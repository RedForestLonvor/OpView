# opview/features

Turns one batch of evaluation windows `x_uv [B, C, T]` (µV, 256 Hz) with electrode coordinates
`xyz [C, 3]` (metres) into a fixed-width `float32 [B, k]` feature vector per view and arm (k 32768
for waveform and dynamics, 24576 for relation (8192 per support), 8192 for frequency and projective),
for the frozen Compass probes (and, differentiably, between encoder and head when fine-tuning).
`scripts/fit_calibration.py` and `scripts/extract_features.py` drive it
through `readout.py`: the T arm (trained checkpoint) and RC arm (same architecture, seeded random
initialisation) export encoder token states (`export.py`), the O arm exports the view's operator
output (`operator_blocks.py`), and every arm goes through the same coordinate-hashed count sketch
(`count_sketch.py`) with its own frozen per-block calibration. Block widths, k per view, the
Relation switches and the hash seed 20260916 are in `configs/eval/compass.json`.

## Files
| File | What it does (one line) |
|---|---|
| `export.py` | runs a frozen encoder and splits its output into named `TokenBlock`s with hashing keys |
| `operator_blocks.py` | the operator (O) arm: per-view operator summaries as `TokenBlock`s |
| `count_sketch.py` | SplitMix64-hashed count sketch, calibration fitting and its npz format |
| `readout.py` | arms, window options and the Relation switches, calibration keys, `Readout` = one (view, arm) sketch |
| `__init__.py` | package docstring only |

## export.py
- `TokenBlock(states [B,N,d], valid [B,N], xyz [N,3] | None, index int64 [N,m])`: one family of token states and the per-token key a sketch hashes (position in metres where the token belongs to a channel or an anchor, plus integer grid positions).
- `encode(view, model, x_uv, xyz, **options)`: casts to float32 on the model's device, checks finite `[B,C,T]` and `[C,3]`, calls `model.encode` (options: `atom_samples` for Frequency, `support_seconds` and, for signed derivations read with `xyz=None`, `measurement` for Relation) and adds `out["tokens"] = token_blocks(...)`. Gradients flow unless the caller disables them.
- `token_blocks` (token order is channel-major, then the grid in row-major order):

| View | Blocks (d) | xyz | index |
|---|---|---|---|
| waveform; `frequency_target` (control, the same blocks of its Waveform encoder) | `macro` C × seconds (192); `micro` C × seconds × 8 (64) | channel | second; second, micro |
| dynamics | `dense` C × T/16 (192) | channel | token |
| frequency | `dense` C × 75 × atoms (192) | channel | group, atom |
| relation (one support) | `anchor` atoms × 6 × K (192); `summary`, `scale` atoms × 6 (192) | Fibonacci anchor on the 0.085 m sphere; none | atom, band |
| projective | `dense` T/16 (192) | none | token |

- With `xyz=None`, channel tokens carry only their grid index, so different channels share keys.
- `native_flat(out)`: all blocks flattened with invalid states zeroed, `[B, ·]` float32 (tests only).

## operator_blocks.py
The O arm: fixed operator summaries per window, no fitted values, everything in µV/10 except Projective.
- `operator_tokens(view, x_uv, xyz, support_seconds=None, max_anchors=12, measurement=None, states="local") -> {block: TokenBlock}` (readout passes the config's `max_anchors` = 14):

| View | Computation | Blocks |
|---|---|---|
| waveform | 1-s patches (T a multiple of 256); per channel mean and sample std over patches of each of the 256 positions | `moments`: C tokens × 512, key = xyz |
| dynamics | `lags.py` fields in 16-sample tokens; per channel valid-sample mean and sample std over tokens of each (field, offset) | `moments`: C tokens × 288, key = xyz |
| frequency | whole window as one ortho rFFT atom; `log1p(|X|²)` of non-DC bins ≤ 75 Hz (F = ⌊75·T/256⌋); `phase_coherence` per bin | `power`: C·F scalars, key xyz + bin; `coherence`: F scalars, key bin |
| relation, `states="local"` | `relation_operator` at one support; log-shape chart `[6,K²]` and log q `[6]` of every atom, valid where the band is | `shape` (atoms·6·K² scalars, key atom, band, coordinate); `scale` (atoms·6 scalars, key atom, band) |
| relation, `states="pooled"` | the same per-atom values; mean and population std over atoms with that band valid | `shape_mean`, `shape_std` (6·K² scalars, key band + coordinate); `scale_mean`, `scale_std` (6 scalars, key band) |
| projective | `scalp_state_tokens` (µV); mean and sample std over valid tokens of the 121 values | `moments`: 1 token × 242, valid iff any token is valid |

- `moments(values, valid, axis, sample_std=True)`: masked mean and std; count 0 gives 0, a single entry has sample std 0.
- `frequency_operator` here is `operators/spectral.frequency_operator` without the 1/2/4-s length restriction; `frequency_target` reads the same operator blocks as `frequency` (hash namespace `operator_frequency_target_*`). Relation reads point xyz, or signed derivations through their `measurement` with `xyz=None` (calibration on hmc-sleep, as in pretraining).
- `operator_flat(tokens)`: blocks flattened in order (the flattened operator array, with pooled Relation states; tests only).

## count_sketch.py
Fixed, untrained compression of token blocks to k columns. For block b with calibration (μ, s):
h = Σ_i Σ_j sign(i,j)·(Z_ij − μ_j)/s_j · e_bucket(i,j) / √N_valid.
- `hash_table(block, coords int64 [N,m], width, k, seed) -> bucket int64 [N,width], sign ±1 float32`: state = mix(seed + γ + FNV-1a(block name)); for each key column state = mix(state + γ + column); per dimension j = 1…width mixed = mix(state + γ·j); bucket = mixed mod k, sign = + if the top bit is 0. mix = SplitMix64 finaliser, γ = 0x9E3779B97F4A7C15, all modulo 2⁶⁴ (no Python `hash`).
- Keys (`token_keys`): xyz rounded to whole millimetres (`quantise_xyz`) then the index columns; a one-atom Frequency window drops its constant atom column. Namespace (`namespace`): `<view>` for a view's only `dense` block, else `<view>_<block>`, prefixed `operator_` for the O arm.
- `project_tokens(states [S,N,d], coords, available, seed, block, k, calibration) -> float32 [S,k]`: float64 arithmetic; invalid tokens contribute nothing and are not counted; a row with no valid token gives zeros (a block without tokens is not hashed); rows are processed in chunks of ≤ 2¹⁸ values with one `bincount` per chunk (bitwise equal to a per-row sketch).
- `project_tokens_torch(states [S,N,d] tensor, coords, available, seed, block, k, calibration, tables=None) -> float32 [S,k]` on the states' device, differentiable in `states`: the same float64 steps as `project_tokens`, the bucket sums by `scatter_add`. On the CPU it equals `project_tokens` bitwise; on CUDA the scatter's order is not fixed, which the float64 sum hides up to its last place. `tables` caches the hash table per (block, keys, d, k, seed, device). Used by the fine-tuning plugin.
- `sketch(view, tokens, widths, calibration, seed, arm)`: one `project_tokens` per block in the order of `widths` (its keys must equal the export's blocks), concatenated; also returns the number of rows without a valid token per block.
- `standardization(calibration, standardize="dimension")`: the calibration a block is read with. `dimension` returns it unchanged; `none` returns centre 0 and one scalar scale √(mean_j s_j²), the RMS of the fitted per-dimension scales (floor included), so z_ij = Z_ij / s. Any other value raises `ValueError`.
- `CalibrationFit`: per block float64 running mean and per-dimension std of valid token states; scale floored at 1e-3 × the block's RMS std; needs ≥ 2 tokens. `save_calibration` / `load_calibration`: one npz with `<arm>/<key>/{mu,scale,count}` and a JSON `meta`.
- `token_coordinates` and `_AXES`: the reference key layout, kept as the reference the tests compare `token_keys` against.

## readout.py
- Arms `T`, `RC`, `O`; calibration sections `encoder`, `random`, `operator`; T and RC share block widths and hash namespaces (`FAMILY`), O has its own.
- `load_arm(view, arm, checkpoint, device)`: T = `models.build.load`; RC = `random_init(view, config, config["seed"])` + the checkpoint's target statistics, eval, no grad; O = config only.
- `window_options(view, samples, supports="all")`: Frequency takes the largest of 1024/512/256 samples that tiles the window. Relation support s ∈ {4, 2, 1} s tiles a window of T samples when its half-overlapping atoms cover it exactly: T ≥ 256s and (T − 256s) divisible by the hop 128s, giving 1 + (T − 256s)/(128s) atoms. `supports="all"` → `{"supports": (s, ...)}`, every tiling support in the order 4, 2, 1; `"longest"` → `{"support_seconds": s}`, the first of them. No tiling support raises `ValueError`. Other views: `{}`.

  | T (samples) | 256 | 512 | 1024 | 1280 | 2048 | 2560 | 3840 | 7680 |
  |---|---|---|---|---|---|---|---|---|
  | tiling supports (s) | 1 | 2, 1 | 4, 2, 1 | 2, 1 | 4, 2, 1 | 4, 2, 1 | 2, 1 | 4, 2, 1 |
  | atoms at 4 / 2 / 1 s | – / – / 1 | – / 1 / 3 | 1 / 3 / 7 | – / 4 / 9 | 3 / 7 / 15 | 4 / 9 / 19 | – / 14 / 29 | 14 / 29 / 59 |

- `arm_options(view, arm, samples, relation)`: the options of one arm. `relation` holds the switches of `sketch.relation`: `encoder_supports` (T, RC) and `operator_supports` (O), each `all` or `longest`, and `operator_states` (O: `local` or `pooled`, added as `states`). Other views: `window_options` for T and RC, `{}` for O.
- `block_widths(table, options)`: one view and family's widths. With `states` the operator table is `table[states]`; with `supports` every block is read once per support, `<block>@support<s>` for s = 4, 2, 1, so the width does not depend on the window.
- `calibration_key(block, options)`: `dense@atom1024`, `anchor@support4` (bare block with `support_seconds`), or the block name itself (per-support blocks already carry `@support<s>`), so Frequency calibrations are per atom and Relation per support, and both Relation modes read the same keys.
- `arm_tokens(view, arm, model, config, x_uv, xyz, options) -> {block: TokenBlock}` under `no_grad`; a Relation `measurement` in `options` goes to the encoder (T, RC) or the operator (O). With `support_seconds` (or no option) it returns the export (`export.encode`) or the operator blocks (`operator_tokens(..., states)`) at that support, with bare names. With `supports` it calls the encoder or the operator once per listed support and returns `<block>@support<s>` for every s of 4, 2, 1; a support not listed (not tiling) gets the same blocks with no token (`states [B, 0, d]`, `valid [B, 0]`, `index [0, m]`), which the sketch turns into zero columns. Per-support blocks have their own namespaces (`relation_anchor@support4`, `operator_relation_shape@support1`) and columns; the sketch divides each by √(its valid tokens), i.e. each support by √(its atoms) times a constant of the montage.
- `standardize_setting(sketch_settings, view, arm)`: `sketch.standardize.<family>.<view>` of the eval config for the arm's family (`encoder` for T and RC, `operator` for O); `dimension` when not named; a value outside `count_sketch.STANDARDIZE` raises `ValueError`.
- `Readout(view, arm, calibration, widths, seed, options, standardize="dimension")`: `options` are the arm's (`arm_options`); widths `block_widths(widths[family][view], options)`; resolves the arm's calibration per block (missing key raises `KeyError`) and applies it with `count_sketch.standardization(·, standardize)`; calling it returns `sketch(...)`. `differentiable(tokens)` returns the same columns as a float32 tensor on the tokens' device, with gradients into the token states (`project_tokens_torch` per block, hash tables cached in `tables`); `opview/eval/plugins/OpViewFinetune` reads the encoder through it while fine-tuning.

### Relation blocks
P_s atoms at support s (table above), K_s = min(3 / 9 / 14, C − 1) at 1 / 2 / 4 s (signed derivations: min(cap, rank)). Index columns as listed; the band is column 1 of every per-atom block.

| Setting | Blocks | Tokens × d | xyz | index |
|---|---|---|---|---|
| encoder, `all` | `anchor@support<s>` | P_s·6·K_s × 192 | anchor | atom, band |
| | `summary@support<s>`, `scale@support<s>` | P_s·6 × 192 | none | atom, band |
| encoder, `longest` | `anchor`, `summary`, `scale` at the longest s | as above | | atom, band |
| operator, `all`, `local` | `shape@support<s>` | P_s·6·K_s² × 1 | none | atom, band, coordinate |
| | `scale@support<s>` | P_s·6 × 1 | none | atom, band |
| operator, `longest`, `local` | `shape`, `scale` at the longest s | as above | | |
| operator, `longest`, `pooled` | `shape_mean`, `shape_std` | 6·K_s² × 1 | none | band, coordinate |
| | `scale_mean`, `scale_std` | 6 × 1 | none | band |

`operator_supports: all` with `operator_states: pooled` also works (`shape_mean@support<s>`, ...). On a 4 s window with C ≥ 15 the local operator reads 7, 3 and 1 atoms of 6·9, 6·81 and 6·196 shape scalars at 1, 2 and 4 s.
