# opview/models

The five view encoders with their self-supervised losses, the shared transformer blocks, and
checkpoint loading. Each model takes microvolt windows `x_uv [B, C, T]` at 256 Hz plus electrode
coordinates `xyz [C, 3]` (metres, 0.085 m head sphere, or None) and exposes the same contract:
`install_statistics(dict)` (target statistics fitted once by `opview/pretrain/statistics.py`),
`forward(...) -> output dict` and `loss(output) -> {loss, trivial_loss, ...}` (driven by
`opview/pretrain/steps.py`; `loss` is back-propagated, `trivial_loss` is the detached loss of a
fixed baseline predictor), and `encode(...) -> dense token states` for frozen export
(`opview/features/export.py`). Trunks use `dim = 192` and 8 heads (`configs/pretrain/*.json`).

| | Waveform | Dynamics | Frequency | Relation | Projective |
|---|---|---|---|---|---|
| Model input | x / row RMS of visible samples, 1-s patches | x/10 and 8 causal lag differences | standardised log power, bins ≤ 75 Hz of 1/2/4-s atoms | standardised log-shape and log-scale of anchor CSDs | 120-d projector + log RMS per 16-sample token |
| Token grid | C × 1 s (8 micro tokens of 125 ms inside) | C × 62.5 ms | C × 75 one-hertz groups × atoms | atoms × 6 bands × (K nodes, K² edges) | 62.5 ms (no channel axis) |
| Trunk | 8 criss-cross blocks | 4 fine + 4 coarse causal criss-cross blocks | 8 tri-axial blocks | 2 graph layers, band mixer, 2 temporal blocks | 8 local/global blocks |
| Pretext | 25 % of channel × 250 ms atoms hidden; whitened spectral error on hidden samples | smooth-L1 of x[t+h] − x[t], h = 16/32/64 samples | MSE, every bin visible | MSE shape + 0.25 MSE scale, all visible | 0.9 projector + 0.1 log-RMS residual + 1.0 topography, all visible |
| Masked option (`mask`) | — | — | `channel_1hz`: 25 % (`mask_fraction`) of channel × 1 Hz units hidden in every atom | `chart_unit`: 25 % (`mask_fraction`) of each band's chart units (diagonals, pairs) hidden in every atom | `point_span2`: 25 % (`mask_fraction`) of tokens hidden, single and paired |
| Retention (0.2) | batch reference, fully visible seconds | batch reference, 2-s causal window | none | fixed reference per support, whole atom | fixed reference, 2-s causal window |
| Slots (0.05) | macro + visible micro states | all tokens | none | detached summary + scale states | valid tokens |
| `encode` | `dense [B,C,T/256,192]`, `dense_micro [B,C,T/256,8,64]` | `dense [B,C,T/16,192]` | `dense [B,C,75,T/atom,192]` | `representation [B,P,6,(K+2)·192]` | `dense [B,T/16,192]` |

## Files
| File | What it does (one line) |
|---|---|
| `blocks.py` | RMSNorm, SwiGLU, rotary time, criss-cross and tri-axial attention blocks, coordinate embedding and bias |
| `trunk.py` | coordinate-conditioned criss-cross trunk (Waveform, Dynamics); `masked_average`, `selected_mean` |
| `retention.py` | band-power retention term added to a pretext loss |
| `slots.py` | 16-slot training auxiliary over native states (not exported) |
| `build.py` | view registry, seeded initialisation, release-checkpoint loading |
| `waveform.py` | Waveform encoder, granular mask, whitened masked reconstruction |
| `dynamics.py` | Dynamics causal encoder, future-change prediction |
| `frequency.py` | Frequency encoder, log-power autoencoder, training support cycle, optional channel × 1 Hz mask |
| `frequency_target.py` | control of Frequency, not a view: the Waveform encoder trained to predict the Frequency target |
| `relation.py` | Relation encoder, CSD chart autoencoder, optional chart-unit mask, (support, K) tables and their fitting |
| `projective.py` | Projective encoder, scalp-state autoencoder, optional token mask |
| `__init__.py` | package docstring only |

## blocks.py
Shared layers; both attention blocks RMS-normalise queries and keys per head and call `scaled_dot_product_attention`.
- `RMSNorm(dim, eps=1e-6)` computes in float32 and multiplies by a float32 weight, so a bf16 input comes back float32.
- `SwiGLU(dim)`: hidden width ⌊8·dim/3⌋ rounded up to a multiple of 64 (192 → 512, 64 → 192, 48 → 128). `LayerScale` init 1e-4. `drop_path`: per batch row, global RNG.
- `RotaryTime(head_dim, base=1e4)`: angle = seconds · base^(−2i/d), positions in physical seconds.
- `CrissCrossAttention(dim, heads)` on `[B,C,N,D]`: heads/2 attend across channels at each time (optional additive bias `[heads/2,C,C]`), heads/2 across time with rotary; `CausalCrissCrossAttention` masks later tokens. `ModernBlock`: pre-norm attention + SwiGLU, LayerScale, drop path.
- `CoordinateRelativeBias(heads)`: MLP(Δx, Δy, Δz, ‖Δ‖; hidden 64) → `[heads,C,C]`. `ElectrodeCoordinateEmbedding`: sin/cos(xyz·2^k·π), k = 0…7 (48 features) → MLP(128) → dim.
- `TriAxialAttention` on `[B,C,F,N,D]` (heads % 4 = 0): heads/4 across channels (bias), heads/4 across frequency groups (bias), heads/2 across time (rotary); folded batches above 65 535 are sliced (CUDA grid limit). `TriAxialBlock` wraps it like `ModernBlock`.

## trunk.py
- `CoordinateTimeTrunk(dim, heads, depth, max_drop_path, causal=False)`: tokens `[B,C,N,D]` + `ElectrodeCoordinateEmbedding(xyz)` per channel, spatial bias from `CoordinateRelativeBias(heads/2)`, `depth` `ModernBlock`s (drop path linspace(0, max, depth)), RMSNorm. With `coordinates=None` neither embedding nor bias is applied.
- The embedding and the bias are computed from float32 coordinates with autocast off and then cast to the token dtype, so the trainer's bf16 autocast does not round the coordinates (bf16 would move them by up to 0.2 mm); float32 runs are unchanged.
- `masked_average(value, mask)` = Σ value·mask / Σ mask; raises on an empty mask; NaN at masked positions would still propagate.
- `selected_mean(value, selected)`: the same through `torch.where`, 0 for an empty selection (hidden and visible parts of the masked R and P losses).
- Used by Waveform (8 blocks) and Dynamics (two causal trunks).

## retention.py
`bandpower_retention_terms(base, prediction, target, valid, weight, reference_mean=None, reference_risk=None)` adds a smooth-L1 band-power term scaled to the pretext's trivial loss L0 (`base["trivial_loss"]`, detached).
- R = mean smooth-L1(prediction, target) `[…,5]` over valid positions.
- Batch reference (Waveform, Dynamics): R0 = smooth-L1 of the per-band mean of the batch's valid targets (detached, floored 1e-3); `loss = L + w·L0·R/R0`, `trivial_loss = (1 + w)·L0`.
- Fixed reference (Relation, Projective): `loss = L + w·L0·R/risk`, `trivial_loss = L0 + w·L0·R0/risk`, with R0 against the installed training mean.
- w = `RETENTION_WEIGHT` = 0.2. No valid position: the pretext loss is kept and the head joins the graph through `0·Σprediction`. Frequency does not use this term.

## slots.py
Training auxiliary (W, D, R, P), weight 0.05; its parameters (`latent_interface`) are in checkpoints but never exported.
- `ContinuousNativeSlots(dim=192, count=16, heads=8)`: 16 learned queries cross-attend to the states `[B,S,D]` (keys/values from RMSNorm(state) + MLP(8-d coordinate)); residual + 0.1·SwiGLU, RMSNorm; a row without valid states gives zero slots. The decoder's queries come from coordinates only and attend to the slots; it reconstructs each valid state divided by its RMS over D, detached. MSE over valid states, decoded 1024 states at a time.
- `state_coordinates`: `[0:3]` xyz (m) or 0, `[3]` log1p(t s)/4, `[4]` log1p(f Hz)/log 76, `[5]` log1p(support s), `[6]` 1 if xyz is known, `[7]` state kind set by the caller (0; 1 = Relation scale, 2 = Waveform micro).
- `add_slot_loss`: `loss += 0.05 · trivial_loss · slot_loss` (training mode only). W, D, P pass live states (gradient reaches the encoder through the slot encoder); R passes detached states.

## build.py
- `MODELS` maps view → class; `build_model(view, config)` = `MODELS[view](**config["model"])` drawn from the global RNG.
- `CONTROLS` maps a control's name → class (`frequency_target`); `build_model`, `random_init` and `load` take it as a `view`. `MODELS` stays the five views.
- `random_init(view, config, seed)` builds under `fork_rng` after `manual_seed(seed)`: the trainer's initialisation and the RC evaluation arm.
- `load(path, device) -> (view, model, resolved_config)`: reads `{view, resolved_config, target_statistics, model, global_step}` with `weights_only=True`, calls `install_statistics` before `load_state_dict(strict=True)` (statistics-derived buffers such as Dynamics per-bucket scales and Relation tables are non-persistent), returns the model in eval mode with `requires_grad=False`.
- `from_payload(payload, device)`: the same from a payload already in memory; `load` reads the file and calls it, `opview.hub` passes the payload it rebuilds from a Hugging Face folder.

## waveform.py
Masked reconstruction on 1-s patches (`PATCH_SAMPLES = 256`), micro tokens of 32 samples (125 ms), mask atoms of 2 micros (64 samples, 250 ms).
- `granular_mask(B, C, N, generator, device) -> bool [B,C,N,8]`: exactly C·N of the 4·C·N atoms of each row hidden (random permutation). `crop_micro_step`: on every 4th one-based update each row is cropped to a random 1-s window.
- `forward(x_uv, xyz, micro_mask)`:
  1. z = x / r, r = per-row RMS over the visible samples of the complete seconds (floor `amplitude_floor_uv` = 0.1 µV, no grad); patches `[B,C,N,256]`.
  2. Micro tokenizer: hidden micros zeroed; Linear(32→64) + learned position + depthwise conv (k 3) residual + one 4-head local attention/SwiGLU block (rotary on micro centres) + RMSNorm; hidden micro states zeroed again.
  3. Macro token = Linear(8·64→192)(micro states) + MLP(log RMS of the patch's visible samples); a channel-second with all 4 atoms hidden becomes `mask_token` (so it is trained only on ≈0.4 % of cells).
  4. `CoordinateTimeTrunk` (8 blocks, token time (n+½) s); head Linear(192 → 129×2) whitened rFFT coefficients, imaginary DC and Nyquist forced to 0.
- `loss`: target C = w ⊙ rFFT(taper·z), taper = 0.98·Hann(256, symmetric) + 0.02, w_f = max(P_f, 1e-5·max P)^−½ from the installed mean training power P `[129]`; effective bins Σ P·w² must be ≥ 8. Error spectrum (pred − C)/w → irFFT → zero outside hidden samples → rFFT·w → Σ|·|²/effective bins ÷ hidden fraction, averaged over channel-seconds with a hidden sample; trivial = the same with pred = 0. The error is measured on the tapered patch, so hidden samples at patch edges weigh down to 0.02.
- Retention: log band power of each fully visible channel-second (1-s window on z); slots: macro states + visible micro states (Linear 64→192, kind 2).
- `spectral_metric_moments`: summed tapered patch power of fully visible RMS-normalised windows (statistics install the mean). `encode` needs T a multiple of 256; nothing hidden.

## dynamics.py
Causal future-change prediction on 16-sample tokens (62.5 ms).
- `LagScaleTokenizer`: the 9 fields of `lags.py` cut to `[N, 9, 16]` (N = T//16); per field Linear(16→48) + lag embedding (log1p(lag)/8, level flag) + projection of the missing-sample mask; 4-head (12-d) attention across the 9 fields in float32 with autocast off; + 0.1·SwiGLU; Linear(9·48 → 192).
- `CausalHierarchicalTrunk`: causal depthwise conv (k 5, left pad 4; LayerScale 1e-2) → fine causal `CoordinateTimeTrunk` (4 blocks) → coarse causal trunk (4 blocks) over means of complete 4-token blocks timed at their last token; token t adds Linear(state of the latest block ending at or before t) (LayerScale 0.1); RMSNorm. Token time = end time (n+1)/16 s. Token t sees only samples ≤ 16t + 15.
- `future_change`: x[e+h] − x[e] (µV/10) at token end e = 16t + 15, h = 16, 32, 64; scored where e ≥ 128 (all lags exist, t ≥ 8) and e + h < T. `forward(..., corpus_index=bucket)` divides by that training bucket's per-horizon scale (`target_scale_c{n}`); `corpus_index=None` uses the pooled `target_scale`.
- `loss`: smooth-L1 (β 1) over scored targets; trivial = zero-change predictor; retention on the 2-s causal window (tokens t ≥ 31); slots on all token states.
- `forward` needs T ≥ 512 (the retention window raises below); samples after the last complete token serve only as future targets. `encode` needs T > 128, a multiple of 16, and also returns `lag_complete [N]`.

## frequency.py
Power-only autoencoder on a channel × 75 one-hertz groups × atom grid; no phase anywhere, no retention, no slots.
- `crop_native_training_support(x, update, generator)`: requested support from `SUPPORT_CYCLE` = (32, 1, 32, 2, 32, 4, 32, 32) s at (update − 1) mod 8; crop to the largest of 1/2/4/32 s that fits, random offset per row; atom = min(crop, 4 s).
- `power(x, atom)`: orthonormal rFFT of x/10 per atom (k = atom/256), the 75·k non-DC bins ≤ 75 Hz, log1p(|X|²/pair²) standardised by the per-bin training mean and scale → `[B,C,75,N,k]`; group g holds the bins in (g, g+1] Hz.
- Tokens: Linear(k→192) + MLP of the group's bin frequencies (log1p(f)/log 76), both per atom size; time = atom centre. The frequency MLP, the sensor embedding and the spatial bias run in float32 with autocast off (bf16 would round bins above 64 Hz to 0.5 Hz).
- `FrequencyTrunk`: sensor embedding + spatial bias (2 heads) when xyz is given; 8 `TriAxialBlock`s, each preceded by a residual depthwise temporal conv (k 3, LayerScale 1e-2). Spectral heads get a learned per-head weighting of three fixed edge types between groups (|Δg| ≤ 4; overlap with 2× and 3× harmonics; hub groups 2, 6, 10, 21, 37, 59 linked to all) and −∞ elsewhere. Blocks 4–7 run on means of adjacent atom pairs (when N > 1) and add their update back to both atoms.
- `output_projection` Linear(192,192) initialised to the identity; decoder Linear(192→k) per atom size.
- `loss`: per-window MSE over all (C, 75, N, k) entries, averaged over windows; trivial = mean target² (zero predictor). Only the layers of the step's atom size get gradient.
- `encode(..., atom_samples=None)`: default atom 1024 if T ≥ 1024, else T; T must be a multiple of the atom.

Masked option (`mask = "channel_1hz"`, `configs/pretrain_mae/frequency.json`): meant to teach where each rhythm sits on the scalp (a hidden channel's power follows from the other channels at that frequency) and the spectral shape and harmonic structure (from the neighbouring and harmonic groups), the structure of SSVEP responses.
- `channel_group_mask(B, C, generator, device, fraction=0.25) -> bool [B,C,75]`: per row round(fraction·C·75) (channel, group) units, shared by every atom and bin of the group. Constraints: at most ⌊C/3⌋ hidden per group (≥ 2/3 of the channels visible); at most 2 hidden in any 5 consecutive groups of a channel (groups beyond 1–75 Hz count as visible); groups g, 2g+1, 3g+2 of a channel (the f, 2f, 3f Hz bins of f = g+1 Hz) never all hidden. Filled group by group from 1 Hz up: the row total spread evenly (remainder on random groups), shortfalls carried to the next group, the eligible channels of highest random priority taken. C < 3 hides nothing and C = 5 at most 20 %; a larger fraction is capped near ⌊C/3⌋/C (at most 1/3), and below that a row ends at most 1.5 % of its units short (C = 3); the step reports the fraction. Draws B·C·75 + B·75 uniforms on the generator's device at any fraction.
- `forward(..., hidden_units)`: a hidden unit's power is zeroed before the content projection and the projection's output (bias included) zeroed after it, so its token is the bin-frequency and sensor embedding alone; no parameter is added (the state dict and the RC arm are V2's). Because every atom of a unit is hidden, the temporal convolution, the atom pairing and the time heads mix a hidden token only with hidden copies of itself.
- `loss`: per window, hidden-entry MSE + 0.25 · visible-entry MSE, averaged over windows; trivial: the same of zero. `mask_fraction`; `mask_ratio_trivial`, `mask_ratio_channel`, `mask_ratio_frequency`: hidden MSE over that of zero, of the mean of the visible ones among the 4 nearest channels (Euclidean xyz; all visible channels of the group without xyz or when none is visible), and of the mean of the visible ±1 Hz groups (±2 Hz at the spectrum's ends) — `interpolation_baselines`, no grad, float32.

## frequency_target.py
Operator-as-target control of the masked Frequency view (`configs/pretrain_control/frequency_target.json`): the Frequency operator is the prediction target of a raw-waveform encoder instead of the encoder's input. `FrequencyTargetModel` subclasses `WaveformModel`, deletes what that class builds for its own objective (`WAVEFORM_OBJECTIVE`: spectral and band-power heads, slots, taper and whitening metric) and adds the target.
- Input and encoder: the Waveform view's, unchanged (`relative_patches`, `_encode`): x / visible common RMS, hidden micros zeroed, macro tokens, 8 criss-cross blocks. The parameters are drawn in the Waveform order, so `random_init` with a seed gives the Waveform view's initial encoder of that seed; 4,072,813 parameters (encoder 3,769,888).
- Target: `power(x, atom)` = `FrequencyModel.power` under the Frequency tables (`install_statistics` = `FrequencyModel.install_statistics`; buffers `pair_scale_*`, `log_power_mean_*`, `log_power_scale_*`), `[B,C,75,N,k]` of the whole support, hidden samples included, detached.
- `target_head[str(atom)]`: Linear(k·192 → 75·k) on the concatenated macro states of each atom's k seconds (k = atom/256), per channel and atom. Its output `log_power [B,C,75,N,k]` is the predicted ln|Z|² of the normalised window z = x / r (r = `visible_common_rms`, the scale `relative_patches` divides by). Only the head of the step's atom size gets gradient.
- `standardised(log_power, rms_uv, atom)`: the same in the target's coordinates. The window's spectrum is X = (r/10)·Z in µV/10, so its target is `(softplus(log_power + 2 ln(r/10) − 2 ln pair) − mean) / scale` (log1p(eᵛ) = softplus(v)); float32 with autocast off, nothing learned. The encoder never sees r and the target moves with it (a doubled window: no encoder state changes, the standardised target of the test windows rises by about 1.5), so without this step that part of the target could only be guessed from what correlates with amplitude. With it, the true ln|Z|² gives the target itself at every scale, the 0.1 µV floor included (`tests/test_frequency_target.py`, to 1e-4).
- `forward(x, xyz, micro_mask, *, atom_samples)` → `prediction` (= `standardised(log_power, r, atom)`), `target`, `hidden`, `micro_mask`, `log_power`; T must be a multiple of the atom. `loss` = `FrequencyModel.loss` without hidden units: per-window MSE over every (C, 75, N, k) entry, averaged over windows; trivial = mean target². No retention, no slots.
- `encode` is `WaveformModel.encode`: `dense [B,C,T/256,192]`, `dense_micro [B,C,T/256,8,64]`; it reads neither the heads nor the tables, and like the Waveform view's export it carries no absolute amplitude.

## projective.py
Autoencoder of the 16-sample scalp-state tokens of `scalp_harmonics.py`; no coordinates enter the encoder.
- `targets(x_uv, xyz)`: operator tokens with the chart cached per montage (key: xyz as float32 bytes; the cache ignores device). `objective_validity`: valid tokens of rows holding ≥ 2 of them.
- Encoding: input 121 = [(projector − mean)/global scale, (log RMS − mean)/scale]; token = Linear(121→192)(standardised, invalid zeroed) + `ProjectiveQuadraticTokenizer` (32 learned unit probes θ, θᵀQθ of the raw projector Q → MLP); + Linear(121→192)(row mean of the standardised valid tokens). Invalid tokens are set to `mask_token`, but every block zeroes them, so `mask_token` never reaches an output.
- 8 `ProjectiveLocalGlobalBlock`s: depthwise conv (k 5) → SiLU residual; 8-head attention (rotary on group centres) among the means of 4-token groups over valid tokens, broadcast back to the group; SwiGLU; drop path linspace(0, 0.1, 8); invalid tokens zeroed.
- Heads: Linear(192→121) predicts the residual target − row mean; topography Linear(192→120) predicts the standardised projector itself; band-power Linear(192→5).
- `loss` = 0.9·projector MSE + 0.1·log-RMS MSE + 1.0·topography MSE over objective-valid tokens; trivial = row-mean predictor for the first two, batch-centre predictor for topography. Retention: fixed reference, channel-mean log band power on a 2-s causal window (tokens ≥ 31). Slots on valid tokens.
- `encode` needs point xyz and T a multiple of 16; `dense_valid` is the operator validity, invalid tokens export as 0.

Masked option (`mask = "point_span2"`, `configs/pretrain_mae/projective.json`): inferring a moment's scalp topography from the states before and after it is meant to teach microstate dynamics, how long a state lasts and how it turns into the next.
- `point_span_mask(valid, generator, fraction=0.25) -> bool [B,N]`: of a row's V objective-valid tokens, h = round(fraction·V) hidden: h // 4 runs of two tokens (125 ms), the rest single tokens. Every run has a valid visible token on each side, so runs never touch and none is longer than two. Greedy in random order, pairs first; single tokens take over any pair without room; a row whose valid runs are too short ends short (reported); rows of valid tokens reach every count up to a fraction of 0.4, and above it random placement jams (2 of 16, 7 of 512 tokens short at 0.5). Draws 2·B·N uniforms on the generator's device at any fraction, places on the CPU.
- `forward(..., hidden_tokens)`: hidden tokens are zeroed before `input_projection` and the quadratic tokenizer, enter as `mask_token`, and are left out of the row mean (context and residual target use visible tokens only); in the blocks they are valid tokens.
- `loss`: projector and log-RMS terms (and their trivial row-mean predictor) = mean over hidden tokens + 0.25 · mean over visible ones; topography, retention (its target is the raw waveform's band power, never an input) and slots unchanged. `mask_fraction`; `mask_ratio_trivial` and `mask_ratio_interpolation`: hidden 0.9 projector + 0.1 log-RMS error over that of the visible row mean and of the mean of the two flanking visible tokens.

## relation.py
Autoencoder of anchor-space cross-spectral shape and scale per (atom, band).
- Supports: `draw_support` samples 1/2/4 s with probabilities 0.25/0.25/0.5 renormalised over those that fit; atom hop is half an atom; K caps 3/9/14 (`max_anchors` = 14), K = min(cap, C − 1) on point montages. `signed_measurement`: the hmc-sleep rows C3−M2, C4−M1, F4−M1, O2−M1 go through `derivation_basis` instead of xyz.
- Chart (`shape_and_scale`, float64, no grad): q = trace/K; shape = log(S/q + 1e-3·I) by eigendecomposition, flattened to K² (diagonal, √2·Re upper, √2·Im upper); scale = log q. Both standardised by the (support, K) table: band means `[6,K²]`, per-family RMS (diagonal/real/imaginary) `[6,3]`, scale mean and RMS `[6]`. `table()` raises `KeyError` for a missing (support, K).
- Graph per (atom, band): K node tokens (diagonal value, anchor geometry, band, visibility) and K² ordered-edge tokens (Re, Im, pair geometry); evidence = residual SwiGLU of them. Two layers in which node and edge queries cross-attend to the fixed evidence memory (visible entries only); then self-attention across the 6 bands per node and per edge; RMSNorm. Summary state = Linear(mean node state ‖ attention-pooled node+edge context).
- Scale branch: Linear(standardised log q) + band embedding + attention over all valid (atom, band) scale states (rotary on atom time, zero-initialised output) → RMSNorm → scale head.
- Temporal: per band, 2 `RelationTemporalBlock`s over atoms (depthwise conv k 3, rotary attention, SwiGLU); node and edge states are FiLM-modulated by (temporal − local summary).
- Decoder: diagonal and directed edge heads → Hermitian matrix (real part symmetrised, imaginary antisymmetrised) → chart.
- `loss`: MSE over every valid shape coordinate + 0.25·MSE of standardised log q; trivial = zero predictor. Retention: fixed reference per support, channel-mean log band power of the whole atom, predicted as head(mean summary over valid bands ‖ log-q contrasts) + mean log q. Slots read detached summary (kind 0) and scale states (kind 1). A batch without any valid band sets `view_missing` and returns a constant zero loss, which the trainer skips.
- The tower's attention masks always keep at least one key (rows without valid entries attend to a zeroed first entry); the slot encoder has no such guard.
- `BalancedReadout`: per (atom, band) export width (K+2)·192: after a fixed orthogonal rotation seeded by `readout_seed`, each anchor keeps 192 − (K−1)r coordinates of its node state and r = ⌊96/(K−1)⌋ of each outgoing ordered-pair state (K = 3: 96 + 2·48; 9: 96 + 8·12; 14: 101 + 13·7), then the summary and the scale state.
- `encode(x, xyz, support_seconds, measurement=None)` → `representation`, `dense` (summary), `dense_scale`, `valid [B,P,6]`.
- Statistics: `fit_statistics` (two passes over a replayable stream: pooled tables per (support, K) and the per-support retention mean, then its Huber risk), `atom_rows`, `table_from_moments` (used by `scripts/fit_relation_tables.py`), `add_table` installs fold- or montage-specific tables; `fit_table` is a convenience wrapper not used by the scripts.

Masked option (`mask = "chart_unit"`, `configs/pretrain_mae/relation.json`): completing a channel pair from the others is meant to teach which pairs rise and fall together (networks) and the lagged interactions in the imaginary parts — the edge information motor imagery depends on, which the readout reads from node and edge states.
- `chart_unit_counts(K, fraction=0.25)`: per band round(fraction·K(K+1)/2) units, split in proportion between pairs and diagonals, with at most ⌊min(fraction, 0.25)·K(K−1)/2⌋ pairs (≥ 75 % visible at any fraction) and at most K − 1 diagonals: K = 3 → 0 pairs + 2 diagonals (2/6 units, 2/9 coordinates); K = 9 → 9 + 2 (11/45); K = 14 → 22 + 4 (26/105). Above a quarter the extra units are diagonals, and the units are capped at ⌊K(K−1)/8⌋ + K − 1 (1/3 at K = 3 and 14, 17/45 at K = 9, at most 2/5); up to a quarter nothing is capped.
- `chart_unit_mask(B, K, generator, fraction=0.25) -> bool [B,6,K²]` (chart layout; a pair's √2·Re and √2·Im together), shared by every atom: pairs in random order, kept while both anchors keep at least half of their K − 1 pairs visible; random diagonals. Draws B·6·(K(K−1)/2 + K) uniforms on the generator's device at any fraction, selects on the CPU. `forward(..., mask_generator, mask_fraction=0.25)` draws it once K is known.
- The tower zeroes hidden coordinates of the standardised chart before `_graph`; a node is visible when its diagonal is, an edge (both directions) when its pair is, independently of its anchors (derived edge visibility from anchors). Evidence memory, node mean and the attention-pooled context use visible nodes and edges only. `VisibleScaleContext` reads log q alone, which the chart does not depend on, so it stays visible.
- Not a leak: every visible coordinate depends on the whole CSD, but chart coordinates are free parameters (any Hermitian L with eigenvalues above log 1e-3 is the chart of a valid CSD), except one scalar coupling from trace normalisation, tr exp(L) = K(1 + 1e-3), which fixes a lone hidden coordinate exactly (K = 2 hides one diagonal) and is negligible otherwise.
- `loss`: shape = hidden-coordinate MSE + 0.25 · visible-coordinate MSE (trivial: the same of zero); scale, retention and slots unchanged. `mask_fraction_<s>s` (hidden units at that support) and `mask_ratio_diagonal` / `_real` / `_imaginary` (hidden MSE over that of zero, per family present).
