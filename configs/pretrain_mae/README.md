# configs/pretrain_mae

Masked autoencoder (MAE) versions of three views. Each file is `configs/pretrain/<view>.json`
with a `mask` field and nothing else changed (30,000 updates, as the autoencoders), and equals the
corresponding base configs in `configs/pretrain/` plus a `mask` field (verified by `tests/test_masks.py`).
Frequency, Relation, and Projective are provided in both autoencoder (`configs/pretrain/`) and 25%-masked
(`configs/pretrain_mae/`) variants. Run them with `scripts/pretrain.py`:

```
python scripts/pretrain.py configs/pretrain_mae/projective.json --store-root <stores> --quality-root <quality> --output runs/projective_mae --full-checkpoints
```

| File | `mask` | Hidden in every atom (25 % per window) | Meant to teach |
|---|---|---|---|
| `frequency.json` | `channel_1hz` | (channel, 1 Hz group) units; each group keeps 2/3 of its channels, each channel 3 of any 5 neighbouring groups, and f, 2f, 3f are never all hidden | the spatial distribution of each rhythm, spectral shape and harmonic structure |
| `relation.json` | `chart_unit` | per band, log-chart diagonals and channel pairs (Re and Im together); 75 % of pairs and a diagonal stay visible, every anchor keeps half of its pairs | covariation of connectivity patterns and lagged (imaginary) interactions |
| `projective.json` | `point_span2` | 62.5 ms tokens, half as single tokens and half as 125 ms pairs, each flanked by visible tokens | microstate dynamics: how long a scalp state lasts and how it turns into the next |

Loss: hidden error + 0.25 × visible error; the other terms of each view are unchanged. The
training log adds `mask_scheduled` (the fraction the update asked for) and `mask_*` terms: the
realized hidden fraction (Relation per support, e.g. `mask_fraction_1s`, since K = 3 at 1 s hides
2 of 6 units) and the hidden error over the zero predictor and over interpolation baselines
(Frequency: nearest channels and ±1 Hz; Relation: per family diagonal, Re, Im; Projective: the
two flanking tokens). Export and evaluation read every unit, exactly as for the autoencoder checkpoints.
Details: `opview/models/README.md`, `opview/pretrain/README.md`.

## Other fractions

`mask_fraction` sets the hidden fraction (absent: 0.25, matching these shipped files bit for bit);
`mask_ramp_updates` R with `mask_start_fraction` raises it linearly from the start at update 1 to
`mask_fraction` at update R (`configs/pretrain/README.md`). For example, beside `"mask"`:

```
"mask_fraction": 0.10
"mask_fraction": 0.25, "mask_ramp_updates": 15000, "mask_start_fraction": 0.05
```

Every constraint above holds at every fraction; a fraction the constraints cannot reach is capped
and the log's realized fraction shows it (`tests/test_masks.py` checks 0.05 to 0.5):

| View | Realized fraction | Capped |
|---|---|---|
| Frequency | round(f · C · 75) units per window, at most ⌊C/3⌋ per group, within 1.5 % of the units | above ⌊C/3⌋ / C: 0.25 at C = 4 and 8, 0.20 at C = 5 (so 0.25 is capped there too), 0.30 at 10, about 0.32 at 19 to 64, never above 1/3; nothing for C < 3 |
| Relation | per band round(f · K(K+1)/2) units, at most min(f, 1/4) of the pairs and K − 1 diagonals; above 1/4 the extra units are diagonals | nothing up to 0.25 (only rounding: K = 3 hides 0 units at 0.05, 1 of 6 at 0.10 to 0.24); above, at ⌊K(K−1)/8⌋ + K − 1 units: 1/3 at K = 3 and 14, 17/45 at K = 9, at most 2/5 |
| Projective | round(f · V) of a row's V valid tokens, half of them in 125 ms pairs | nothing up to 0.4 on rows of valid tokens; at 0.45 and 0.5 random placement jams (2 of 16, 7 of 512 tokens short at 0.5); fragmented rows earlier |
