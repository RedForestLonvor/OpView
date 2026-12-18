# configs/pretrain

One file per view, the only argument of `scripts/pretrain.py` besides paths. The trainer copies
it unchanged into every checkpoint as `resolved_config`; evaluation reads it back from there.
What one run does with these values is described in
[opview/pretrain/README.md](../../opview/pretrain/README.md).

## Fields

| Field | Read by | Meaning and effect |
|---|---|---|
| `view` | `opview.pretrain.train`, `statistics.fit`, `steps.training_step`, `models.build.MODELS` | which model class, corpus share column (`weights[view]`), statistics fitter and loss step to use |
| `model` | `models.build.build_model` (`MODELS[view](**model)`) | constructor arguments. `dim`: token width. `heads`: attention heads. `depth`: trunk blocks. `max_drop_path`: stochastic-depth rate, rising linearly from 0 over the blocks. Waveform `amplitude_floor_uv`: floor (µV) of the per-window RMS scale. Relation `max_anchors`: anchor cap K (effective K = min(cap, Welch limit of the support, C − 1)). Relation `temporal_depth`, `temporal_kernel`: temporal blocks over atoms and their convolution width. Relation `readout_seed`: seed of the fixed orthogonal rotation in the exported readout |
| `origin` | nothing | provenance label of the objective |
| `mask` (optional) | `train.train` → `steps.training_step` (`steps.check_mask`) | masked training of Frequency (`channel_1hz`), Relation (`chart_unit`) or Projective (`point_span2`); absent or `none` (every file here) runs the unmasked autoencoder objective. Any other value, or a mask on another view, stops the run. See `configs/pretrain_mae/` |
| `mask_fraction` (optional) | `steps.scheduled_fraction` → `steps.training_step` (`steps.check_mask_schedule`) | fraction of the view's units the mask hides, in (0, 1); absent: 0.25. A fraction the view's constraints cannot reach is capped and the realized one logged (`configs/pretrain_mae/README.md`). Needs a `mask` |
| `mask_ramp_updates`, `mask_start_fraction` (optional) | same | a ramp: the fraction rises linearly from `mask_start_fraction` (in (0, `mask_fraction`)) at update 1 to `mask_fraction` at update `mask_ramp_updates` (an integer ≥ 2; 0 or absent: no ramp) and stays there; a function of the update alone, so resuming is exact. Each needs the other |
| `corpus` | `train.view_corpus` (also through `train.prepare` in `scripts/fit_calibration.py`, `scripts/fit_relation_tables.py`) | name of `opview/data/corpora/<corpus>.json` (stores, banks, per-view shares) |
| `support_rule` | `opview.data.supports.open_corpus` (also in the two scripts above) | minimum good run: `default` 2 s, `single_second` 1 s; supports are min(32 s, run) |
| `steps` | `train.train` | number of updates (skipped updates count); a release checkpoint is written at the last one |
| `schedule_steps` | `train.learning_rate_factor` | applied optimizer steps at which the cosine reaches 0 |
| `warmup` | `train.learning_rate_factor` | applied optimizer steps of linear warm-up from lr/warmup to lr |
| `cooldown` (optional) | `train.learning_rate_factor` | `{start, end}`: from applied step `start` the factor falls linearly from its half-cosine value there to 0 at `end`; absent (every file here): the half-cosine alone |
| `sampler.updates_per_epoch` | `MixedUpdateSampler`; `train.train` | updates per epoch: the period of window allocation and reseeding (`seed + 1009 · epoch`); with `--full-checkpoints` a resume file is written at each of its multiples |
| `sampler.windows_per_update` | `MixedUpdateSampler` | windows in every update, from all buckets |
| `sampler.cost_budget` | `resource_batch_size` | channel × sample budget of one micro-batch: size = floor(budget / (C · T)), clamped to [1, `max_batch`] and to the bucket's unique windows; computed on the stored support, before any crop. W, D and R statistics batches use it too |
| `sampler.max_batch` | same; `steps.admit_projective_rows` | cap on windows per micro-batch (W, D, R statistics too); Projective admits rows only in buckets of at most this many training rows |
| `statistics.batches` | `statistics.sampler` | base statistics draw: max(#buckets, this) batches split by bucket hours^0.5 |
| `statistics.minimum_windows` | `statistics.CoveringSampler` | each bucket gives min(rows, max(draw, this)) distinct windows to the statistics |
| `checkpoint_every` | `train.train` | updates between release checkpoints; with `--full-checkpoints` it must be a multiple of `updates_per_epoch` |
| `seed` | `train`, `statistics.sampler`, `opview.features.readout` | initialisation (`random_init`), global RNGs, mask generator (`seed`), Relation support generator (`seed + 90007`), training sampler (`seed + 1009 · epoch`), statistics sampler (`seed + 80003`; Frequency uses 20260815 instead), and the RC evaluation arm |
| `lr` | AdamW | peak learning rate |
| `weight_decay` | AdamW | decoupled weight decay, on every trainable parameter |
| `gradient_clip` | `clip_grad_norm_` | maximum global L2 gradient norm |

## Per-view values

Shared by all five: `corpus` `pretraining`; `steps` and `schedule_steps` 30000; `warmup` 1500;
1000 updates per epoch of 32 windows; statistics 512 batches, at least 32 windows per bucket;
`checkpoint_every` 5000; `seed` 0; `lr` 4e-4; `weight_decay` 0.05; `gradient_clip` 1.0;
`dim` 192, `heads` 8, `max_drop_path` 0.1.

| View | `support_rule` | `cost_budget` (× 8192) | `max_batch` | Micro-batch at 62 ch × 32 s | Other `model` keys |
|---|---|---|---|---|---|
| waveform | `single_second` | 1,720,320 (210) | 16 | 3 | `depth` 8, `amplitude_floor_uv` 0.1 |
| dynamics | `default` | 1,966,080 (240) | 1 | 1 | `depth` 8 |
| frequency | `default` | 2,072,576 (253) | 16 | 4 | `depth` 8 |
| relation | `default` | 3,440,640 (420) | 8 | 6 | no `depth` (graph stack fixed in code); `max_anchors` 14, `temporal_depth` 2, `temporal_kernel` 3, `readout_seed` 20260930 |
| projective | `default` | 4,128,768 (504) | 8 | 8 | `depth` 8 |

`cost_budget / 8192` is the number of 32-s channel signals one micro-batch may hold.
