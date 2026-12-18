# opview/pretrain

Trains one view. `scripts/pretrain.py <config>` parses the command line and calls
`train.train`. Inputs: a `configs/pretrain/` file, the stores and banks of
`opview/data/corpora/<corpus>.json` under `--store-root`, and the QC overlays under
`--quality-root`. Outputs: release checkpoints `step_XXXXXXXX.pt` for
`opview.models.build.load` and, with `--full-checkpoints`, `resume_XXXXXXXX.pt`. Commands and
hyper-parameters are in [docs/reproduce.md](../../docs/reproduce.md#pretraining).

| File | Role |
|---|---|
| `train.py` | corpus → model → statistics → update loop (AdamW, schedule, clipping, skip guard) → checkpoints |
| `statistics.py` | target statistics fitted once on training rows before update 1 |
| `steps.py` | loss of one single-bucket micro-batch per view; Projective row admission; Frequency delivery weights; signal time per window |

```
open_corpus                      -> MultiCorpusSupports (all buckets), train rows, held rows
random_init(view, config, seed)  -> model on device
SupportBatcher(supports, train rows).specs()  -> one CorpusSpec per bucket with training rows
bucket_weights(shares, specs)    [Frequency: steps.frequency_delivery_weights]
statistics.fit(...)              -> model.install_statistics(...)
MixedUpdateSampler(specs, weights)            -> per update: micro-batches of flat rows
  batcher.batch(rows) -> x [B, C, T] float32 µV, xyz [C, 3] or None, bucket number
  steps.training_step (bf16 autocast) -> accumulate (weights: windows x steps.window_signal)
  -> optimizer_update -> checkpoint
```

Two index spaces meet here. Samplers count *flat rows* over the buckets that have training rows
(empty buckets are absent from `specs`). `batcher.batch` returns the *bucket number*, the
position in `MultiCorpusSupports.indices` with empty buckets included. Dynamics per-bucket scales
and Relation signed measurements are keyed by bucket number. From `opview/data/sampler.py`,
train.py uses `SupportBatcher`, `bucket_weights` and `MixedUpdateSampler`, statistics.py wraps
`ResourceBatchSampler`, and steps.py builds a temporary `SupportBatcher` for Projective
admission. Every statistic accumulates in
`opview/moments.py` `Moments`: float64 sums on the CPU, population std floored at 1e-6, and a
`ValueError` on NaN or infinity.

## train.py

`train(config, *, store_root, quality_root, output, device="cuda", resume=None,
full_checkpoints=False, log_every=100)` returns the model.

- `prepare` keeps the corpus sources that have a share for the view (`view_corpus`) and calls
  `open_corpus(rule=support_rule)`. It seeds Python, NumPy, torch and CUDA with `seed`, then
  calls `random_init`, which seeds a forked CPU RNG, so the initialisation depends only on
  `seed`. Projective row admission, specs, weights and statistics follow. A source with a share
  but no training bucket (no supports, no pretrain rows, or every row dropped by Projective
  admission) stops the run in `bucket_weights`. On resume, the stored statistics are installed
  instead of refitted; `scripts/fit_calibration.py` and `scripts/fit_relation_tables.py` call it the
  same way with a checkpoint's statistics to rebuild that view's training windows.
- AdamW (default betas and eps) runs on all trainable parameters, with weight decay on every
  one of them, norms and biases included. LambdaLR uses `(k + 1) / warmup` for `k < warmup`,
  then `0.5 (1 + cos(pi · min(1, (k − warmup) / (schedule_steps − warmup))))`, where k counts
  applied optimizer steps. With the shipped configs, update 1 runs at lr/1500, updates 1500 and
  1501 at lr, and update 30000 at 3e-9 · lr. A skipped update delays the schedule by one.
- `cooldown` (config, optional) = `{start, end}`: from applied step `start` on, the factor falls
  linearly from its half-cosine value at `start` to zero at `end`. Absent, the schedule above is
  unchanged. Used only by the 75k-update single-Waveform compute control (70k → 75k of a 150k cosine).
- `mask` (config, default `none`) is checked by `steps.check_mask`, and `mask_fraction`,
  `mask_ramp_updates`, `mask_start_fraction` by `steps.check_mask_schedule`, before the data are
  opened. Every `training_step` of update k gets `mask` and `steps.scheduled_fraction(config, k)`.
- RNGs: `mask_generator` (on `device`, `seed`) draws crops, the Waveform mask and the masks of
  Frequency, Relation and Projective (after the step's other draws; with `mask` off nothing more);
  `scale_generator` (CPU, `seed + 90007`) draws Relation supports. The sampler reseeds each
  epoch e with `seed + 1009 e`. Drop-path uses the global RNG.
- One update runs `zero_grad`, then `accumulate`, then `step += 1` (a skipped update counts
  too), then `optimizer_update`. That function calls `clip_grad_norm_(gradient_clip)`. If the
  norm is not finite it zeroes the gradients and skips both the optimizer and the scheduler;
  `NonFiniteGuard` raises after 20 such updates in a row or 200 in total. A log line every 100
  updates gives loss, trivial loss, norm, lr, skips, micro-batches per update and s per update,
  then, with a mask, `mask_scheduled` (the update's scheduled fraction) and every `mask_*` term
  (signal-time-weighted mean over the micro-batches that report it; `mask_fraction*` is the realized fraction).
- `accumulate(micro_batches, terms_of, parameters, signal)` back-propagates `loss · s_i / Σ s`
  for each micro-batch i, where `s_i` = windows × `steps.window_signal(view, samples)` is the
  signal time it holds (the stored support's samples; for Frequency the support's mean consumed
  length over the 8-update cycle, which its delivery weights assume). It leaves out any
  micro-batch whose loss has no grad (`steps.no_terms`) and rescales the gradients by the sum of
  all `s_i` over the sum of the contributing ones. The update's gradient is that of the signal-time-weighted
  mean of the micro-batch mean losses; the logged `loss` and `trivial_loss` are the same
  weighted means. If nothing contributes, it returns `None` and the update makes no step.
- Each second of signal therefore counts equally. The sampler draws windows ∝ weight / samples,
  so over an epoch each bucket's share of the objective is its signal-time weight, i.e. each
  source keeps its configured share (`tests/test_training.py`: total variation below 0.01 for
  every view on the corpus bucket list). Waveform's 1-s crop on every fourth update still
  counts the window's whole support. Weighting micro-batches equally, as before, gave each
  bucket roughly its share of windows (∝ weight / samples) instead, several times the share of
  short-window buckets (total variation 0.20–0.25 per source).
- The terms normalised inside one micro-batch keep their per-micro-batch references: the
  retention term's scale (the micro-batch's pretext trivial loss) and, for Waveform and
  Dynamics, its reference (the batch's per-band mean predictor); the slot auxiliary's scale (the
  micro-batch's trivial loss); and Projective's topography trivial term (the batch centre). Most
  buckets get at most one window per update and an update holds about 20–32 micro-batches, so
  these batch references are mostly per window.
- Forward and loss run under `torch.autocast("cuda", bfloat16)` on CUDA only; backward runs
  outside autocast, with no gradient scaler. Batches are read synchronously, with no DataLoader.
  `held_rows` is unused, so there is no validation during training.
- `step_XXXXXXXX.pt` is written when `step % checkpoint_every == 0` and at `step == steps`. It
  holds `{view, resolved_config (the config as passed), target_statistics, model, global_step}`.
  Non-persistent buffers (Dynamics bucket scales, Relation tables) are rebuilt from
  `target_statistics` by `install_statistics`.
- `--full-checkpoints` requires `checkpoint_every % updates_per_epoch == 0`. At every epoch
  boundary (1,000 updates) it writes `resume_XXXXXXXX.pt`: `{model, target_statistics,
  optimizer, scheduler, rng (python, numpy, torch, cuda, mask, scale), epoch (the next one),
  global_step, skipped}`, first as `.partial`, then renamed. Files at release checkpoints are
  kept; any other one replaces the previous non-checkpoint file of the run, which is deleted
  only after the new one is complete. The file is read with `weights_only=False`. The sampler
  state is only the epoch number. Resuming is bitwise on CPU; on CUDA the mask generator,
  drop-path and bf16 kernels make it statistical.

## statistics.py

`fit(view, model, batcher, sampler, device)` fits, installs and returns the statistics.
`sampler(view, specs, config)` wraps a `ResourceBatchSampler` in a `CoveringSampler`. The base
sampler has `max(#buckets, statistics.batches)` batches, split over buckets by hours^0.5
(largest remainder, at least one each). For W, D and R it uses seed `seed + 80003` and the
training `cost_budget`/`max_batch`. For P it uses `seed + 80003` and size 1; for F, the fixed
seed 20260815 and size 1.

- `CoveringSampler`: a bucket with r training rows and base draw d (batches × size) contributes
  `min(r, max(d, minimum_windows))` distinct rows. That is every row if the minimum is r,
  otherwise a sorted `randperm` prefix (generator `base.seed + 1`), emitted at the bucket's first
  base batch. Every training bucket is covered, and iteration replays exactly: F and R iterate
  twice.
- Waveform: each window is divided by its RMS over all channels and complete seconds (floor
  `amplitude_floor_uv`). Every 256-sample channel patch is Hann-tapered (floor 0.02) and
  rFFT'd. `spectral_power [129]` is the mean |X|² and `spectral_count` the number of patches.
- Dynamics: the targets are `x[t+h] − x[t]` (µV/10), h ∈ {16, 32, 64}, at 16-sample token ends
  that have every lag (≥ 128) and the future sample. The fit gives a mean, std (`scale`) and
  count per horizon, pooled and per bucket seen (`per_corpus`). A store bucket without training
  rows borrows the merged moments of its store's training buckets; a bank bucket without them
  raises. Training divides the target by its bucket's scale without centring it.
- Frequency, per atom 256/512/1024: each window is cropped to `T // atom · atom` at a random
  offset (generator 20260815, identical in both passes). Bins 1 … 75·atom/256 of the ortho rFFT
  of µV/10 are kept. Pass 1 gives `pair_scale = sqrt(mean |X|² / 2)`; pass 2 gives the mean and
  std of `log1p(|X|² / pair²)`.
- Projective, on valid tokens of `model.targets`: `projector_mean [120]` and one global scale,
  sqrt(mean variance); the mean and std of the log chart RMS; and `bandpower_reference`, the mean
  [5] and Huber risk of the channel-mean log band power on valid tokens with a full 512-sample
  window.
- Relation: `opview.models.relation.fit_statistics` covers every window and support s ∈ {1, 2,
  4} s with 256 s ≤ T. It fits pooled (s, K) shape/scale tables on fully valid atoms, and a
  retention mean (pass 1) and Huber risk (pass 2) per support. `relation_measurements` adds the
  hmc-sleep signed measurements by bucket number and refuses them under CAR or interpolation.
- Pooled tables weigh buckets by volume (patches, tokens, atoms), not by source share.

## steps.py

`training_step(view, model, x, xyz, bucket, *, update, mask_generator, scale_generator, mask="none",
mask_fraction=0.25)` returns the terms; `loss` is back-propagated. `update` is 1-based.

| View | Draws | Forward and loss |
|---|---|---|
| Waveform | if `update % 4 == 0`, each row is cropped to one random 256-sample second; then each row hides exactly C·N of its 4·C·N channel × 64-sample (250 ms) atoms (N = complete seconds) | `model.loss(model(x, xyz, micro_mask))` |
| Dynamics | none | `model.loss(model(x, xyz, corpus_index=bucket))` |
| Frequency | request `SUPPORT_CYCLE[(update − 1) % 8]` = (8192, 256, 8192, 512, 8192, 1024, 8192, 8192); crop each row (random offset) to the largest of {256, 512, 1024, 8192} ≤ min(T, request); atom = min(crop, 1024); `channel_1hz`: then `channel_group_mask` | `model.loss(model(x, xyz, atom_samples=atom, hidden_units=...))` |
| Relation | one support per micro-batch: s ∈ {1, 2, 4} s, P = (0.25, 0.25, 0.5) renormalised over 256 s ≤ T; `chart_unit`: `chart_unit_mask` from `mask_generator` inside the forward | `model(x, xyz, support_seconds=s, measurement=..., mask_generator=...)`; `xyz=None` for a signed-measurement bucket; `no_terms` if no band is valid |
| `frequency_target` (control) | the Frequency crop (`crop_native_training_support`, the same cycle); then the Waveform mask, `granular_mask`: each row hides exactly C·N of its 4·C·N channel × 250 ms atoms (N = seconds of the crop) | `model.loss(model(x, xyz, micro_mask, atom_samples=atom))` |
| Projective | `point_span2`: `point_span_mask` on the objective-valid tokens | `model.targets(x, xyz)`; rows with ≥ 2 valid tokens are scored; `no_terms` if none (before any mask draw) |

- `no_terms(x)` returns a constant zero `loss` and `trivial_loss`, with no gradient.
- `MASKS` = {frequency: `channel_1hz`, relation: `chart_unit`, projective: `point_span2`};
  `check_mask(view, mask)` refuses anything else but `none` (Waveform's mask is part of its
  objective, Dynamics has none). With `none` each step runs the unmasked autoencoder objective
  (`tests/test_masks.py`).
- `mask_fraction` goes to the view's sampler as its `fraction` (`channel_group_mask`,
  `chart_unit_mask`, `point_span_mask`): the same draws at every fraction, constraints kept, a
  fraction they cannot reach capped (`configs/pretrain_mae/README.md`). At 0.25 (`MASK_FRACTION`,
  a config without `mask_fraction`) each masked step matches the reference fixture
  (`tests/test_masks.py`).
- `scheduled_fraction(config, k)`: `mask_fraction` (absent 0.25); with `mask_ramp_updates` R ≥ 2,
  `min(f, s + (f − s)(k − 1)/(R − 1))` for k < R (s = `mask_start_fraction` < f) and f from update
  R on. `check_mask_schedule(config)` refuses these fields without a mask, fractions outside (0, 1),
  R = 1, a non-integer or negative R, a ramp without a start below its target and a start without a ramp.
- `frequency_consumed_fraction(n)`: a bucket of n samples consumes, on average over the 8 cycle
  entries, the fraction (largest of {256, 512, 1024, 8192} ≤ min(n, request)) / n. The fraction
  is 0.652 at 32 s, 0.844 at 4 s, 0.625 at 3 s and 0.938 at 2 s.
- `CONTROL_OF` = {`frequency_target`: `frequency`}; `data_view(view)` is the view whose data path a run uses, itself
  or the view a control controls: the share column of the corpus (`train.view_corpus`), the delivery weights
  (`train.prepare`), the statistics sampler and fitter (`statistics.sampler`, `statistics.fit`) and `window_signal`.
  With the Frequency sampler settings and seed, the control's buckets, weights, updates and target statistics are
  those of the Frequency run (`tests/test_frequency_target.py`); its crops use the same cycle but other offsets
  after the first micro-batch, because the two masks draw different numbers of uniforms. No 1-s Waveform crop
  (`crop_micro_step`) is applied; the cycle already holds 1, 2 and 4 s supports.
- `frequency_delivery_weights`: each weight divided by its bucket's fraction, renormalised, so
  that the consumed signal of each bucket matches its weight.
- `window_signal(view, n)`: the signal one window carries into the objective, n samples, or for
  Frequency n × `frequency_consumed_fraction(n)`; `train.accumulate` weighs micro-batches by it.
- `admit_projective_rows`: in each bucket with 1 to `limit` (= `max_batch`) training rows, it
  computes the tokens of all rows at once and drops rows with fewer than 2 valid tokens; returns
  the admitted rows. Larger buckets keep such rows, masked in the loss. A bucket left empty drops
  out of the specs and its source's share goes to its other buckets.
