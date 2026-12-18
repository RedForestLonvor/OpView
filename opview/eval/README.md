# opview/eval

Frozen probing of fixed feature matrices with the vendored EEG-FM-Compass loop.
`scripts/evaluate_compass.py` calls `frozen.score` once per dataset, protocol, view, arm, transform
and head seed with a float32 feature matrix `[N, D]` (an array or a memory map; D = the view's k from
`scripts/extract_features.py`), the targets, the subject ids and, where present, the `usage` column
and the image features. It gets back the Compass `final_metrics` of every split and their unweighted
mean over splits. Nothing on this path sees EEG or an encoder. `third_party/compass` runs unchanged: this
package puts it on `sys.path`, registers a feature plugin and replaces its data loaders. Commands
are in [docs/reproduce.md](../../docs/reproduce.md#evaluation).

`finetune.py` is the second path: Compass full fine-tuning of one view's encoder on the raw windows of a
cell, under the evaluation reference extraction reads (`scripts/finetune_compass.py`), through the fine-tuning plugin and Compass's own data loaders,
trainer and final-epoch evaluation ([docs/reproduce.md](../../docs/reproduce.md#fine-tuning)).

## Files
| File | What it does (one line) |
|---|---|
| `compass.py` | Compass on `sys.path`, the `OpViewFrozen` plugin registered, features wrapped as Compass `EEGData`, official splits |
| `head.py` | Compass arguments of the probe, the batched row loader, one seeded Compass run, the `per_run` / `per_fold` RNG contracts |
| `transforms.py` | the `raw`, `zscore` and `colstd` feature transforms of one fold |
| `frozen.py` | protocol → split function; `score` = probe + mean over splits |
| `ridge.py` | closed-form class-balanced and multi-output Ridge readouts (dual, primal, `GramBank`) and `SubjectStandardised` per-subject alignment |
| `fusion.py` | multi-view combination rules (`R-cal` temperature-calibrated simplex fusion and `uniform` equal weights) across classification, regression, and retrieval |
| `finetune.py` | the fine-tuning recipe, the encoder spec the plugin builds, one seeded Compass fine-tuning run across or within subjects |
| `dev_panel.py` | development panel: closed-form ridge and the official head over six fixed subject folds, identity metrics, the colstd/zscore rule |
| `plugins/` | the Compass model loaders for fixed features and for fine-tuning ([plugins/README.md](plugins/README.md)) |
| `__init__.py` | package docstring only |

```
frozen.score(matrix, targets, subjects, protocol, transform, seed, method, fraction, rng, task, usage, image_features, device, epoch_eval)
  -> head.probe(..., split_maker(protocol, method, fraction), ...)
     -> head.run_probe: feature_data -> set_seed(seed) -> throwaway head -> make_splits(data)
        -> official.process_all_splits_dl: per split create_dataloaders (replaced) -> new head
           -> trainer.train_model (20 epochs) -> evaluate_model(test rows) = final_metrics
```

## compass.py
- On import: inserts `COMPASS_ROOT = third_party/compass` at the front of `sys.path` (Compass imports `utils`, `models` and `run_finetuning` as top-level modules), appends `opview/eval/plugins` to `models.DL.__path__` and sets `MODEL_CATEGORY["OpViewFrozen"] = MODEL_CATEGORY["OpViewFinetune"] = "DL"`, so Compass's `import_model("OpViewFrozen", ...)` finds `plugins/OpViewFrozen/Loader_OpViewFrozen.py` (and `OpViewFinetune` its loader). Re-exports `official` (`run_finetuning`), `trainer` (`utils.trainer`), `EEGData`, `Logger`, `import_model`.
- `feature_data(matrix [N,D], targets, subjects, task="classification", usage=None, image_features=None, name="cell") -> EEGData`: an `EEGData` built empty (sampling rate 1, D channel names `feature_i`), then `eeg_data = matrix[:, :, None]`, i.e. `[N, D, 1]` without a copy. `labels` = int64 targets (classification; matching: the image identity), None for regression; `regression_values` = float64 targets (regression only); `img_feature` float32 or None; `usage` as `U10`; `is_binary` iff classification with exactly 2 distinct targets. `task` outside classification/regression/matching raises.
- `cross_splits(data, method)` = Compass `split_dataset_cross`. `LOSO`: one split per subject in ascending numeric order, test = that subject. `10-fold`: `KFold(10, shuffle=True)` over the sorted subjects with no `random_state`, i.e. NumPy's global generator. With `usage`: train = training subjects' `train` rows, test = held-out subjects' `test` rows.
- `within_splits(data, fraction)` = Compass `split_dataset_fewshot`, one split per subject (sorted). With `usage`: that subject's `train` / `test` rows. Classification: per label, the first `max(1, int(n·fraction))` rows in row order train, the rest test. Regression: `np.random.permutation` of the subject's rows, the first `max(1, min(int(n·fraction), n − 1))` train. Exactly one of `fraction` and `usage` must be given, else `ValueError`.

## head.py
- `PROBE_RECIPE` = `epochs 20, batch_size 32, dropout_rate 0.5, optimizer_type adamw, lr 1e-3, weight_decay 0.01, warmup_epochs 5, min_lr 1e-6`: every recipe value passed to Compass, and part of each run's identity in `scripts/evaluate_compass.py`. `probe_args(seed)`: Compass's own parser with `--model_name OpViewFrozen --task_mode Cross --finetune_strategy head_only --seeds <seed> --dataloader_workers 0` and `--<key> <value>` for each `PROBE_RECIPE` entry; everything else keeps the Compass default (no class weights, no label smoothing, no gradient clipping, `filter_bias_and_bn` off, scheduler on). Class weights and clipping cannot be passed as off: Compass parses them with `type=bool`, so any given string reads as true.
- What Compass then runs per split (`train_model`, unchanged): a new head; AdamW (eps 1e-8, weight decay 0.01 on every head parameter, biases included); cross-entropy, MSE (regression) or CLIP loss with in-batch image negatives and a fixed logit scale of 100 (matching); 20 epochs over the shuffled training rows. The learning rate is set once per epoch from Compass's cosine table: epoch 1 at 1e-3, epochs 2–5 at about 0.2/0.4/0.6/0.8 × 1e-3, epochs 6–20 a cosine from 1e-3 down to 1.2e-5. No selection: the head after epoch 20 is scored on the test rows.
- `Rows(matrix, targets, indices, transform=None, image_features=None)`: a `Dataset` with only `__getitems__`: one fancy read `matrix[indices[positions]]` as float32, then the fold transform, returned as `([b, D, 1], targets[b])`, plus `[b, D_img]` image features for matching. `tensors[1]` holds the fold's targets because Compass counts classes there. Batches stay on the CPU; the trainer moves them.
- `run_probe(matrix, targets, subjects, make_splits, transform, seed, *, task, usage, image_features, device, epoch_eval) -> (splits, results)`. With stdout and stderr sent to `/dev/null`, it patches `official.create_dataloaders` (training loader shuffled, test loader not, batch 32, no workers, `drop_last=False`, `fold_transform` fitted on that fold's training rows) and, if `epoch_eval` is false, `trainer.evaluate_model`. Then `set_seed(seed)` (Python, NumPy, torch, CUDA; cuDNN deterministic when CUDA is present), a throwaway `import_model` (the torch draws of one head initialisation, as in `run_single_seed`), `make_splits(data)`, `ValueError` if a split has no training or no test row, and `process_all_splits_dl`. The final evaluation goes through `run_finetuning.evaluate_model`, which is never patched.
- `_skipped_evaluation` calls `iter(loader)` once (matching: twice, as the real evaluation does), because each DataLoader iterator draws its base seed from torch's global generator. Training and the final metrics are therefore those of an `epoch_eval=True` run, except the Things-EEG2 2-way and 10-way negatives, which come from Python's `random`.
- `probe(..., rng)`. `per_run`: one `run_probe` over all splits, so fold k's head and shuffles follow from the folds before it. `per_fold`: `set_seed`, throwaway head and `make_splits` once, then one `run_probe` per split with `make_splits = lambda _: [split]`, so every fold starts from the same seeded state. Returns per split `{test_subjects, n_train, n_test, metrics}`; `metrics` holds every `final_metrics` key as a float, `loss` included.

## transforms.py
- `fold_transform(matrix, protocol, train_rows)`: `raw` → None (rows as exported); `colstd` → `ColumnStandardiser(matrix, train_rows)`; `zscore` → `ColumnStandardiser(matrix, train_rows, scaled=False)`; anything else raises. Which transforms run for a view is `transforms.<view>` in `configs/eval/compass.json`.
- `ColumnStandardiser`: float64 mean and population std (`ddof=0`) of each column over `train_rows`, std floored at the absolute `EPSILON = 1e-6`; applied per batch as `((x − mean) / std) · 1/√D` in float64 (in place on one copy of the batch), cast to float32, so training rows have mean squared norm 1 whatever D is; `zscore` (`scaled=False`) leaves out the 1/√D, so each training column has unit variance. Test rows use the training rows' statistics. The floor is absolute, not relative to the column scale. Calibrated sketch columns have stds of about 1e-2 to 1 (a column sums about N·d/k unit-variance terms over √N), so the floor acts only on columns that are constant on the fold's training rows: mostly columns no token hashes to, zero in every row; a column whose tokens are invalid in every training row but valid in a test row would be multiplied by 1e6 there.
- Columns are reduced in blocks of `min(2048, 2²⁷ // rows)` columns, each read as `matrix[rows, block]`, so a memory map is never loaded whole; the block width does not change the result.

## frozen.py
- `PROTOCOLS = ("cross", "within")`. `split_maker(protocol, method="LOSO", fraction=None)` returns `cross_splits(data, method)` or `within_splits(data, fraction)` as a closure.
- `score(...) -> {splits, mean}`: `head.probe`, then the unweighted mean over splits of every metric key that all splits report.

## finetune.py
```
finetune.run(cell, encoder(view, arm, checkpoint, calibration, sketch, T, xyz, standardize), seed, folds, recipe, device)
  -> cell_data (raw windows, opview_encoder) -> set_seed(seed) -> throwaway OpViewFinetune -> cross_splits[:folds]
     -> official.process_all_splits_dl: per split official create_dataloaders (raw windows on the device)
        -> new OpViewFinetune (checkpoint or seeded RC) -> trainer.train_model (20 epochs) -> evaluate_model = final_metrics
```
- `FINETUNE_RECIPE` = `epochs 20, batch_size 16, dropout_rate 0.5, optimizer_type adamw, lr 1e-3, weight_decay 0.01, warmup_epochs 5, min_lr 1e-6`: the defaults of Compass's `run_finetuning.create_parser` (lines 82–174), which is what its `full` strategy runs with; `finetune_args(seed, recipe)` passes them with `--model_name OpViewFinetune --task_mode Cross --finetune_strategy full --dataloader_workers 0`. No class weights, label smoothing, gradient clipping, layer decay or weight-decay schedule (parser defaults). One learning rate for every parameter, encoder and head alike: with `filter_bias_and_bn` off, `optimizer.create_optimizer` gives AdamW all of `model.parameters()` (lines 145–172); layer-wise scales exist only for LaBraM and CBraMod. The schedule is Compass's: the learning rate is set once per epoch after it (`trainer.py` 305, 326–335), so epoch 1 runs at `lr`, epochs 2–5 at about 0.2/0.4/0.6/0.8 × `lr`, then a cosine to `min_lr`. Final-epoch scoring: `process_all_splits_dl` evaluates the model `train_model` returns (`run_finetuning.py` 352–367), which is the last epoch's (`trainer.py` 302–323 never restores a best model). The Compass paper (arXiv 2601.17883 v3, p. 16) reports the final epoch, three seeds and per-model tuned fine-tuning hyperparameters; it gives no learning rate.
- `ENCODER_MODE = "eval"`: the plugin keeps the encoder in eval mode while its weights train (see [plugins/OpViewFinetune/README.md](plugins/OpViewFinetune/README.md)); T and RC alike. This departs from Compass, which sets the whole model to train mode every epoch, and is disclosed: for Dynamics the only layer it affects is drop-path (rates 0 to 0.1), and on 2026-09-03 (earlier towers, BCI IV-2a fold 0) a pretrained trunk left in train mode made the fine-tuning loss rise at learning rates 3e-4, 1e-4 and 1e-5, while in eval mode it fell.
- `encoder(view, arm, checkpoint, calibration, sketch_settings, samples, xyz, standardize=None) -> Encoder`: T or RC only; `readout.arm_options` for windows of `samples`, `Readout` of the calibration file with `sketch_settings` (the eval config's `sketch`) and `standardize` (None: `sketch.standardize` of the config); its width must equal `sketch.k.<view>`.
- `cell_data(cell, encoder)`: an `EEGData` holding the cell's windows without a copy (classification only), its labels, subjects, `split_method` and `usage`, plus `opview_encoder`.
- `run(cell, encoder, seed, *, folds=None, recipe, device, epoch_eval=False, start=None, before_fold=None, on_fold=None) -> per split {test_subjects, n_train, n_test, metrics, train_metrics, train_log, epoch_seconds, seconds, peak_memory_gib (CUDA)}`: Compass's `run_single_seed` order (`set_seed`, throwaway model, splits, `process_all_splits_dl`) with stdout and stderr sent to `/dev/null`. `folds` keeps the first folds, which are exactly those folds of a full run. `process_all_splits_dl` is called once per fold, in order; its own loop draws no random number between folds, so this equals one call over all folds (tested). Before each fold `before_fold(index)` (the script's stop files and memory wait), after it `on_fold(index, result, rng_state())`; neither draws a random number, an exception from either ends the run, and only Compass's own calls have their output sent to `/dev/null`; `start = (results of folds 0..j-1, the state after fold j-1)` restores that state after the splits and runs folds j, j+1, ...: Compass seeds once per run, so each fold's head, shuffles and dropout masks follow from the folds before it, and the restored state gives them the draws of an uninterrupted run (bitwise on the CPU; on CUDA up to the non-deterministic float64 scatter of the sketch, as between any two CUDA runs).
- `rng_state()` / `set_rng_state(state)`: Python `random`, NumPy's global generator, torch's CPU generator and every visible CUDA generator, as JSON lists (a different number of CUDA devices raises). `metrics` = `final_metrics` (test rows, final epoch); `train_metrics` = Compass's `final_train_metrics` (the last epoch's running training metrics, with the head's dropout on and the weights moving); `train_log` = every epoch's training metrics. `epoch_seconds` are timed by wrapping `official.train_model` and `trainer.update_optimization_params` (called once per epoch); both wrappers call the originals unchanged. `epoch_eval=False` replaces the per-epoch test evaluation with `head._skipped_evaluation` (its loader draw kept); the encoder in eval mode and the head without dropout draw nothing in evaluation, so training and the final metrics are those of an `epoch_eval=True` run.

## dev_panel.py
Read by `scripts/evaluate_dev_panel.py` on the features of the four development cells (`opview/data/dev_cells.py`).
- `subject_folds(subjects, folds, seed)`: the sorted subject ids permuted by `default_rng(seed)`, fold = position mod
  `folds`. Outer: `FOLDS = 6`, `FOLD_SEED = 20261106` (the three Lee2019 cells, the same 54 people, share the
  assignment); inner: `INNER_FOLDS = 5` over the outer training subjects, seed `FOLD_SEED + 1 + fold`.
- `ridge_scores(x, train, test, y, alphas, device)`: per column chunk (2048) the training rows' mean and population
  std (columns with std ≤ 1e-6 dropped), class weights `n / (C·n_c)`, weighted centring (unpenalised intercept);
  `K = Z_w Z_w^T` and the test cross-products accumulated in float32 on `device`; per penalty one Cholesky solve
  (float64 on the host if the float32 factorisation fails); one-hot scores. Equals scikit-learn `Ridge(alpha)` with those sample
  weights on the standardised columns.
- `select_and_fit`: the penalty in `ALPHAS · D` (D = feature width; 10^-3 … 10^3 in half decades) with the best mean
  inner balanced accuracy, then the fit on all training rows. `cross_subject` → per fold (test subjects, sizes,
  penalty, inner curve, balanced accuracy), the mean over folds and the balanced accuracy pooled over all rows.
- `variance_fractions(x, groupings)`: columns standardised over all rows; per grouping
  Σ_g n_g |mean_g|² / Σ z², i.e. the between-group share of the total sum of squares (subject, label).
- `subject_identification`: `IDENTITY_ROWS = 100` rows per subject (`spaced_rows`, evenly spaced, row order kept),
  `time_blocks` cuts each subject's rows into `BLOCKS = 5` contiguous blocks; per block, the ridge subject
  classifier fitted on the other four (penalty by leave-one-block-out on them) and its accuracy on that block;
  mean over blocks and chance 1/subjects.
- `evaluate(x, y, subjects, device)` = the three above; `SETTINGS` is written into every result file.
- `head_splits(subjects)`: the six subject folds as Compass splits. `official_head(x, y, subjects, transforms, seeds,
  rng, epoch_eval, device)`: `head.probe` (the probe of `scripts/evaluate_compass.py`: Dropout + Linear, AdamW, 20
  epochs, the head after the last epoch scored) on those splits, per transform (`raw`, `colstd`, `zscore`) and head
  seed; per transform the per-seed balanced accuracy (mean over folds, and per fold), their mean and sd.
- `transform_choice(four_task)`: from each arm's four-task mean per transform, the mean over arms; `zscore` when it
  exceeds `colstd` by at least 0.005 (half a point), else `colstd`.

