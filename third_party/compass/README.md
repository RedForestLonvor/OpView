# third_party/compass

A subset of EEG-FM-Benchmark (EEG-FM-Compass) at commit 680b12b, byte-identical to upstream (see
`NOTICE`; MIT, `LICENSE`). Two parts of OpView use it. `opview/eval` runs its probe loop on fixed
features: `run_finetuning.py` and `utils/` with the `OpViewFrozen` plugin from
`opview/eval/plugins`. `opview/data/compass_datasets.py` runs its dataset generators to write seven
evaluation caches and reads and writes its `EEGData` pickles. Compass imports its own modules as
top-level `utils`, `models` and `run_finetuning`, so this directory must be on `sys.path`; both
users insert it. Nothing here is called with its own CLI. Needs torch, numpy, scikit-learn, scipy,
pandas, mne, timm and tqdm; the generators also need moabb or pyedflib.

## Files
| Path | What it is used for here (one line) |
|---|---|
| `run_finetuning.py` | CLI defaults, `set_seed`, the per-split train/evaluate loop of the probe |
| `utils/` | splits, loaders, trainer, optimiser, metrics, heads, model loading, `EEGData` |
| `models/config.py` | model name → loader category; OpView adds `OpViewFrozen` |
| `models/DL/__init__.py` | the `models.DL` package that the plugin directory is appended to |
| `datasets/*/Preprocess_*.py` | official generators of the BNCI2014-001/008/009, BNCI2015-001, SEED, CHB-MIT and EEGMat caches |
| `NOTICE`, `LICENSE` | source commit, file list and licence |

## run_finetuning.py
Used through `opview.eval.compass` (as `official`) by `opview/eval/head.py`; `main`, `run_single_seed` and the traditional-ML branch are not called.
- `create_parser()`: the CLI whose defaults the probe keeps (`head.probe_args` overrides batch 32 and the recipe). `build_model_import_kwargs(args)` → `{finetune_strategy, dropout_rate}`.
- `set_seed(seed)`: `random.seed`, `np.random.seed`, `torch.manual_seed`, CUDA seeds, cuDNN deterministic and no benchmark when CUDA is present, `PYTHONHASHSEED`.
- `split_dataset_cross`, `split_dataset_fewshot`, `create_dataloaders` are imported here from `utils.utils`; OpView calls the first two through this module and replaces `create_dataloaders` on it for the duration of a probe.
- `process_all_splits_dl(splits, model, eeg_data, task_type, is_binary, device, args, logger)`: drops the given model; per split: `create_dataloaders(train_mask, test_mask, batch_size)`, a new `import_model(...)` moved to `device`, `train_model`, then `evaluate_model` on the test loader with cross-entropy, MSE or `ClipLoss` (matching with k = 2, 10 and top-1, 5). Returns per split `{split_idx, test_subject(s), fold_idx, best_val_score, final_loss, final_metrics, train_log, final_train_metrics}`. `final_metrics` is what OpView reports.
- `run_single_seed` defines the order OpView reproduces: `set_seed`, a throwaway `import_model`, the splits, then `process_all_splits_dl`.

## utils/
| File | What it holds; who calls it here |
|---|---|
| `EEGDataLoader.py` | `EEGData` (arrays, subject ids, labels or regression values, image features, `usage`, `dataset_type`); pickle save/load. `opview.eval.compass.feature_data` builds one; `compass_datasets` reads and writes the cache pickles |
| `dataset_split.py` | `split_dataset_cross`, `split_dataset_fewshot` (rules in [opview/eval/README.md](../../opview/eval/README.md#compasspy)); `create_dataloaders` (TensorDataset loaders, replaced by `head.run_probe`) |
| `utils.py` | re-exports of `dataset_split`, `channels` and `model_layers` |
| `trainer.py` | `train_model`, `evaluate_model`, `ClipLoss`; called by `process_all_splits_dl`; `head.run_probe` may patch `evaluate_model` here |
| `optimizer.py` | `cosine_scheduler`, `create_optimizer` (AdamW over `model.parameters()` when `filter_bias_and_bn` is off), layer decay (only LaBraM/CBraMod; off at `layer_decay` 1) |
| `metrics.py` | `get_metrics`: keys `accuracy`, `balanced_accuracy`, `cohen_kappa`, `f1_score` (weighted), `auroc`, `auprc` (binary), `MSE`, `RMSE`, `MAE`, `R2`, `CORR` |
| `model_layers.py` | `LinearLayers` (flatten → Dropout → Linear), `RegressionLayers` (Linear 512 → ELU → Dropout → Linear 512 → ELU → Dropout → Linear 1); `Conv1dWithConstraint` unused |
| `ModelLoader.py` | base class of the plugin: class count, `set_task_head`, `apply_finetune_strategy` |
| `model_loader.py` | `import_model(name, data, **kwargs)` → `models.<category>.<name>.Loader_<name>`; `import_dataset`, `import_preprocessor`, `apply_preprocessor` unused |
| `logger.py` | `Logger`; `Logger(verbose=False)` without `output_dir` keeps its history in memory and writes no file |
| `channels.py` | `standard_1020` names, `get_input_chans`; only imported through `utils.py` |
| `preprocessing.py` | `Preprocessor` (MNE resampling, filters, EA, normalisation); imported by nothing here. `compass_datasets.compass_resample` re-implements its resampling and trim for BNCI2014-001 and BNCI2014-004 |

`trainer.py` as it runs for the probe:
- `train_model`: classes counted from `train_loader.dataset.tensors[1]`; AdamW from `create_optimizer`; `cosine_scheduler(lr, min_lr, epochs, steps per epoch, warmup_epochs)` (linear ramp from 0 over the warm-up steps, then cosine to `min_lr`), applied only after each epoch at index `global_step`, so epoch 1 runs at the initial `lr`. Per batch: zero grad, forward, loss, backward, step (no clipping unless asked). Matching: `loss_scale` / `logit_scale` = a fixed tensor 100 outside the optimiser; after each epoch a global top-1/5 over the whole training set (an n_train × n_train logit matrix). After each epoch: `evaluate_model` on the test loader, never used for selection; the final model is returned.
- `evaluate_model`: eval mode, no grad; loss and `get_metrics` on argmax predictions (binary: class-1 softmax for AUROC/AUPRC). Matching: global top-1/5 over the test rows (a hit when one of the top-n image features has the row's label), then for k = 2, 10 and each test row, k − 1 negatives with other labels drawn by Python's `random.sample` (`random.choices` if too few): `v2_top1`, `v10_top1`.

## models/
- `config.py`: `MODEL_CATEGORY` maps each Compass model name to its directory (`ML`, `DL`, `FM`); `get_model_category` raises on an unknown name. `opview.eval.compass` adds `"OpViewFrozen": "DL"`. `run_finetuning` derives its traditional-ML list from it at import.
- No model code is vendored.

## models/DL/
- `__init__.py`: one comment line. It makes `models.DL` a package; `opview.eval.compass` appends `opview/eval/plugins` to its `__path__`, so `models.DL.OpViewFrozen.Loader_OpViewFrozen` resolves to the OpView plugin.

## datasets/
`compass_datasets.build_cache` (from `scripts/build_cells.py`) loads each generator by file path with `_generator`, which, unless told otherwise, replaces the module's `os` so the generator never creates its default output directory inside this tree. Outputs go to the cache directory: through a patched pickle writer (BNCI), the generator's `output_dir` argument (SEED writes the `SEED.pkl` cache; CHB-MIT writes a `CHB_MIT.pkl` that OpView does not read; for the `aligned` CHB-MIT build OpView replaces the module's `open` so the summary's seizure-time lines have one space after `Time:`, and its pickle writer with a no-op), or OpView's own `.npz` writer (CHB-MIT, EEGMat). The BNCI2014-004, Nakanishi2015, SEED-VIG, Sleep-EDF, TUAB and Things-EEG2 caches are written by OpView's own code, not from here.

| File | Produces | Called as |
|---|---|---|
| `BNCI2014001/Preprocess_Dataset.py` | MOABB `MotorImagery(fmin=0.1, fmax=75)`, session `0train`, first 1000 samples (4 s at 250 Hz), 22 channels; left_hand 0, right_hand 1, feet 2, tongue 3 → `BNCI2014001.pkl` | `download_data_BNCI2014001()` |
| `BNCI2014008/Preprocess_Dataset.py` | MOABB `P300(fmin=0.1, fmax=75)`, session `0train`, 8 channels at 256 Hz; Target 0, NonTarget 1 → `BNCI2014008.pkl` | `download_data_BNCI2014008()`, paradigm replaced by a subclass that names each subject's first session `0train` |
| `BNCI2014009/Preprocess_Dataset.py` | as 008 with 16 channels → `BNCI2014009_paper_context1s.pkl` | `download_data_BNCI2014009()`, with tmin −0.2 s, tmax 0.8 s and the first 256 samples kept |
| `BNCI2015001/Preprocess_Dataset.py` | MOABB `MotorImagery(fmin=0.1, fmax=75)`, 13 channels at 512 Hz; right_hand 0, feet 1 → `BNCI2015001.pkl` | `download_data_BNCI2015001()`, first session (`0A`) renamed `0train` |
| `SEED/Preprocess_Dataset.py` | the 15 trials of each session-1 file in 1-s segments at 200 Hz, 62 channels; negative 0, neutral 1, positive 2; `usage` per subject and label: segments of the first trial `train`, the rest `test` → `SEED.pkl` | `download_data_SEED(sessions=[1], data_dir, output_dir)` with its file system intact |
| `CHB_MIT/Preprocess_Dataset.py` | 18 bipolar rows at 256 Hz; 4-s windows of each seizure (1) and of the 600 s before it, or after it when less than 95 % is recorded (0); patient 19's first seizure dropped; `usage` per subject and label: windows of the first event `train`, the rest `test` | `main(output_dir)` with `CHB_MIT_RAW_DIR` / `CHB_MIT_OUTPUT_DIR` set; saved as `CHB_MIT_official_uV.npz` (`chbmit_aligned.npz` for the `aligned` build) |
| `EEGMAT/Preprocess_EEGMAT.py` | 36 subjects, 19 channels; last 60 s of `SubjectXX_1.edf` (rest, 0), first 60 s of `SubjectXX_2.edf` (arithmetic, 1); 4-s windows at 500 Hz in volts | `preprocess_eegmat_data(raw)`; ×1e6 and saved as `EEGMAT_official_uV.npz` |

MOABB's downloader is replaced by a lookup in the raw directory for the 008, 009 and 2015-001 files.
