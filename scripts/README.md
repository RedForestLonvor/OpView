# scripts

Command-line entry points, in the order a reproduction runs them. Each script parses its arguments
(and, for the evaluation scripts, a config in `configs/`), calls library code in `opview/`, and
writes files; none holds model or data logic of its own beyond the evaluation bookkeeping (hashes,
reuse, summaries). Every script runs from the repository root. Commands and settings are in
[docs/data.md](../docs/data.md) and [docs/reproduce.md](../docs/reproduce.md).

## Files
| File | What it does (one line) |
|---|---|
| `build_store.py` | raw recordings of one source → one pretraining store or signal bank at its corpus path |
| `build_cells.py` | raw evaluation data → the Compass cache each cell is loaded from, checked by loading it |
| `pretrain.py` | one view's pretraining run from `configs/pretrain/<view>.json` |
| `fit_relation_tables.py` | adds the Relation (support, K) tables that evaluation montages need to a trained checkpoint |
| `fit_calibration.py` | per-arm, per-block readout calibration of one view from crops of its own training windows |
| `extract_features.py` | one evaluation dataset through every view and arm → float32 `[N, k]` sketch features with sidecars (k per view) |
| `evaluate_ridge_fusion.py` | closed-form Ridge probing and multi-view calibrated fusion (`R-cal` and `uniform`) across all 13 Compass datasets, with optional per-subject standardization (`--ea`) |
| `evaluate_compass.py` | Compass official linear-head frozen probes of every dataset × view × arm × protocol × transform × head seed, then `summary.csv` |
| `finetune_compass.py` | Compass full fine-tuning of any view (`--view`, T and RC) across subjects or within subject (`--mode cross|within`, optional `--train-subject-fraction`), one JSON per arm and head seed |
| `build_dev_cells.py` | raw Lee2019 MI/ERP/SSVEP and FACED → the four development caches, checked by loading them |
| `check_dev_cells.py` | classical within-subject checks of the Lee2019 development cells (CSP+LDA, CCA, shrinkage LDA) |
| `evaluate_dev_panel.py` | one view and arm on the development panel (ridge, identity metrics, official head per transform), or the summary and transform choice |
| `export_hf.py` | one checkpoint set of `weights/` → a Hugging Face model folder in `outputs/hf/`, checked against `weights/MANIFEST.tsv` and the source tensors |
| `push_to_hub.py` | uploads such a folder to a Hugging Face model repository (private by default; the owner's own login) |

## build_store.py
`build_store.py <dataset_id> --raw-root R (--store-root S | --destination D) [--split FILE] [--cache DIR]`.
The parent directory comes from the `store` or `bank` path of `<dataset_id>` in
`opview/data/corpora/pretraining.json` (`S/shards_nonbids`, ...) unless `--destination` names it;
the split is `opview/data/corpora/splits/<dataset_id>.json` (`splits.read_split`) unless `--split`
is given. Calls `opview.data.builders.build(dataset_id, R, split, parent, cache)`, which writes
`<parent>/<dataset_id>` and its report, and prints recordings, windows and channels. Builders:
[opview/data/builders/README.md](../opview/data/builders/README.md).

## build_cells.py
`build_cells.py <names | all> [--raw-root R] --caches C [--from-cache] [--chbmit-build paper|aligned|corrected]`.
`all` = the 13 names of `compass_datasets.DATASETS`. Per name: `compass_datasets.build_cache(name, R, C,
chbmit_build=...)` (or, with `--from-cache`, the existing `C/<CACHE_FILES[name]>`; CHB-MIT
`C/<CHBMIT_BUILDS[build][0]>`: `chbmit_aligned.npz` for `aligned`, built by the Compass generator with its
seizure-time parsing fixed; `chbmit_corrected.npz` for `corrected`, built by `chbmit_corrected.build`). Then the cache is
loaded once with `compass_datasets.load(name, cache, chbmit_build=...)` (row counts, chart and
channel checks) and its shape printed. No cell file is written: `extract_features.py` and
`fit_relation_tables.py` load each cell from its cache.

## pretrain.py
`pretrain.py <config> --store-root S --quality-root Q --output DIR [--device cuda] [--resume FILE] [--full-checkpoints]`:
reads the config JSON and calls `opview.pretrain.train.train(config, store_root=S, quality_root=Q,
output=DIR, device, resume, full_checkpoints)`. Everything else is in
[opview/pretrain/README.md](../opview/pretrain/README.md).

## fit_relation_tables.py
`--checkpoint <relation>.pt --store-root S --quality-root Q --output <new>.pt [--caches DIR] [--datasets ...] [--montage NAME SAMPLES CH1,CH2,...]... [--windows 1024] [--batch 8] [--device cpu]`.
Run once after Relation pretraining, before calibration.
1. Loads the checkpoint (`weights_only=True`), refuses another view or `--output` equal to the input, builds the model from `resolved_config` and installs its statistics (weights are not needed: the tables are statistics of the operator).
2. Per `--montage` (name, window length T, comma-separated channel names; for montages without a cell) and per dataset (default: all 13; the cell is loaded from `--caches/<CACHE_FILES[name]>`, else `$OPVIEW_CACHE_ROOT`, and only its upper-cased channel names and T are kept; a cell that fails to load is recorded and skipped). Needed keys (`required_keys`): for every s in `window_options("relation", T)["supports"]` (all supports that tile T), K = min(`model.supports[s].anchors`, C − 1); no support or C < 3 → n/a; a key already in `model.table_indices` is kept.
3. Each missing (s, K) is fitted from the windows Relation trains on: `train.prepare` with the checkpoint's config and statistics (the view's sources, pretrain subjects, support rule, QC overlay). Eligible buckets have training rows, point coordinates, no signed measurement (hmc-sleep is read through its derivations in training) and supports of at least 256·s samples. Per montage, with `default_rng([20260916, s, K, montage number])`: the buckets whose channel names include all of the montage's, restricted to those channels in the montage's order; if there are none (bipolar montages), buckets with at least C channels and a sorted random C-subset per batch.
4. `--windows` rows per montage, buckets drawn ∝ hours^0.5 (as the pretraining statistics) and rows uniformly with replacement, in single-bucket batches of at most `--batch`, whole supports (up to 32 s). `relation.atom_rows(retention=False)` gives the shape chart `[atoms, 6K²]` and log q `[atoms, 6]` of fully valid atoms; an ill-conditioned subset (`ValueError`) is skipped; a different K raises. Montages that need the same key share one pair of `Moments` → `table_from_moments`.
5. Writes the input payload with the new rows appended to `target_statistics["pooled"]` (read by `install_statistics`, so T and RC use them alike) and `evaluation_tables = {parent, parent_sha256, seed, windows_per_montage, datasets (status per dataset), tables (per key: montages, source, buckets, windows, skipped, atoms), seconds}`, first to `<output>` with suffix `.partial`, then renamed.

## fit_calibration.py
`--checkpoint <view>.pt --store-root S --quality-root Q --output <view>.npz [--windows 1024] [--batch 8] [--device cuda]`.
One run per view after training; for Relation, on the output of `fit_relation_tables.py`.
1. `readout.load_arm` builds T (`models.build.load`), RC (`random_init(view, config, config["seed"])` + the checkpoint's target statistics) and O (no model).
2. `training_windows`: `train.prepare(config, S, Q, device, checkpoint statistics)`, i.e. the trainer's own data path: the sources the view has a share for in its corpus, pretrain subjects only, the same support rule, QC overlay (repair, CAR) and coordinates, and for Projective the admitted rows. Each training bucket's share of the training signal = its trainer weight × `steps.window_signal(view, samples) / samples` (its window allocation times the signal one window carries; for every view this is the bucket's configured signal-time share).
3. `draws`: buckets with training rows and supports of at least 1024 samples; `--windows` bucket draws ∝ that share (`np.random.default_rng(20260916)`), rows uniformly with replacement, single-bucket batches of at most `--batch`. Each batch is read with `SupportBatcher.batch` and cut to its first 1024 samples (4 s). Buckets whose supports are shorter than 4 s are not drawn and the rest renormalised.
4. Every batch goes through all three arms: T and RC at Frequency atoms 256/512/1024 and Relation supports 1/2/4 s, O at the Relation supports with local and pooled states (`OPERATOR_VARIANTS`); other views read the window whole. A 4 s crop tiles all three supports, so the per-support blocks of the multi-support readout are calibrated on the same crops. Relation reads signed-derivation buckets (hmc-sleep, `statistics.relation_measurements`) through their measurement with `xyz=None`, as `steps.relation_step` does. Token blocks accumulate in one `CalibrationFit` per arm under `calibration_key` (`dense@atom512`, `anchor@support4`, `shape@support1`, `shape_mean@support4`, `moments`, ...). Any error stops the fit.
5. `save_calibration` writes `{encoder: T, random: RC, operator: O}`: per key the float64 mean and per-dimension std of valid token states (std floored at 1e-3 × the block's RMS std), and `meta` = view, checkpoint path and sha256, corpus, `random_init_seed`, windows, `window_samples` 1024, seed, windows drawn per bucket (`buckets`), token counts, seconds.

## extract_features.py
`--dataset NAME --checkpoints DIR --calibration DIR [--out features] [--config configs/eval/compass.json] [--cache FILE] [--chbmit-build paper|aligned|corrected] [--views ...] [--arms ...] [--device cuda] [--cost-budget 2097152]`.
- Loads the cell with `compass_datasets.load(name, --cache, chbmit_build=...)` (CHB-MIT: the aligned build, 29,841 windows, unless `--chbmit-build paper` (27,436) or `corrected` (29,410); the flag on another dataset is an error) and `write_cell`s `<out>/<name>/`: `y.npy`, `subjects.npy`, `usage.npy` (`U10`, SEED and CHB-MIT), `image_features.npy` (float32, Things-EEG2), `cell.json` (name, task, metric, split_method, channel_names, CHB-MIT `build`, rows, channels, samples, subjects, `cell_sha256`). `usage.npy` and `image_features.npy` of an earlier cell are deleted when the new cell has none. `cell_sha256` (`compass_datasets.cell_sha256`) hashes the name, channel names and x shape, then dtype, shape and bytes of x, y, subjects, xyz, usage and image features. A `cell.json` with another hash is overwritten only when the folder holds no `<view>_<T|RC|O>.npy`; otherwise `ValueError`. `cell.json` and the labels describe the cell as loaded.
- Per view, the reference: `compass_datasets.reference_rule(config["reference"], name, view)` (`recorded` for a dataset or view the table does not name, and for every view when the config has no `reference`), applied once per rule by `compass_datasets.referenced(cell, rule)`, which returns the referenced cell and its record (`rule`, `k` or null, the referenced cell's `cell_sha256`). The view's arms are extracted from the referenced cell.
- Per view: `<checkpoints>/<view>.pt` and `<calibration>/<view>.npz`; the calibration's `checkpoint_sha256` must equal the checkpoint's sha256 (`ValueError`). `not_readable(view, xyz, T)` names the only cases that become n/a: no Frequency atom or Relation support for T (`window_options`), Relation on fewer than 3 channels, Projective where `resolve_chart` refuses the montage (fewer than 4 channels, duplicate directions, fewer than two harmonic modes). Per arm the output is reused when the sidecar `<view>_<arm>.json` has the same cell sha256 (as loaded), reference record, checkpoint and calibration sha256 and sketch settings (k, seed, the arm's resolved block widths, which name the Relation setting: `anchor` or `anchor@support4`, `shape_mean`, `shape` or `shape@support4`) and either status n/a with the same reason (when the view cannot read the dataset) or status ok with the `.npy` of the recorded byte size.
- `extract`: options = `readout.arm_options(view, arm, T, sketch.relation)` (Relation: the config's switches; O of other views: none); `load_arm`; `Readout` with `readout.standardize_setting(sketch, view, arm)` (its width must equal k); a non-default `standardize` is part of the sidecar's sketch settings (`sketch_identity`); rows per encoder batch = max(1, cost_budget // (C·T)), halved on a CUDA out-of-memory error down to 1. Per batch: float32 x on the device → `arm_tokens` (no grad) → sketch on the CPU → rows of `<view>_<arm>.partial.npy` (float32 `[N, k]` `open_memmap`), renamed to `<view>_<arm>.npy` when complete.
- Sidecar: status ok, shape, options, rows without a valid token per block, final batch size, `feature_sha256`, `feature_bytes`, encode and sketch seconds, plus the expected hashes, the `reference` record, sketch settings, checkpoint and calibration paths and wall seconds. A view that cannot read the dataset gets status n/a with the `not_readable` reason and no array. Any other error (a missing (s, K) table or calibration key, widths that do not sum to k, non-finite input) stops the script without a sidecar for that arm.

## evaluate_compass.py
`--features features --out results/compass [--config] [--datasets] [--views] [--arms] [--protocols cross within] [--seeds] [--shard i/n] [--retry-failed] [--summary-only] [--device cuda] [--threads 2] [--memory-limit 4.0]`.
- `plan(config, dataset, protocols, views, arms, seeds)`: one dataset's runs, protocols × views × arms × the view's transforms (`transforms.<view>`) × seeds; a `null` within is planned (and recorded n/a) only when it has a `within_na` reason. `planned_runs`: datasets in config order that have `<features>/<name>/cell.json`, narrowed by the command line, keeping only views and arms with a sidecar `<view>_<arm>.json` (not extracted → not probed). `--shard i/n` keeps the planned runs whose position ≡ i mod n. `torch.set_num_threads(--threads)`.
- `identity(config, features, run, device)`: config n/a → `{not_applicable: reason}`; otherwise `features` (sidecar status and cell, checkpoint, calibration and feature sha256) and `probe` (`head.PROBE_RECIPE`, `probe.rng`, `probe.epoch_eval`, the dataset's `within` for within runs (None for cross), and the device type, `cpu` or `cuda`). `needs_run`: true when there is no run file, when its identity differs from the one the present sidecar, config and `--device` give, or when it failed and `--retry-failed` is set.
- `execute`: config n/a → n/a; sidecar n/a → n/a with the sidecar's reason. Otherwise it checks the sidecar's cell hash against `cell.json` (`RuntimeError`), `usage.npy` against `within == "usage"` under the within protocol (`ValueError`) and feature rows against labels and subjects (`RuntimeError`); loads `<view>_<arm>.npy` into memory up to `--memory-limit` GiB, else memory-maps it (one matrix cached); calls `frozen.score` with the cell's `split_method`, the within fraction (None for usage), task, usage, image features, `probe.rng` and `probe.epoch_eval`. A `ValueError` or `torch.OutOfMemoryError` from the probe gives status failed.
- Run file `<out>/runs/<dataset>/<protocol>/<view>_<arm>__<transform>__seed<s>.json`: the run keys, task, primary metric, identity, status, and either the reason or width, seconds, `splits` (`test_subjects`, `n_train`, `n_test`, `metrics`) and `mean`.
- `summarise` (every invocation, also `--summary-only`) goes through the config's full plan (config views, arms, transforms and seeds) on every dataset with a `cell.json`; run files outside that plan are ignored. A planned run counts when its run file is current (under `--device`) and ok; otherwise it becomes a note: `not extracted` (no sidecar), `not run`, `stale run file`, or `n/a` / `failed` with the reason, grouped per arm and note with the seeds it concerns. One row per (dataset, protocol, transform, view) and reported metric (`balanced_accuracy`; SEED-VIG `RMSE`, `CORR`; Things-EEG2 `v2_top1`, `global_top5`): `primary`, `higher_is_better` (false for RMSE, MSE, MAE), per arm the mean, population sd and count over seeds of the split-mean metric, and `T_minus_RC` / `T_minus_O` mean and sd over the seeds shared with T; classification and matching ×100; 4 decimals; `notes`. Writes `<out>/summary.csv`.
- The script stops, without a run file, on a cell mismatch or a usage mismatch.

## finetune_compass.py
`--dataset NAME --checkpoints DIR --calibration DIR [--out results/finetune] [--config configs/eval/compass.json] [--cache FILE] [--view dynamics] [--arms T RC] [--seeds 0 1 2] [--folds N] [--standardize none] [--device cuda] [--threads 4] [--stop-file PATH]... [--wait-free-gib X] [--reference rule|recorded|car|car_rescaled] [--ea]`; or `--out DIR --summary-only`.
- Reads `<checkpoints>/<view>.pt` and `<calibration>/<view>.npz` (the calibration's `checkpoint_sha256` must equal the checkpoint's sha256, else `ValueError`), the eval config's `sketch` (k, seed, widths) and the cell (`compass_datasets.load`).
- Inputs, in this order: the reference, `compass_datasets.referenced(cell, rule)`, with `rule` = `--reference` when it names one, else (`rule`, the default) `compass_datasets.reference_rule(config["reference"], dataset, --view)`, as extraction reads the view; `--car` is the deprecated spelling of `--reference car` (with another `--reference`, an error). Then `--ea`: `euclidean_aligned(x, subjects, pseudo)`, Compass's `Preprocessor.EA` in Cross mode per subject (labels unused, the test subject's trials included), times the root mean channel variance of the referenced cell over subjects; after `car` or `car_rescaled` (rank C − 1) `pseudo` takes R's inverse square root on its non-null eigenspace (eigenvalues below 1e-8 of the largest as 0). `--standardize` sets how T and RC apply their calibration (default `none`, matching `compass.json`). All five views (`waveform`, `dynamics`, `frequency`, `relation`, `projective`) and both `--mode cross` and `--mode within` (plus `--train-subject-fraction`) are supported.
- Per arm and seed: `finetune.encoder` and `finetune.run` (the one recipe `finetune.FINETUNE_RECIPE`; `--folds N` = the first N folds, as in the full run). Writes `<out>/<dataset>/<view>_<arm>__seed<s>.json`: status ok, the keys, `identity` (sha256 of the loaded cell's windows, labels, subjects and positions, of the checkpoint and of the calibration; `reference` (rule, k, the referenced cell's `compass_datasets.cell_sha256`); `ea` (the alignment rule) with `--ea`; sketch k, seed, widths, standardize; the recipe; `encoder_mode`; folds; device type), checkpoint and calibration paths, `splits` (per fold test subjects, row counts, final-epoch test metrics, last-epoch training metrics, per-epoch training log, epoch and fold seconds, on CUDA the fold's peak allocated and reserved memory), `mean` over folds, `seconds` (summed over folds), `machine` (host name), and on CUDA the GPU name and the largest fold peak. A file with status ok and the same identity is kept; any other is overwritten.
- Resume: each fold is written as it finishes to `<view>_<arm>__seed<s>.folds/fold<k>.json` (`.partial.json`, then renamed): its result, `finetune.rng_state()` after it, and the run's identity without `folds`. A rerun takes the longest prefix of fold files 0, 1, ... with that identity (at most `--folds`), passes them and the last state to `finetune.run(start=...)` and runs only the rest, so the record equals that of an uninterrupted run except the measured seconds and memory; a `--folds 1` smoke is the first fold of the full run. Fold files are never deleted.
- Before every fold (`finetune.run(before_fold=...)`): if any `--stop-file` exists, the process prints it and exits with status 0, keeping the folds already written (a rerun resumes); with `--wait-free-gib X` it then waits, 60 s at a time and logging each wait, until `torch.cuda.mem_get_info` (the driver's free memory, as nvidia-smi shows it) reports X GiB free. Neither flag enters any identity.
- `--summary-only` writes `<out>/summary.csv` from the records of every dataset folder: complete runs only (`identity.folds` None), one row per dataset and view with `folds`, per arm `<arm>_seeds` (`seed:BAC` in percent), `<arm>_mean`, `<arm>_sd` (population, over seeds), `T_minus_RC_mean` / `_sd` over the seeds both arms have (`paired_seeds`), the number of distinct `identities` (1 when every run read the same cell, reference, alignment, checkpoint, calibration, sketch and recipe), `machines` and summed `hours`.

## build_dev_cells.py
`build_dev_cells.py <tasks | all> --raw-root R --caches C [--workers 1]`: `dev_cells.build(task, R, C, workers)` unless
`C/<task>` exists, then `dev_cells.load` and the shape, class counts, subjects and the range of rows per subject and class.

## check_dev_cells.py
`--caches C [--out FILE]`. The protocol of Lee et al. 2019 (GigaScience 8(5), giz002): per subject and session, fit on
the offline run and test on the online run. MI: 20 motor channels, 8–30 Hz, [1, 3.5) s, CSP (2 filters per class),
log-variance, LDA (accuracy). SSVEP: multichannel CCA on 10 occipital channels against f and 2f references over
[0, 4) s on every trial, and shrinkage LDA on log power at f and 2f. ERP: mean amplitude in ten consecutive intervals of [0, 1) s,
shrinkage LDA, epoch balanced accuracy and AUC (offline runs of both sessions → online runs), and the latency of the
grand-average target-minus-nontarget peak at Pz.

## evaluate_dev_panel.py
`--view V --arm T|RC|O --checkpoint F --calibration F --name NAME --caches C --out DIR [--tasks ...] [--readouts ridge head] [--seeds ...] [--config configs/eval/compass.json] [--device cuda] [--cost-budget 2097152] [--drop-features]`,
or `--summary --out DIR`.
- The calibration's `checkpoint_sha256` must equal the checkpoint's; each arm reads its own section (`encoder`,
  `random`, `operator`). RC = `readout.load_arm(view, "RC", checkpoint)`, O = the view's operator. All five views.
- Per task: `dev_cells.load`; `extract_features.write_cell`, `not_readable` and `extract` (loaded from
  `scripts/extract_features.py`, options from `readout.arm_options` with `sketch.relation`, widths from `block_widths`,
  calibration applied as `readout.standardize_setting` gives for the arm's family)
  into `<out>/features/<name>_<view>/<task>/`, reused when its sidecar's cell, checkpoint, calibration and sketch match
  (`extract_features.reusable`); then on the features in memory `ridge` (`dev_panel.evaluate`) and `head`
  (`dev_panel.official_head` with `transforms.<view>`, `probe.seeds` or `--seeds`, `probe.rng`, `probe.epoch_eval`);
  `--drop-features` deletes the feature file afterwards.
- Writes `<out>/<name>_<view>.json` after every task (tasks of an earlier file with the same arm, hashes, `standardize`,
  panel settings and readouts are kept): provenance, per task rows, subjects, class counts, cell hash, extraction seconds, `ridge`
  (cross-subject, variance fractions, subject identification) and `head` (per transform and seed), their seconds; with
  all four tasks, `mean` = four-task means of the ridge numbers and of the head balanced accuracy per transform.
- `--summary`: `<out>/summary.json` with one row per (name, view, arm, standardize, readout, transform, task or `mean`) and, per view
  with one complete result per arm, `dev_panel.transform_choice` over the arms' head four-task means (`complete` when
  the arms are exactly T, RC and O). The choice is reported only.

## export_hf.py
`[--set 30k] [--weights-root DIR] [--out outputs/hf/opview-<set>] [--format auto|safetensors|torch] [--repo-id ID] [--code-url URL]`, or `--check FOLDER`.
- Per view of `weights/<set>` (`<view>.pt`, Relation `relation.pt`): the checkpoint and `weights/calibration/<set>/<view>.npz` must match sha256 and size in `weights/MANIFEST.tsv` and `weights/calibration/MANIFEST.tsv`, and the calibration's `checkpoint_sha256` must match the checkpoint (`ValueError`, `KeyError` for a file not listed). `opview.hub.write_view` writes `<view>/model.safetensors` (or `model.pt` with `--format torch`, or `auto` without `safetensors`) and `<view>/config.json`; `save_calibration` writes `<view>/calibration.npz` with `redact_paths(meta)`.
- Then `LICENSE`, `README.md` (`docs/huggingface_model_card.md` with its `{{...}}` fields filled: set note, install line, repo id, parameter counts of the encoders rebuilt from the folder, feature widths, file sizes, Relation tables, format, commit; an unfilled field raises) and `config.json` (set, views, format, `git rev-parse HEAD` and whether tracked files are unmodified, input contract, `sketch` of `configs/eval/compass.json` as `readout`, per-view provenance from the manifest, sha256 and size of every other file). `--out` must be absent or empty.
- `check(folder)`, run at the end and by `--check`: files equal `config.json`'s list; no JSON, Markdown or calibration `meta` holds an absolute local path or an IPv4 address; each view read back (`read_view`) equals its source checkpoint exactly (`same`: structure, key types, dtypes, shapes and bits; Relation's `evaluation_tables` after `redact_paths`) and loads strictly (`from_payload`); the calibration arrays equal the source's. Details: [docs/huggingface.md](../docs/huggingface.md).

## push_to_hub.py
`--folder F --repo-id ID [--private | --public] [--revision BRANCH]`: `HfApi().create_repo(ID, repo_type="model", private=..., exist_ok=True)` (private by default; an existing repository keeps its visibility), `create_branch` when `--revision` is given, then `upload_folder` in one commit; prints the commit URL. Refuses a folder without `config.json` and `README.md`. Credentials are whatever `huggingface_hub` finds (`huggingface-cli login`, `HF_TOKEN`); the script never reads, prints or stores a token.
