# configs/eval

`compass.json` holds every setting of the frozen Compass evaluation: the evaluation reference, the
count-sketch readout and the probe suite. `scripts/extract_features.py` reads `reference`, `sketch`, `views` and `arms`;
`scripts/evaluate_compass.py` reads `views`, `arms`, `probe`, `transforms` and `datasets` (both
take `--config`, default this file); `scripts/finetune_compass.py` reads `reference` (for Dynamics, unless
`--reference` names a rule) and `sketch` (k, seed, widths and the
Relation switches; its `--standardize` flag, default `none`, sets how T and RC apply their calibration). Code under `opview/` never opens it, and
`scripts/fit_calibration.py` and `scripts/fit_relation_tables.py` do not read it. `scripts/export_hf.py` copies `sketch` into the
Hugging Face folder's `config.json` (`readout`), which `opview.hub` reads instead of this file. Commands are in
[docs/reproduce.md](../../docs/reproduce.md#evaluation).

## Fields

| Field | Read by | Meaning and effect |
|---|---|---|
| `reference.<name>` | `extract_features.py` (every view), `finetune_compass.py` (`--view`, under `--reference rule`) → `compass_datasets.reference_rule` → `compass_datasets.referenced` | the reference every model reads the dataset's windows under: one rule for every view, or `{"<view>": rule, ...}`; a dataset or view not named reads `recorded`. `recorded`: as loaded; `car`: every window minus its channel mean at every sample (float32, as Compass's `Preprocessor.common_average_reference`); `car_rescaled`: `car` times one constant k per cell, the median window RMS as loaded over the median window RMS after CAR (float64, all windows, no labels), product in float32. The rule, k and the referenced cell's `cell_sha256` are stored in each sidecar and fine-tuning identity, so a change re-extracts (re-runs) the views it concerns |
| `sketch.k.<view>` | `extract_features.py` | columns of the view's feature files. The resolved block widths of each arm must sum to it, else the script stops (`ValueError`). A number for all three arms, or `{"encoder": ..., "operator": ...}` when the families differ (a Relation ablation that mixes settings). Stored in each sidecar, so a change re-extracts |
| `sketch.seed` | `extract_features.py` → `readout.Readout` → `count_sketch.hash_table` | seed of the SplitMix64 hash that sends (block namespace, token key, state dimension) to a column and a sign; the same for all arms; stored in each sidecar |
| `sketch.standardize.<family>.<view>` | `extract_features.py` → `readout.standardize_setting` → `Readout` → `count_sketch.standardization` | how the arm family (`encoder` = T and RC, `operator` = O) of the view applies its calibration: `dimension` subtracts each dimension's centre and divides by its scale; `none` subtracts nothing and divides every dimension of a block by one scalar, the RMS of the block's fitted scales. A family or view not named reads `dimension`. A non-default value is stored in each sidecar, so a change re-extracts that family's arms; `dimension` leaves the sidecar identity as it was before this switch |
| `sketch.relation.encoder_supports` | `extract_features.py` → `readout.arm_options` | Relation T and RC: `all` reads every support of 4, 2 and 1 s that tiles the window, one set of blocks per support (`anchor@support4`, ...; a support that does not tile keeps its blocks with zero columns); `longest` reads only the longest tiling support with the bare block names, the readout before 2026-11-06 |
| `sketch.relation.operator_supports` | same | Relation O: `all` or `longest`, as above |
| `sketch.relation.operator_states` | same | Relation O: `local` reads every atom's log-shape and log-scale (`shape`, `scale`); `pooled` their per-band mean and population std over atoms (`shape_mean`, `shape_std`, `scale_mean`, `scale_std`) |
| `sketch.widths.encoder.<view>.<block>` | `Readout` of the T and RC arms (`readout.FAMILY`) | columns of each encoder token block; the keys must be exactly the blocks of `export.token_blocks`, else the script stops. Relation: the widths of one support, repeated per support under `all`. The resolved widths are stored in each sidecar |
| `sketch.widths.operator.<view>.<block>` | `Readout` of the O arm | columns of each operator block of `operator_blocks.operator_tokens`; same rules. Relation: `local` and `pooled` tables, chosen by `operator_states` |
| `views` | both scripts (default of `--views`) | the views extracted and probed, in this order |
| `arms` | both scripts (default of `--arms`) | `T` trained, `RC` seeded random initialisation, `O` operator |
| `probe.rng` | `evaluate_compass.py` → `frozen.score` → `head.probe` | `per_run`: one seeded Compass run over all folds in order; `per_fold`: every fold restarts from the seed. Part of each run's identity, so a change redoes the runs |
| `probe.seeds` | `evaluate_compass.py` (default of `--seeds`) | head seeds. Each is a full `set_seed` run; it also fixes the ten subject folds of Sleep-EDF and TUAB, the random SEED-VIG within-subject rows and the Things-EEG2 negatives, so all arms of one seed share them |
| `probe.epoch_eval` | `evaluate_compass.py` → `head.run_probe` | `false` skips the per-epoch test evaluations but keeps their RNG draw; final metrics are unchanged except the Things-EEG2 2-way and 10-way negatives. Part of each run's identity |
| `transforms.<view>` | `evaluate_compass.py` | feature transforms probed for the view under both protocols: `raw` (rows as extracted), `zscore` (each column z-scored with the mean and population std of the fold's training rows, std floored at 1e-6) and `colstd` (`zscore` multiplied by 1/√D, D the view's `k`, so training rows have mean squared norm 1; [opview/eval/README.md](../../opview/eval/README.md#transformspy)). The transform is part of each run's key; a transform dropped from the list leaves the summary |
| `datasets.<name>` | `evaluate_compass.py` (`plan`, `planned_runs`) | the datasets probed, in this order, if `<features>/<name>/cell.json` exists; names as in `compass_datasets.DATASETS`. The cross-subject split (LOSO or 10-fold) is not set here: it comes from `cell.json` (`compass_datasets.PROTOCOLS`) |
| `datasets.<name>.within` | `evaluate_compass.py` → `frozen.split_maker` | a number: training fraction per label and subject (SEED-VIG, a regression: a random fraction per subject); `"usage"`: the cell's `usage` rows (`usage.npy` must exist, else `ValueError`); `null`: within-subject does not apply. Part of the identity of that dataset's within runs |
| `datasets.<name>.within_na` | `evaluate_compass.py` | reason written into the within run files when `within` is `null`; with neither, no within run is planned |

## Values

`k` 32768 for waveform and dynamics, 24576 for relation (8192 per support), 8192 for frequency and
projective; `seed` 20260916; `standardize` `none` for both families of every view, the setting of every
reported paper result (using this file's `reference` table). `dimension`, the readout before the switch, stays
available per view and family. Relation `encoder_supports` and `operator_supports` `all`,
`operator_states` `local`; all five views, all three arms; `probe` `per_run`, seeds 0, 1, 2,
`epoch_eval` false; `raw` only for every view under both protocols: the official head reads the features
unchanged. `colstd` and `zscore` remain available; their earlier runs are records.

Evaluation reference (identical for every model, frozen and fine-tuned): recordings against CMS/DRL
(BioSemi, among the evaluation datasets only `nakanishi2015`) and monopolar motor imagery (`bnci2014001`,
`bnci2015001`) are average-referenced and multiplied by k, which restores the recorded amplitude (`car_rescaled`;
k 2.4914, 2.4294, 2.2338); every other dataset is read as recorded. On these three datasets the table names the rule
per view: waveform, dynamics and frequency read `car_rescaled`; relation and projective average-reference inside
their operators, so the reference changes nothing for them, and they read the cell as recorded, as in pretraining.

| View | Encoder blocks (T, RC) | Operator blocks (O) |
|---|---|---|
| waveform | `macro` 16384, `micro` 16384 | `moments` 32768 |
| dynamics | `dense` 32768 | `moments` 32768 |
| frequency | `dense` 8192 | `power` 4096, `coherence` 4096 |
| relation, per support | `anchor` 4096, `summary` 2048, `scale` 2048 | `local`: `shape` 6144, `scale` 2048; `pooled`: `shape_mean`, `shape_std`, `scale_mean`, `scale_std` 2048 each |
| projective | `dense` 8192 | `moments` 8192 |

Relation settings and their k (every setting reads the calibration of the same file):

| Setting | `encoder_supports` | `operator_supports` | `operator_states` | k (T, RC / O) |
|---|---|---|---|---|
| shipped: 1, 2 and 4 s, local operator states | `all` | `all` | `local` | 24576 / 24576 |
| before 2026-11-06 (bit for bit) | `longest` | `longest` | `pooled` | 8192 / 8192 |
| operator: local states at one support | – | `longest` | `local` | – / 8192 |
| operator: local states at all supports | – | `all` | `local` | – / 24576 |

Each Relation ablation is a copy of this file with the switches and `k.relation` changed (a number,
or `{"encoder": 24576, "operator": 8192}` when T and RC read all supports and O one), extracted into
its own `--out`. Relation on all supports needs the (support, K) tables of every tiling support
(`scripts/fit_relation_tables.py`) and a calibration fitted after this change (operator keys `shape@support<s>`
and `scale@support<s>`).

`compass_frequency_target_k32768.json` and `compass_frequency_target_k8192.json` evaluate the operator-as-target
control of Frequency ([configs/pretrain_control](../pretrain_control/README.md)): this file with `views`
`["frequency_target"]`, `arms` `["T", "RC"]` and the control's entries added; nothing else differs
(`tests/test_frequency_target.py`). The control exports the Waveform encoder's blocks, so its entries are the
Waveform view's (`macro` and `micro`, `standardize` `none`, `car_rescaled` on the three datasets, `raw`). The two
files differ in width only, and both are reported: `k` 32768 = 16384 + 16384, the Waveform view's readout, and `k`
8192 = 4096 + 4096, the width of the Frequency view it is compared with (the Compass head's score moves with input
width alone, below). They share one calibration and need separate `--out` folders. Neither has operator entries:
the control's operator is the Frequency operator, the `frequency` O arm.

Within-subject fractions: bnci2014001, bnci2014004, bnci2015001 0.30; bnci2014008 0.05;
bnci2014009 0.10; nakanishi2015 0.80; eegmat 0.60; seed_vig 0.10; sleepedf 0.10; seed and chbmit
`usage`; things_eeg2 and tuab `null`.

The widths were set on 2026-11-05 by a pre-registered comparison on the paper weights against native
features. No width up to 65536 kept every time-locked cell within 1 point of native features. The
Compass head's score moves with input width alone (the 8192 sketch lifted to 65536 by a fixed
Gaussian map changes it by -1.8 to +4.7 points), so information was measured against that lifted
sketch: 8192 columns lose about 3 points on Nakanishi2015 waveform, 1.5 on BNCI2015001 dynamics and
1 on BNCI2014001 dynamics. We use 32768 for waveform and dynamics. At 8192, frequency and
relation scored as the paper readout did; projective lost about 5 points on EEGMat because it no
longer reads the learned slots, which a time average of its tokens does not restore (open).

A run file's identity holds the hashes of cell, checkpoint, calibration and feature file and every
probe setting the result depends on (`opview.eval.head.PROBE_RECIPE`, `probe.rng`,
`probe.epoch_eval`, the dataset's `within` for within runs, the device type), so after an edit of
this file, or with another `--config`, the runs whose settings changed are redone and their old
files no longer count in the summary. The summary counts only the runs this file plans (its
datasets, views, arms, transforms and seeds).
