# configs

JSON settings for the scripts. One family per stage. Code under `opview/` takes these values as
arguments and does not open this directory.

| Path | Read by | Holds |
|---|---|---|
| `pretrain/<view>.json` (5 files) | `scripts/pretrain.py` → `opview.pretrain.train.train`. Each checkpoint stores the file as `resolved_config`. From there `opview.models.build.load` reads `model`, `opview.features.readout` reads `seed` (RC arm), and `scripts/fit_calibration.py` and `scripts/fit_relation_tables.py` pass the whole config to `opview.pretrain.train.prepare` to rebuild the view's training windows | one view's model, corpus, sampler, statistics, schedule and optimiser ([pretrain/README.md](pretrain/README.md)) |
| `pretrain_mae/<view>.json` (3 files) | same as `pretrain/` | 25%-masked Frequency, Relation, and Projective: `pretrain/<view>.json` with a `mask` field (30,000 updates) ([pretrain_mae/README.md](pretrain_mae/README.md)) |
| `pretrain_control/frequency_target.json` | same as `pretrain/` | the operator-as-target control of masked Frequency: the masked Frequency config with the Waveform model block and no `mask` ([pretrain_control/README.md](pretrain_control/README.md)) |
| `eval/compass.json` | `scripts/extract_features.py` and `scripts/evaluate_compass.py` (`--config` default) | count-sketch k, seed, block widths and the Relation readout switches; views, arms, probe seeds, per-view transforms and per-dataset within-subject fractions |
| `eval/compass_frequency_target_k32768.json`, `..._k8192.json` | the same scripts, with `--config` | `eval/compass.json` plus the control's entries (the Waveform view's blocks at 32768 columns, or at the Frequency view's 8192), with only its T and RC arms planned |

`tests/test_models.py` and `tests/test_views.py` build models from `pretrain/*.json`.
