# opview

The OpView package: six subpackages, one per stage from raw EEG files to frozen evaluation
features, plus one shared accumulator (`moments.py`) and the Hugging Face loader (`hub.py`). Library code takes paths and settings as
arguments and never opens `configs/`; the scripts in `scripts/` read the configs and the command
line and call it. At every boundary a window is microvolt EEG `x_uv [B, C, T]` at 256 Hz with
electrode positions `xyz [C, 3]` in metres on the 0.085 m head sphere (or None).

## Subpackages
| Package | What it does | Guide |
|---|---|---|
| `data` | raw recordings → continuous stores and signal banks; QC overlays; record-local supports and subject splits; the mixed-source sampler and the batcher that returns repaired windows; the 13 Compass evaluation datasets as cells | [data/README.md](data/README.md) |
| `operators` | the five fixed, parameter-free maps from `x_uv` to each view's input coordinates and band-power targets | [operators/README.md](operators/README.md) |
| `models` | the five view encoders and their self-supervised losses, shared transformer blocks, `build_model` / `random_init` / `load` | [models/README.md](models/README.md) |
| `pretrain` | target statistics, per-view loss steps, the update loop with signal-time-weighted micro-batches, release and resume checkpoints | [pretrain/README.md](pretrain/README.md) |
| `features` | frozen export of encoder tokens (T, RC) or operator summaries (O), and the calibrated count sketch to `[B, 8192]` | [features/README.md](features/README.md) |
| `eval` | the vendored Compass probe on feature matrices: splits, `raw` / `colstd`, RNG contracts, per-split metrics; Compass full fine-tuning of an encoder through the same readout | [eval/README.md](eval/README.md) |

## Data flow
```
raw files ─ data.builders ─> store x.npy [grains, C, grain·256] / bank record .npy [C, samples]
          ─ data.quality ─> QC overlay .npz (bad channels, rejected grains)
          ─ data.supports / data.banks ─> buckets "<dataset>::s<samples>", train / held rows
          ─ data.sampler ─> per update 32 windows in single-bucket micro-batches
          ─ SupportBatcher.batch ─> x_uv [B, C, T], xyz, bucket number
          ─ pretrain (models + operators) ─> step_XXXXXXXX.pt {view, resolved_config, target_statistics, model, global_step}

raw evaluation data ─ data.compass_datasets ─> cache ─> Cell (x [N, C, T], y, subjects, xyz, usage)
          ─ features.readout (models.build.load / random_init, operators) ─> token blocks
          ─ features.count_sketch (calibration .npz) ─> float32 [N, 8192] per view and arm
          ─ eval (third_party/compass) ─> per-split metrics ─> summary.csv
```
`operators` sits under both paths: the models call it for their inputs, `pretrain/statistics.py`
for target statistics, and `features/operator_blocks.py` for the O arm.

## Scripts by stage
| Script | Drives |
|---|---|
| `build_store.py`, `python -m opview.data.quality` | `data.builders`, `data.quality` |
| `build_cells.py` | `data.compass_datasets` (caches) |
| `pretrain.py` | `pretrain.train` (with `data`, `models`, `operators`) |
| `fit_relation_tables.py` | `pretrain.train.prepare` (Relation's training windows) and `models.relation.atom_rows` / `table_from_moments` |
| `fit_calibration.py` | `pretrain.train.prepare` (the view's training windows), `features.readout`, `features.count_sketch.CalibrationFit` |
| `extract_features.py` | `data.compass_datasets.load`, `features.readout`, `features.count_sketch` |
| `evaluate_compass.py` | `eval.frozen` |
| `finetune_compass.py` | `data.compass_datasets.load`, `eval.finetune` (with `features.readout`) |

Details of every script: [scripts/README.md](../scripts/README.md).

## Files
| File | What it does (one line) |
|---|---|
| `__init__.py` | empty |
| `moments.py` | `Moments`: float64 running count, sum and sum of squares of a `[N, width]` stream |
| `hub.py` | Hugging Face folders of the released encoders: per-view file format, `from_pretrained`, `Pretrained.features` |

## moments.py
- `Moments(width)`: `count`, `total [width]`, `square [width]`, float64 on the CPU. `update(values [N, width])` ignores N = 0, raises `ValueError` on NaN or infinity, and adds the batch in float64 on its device before moving the sums to the CPU. `absorb(other)` adds another accumulator.
- `finish(minimum_scale=1e-6) -> (mean, std, count)`: population variance `square/count − mean²` clamped at 0; std floored; mean and std returned as float32.
- `finish_global_scale(minimum_scale=1e-6) -> (mean, scale, count)`: one scalar scale, √(mean variance over the width), floored.
- `finish_with_second(minimum_scale=1e-6) -> (mean, second moment, std, count)`, float32.
- Used by `pretrain/statistics.py` (every target statistic), `models/relation.py` (pooled (support, K) tables and retention references) and `scripts/fit_relation_tables.py`. The readout calibration has its own NumPy accumulator, `features.count_sketch.CalibrationFit`.

## hub.py
The released encoders as a Hugging Face model folder; how to export, upload and load one: [docs/huggingface.md](../docs/huggingface.md).
- `write_view(payload, folder, fmt)` / `read_view(folder, view, fmt)`: one checkpoint payload as `<view>/model.safetensors` (`fmt` `safetensors`) or `<view>/model.pt` (`torch`, a `torch.save` of the same dictionary) holding `model.<key>` and `target_statistics.<path>` tensors, and `<view>/config.json` holding `view`, `global_step`, `resolved_config`, the statistics with `{"__tensor__": name}` in place of each tensor (`{"__int_keys__": {...}}` for integer-keyed dictionaries) and Relation's `evaluation_tables`. `read_view` returns the payload `models.build.from_payload` loads.
- `redact_paths(value)`: every absolute path in the strings of a provenance record reduced to its file name (Relation's `evaluation_tables`, calibration `meta`).
- `from_pretrained(source, views=None, revision=None, device="cpu") -> Pretrained`: `source` is a folder of `scripts/export_hf.py` or a repo id, fetched by `huggingface_hub.snapshot_download` (imported only then) with `config.json` and the requested views' files. Each view: `from_payload(read_view(...))` (frozen, eval mode) and `load_calibration(<view>/calibration.npz)`.
- `Pretrained`: `encoders`, `configs` (resolved training configs), `calibrations`, `readout` (the `sketch` section of `configs/eval/compass.json`, stored in the folder's `config.json`). `features(view, x_uv, channel_names=None, sample_rate=256, xyz=None, batch_size=16) -> float32 [B, k]`: `[B, C, T]` or `[C, T]` µV; another rate goes through `data.preprocess.resample_recording`; `xyz` defaults to `geometry.standard_1005_085(channel_names)`; then, per batch, `readout.arm_tokens` and `Readout` of the T arm with the folder's settings, i.e. what `scripts/extract_features.py` writes for the T arm (equal bit for bit, `tests/test_hub.py`). No filter and no evaluation reference.
