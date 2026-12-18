# OpView

**Learning EEG Structure in Its Native Coordinates: Operator-Preconditioned Multi-View Pretraining** (*ICLR 2027*)

Honglin Li¹, Ang Li², Haifeng Liu¹,², Longjie Ran¹, Zhenyu Wang¹,\*, Honglin Hu¹,²,\*

¹ShanghaiTech University · ²Shanghai Advanced Research Institute, Chinese Academy of Sciences

\*Corresponding authors: `wangzhy2@shanghaitech.edu.cn`, `huhl1@shanghaitech.edu.cn`

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-blue.svg)](#citation)
[![Hugging Face 30k](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-opview--30k-yellow.svg)](https://huggingface.co/Anony-0x3f/opview-v2-30k)
[![Hugging Face Mask25](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-opview--mask25-orange.svg)](https://huggingface.co/Anony-0x3f/opview-v2-mask25)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Overview

<p align="center">
  <img src="docs/assets/opview_architecture.png" alt="OpView: Operator-Preconditioned Multi-View Pretraining" width="100%"/>
</p>
<p align="center">
  <em>Each OpView encoder takes an operator-defined observation (solid arrow) and predicts its native target (dashed arrow) under independent self-supervised pretraining.</em>
</p>

EEG foundation models aim to learn general-purpose representations from raw recordings, yet different physiological structures are not equally accessible in a single signal space under finite data, capacity, optimization, and readout budgets (**feature-space mismatch**).

**OpView** instantiates *operator-preconditioned multi-view pretraining*: fixed, parameter-free operators guided by electrophysiology first map raw EEG into five native observation spaces, and an encoder is pretrained independently in each space with a native self-supervised objective. Because views share no parameters or cross-view losses, objectives do not compete, and views can be added or replaced modularly at the downstream readout.

| View | Native Operator Space | Declared Invariances | Pretraining Objective | Full Params |
|---|---|---|---|---:|
| **Waveform** | Calibrated 1 s patches (visible-RMS scaled) | Window amplitude scale | 25% masked 250 ms atom reconstruction (whitened spectrum) | 4.43 M |
| **Dynamics** | Signal level + 8 causal lag differences (1–128 samples) | — (causal time-resolved) | Future-change prediction at 62.5, 125, 250 ms | 4.36 M |
| **Frequency** | Standardized log-power grid (1 Hz bins up to 75 Hz, 1/2/4 s atoms) | Per-sensor phase | Log-power autoencoder (also 25%-masked variant) | 3.74 M |
| **Relation** | Reference-free anchor cross-spectral log-shape & log-scale (6 bands) | Common reference, sign | Cross-spectral graph autoencoder (also 25%-masked variant) | 5.02 M |
| **Projective** | Degree 1–3 spherical-harmonic spatial projector & log RMS (62.5 ms) | Global sign, high-degree detail | Spatial-topographic autoencoder (also 25%-masked variant) | 4.29 M |

**Total size:** 19.3 M inference-time feature-extractor parameters (21.83 M full checkpoints including pretraining-only heads) · **Pretraining corpus:** 61 public EEG datasets (2,321 h, zero exposure to all 13 EEG-FM-Compass benchmarks) · **Compute:** 24–27 A100-eq. GPU-hours total.

<p align="center">
  <img src="docs/assets/opview_views_specialization.png" alt="Pretraining Progress and Five-View Specialization across 13 Datasets" width="92%"/>
</p>
<p align="center">
  <em>Every encoder learns its pretraining task beyond the strongest training-free baseline (a), and the five views specialize across all 13 EEG-FM-Compass datasets (b).</em>
</p>

---

## Installation

Requires Python 3.10+ and PyTorch 2.4+.

```bash
git clone https://github.com/RedForestLonvor/OpView.git
cd OpView
pip install -e .            # core models, operators, pretraining, and evaluation
pip install -e ".[data]"    # dataset store, signal bank, and evaluation-cache builders
pip install -e ".[hub]"     # Hugging Face export, upload, and remote checkpoint loading
```

---

## Quick Start (Feature Extraction)

Pretrained checkpoints (both standard `30k` and 25%-masked `mask25_30k` variants) can be loaded from a local exported folder or a Hugging Face Hub repository via `opview.hub.from_pretrained`:

```python
import numpy as np
from opview.hub import from_pretrained

# Load directly from Hugging Face Hub (or a local exported folder)
model = from_pretrained("Anony-0x3f/opview-v2-30k")  # 25%-masked variant: "Anony-0x3f/opview-v2-mask25"

# x_uv: float32 array in microvolts, shape [B, C, T] at 256 Hz
x_uv = np.random.randn(4, 8, 1024).astype(np.float32) * 10.0
channel_names = ["Fz", "C3", "Cz", "C4", "Pz", "O1", "O2", "Oz"]

# Extract frozen count-sketch features for any view
features = model.features("dynamics", x_uv, channel_names, sample_rate=256)  # [4, 32768]
encoder = model.encoders["dynamics"]                                         # frozen nn.Module
```

For full details on input preprocessing, window length rules, and Hugging Face export/upload, see [docs/huggingface.md](docs/huggingface.md).

---

## Pretraining & Evaluation

1. **Prepare data** ([docs/data.md](docs/data.md)):
   ```bash
   # Build pretraining continuous stores / signal banks from raw public datasets
   python scripts/build_store.py <dataset_id> --raw-root <raw_dir> --store-root <store_dir>

   # Generate QC overlays
   python -m opview.data.quality \
       --corpus opview/data/corpora/pretraining.json \
       --store-root <store_dir> \
       --policies opview/data/corpora/qc_policies.json \
       --output <quality_dir>

   # Build EEG-FM-Compass evaluation caches
   python scripts/build_cells.py all --raw-root <raw_dir> --caches data/caches
   ```

2. **Pretrain each view independently** ([docs/reproduce.md](docs/reproduce.md)):
   ```bash
   python scripts/pretrain.py configs/pretrain/<view>.json \
       --store-root <store_dir> \
       --quality-root <quality_dir> \
       --output runs/<view> \
       --device cuda
   ```
   Masked pretraining configs for Frequency, Relation, and Projective are in `configs/pretrain_mae/`. The operator-as-target control config is in `configs/pretrain_control/frequency_target.json`.

3. **Calibrate, extract features, and evaluate on EEG-FM-Compass**:
   ```bash
   # Fit Relation montage tables & readout calibrations on training windows
   python scripts/fit_relation_tables.py --checkpoint <relation.pt> --store-root <store_dir> --quality-root <quality_dir> --caches data/caches --output weights/relation.pt
   python scripts/fit_calibration.py --checkpoint weights/<view>.pt --store-root <store_dir> --quality-root <quality_dir> --output weights/calibration/<view>.npz

   # Extract frozen features for T (pretrained), RC (random encoder), and O (operator)
   python scripts/extract_features.py --dataset bnci2014001 --checkpoints weights --calibration weights/calibration --out outputs/features

   # Run closed-form Ridge + multi-view R-cal fusion (Tables 1–2), official Compass head probing, or end-to-end fine-tuning
   python scripts/evaluate_ridge_fusion.py --features outputs/features --dataset bnci2014001 --arm T --out outputs/ridge --ea
   python scripts/evaluate_compass.py --features outputs/features --out outputs/compass
   python scripts/finetune_compass.py --dataset bnci2014001 --view dynamics --checkpoints weights --calibration weights/calibration --out outputs/finetune
   ```

---

## Repository Structure

| Path | Description |
|---|---|
| `opview/operators/` | Fixed parameter-free operators (amplitude, lags, spectral, cross-spectral, scalp harmonics) |
| `opview/models/` | Five view encoders, transformer blocks, retention/slot auxiliaries, and model loader |
| `opview/pretrain/` | Per-view self-supervised training steps, target statistics, and signal-time-weighted trainer |
| `opview/features/` | Coordinate-hashed count sketch, operator block extraction, and readout calibration |
| `opview/data/` | Preprocessing, 3D scalp geometry, 61-source corpus spec & subject splits, store/cell builders |
| `opview/eval/` | Closed-form Ridge & `R-cal` multi-view fusion, EEG-FM-Compass frozen probing, fine-tuning plugins, and external evaluation panel |
| `opview/hub.py` | Local and Hugging Face Hub checkpoint loading (`from_pretrained`) |
| `configs/` | Pretraining (`pretrain/`, `pretrain_mae/`, `pretrain_control/`) and evaluation (`eval/`) configs |
| `scripts/` | CLI entry points for data prep, pretraining, calibration, evaluation, and HF export |
| `weights/` | Cryptographic SHA-256 manifests (`MANIFEST.tsv`) for released `30k` and `mask25_30k` checkpoints ([PROVENANCE.md](PROVENANCE.md)) |
| `docs/` | Data specification ([data.md](docs/data.md)), reproduction guide ([reproduce.md](docs/reproduce.md)), and HF guide ([huggingface.md](docs/huggingface.md)) |
| `third_party/compass/` | Vendored EEG-FM-Compass evaluation utilities (MIT license) |
| `tests/` | Unit tests covering operators, models, masking, count sketch, data pipeline, and evaluation |

Run the unit test suite with:
```bash
pytest
```

---

## Citation

```bibtex
@inproceedings{li2027opview,
  title     = {Learning EEG Structure in Its Native Coordinates: Operator-Preconditioned Multi-View Pretraining},
  author    = {Li, Honglin and Li, Ang and Liu, Haifeng and Ran, Longjie and Wang, Zhenyu and Hu, Honglin},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## License

This project is released under the MIT License (see [LICENSE](LICENSE)). `third_party/compass` retains its original MIT license.
