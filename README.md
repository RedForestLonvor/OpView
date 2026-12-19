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

---

## Main Results (13 EEG-FM-Compass Benchmarks)

Five-view **OpView (`R-cal`)** leads or ties the best of **12 released EEG foundation models (13 encoders)** on **11/13** datasets without alignment and **11/12** with alignment, significantly outperforming **13/13** evaluated encoders on clinical **TUAB** (**82.3%** BAC) and **5/5** applicable encoders on **Sleep-EDFx** (**67.8%** BAC).

### Table 2: Five-View OpView vs. Released Encoders & Published Benchmarks
*(Balanced accuracy, %; `ᵃ`AUROC; `ᵇ`2-way accuracy, %; `ᶜ`RMSE ↓ / Pearson r ↑. **Best released**: top-scoring released encoder under the exact same ridge readout — CB: CBraMod, EM: EEGMamba, EP: EEGPT, ST: ST-EEGFormer. **FM / Trad.**: best of 12 published foundation models and scratch decoders in EEG-FM-Compass. `‡`: pretraining corpus includes the dataset.)*

#### With Alignment (Per-Subject Standardization / EA)

| Dataset | Cross-Subj. Frozen (Ours) | Best Released | Diff. (`p`) | Compass FM | Cross-Subj. Fine-Tuned (Ours) | Compass FM | Within-Subj. Frozen (Ours) | Within-Subj. Fine-Tuned (Ours) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **BCI IV-2a** | **61.7** | 58.4 (ST‡) | +3.2 (`0.059`) | 50.5 | **61.8** | 54.2 | **56.5** | 61.2 |
| **BCI IV-2b** | **80.7** | 71.88 (EP) | **+8.8** (`0.039`) | 79.4 | **81.0** | 78.4 | **79.2** | 80.3 |
| **BNCI2015001** | 75.7 | **76.6** (ST) | −0.9 (`0.44`) | 72.3 | **73.2** | 69.6 | **72.9** | 75.1 |
| **BNCI2014009** `ᵃ` | **86.3** | 85.43 (ST) | +0.9 (`0.16`) | 66.5 | **86.6** | 62.8 | 67.5 | **80.6** |
| **Nakanishi2015** | **96.8** | 94.94 (EP) | +1.9 (`0.81`) | 85.5 | **96.5** | 88.3 | **100.0** | **99.7** |
| **EEGMat** | **84.4** | 81.0 (ST) | +3.4 (`0.091`) | 59.4 | **93.3** | 58.0 | 91.2 | **99.0** |
| **BNCI2014008** | **69.3** | 68.5 (ST) | +0.8 (`0.46`) | 57.3 | **62.4** | 58.2 | 58.5 | **57.0** |
| **SEED** | **58.4** | **58.7** (ST) | −0.3 (`0.85`) | 50.0‡ | 48.1 | **48.7**‡ | 57.3 | **58.1** |
| **CHB-MIT** | **71.7** | **71.4** (CB) | +0.3 (`0.86`) | 70.9 | **88.8** | 66.9 | **73.1** | **85.6** |
| **Sleep-EDFx** | **67.8** | 65.9 (EM) | **+1.9** (`0.002`) | 55.7 | **68.5** | 62.9 | 50.9 | **68.5** |
| **Things-EEG2** `ᵇ` | 58.3 | 60.1 (ST) | −1.8 (`0.006`) | **66.4** | 62.9 | **74.9** | 60.6 | **76.3** |
| **SEED-VIG, RMSE** `ᶜ` | **0.210** | 0.216 (ST) | −0.005 (`0.096`) | 0.234 | **0.242** | **0.240** | **0.129** | **0.177** |
| **SEED-VIG, `r`** `ᶜ` | **0.60** | 0.58 (EP) | +0.02 (`0.41`) | n/r | **0.67** | n/r | **0.75** | **0.52** |

#### Without Alignment

| Dataset | Cross-Subj. Frozen (Ours) | Best Released | Diff. (`p`) | Compass FM | Cross-Subj. Fine-Tuned (Ours) | Compass FM | Within-Subj. Frozen (Ours) | Within-Subj. Fine-Tuned (Ours) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **BCI IV-2a** | **51.6** | 50.5 (ST‡) | +1.1 (`0.57`) | 48.2 | **56.4** | 53.0 | **56.5** | 53.9 |
| **BCI IV-2b** | **78.0** | 71.90 (EP) | +6.1 (`0.20`) | 75.6 | **77.8** | **77.7** | **79.2** | 74.4 |
| **BNCI2015001** | **64.6** | **64.8** (EP) | −0.2 (`1.0`) | 63.4 | **67.0** | 64.1 | **72.9** | 71.8 |
| **BNCI2014009** `ᵃ` | **86.1** | 85.41 (ST) | +0.7 (`0.23`) | 74.1 | **86.1** | 77.3 | 67.5 | **67.5** |
| **Nakanishi2015** | **95.8** | 94.81 (EP) | +1.0 (`1.0`) | 85.5 | **96.5** | 92.9 | **100.0** | 95.7 |
| **EEGMat** | **77.4** | 74.8 (ST) | +2.6 (`0.39`) | 68.6 | **82.2** | 72.6 | 91.2 | **95.6** |
| **BNCI2014008** | **69.2** | 68.6 (ST) | +0.6 (`0.55`) | 67.1 | 61.4 | **69.9** | 58.5 | 55.1 |
| **SEED** | 50.8 | **54.5** (ST) | −3.7 (`0.030`) | 52.5‡ | 46.8 | **53.6** | 57.3 | **58.5** |
| **CHB-MIT** | 71.1 | 67.5 (CB) | **+3.6** (`0.045`) | **75.2** | **89.7** | 78.1 | 73.1 | 87.4 |
| **TUAB** | **82.3** | 80.5 (EP) | **+1.7** (`0.002`) | 79.6‡ | 80.5 | **81.9**‡ | N/A | N/A |
| **Sleep-EDFx** | **66.5** | 64.1 (CB) | **+2.4** (`0.002`) | 62.7 | 69.2 | **72.3** | 50.9 | **71.1** |
| **Things-EEG2** `ᵇ` | 58.1 | 60.1 (ST) | −2.0 (`0.002`) | **75.8** | 61.7 | **80.3** | 60.6 | 74.7 |
| **SEED-VIG, RMSE** `ᶜ` | 0.232 | **0.226** (ST) | +0.006 (`0.76`) | 0.233 | **0.212** | 0.228 | **0.129** | **0.170** |
| **SEED-VIG, `r`** `ᶜ` | **0.57** | 0.55 (EP) | +0.02 (`0.16`) | n/r | **0.65** | n/r | **0.75** | **0.56** |

### Why Five Views? Single-View Specialization (Figure 3)

Each view alone specializes in distinct paradigms (shown below for **single-view unaligned** frozen probing), motivating `R-cal` multi-view fusion in Table 2 above:

<p align="center">
  <img src="docs/assets/opview_views_specialization.png" alt="Pretraining Progress and Five-View Specialization across 13 Datasets" width="92%"/>
</p>
<p align="center">
  <em>(a) Every encoder learns its pretraining task beyond the strongest training-free baseline. (b) Single-view unaligned frozen scores across all 13 EEG-FM-Compass datasets — no single view leads everywhere, and calibrated five-view fusion (Table 2) combines their complementary strengths.</em>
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
