---
license: mit
library_name: pytorch
pipeline_tag: feature-extraction
tags:
- eeg
- brain
- foundation-model
- self-supervised
- neuroscience
- iclr-2027
---

# OpView

**Learning EEG Structure in Its Native Coordinates: Operator-Preconditioned Multi-View Pretraining** (*ICLR 2027*)

Honglin Li¹, Ang Li², Haifeng Liu¹,², Longjie Ran¹, Zhenyu Wang¹,\*, Honglin Hu¹,²,\*

¹ShanghaiTech University · ²Shanghai Advanced Research Institute, Chinese Academy of Sciences

\*Corresponding authors: `wangzhy2@shanghaitech.edu.cn`, `huhl1@shanghaitech.edu.cn`

---

OpView is a modular multi-view EEG foundation model comprising five independently pretrained encoders. Each encoder reads EEG through a fixed, parameter-free operator guided by electrophysiology that maps raw recordings into explicit native coordinates, and each is pretrained with its own self-supervised objective. Because views share no parameters or cross-view losses, objectives do not compete, and views can be combined via calibrated probability fusion (`R-cal`) or extended modularly at the readout.

{{set_note}}

| View | Native Operator Space | Declared Invariances | Pretraining Objective |
|---|---|---|---|
| **Waveform** | Window divided by visible RMS, 1 s patches of 125 ms micro-tokens | Window amplitude scale | 25% of 250 ms channel atoms hidden; whitened spectral reconstruction |
| **Dynamics** | Signal level + 8 causal lag differences (1–128 samples), 62.5 ms tokens | — (causal time-resolved) | Future-change prediction `x[t+h] − x[t]` at `h = 62.5, 125, 250` ms |
| **Frequency** | Standardized log power in 1 Hz bins up to 75 Hz (1, 2, 4 s atoms) | Per-sensor phase | Log-power autoencoder (or 25%-masked variant) |
| **Relation** | Log-shape and log-scale of reference-free anchor cross-spectra (6 bands) | Common reference, sign | Cross-spectral graph autoencoder (or 25%-masked variant) |
| **Projective** | Degree 1–3 spherical-harmonic spatial projector and log RMS (62.5 ms) | Global sign, detail > degree 3 | Spatial-topographic autoencoder (or 25%-masked variant) |

Waveform, Dynamics, Relation, and Projective include small training-only auxiliary heads (band-power retention and slot auxiliary) stored in the checkpoints but excluded from downstream inference (19.3 M inference-time feature-extractor parameters across all five views; 21.83 M full checkpoints).

## Intended use

Research feature extractor and pretrained backbone for EEG decoding: frozen linear / ridge probing, multi-view temperature-calibrated fusion (`R-cal`), and end-to-end fine-tuning across cognitive, BCI, sleep, and clinical EEG paradigms.

**Out of scope:** OpView is not a medical device. It has not been validated or approved for clinical diagnosis, patient monitoring, or treatment decisions.

## How to use

{{install}}

```python
import numpy as np
from opview.hub import from_pretrained

model = from_pretrained("{{source}}")         # local exported folder or Hugging Face repo id

# x_uv: float32 array in microvolts, shape [B, C, T] at 256 Hz
x_uv = np.random.randn(4, 8, 1024).astype(np.float32) * 10.0
channel_names = ["Fz", "C3", "Cz", "C4", "Pz", "O1", "O2", "Oz"]

features = model.features("dynamics", x_uv, channel_names, sample_rate=256)   # float32 [4, 32768]
encoder = model.encoders["dynamics"]                                          # frozen torch.nn.Module
```

Input contract for `model.features`:

- **Units & layout:** `x_uv` is a NumPy array `[B, C, T]` (or `[C, T]`) in microvolts (`µV`).
- **Sampling rate:** 256 Hz (`features` resamples other rates with the pretraining polyphase resampler; resampling continuous recordings prior to epoching avoids edge effects).
- **Channels:** Standard 10-20 / 10-05 names (`MNE` `standard_1005` directions scaled to radius `0.085` m). For bipolar derivations, pass `xyz` (`[C, 3]` in metres on the `0.085` m sphere) instead of `channel_names`.
- **Window length:** Waveform and Frequency require `T` to be a multiple of 256 samples; Dynamics a multiple of 16 above 128; Projective a multiple of 16; Relation a 1, 2, or 4 s support tiling the window. A 4 s window (1,024 samples) is compatible with all five views.
- **Montage:** Relation requires at least 3 channels and statistics tables for its `(support, anchors)` pairs (`{{relation_tables}}`; additional tables can be fitted with `scripts/fit_relation_tables.py`). Projective requires at least 4 distinct channel directions.
- **Preprocessing:** `features` does not filter or re-reference. Pretraining recordings were band-passed 0.1–75 Hz with 50/60 Hz notches (`opview.data.preprocess.preprocess_recording`).

Multi-view calibrated probability fusion (`R-cal` and `uniform`) and closed-form Ridge probing are provided in `opview.eval.ridge`, `opview.eval.fusion`, and `scripts/evaluate_ridge_fusion.py`.

## Architecture, files, and parameters

Every encoder trunk uses hidden dimension 192 and 8 attention heads. Format: `{{format}}`. Total full-checkpoint parameters in this folder: **{{total_parameters}}**.

{{views_table}}

Files in this repository:

{{files_table}}

## Training data and procedure

Pretrained on 61 public EEG datasets (55 continuous recording stores and 6 signal banks; 2,321 h total) using 70/15/15 study-level subject splits, with **zero exposure** to all 13 EEG-FM-Compass evaluation benchmarks. Each view was trained independently for 30,000 AdamW steps of 32 windows (`lr=4e-4`, `weight_decay=0.05`, 1,500-step linear warm-up, cosine decay to zero, gradient clip `1.0`, `bf16` autocast; 24–27 A100-eq. GPU-hours across all five views).

## Evaluation summary (ICLR 2027)

Frozen cross-subject evaluation across all 13 EEG-FM-Compass benchmarks (closed-form ridge readout, 161 held-out evaluation units across 12 percentage-metric datasets unaligned / 151 with per-subject standardization, plus 21 subjects on SEED-VIG vigilance regression; Table 1 of the paper):

| Model / View | Pre. − Random (aligned) | Pre. − Operator (aligned) | Pre. − Random (unaligned) | Pre. − Operator (unaligned) |
|---|---|---|---|---|
| **Five-view OpView (`R-cal`)** | **+1.6** (`2e-7`) | **+2.6** (`4e-9`) | **+1.5** (`2e-5`) | **+2.8** (`2e-8`) |
| **Five-view OpView (equal)** | **+1.5** (`5e-7`) | **+1.9** (`1e-4`) | **+0.6** (`0.026`) | **+1.9** (`3e-4`) |
| **Dynamics** (all paradigms) | **+7.3** (`2e-18`) | **+8.9** (`7e-15`) | **+5.2** (`8e-11`) | **+9.9** (`8e-16`) |
| **Waveform** (all paradigms) | **+4.8** (`4e-6`) | **+8.3** (`7e-7`) | **+2.8** (`7e-4`) | **+8.3** (`8e-10`) |
| **Projective** (all paradigms) | **+4.2** (`3e-10`) | +0.8 (`0.085`) | **+2.7** (`1e-7`) | +0.7 (`0.073`) |
| **Frequency** (specialty paradigms) | **+2.2** (`6e-5`) | +0.9 (`0.12`) | +0.5 (`0.31`) | −0.9 (`0.27`) |
| **Frequency, 25%-masked** (specialty) | **+2.1** (`3e-6`) | **+1.5** (`6e-4`) | +0.5 (`0.13`) | −0.5 (`0.77`) |
| **Relation** (specialty paradigms) | +0.2 (`0.34`) | **+1.3** (`0.007`) | +0.3 (`0.35`) | +0.8 (`0.30`) |
| **Relation, 25%-masked** (specialty) | +0.1 (`0.29`) | **+1.8** (`0.016`) | **+0.6** (`0.040`) | **+1.0** (`0.032`) |
| **All views, matched paradigms** | **+4.6** (`1e-30`) | **+3.9** (`3e-15`) | **+3.0** (`6e-18`) | **+4.0** (`1e-16`) |
| **Five-view OpView, SEED-VIG `r`** | **+0.04** (`0.008`) | **+0.04** (`0.046`) | **+0.03** (`0.022`) | +0.07 (`0.089`) |

Key highlights (Tables 2, 23, 24 & Appendix H):
- **Against 12 released foundation models (13 encoders):** OpView leads or ties the best released encoder on **11/13** datasets without alignment and **11/12** with alignment, significantly outperforming **13/13** encoders on clinical TUAB (**82.3%** BAC) and **5/5** applicable encoders on Sleep-EDFx, while beating **12/13** on Things-EEG2 and **13/13** aligned encoders on SEED-VIG.
- **Scarce-label & five-view fine-tuning:** Under within-subject and 10%-subject cross-subject fine-tuning, pretraining gains **+10.1 to +14.4** points over random initialization (`p <= 7e-9`), and five-view `R-cal` fine-tuning provides up to **+19.3** points over single-branch fine-tuning.
- **External validation:** Consistent target-paradigm pretraining gains replicate across **8 external datasets** outside EEG-FM-Compass (Lee2019 MI/ERP/SSVEP, FACED, Siena seizure, Hinss workload, ds004148, and unseen ADFTD dementia).

## Limitations

- Every view requires its own pretraining objective tailored to its operator space.
- Five parallel branches yield higher inference latency than compact single-branch encoders (`2.20` ms/window at batch 32 on an RTX 5090, below ST-EEGFormer at `3.49` ms).
- Pretraining amplifies inter-subject differences; cross-subject transfer benefits substantially from per-subject alignment.
- Pretraining corpora consist of public research EEG datasets; demographic and hardware coverage reflects those public sources.

## License

MIT (`LICENSE`). Pretraining datasets retain their original licenses.

## Citation

```bibtex
@inproceedings{li2027opview,
  title     = {Learning EEG Structure in Its Native Coordinates: Operator-Preconditioned Multi-View Pretraining},
  author    = {Li, Honglin and Li, Ang and Liu, Haifeng and Ran, Longjie and Wang, Zhenyu and Hu, Honglin},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

Exported from checkpoint set `{{checkpoint_set}}` with code commit `{{code_commit}}`.
