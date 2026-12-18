# Checkpoint & Corpus Provenance (`PROVENANCE.md`)

This document records the cryptographic digests, training configurations, and zero-exposure corpus scope of the released OpView checkpoints reported in *Learning EEG Structure in Its Native Coordinates: Operator-Preconditioned Multi-View Pretraining* (ICLR 2027).

## 1. Zero-Exposure Pretraining Corpus

All released encoders were pretrained on the 61 public EEG sources specified in [`opview/data/corpora/pretraining.json`](opview/data/corpora/pretraining.json) (55 continuous stores and 6 signal banks; 2,320.7 training hours total, using only the 70% `pretrain` subject partition in [`opview/data/corpora/splits/`](opview/data/corpora/splits/)).

**Zero evaluation-benchmark exposure:** None of the 13 EEG-FM-Compass evaluation datasets (`BNCI2014001`, `BNCI2014004`, `BNCI2015001`, `BNCI2014008`, `BNCI2014009`, `Nakanishi2015`, `EEGMat`, `SEED`, `CHB-MIT`, `TUAB`, `Sleep-EDFx`, `Things-EEG2`, `SEED-VIG`) appear in the pretraining corpus.

## 2. Released Checkpoints (`30k` and `mask25_30k`)

Every view was trained independently for 30,000 AdamW steps of 32 windows (`lr=4e-4`, `weight_decay=0.05`, 1,500-step linear warmup, cosine decay to zero, gradient clip `1.0`, `bf16` autocast). Machine-readable checksum manifests are stored in [`weights/MANIFEST.tsv`](weights/MANIFEST.tsv) and [`weights/calibration/MANIFEST.tsv`](weights/calibration/MANIFEST.tsv) and verified by `scripts/export_hf.py`.

### Primary Five-View Set (`30k`)

| View | Config | Objective | Steps | Full Params | Bytes | SHA-256 |
|---|---|---|---:|---:|---:|---|
| Waveform | `configs/pretrain/waveform.json` | 25% masked 250 ms atoms, whitened spectral loss | 30,000 | 4,428,519 | 17,775,407 | `92d8126eca83eb06cc419ca87eb6f996df8ddc6d4238054cf83970f191f40892` |
| Dynamics | `configs/pretrain/dynamics.json` | Causal future-change prediction (62.5/125/250 ms) | 30,000 | 4,359,792 | 17,565,523 | `28fd40bb14d4effa766aeb11c210ce96673edad0191caa22fbeb243027cc9ee4` |
| Frequency | `configs/pretrain/frequency.json` | Log-power autoencoder (0% mask) | 30,000 | 3,739,789 | 15,053,787 | `0e819c25371e866aafd0e8f89ea29ed08c1eb639c65bcc70353491cdda11caac` |
| Relation | `configs/pretrain/relation.json` | Cross-spectral graph autoencoder (0% mask) | 30,000 | 5,015,494 | 20,167,845 | `186d9101ccd57ee66038781e42dfcd28f01d4820cbbcd9641df7818cbfbce00f` |
| Projective | `configs/pretrain/projective.json` | Spherical-harmonic spatial autoencoder (0% mask) | 30,000 | 4,287,126 | 17,199,947 | `1d5ba346e2ec2f3d9f3350c83d1d3013299bd6303df21c18d337a214a6dc78e5` |

*Total full-checkpoint parameters:* **21,830,720** (21.83 M) · *Inference-time feature-extractor parameters (excluding pretraining-only heads):* **19.3 M**.

### 25%-Masked Variant Set (`mask25_30k`)

| View | Config | Objective | Steps | Bytes | SHA-256 |
|---|---|---|---:|---:|---|
| Frequency | `configs/pretrain_mae/frequency.json` | 25% masked `channel_1hz` reconstruction | 30,000 | 15,053,851 | `26213ea754cfc1a88c2a5223a6198ceb05196011a7b603f8df1d449d66e615f0` |
| Relation | `configs/pretrain_mae/relation.json` | 25% masked `chart_unit` reconstruction | 30,000 | 20,169,877 | `39b3762f0ab2e3df94c37d2b2a815706799ca308f7110b2073f29327910e2930` |
| Projective | `configs/pretrain_mae/projective.json` | 25% masked `point_span2` reconstruction | 30,000 | 17,200,011 | `4a4ff428a1dc65bbf80baebcbdf1c5d5b6e89af4db899d14f3bb6575f3dc9f1c` |
