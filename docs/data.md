# Data

Everything the encoders are trained on and evaluated with is rebuilt from public raw
recordings by the code in `opview/data/`. This page documents the pretraining corpus, expected raw directory layout, and store/cell builders.

## Pretraining corpus

`opview/data/corpora/pretraining.json` lists 55 continuous stores and 6 signal banks and, per
view, a share of training signal time for every source the view reads. All 13 EEG-FM-Compass evaluation datasets are strictly excluded from the pretraining corpus:

| Compass dataset | Corpus sources removed |
|---|---|
| BNCI2014-001 (2a) | none (`bciciv2a` was never in the full corpus) |
| BNCI2014-004 (2b) | bank `bnci2014_004` |
| BNCI2014-008, BNCI2014-009, BNCI2015-001 | stores `bnci2014_008`, `bnci2014_009`, `bnci2015_001` |
| CHB-MIT | bank `chbmit` (7 montage groups) |
| Nakanishi2015 ("Dial") | store `nakanishi2015` |
| SEED | store `seed` |
| Sleep-EDF | banks `sleep_edfx_cassette`, `sleep_edfx_telemetry` |
| EEGMat, SEED-VIG, Things-EEG2, TUAB | none (not in the corpus) |

`seed-v` (SEED-V) and `seed_iv` (SEED-IV) are other datasets than SEED and SEED-VIG, `ds003825`
is THINGS-EEG (Grootswagers et al. 2022, 50 people) rather than Things-EEG2, `siena` and
`hmc-sleep` are not TUAB or Sleep-EDF; they stay.

Per-view training signal shares are normalized over the 61 included sources (sources without a view-specific weight fall back to their Waveform share; Frequency: the six banks, `hinss2021_workload_epochs`,
`liu2020_beta`, `wang2016`, 6.8 % in total; Relation: `dicis_eegfmmi`, `mi_bmpi`,
`hinss2021_workload_epochs`, `hmc-sleep`, 4.7 %). Relation and Projective cannot read the
coordinate-free bank `dong2023`, and Projective not the four mastoid-referenced derivations of
`hmc-sleep`. At training time a source's share is split between its buckets in proportion to
their training hours. Shares in percent:

| Source | W | D | F | R | P |
|---|---|---|---|---|---|
| bnci2015_013 | 0.88 | 1.10 | 0.36 | 0.37 | 0.78 |
| cattan2019_phmd | 0.30 | 0.20 | 0.17 | 0.26 | 0.26 |
| cho2017 | 2.31 | 2.30 | 0.40 | 3.22 | 2.94 |
| dicis_eegfmmi (bank) | 0.33 | 0.33 | 0.31 | 0.31 | 0.30 |
| dong2023 (bank) | 1.28 | 0.64 | 1.19 | – | – |
| ds001787 | 0.96 | 0.64 | 0.54 | 0.84 | 0.84 |
| ds002680 | 1.68 | 2.09 | 0.69 | 0.71 | 1.48 |
| ds002721 | 0.93 | 0.62 | 0.53 | 0.82 | 0.82 |
| ds002778 | 0.20 | 0.20 | 0.47 | 0.48 | 0.50 |
| ds003004 | 1.30 | 0.86 | 0.73 | 1.14 | 1.15 |
| ds003690 | 2.51 | 3.13 | 1.03 | 1.07 | 2.22 |
| ds003775 | 2.35 | 2.34 | 1.30 | 3.33 | 4.15 |
| ds003810 (bank) | 0.58 | 0.58 | 0.54 | 0.80 | 0.54 |
| ds003825 | 2.38 | 2.96 | 0.97 | 1.01 | 2.10 |
| ds003846 | 1.71 | 2.13 | 0.70 | 0.73 | 1.51 |
| ds003969 | 1.49 | 0.99 | 0.84 | 1.32 | 1.32 |
| ds004148 | 5.29 | 4.86 | 2.93 | 6.82 | 8.24 |
| ds004262 | 0.53 | 0.35 | 0.30 | 0.47 | 0.47 |
| ds004279 | 1.36 | 0.91 | 0.77 | 1.20 | 1.20 |
| ds004315 | 0.83 | 0.55 | 0.47 | 0.73 | 0.73 |
| ds004572 | 1.33 | 0.88 | 0.75 | 1.17 | 1.18 |
| ds004902 | 3.08 | 3.07 | 1.70 | 4.36 | 5.44 |
| ds005095 | 0.76 | 0.51 | 0.43 | 0.67 | 0.67 |
| ds005342 | 1.57 | 1.57 | 1.58 | 2.16 | 1.45 |
| ds005620 | 0.37 | 0.37 | 0.88 | 0.91 | 0.94 |
| eegmmidb | 2.61 | 2.59 | 2.22 | 3.62 | 3.15 |
| epflp300 | 0.65 | 0.80 | 0.26 | 0.27 | 0.57 |
| erpcore_flanker | 1.09 | 1.35 | 0.44 | 0.46 | 0.96 |
| erpcore_mmn | 0.95 | 1.18 | 0.39 | 0.40 | 0.84 |
| erpcore_n170 | 0.93 | 1.16 | 0.38 | 0.40 | 0.82 |
| erpcore_n2pc | 0.95 | 1.19 | 0.39 | 0.41 | 0.84 |
| erpcore_n400 | 0.82 | 1.02 | 0.33 | 0.35 | 0.72 |
| erpcore_p3 | 0.77 | 0.96 | 0.31 | 0.33 | 0.68 |
| faced | 2.30 | 1.53 | 1.30 | 2.03 | 2.03 |
| hinss2021_rsraw | 0.66 | 0.65 | 0.36 | 0.93 | 1.16 |
| hinss2021_workload_epochs | 0.63 | 0.42 | 0.59 | 0.60 | 0.56 |
| hmc-sleep | 3.57 | 3.55 | 9.66 | 3.40 | – |
| lee2019-erp | 2.80 | 3.48 | 1.14 | 1.19 | 2.47 |
| lee2019-mi | 2.65 | 2.64 | 2.67 | 3.64 | 2.44 |
| lee2019-ssvep | 3.21 | 1.60 | 13.78 | 3.09 | 1.59 |
| lee2021mobile | 2.81 | 2.60 | 5.84 | 1.85 | 2.01 |
| liu2020_beta | 1.23 | 0.61 | 1.14 | 1.06 | 0.61 |
| mamem1 | 0.83 | 0.41 | 3.57 | 0.80 | 0.41 |
| mamem2 | 0.79 | 0.39 | 3.40 | 0.76 | 0.39 |
| mamem3 (bank) | 0.76 | 0.38 | 0.71 | 0.73 | 0.38 |
| mi_bmpi (bank) | 0.37 | 0.37 | 0.34 | 0.35 | 0.34 |
| milimb_eeg (bank) | 0.78 | 0.78 | 0.73 | 1.07 | 0.72 |
| nm000136 | 1.23 | 1.54 | 0.50 | 0.52 | 1.09 |
| nm000227 | 0.74 | 0.74 | 0.74 | 1.02 | 0.68 |
| nm000265 | 1.04 | 1.04 | 1.05 | 1.43 | 0.96 |
| nm000310 | 0.71 | 0.35 | 3.04 | 0.68 | 0.35 |
| physiomotion_artifact_ds006386 | 5.76 | 5.74 | 3.18 | 8.15 | 10.17 |
| regait_start | 1.44 | 1.64 | 0.96 | 1.20 | 1.30 |
| regait_stop | 1.38 | 1.57 | 0.92 | 1.15 | 1.24 |
| schirrmeister2017 | 1.47 | 1.47 | 1.48 | 2.03 | 1.36 |
| seed-v | 1.24 | 0.83 | 0.70 | 1.10 | 1.10 |
| seed_iv | 1.22 | 0.81 | 0.69 | 1.07 | 1.07 |
| siena | 1.47 | 1.46 | 3.49 | 3.63 | 3.77 |
| stieger2021 | 6.59 | 6.57 | 6.64 | 9.06 | 6.09 |
| thielen2021 | 5.91 | 11.78 | 4.83 | 5.02 | 5.22 |
| wang2016 | 1.34 | 0.67 | 1.25 | 1.29 | 0.66 |

Each store holds the pretrain and dev subjects of its dataset; test subjects never enter a
store. Pretrain subjects train, dev subjects are held out.

## Raw data

`--raw-root` is a `datasets/raw` tree laid out as the sources publish it:

| Under `<raw>` | Contents |
|---|---|
| `moabb/MNE-<name>-data/...` | MOABB/MNE download cache, unchanged: BNCI, ERP CORE (`MNE-erpcore<task>2021-data`), Lee2019, Nakanishi, EPFL P300, Cho2017 (gigadb), Cattan2019-PHMD (headmounted), Lee2021-mobile, Liu2020-beta, MAMEM, Hinss2021 (neuroergonomics2021), Thielen2021, Schirrmeister2017 |
| `openneuro/dsXXXXXX`, `openneuro_reve_exact/dsXXXXXX`, `nemar/nmXXXXXX` | OpenNeuro and NEMAR BIDS datasets |
| `physionet/chbmit/1.0.0`, `physionet/eegmat/1.0.0`, `physionet/sleep-edfx/1.0.0`, `physionet_eegmmidb`, `siena-scalp-eeg`, `hmc-sleep-staging` | PhysioNet releases |
| `tuh/tuab/v3.0.1/edf` | TUH Abnormal EEG Corpus (TUAB v3.0.1) |
| `affective/SEED_extracted`, `affective/SEED-V_extracted`, `affective/seed_iv`, `affective/SEED-VIG`, `affective/FACED` | SEED, SEED-IV, SEED-V, SEED-VIG (`Raw_Data/`, `perclos_labels/`), and FACED (`Data/`) |
| `things_eeg2/features/nice_release`, `things_eeg2/Preprocessed_data_1000Hz` | Things-EEG2 CLIP image features (`clip_feature_maps_training.npy`) and the 1000 Hz 63-channel preprocessed tree Compass reads (not published; see below) |
| `thu_benchmark/raw`, `regait/ReGAIT_ErrP`, `stieger2021`, `mi_bmpi` | Wang2016 (`S1.mat..S35.mat`), ReGAIT start/stop publisher ZIPs, Stieger2021, and MI-BMPI (optional intact `mi_bmpi/recovered/D03_s1.set`) |

The family modules in `opview/data/builders/` name the exact files each source reads.
A builder raises if the recordings it finds do not cover the cohort in the shipped split.

## Pretraining stores

```
python scripts/build_store.py lee2019-mi --raw-root <raw> --store-root <stores> [--cache <scan-cache>]
```

This builds one source into the path the corpus file names, for example
`<stores>/shards_nonbids/lee2019-mi`, using `opview/data/corpora/splits/<dataset_id>.json`.
It also writes `<store>.report.json` with counts, the split hash and the library versions.
`opview.data.builders.FAMILIES` lists all supported dataset builders. The QC overlays are written
afterwards by `opview.data.quality` (see `docs/reproduce.md`).

A store is a directory of plain arrays read by `opview.data.store.Store`:

- `x.npy` float32 `[grains, channels, grain·256]` in µV at 256 Hz. Grains are 4 s, except
  1 s in MAMEM I/II and the trial stores Cho2017, Liu2020-beta, Wang2016 and Nakanishi2015,
  and 2 s in the Hinss2021 workload epochs (also a trial store).
- `subject_codes.npy`, `recording_codes.npy`, `source_start_sample.npy`.
- `channel_coordinates.npy` with `channels.json`, `subjects.json`, `recordings.json` and
  `manifest.json` (per-file sha256).

Each recording goes through the following steps at its source rate, in float64
(`opview/data/preprocess.py`):

1. A 4th-order Butterworth band-pass, 0.1–75 Hz, applied zero-phase.
2. Zero-phase notches at 50 and 60 Hz (Q 30).
3. An amplitude gate: the median |x| must lie in [0.5, 200] µV.
4. Polyphase resampling to 256 Hz with a fixed Kaiser FIR, cast once to float32.

The signal banks (`builders/banks/`) hold fixed-length rows instead of continuous
recordings: CHB-MIT, Sleep-EDFx, BNCI2014-004, MI-BMPI, Dong2023, MILimb, MAMEM3, ds003810
and DICIS. Each bank keeps the filter of its original builder, and its report names it. For
example, Sleep-EDFx (100 Hz) is band-passed 0.1–45 Hz with no notch, while MI-BMPI and MILimb
keep only the publisher's filtering.

`valid_samples.npy` and `channel_valid.npy` are always full. They are kept, together with
the manifest key names (`window_count`, `sample_count`, `window_seconds`), for schema compatibility across continuous stores.

### Subject splits

`opview/data/corpora/splits/` holds the 61 split files of the pretraining sources. Each file sorts the study's
cohort and permutes it with a seed derived from `sha256("opview-pretraining-subject-split-v1|<study>|...")`.
The first 15 % of the permuted cohort becomes test, the next 15 % dev, and the rest pretrain.
Datasets of one study share one draw: the three Lee2019 sets, the four Eye-BCI `nm*` sets,
the six ERP CORE tasks, the two Hinss2021 sets, MAMEM 1–3 and the two ReGAIT sets.
`opview.data.splits.resplit(split)` regenerates a file from its own fields.

## Coordinates

`opview/data/geometry.py` is the only source of electrode positions. Every position a model
reads, in training and evaluation, is an electrode direction times 0.085 m:

- Template stores keep `standard_1005` unit vectors; pretraining multiplies them by 0.085 m
  (`to_head_085`).
- ds003004 and ds005095 keep the median of their recordings' measured directions (EEGLAB
  header, `electrodes.tsv`); the ERP CORE stores keep each file's measured head-frame metres,
  which lie at radius 0.085 m.
- MAMEM I/II stores recorded GSN-HydroCel-256 directions taken in MNE's fiducial head frame,
  a median 19.7° (at most 31.2°) from the template's own frame. Training reads them as the
  template's own-frame directions (`gsn_hydrocel_256_unit`, through `Store.coordinates`).
- The signal banks recorded template metres in other frames: MAMEM III, DICIS and ds003810 the
  fiducial head frame (Cz at radius 0.143 m, directions a median 26° and up to 33° off),
  MI-BMPI and MILimb unscaled `standard_1005` positions (radius 0.083–0.110 m). Training reads
  every bank with coordinates as `standard_1005_085` of its channel names
  (`banks.bank_coordinates`; T3–T6 resolve to the T7/T8/P7/P8 positions); `dong2023` stays
  coordinate-free.
- The stores and banks on disk are unchanged; these charts replace the recorded ones when they
  are read, so batches and the spherical-spline repair of bad channels both use them. The QC
  overlays do not depend on coordinate values.
- Nine standard Compass datasets, plus SEED-VIG, TUAB and Things-EEG2, use standard_1005 at 0.085 m
  (`standard_1005_085`; EEGMat's cache stores that chart; TUAB's old names T3–T6 and the ear
  electrodes A1/A2 are in the template).
- SEED uses the publisher's `channel_62_pos.locs` (`seed_publisher_chart`), a median 5.9° from
  `standard_1005`.
- CHB-MIT and Sleep-EDF (Fpz-Cz, Pz-Oz) use the midpoints of each bipolar pair (`bipolar_midpoint_085`).

`standard_1005_085` raises on the SEED, CHB-MIT and Sleep-EDF names, so these charts are only
ever used when they are asked for by name.

## Evaluation cells

```
python scripts/build_cells.py all --raw-root <raw> --caches data/caches
python scripts/build_cells.py chbmit --raw-root <raw> --caches data/caches --chbmit-build aligned
python scripts/build_cells.py chbmit --raw-root <raw> --caches data/caches --chbmit-build corrected
```

`all` builds the 13 datasets in `compass_datasets.DATASETS`; the last one, Things-EEG2, needs
the preprocessed tree described below.

Raw data first becomes a cache: the format the original evaluation read. Whoever needs a cell
(`build_cells.py` once, as a check; `extract_features.py`; `fit_relation_tables.py`) loads it from
its cache as a 256 Hz `Cell` in memory (`opview/data/compass_datasets.py`); no cell file is
written:

| Dataset | Cache from | Cell |
|---|---|---|
| BNCI2014-001 (2a) | EEG-FM-Benchmark generator (`third_party/compass`) | event + [2, 6) s, resampled 250→256 Hz |
| BNCI2014-004 (2b) | MOABB imagery epochs, session `3test` | first 4 s of the imagery interval, 250→256 Hz |
| BNCI2015-001 | EEG-FM-Benchmark generator | [0, 5) s, polyphase 512→256 Hz |
| BNCI2014-008 | EEG-FM-Benchmark generator | first 256 samples |
| BNCI2014-009 | generator with [-0.2, 0.8) s epochs | as cached |
| Nakanishi2015 | MOABB SSVEP epochs [0.15, 4.15) s | as cached |
| EEGMat | EEG-FM-Benchmark reader (last 60 s rest, first 60 s arithmetic, 4 s windows) | polyphase 500→256 Hz |
| SEED | EEG-FM-Benchmark generator, session 1 | as cached, with `usage` folds |
| CHB-MIT | EEG-FM-Benchmark generator | as cached, with `usage` folds |
| SEED-VIG | Compass generator, re-implemented (`seed_vig_data`): 23 recordings × 885 windows of 8 s at 200 Hz, PERCLOS | polyphase 200→256 Hz (2048 samples); `y` is PERCLOS |
| Sleep-EDF (cassette) | Compass generator, re-implemented (`sleepedf_data`): 153 nights, 30 s epochs at 100 Hz, volts | ×1e6, polyphase 100→256 Hz (7680) |
| TUAB | Compass generator, re-implemented (`tuab_data`): first 3 min of each recording, 10 s at 250 Hz, µV | polyphase 250→256 Hz (2560) |
| Things-EEG2 | Compass generator, re-implemented (`things_eeg2_data`): repetition mean per training image, 1000 Hz | whole seconds, polyphase 1000→256 Hz; `image_features` per row |

The SEED-VIG, Sleep-EDF, TUAB, and Things-EEG2 caches are built by functions matching the EEG-FM-Compass generators; rows follow sorted file names.
Each cell records the Compass task, metric and cross-subject split in `meta`
(`PROTOCOLS`):

| Dataset | Task | Metric | Split |
|---|---|---|---|
| nine core Compass datasets | classification | balanced accuracy | LOSO (SEED, CHB-MIT with `usage`) |
| Sleep-EDF, TUAB | classification | balanced accuracy | 10 subject folds |
| SEED-VIG | regression of PERCLOS | RMSE | LOSO |
| Things-EEG2 | EEG-to-image matching against CLIP features | 2-way accuracy (`v2_top1`) | LOSO |

Compass pools TUAB's train and eval partitions and ignores the official split; none of the
four has a `usage` column. Its within-subject protocol uses 10 % of each subject for Sleep-EDF
and SEED-VIG, 3 of 10 images per class for Things-EEG2, and none for TUAB.

Things-EEG2: Compass reads a 63-channel, 1000 Hz preprocessed tree
(`sub-XX/preprocessed_eeg_training.npy` with `preprocessed_eeg_data` of shape images ×
repetitions × channels × time) that is not published, so no tree built from the public raw
recordings is known to equal it. `build_cells.py things_eeg2` reads such a tree from
`<raw>/things_eeg2/Preprocessed_data_1000Hz`; the cell inherits its units.

Neither MOABB cell (Nakanishi2015, BNCI2014-004) is notched: the original builder applied a
notch only to line frequencies below 45 Hz.

CHB-MIT has three builds (`compass_datasets.CHBMIT_BUILDS`):

- `paper`: the unmodified Compass generator's 27,436 windows. Compass publishes 29,840 windows; the public generator falls
  short because it reads seizure seconds with `line.split(': ')[1].split(' ')[0]`. On the 20
  PhysioNet 1.0.0 summary lines with two or three spaces after `Time:` (19 in chb12, 1 in chb20)
  that fails, the error is swallowed and the following lines are paired out of order: 23 annotated
  seizures are lost and three inter-seizure intervals (831 windows) are labelled ictal.
- `aligned` (`chbmit_aligned.npz`): the same generator with only that parsing fixed (seizure-time
  lines read with one space after the colon), 29,841 windows (27,150 control, 2,691 ictal; usage
  3,806 train / 26,035 test). It differs from `paper` only in chb12 and chb20; its seizure times
  equal PhysioNet's `.seizures` annotations. Compass's 29,840 is one window fewer; the public
  material does not say why. It keeps the generator's zero-filled rows (chb12_27/28/29),
  incomplete windows and controls that overlap seizures.
- `corrected` (`opview/data/chbmit_corrected.py`): 29,410 windows. It fixes seizure pairing,
  missing bipolar rows, incomplete windows and controls that overlap seizures. Relative to
  `aligned` it drops 40 control windows without complete samples and 391 controls that overlap a
  seizure. It was not used for any paper number.

`extract_features.py` and `build_cells.py` read the `aligned` build (29,841 windows) by default; `--chbmit-build paper` selects the unmodified 27,436-window generator and `corrected` selects the 29,410-window build. `cell.json` records which (`build`). `compass_datasets.load`
keeps `paper` as its own default.

`compass_datasets.load(name)` reads `$OPVIEW_CACHE_ROOT/<CACHE_FILES[name]>` (default
`data/caches`). It returns a `Cell` that unpacks as `x, y, subjects, xyz, usage, meta`, where
`meta` holds `name`, `channel_names`, `class_names`, `task`, `metric` and `split_method`;
Things-EEG2 cells also carry `image_features`. Sleep-EDF and TUAB caches are about 20 GB of
float64 each and their cells 25 GB and 11 GB of float32, so build them on a machine with
at least 64 GB of memory.

### Evaluation reference

Every model, frozen or fine-tuned, reads a cell under one fixed evaluation reference rule, applied after
`load` by `compass_datasets.referenced(cell, rule)`; the eval config's `reference` table names the rule per dataset
and, where needed, per view ([configs/eval/README.md](../configs/eval/README.md)):

| Recording | Datasets | Rule |
|---|---|---|
| CMS/DRL reference (BioSemi) | Nakanishi2015 | `car_rescaled` (k 2.4914) for waveform, dynamics, frequency; `recorded` for relation, projective |
| monopolar motor imagery | BNCI2014-001 (2a), BNCI2015-001 | `car_rescaled` (k 2.4294, 2.2338) for waveform, dynamics, frequency; `recorded` for relation, projective |
| everything else | the other ten | `recorded`: as loaded |

`car` is every window minus its channel mean at every sample (float32, as Compass's
`Preprocessor.common_average_reference`). `car_rescaled` multiplies that by one constant k per cell, k = median window
RMS as loaded / median window RMS after CAR (float64, every window, no labels), so every average-referenced cell keeps
its recorded amplitude: the views read absolute scale (Dynamics' input level, Frequency's log power, Relation's
log-scale, Projective's log chart RMS and its 2 µV field-power floor), and plain CAR leaves these cells 2.2-2.5 times
quieter than the recordings, and further from the pretraining corpus's operator statistics than the rescaled cell.
Relation and Projective average-reference inside their operators, so for them `recorded` and `car` are the same input;
they read these cells as recorded, as in pretraining, and the table names that per view. The rescale is for the views
that see the reference (waveform, which normalises each window, dynamics and frequency) and for Dynamics fine-tuning.
Giving relation and projective the rescale as well changed the five-view fusion by −0.10 points over the 30 held-out
subjects of the three datasets (p 0.47), so it waits for a version pretrained on that input. `car` stays available
for records. The rule, k and the
referenced cell's `cell_sha256` are part of every feature sidecar and fine-tuning identity; `cell.json` and its
`cell_sha256` describe the cell as loaded.

## External evaluation cells

The external panel reads four labelled datasets outside EEG-FM-Compass (`opview/data/dev_cells.py`):

| Task | Raw (under `<raw>`) | Rows | Window | Classes |
|---|---|---|---|---|
| `lee2019_mi` | `moabb/MNE-lee2019-mi-data/.../sess0{1,2}_subjNN_EEG_MI.mat` | 54 subjects × 2 sessions × 200 trials (offline and online runs) = 21,600 | [0, 4) s from the cue, 62 channels | right, left |
| `lee2019_erp` | `moabb/MNE-lee2019-erp-data/...` | 400 of each subject's 8,280 flashes, each class in proportion, evenly spaced in recording order = 21,600 | [0, 1) s from the flash | target, nontarget |
| `lee2019_ssvep` | `moabb/MNE-lee2019-ssvep-data/...` | 21,600 | [0, 4) s from the cue | up, left, right, down (12, 8.57, 6.67, 5.45 Hz) |
| `faced` | `affective/FACED/Data/subNNN/{data,evt}.bdf` | 123 subjects × 28 clips × 8 windows = 27,552 | 4 s, 30 scalp channels | negative, neutral, positive |

Each recording goes through the store contract (0.1–75 Hz, 50/60 Hz notches, amplitude gate,
polyphase to 256 Hz) before it is cut, so the cells carry the input distribution of pretraining.
Lee2019 windows start at the publisher's event sample `t` (1000 Hz; every publisher epoch `smt` is
checked to start there); MOABB is not used. FACED clips run from trigger 101 to trigger 102 after a
video trigger 1–28 (Task_event.xlsx); every subject has the 28 videos once, each as long as
Stimuli_info.xlsx says (video 22 lasts 83 s for subjects 36–60, as its note says); the label is the
video's valence. A clip is cut into consecutive 4 s windows from its start and 8 of them (the
shortest clip, video 23 at 34 s, holds 8) are kept, evenly spaced. ERP and FACED are thinned so that
every task holds about 20,000 rows: all 447,120 ERP flashes would be a 28 GB cell and 58 GB of
features per arm and view.

```
python scripts/build_dev_cells.py all --raw-root <raw> --caches <dev caches> --workers 3
python scripts/check_dev_cells.py --caches <dev caches>
```

