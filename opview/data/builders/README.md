# opview/data/builders

Raw recordings → continuous stores. `build(dataset_id, raw_root, split, destination, cache_root=None)`
dispatches through `FAMILIES` (70 dataset ids) to one family module, which writes
`destination/<dataset_id>/` (the store format of `opview.data.store`) and returns a report that
`write_report` saves as `destination/<dataset_id>.report.json`. `scripts/build_store.py` calls it with
the shipped split and the parent folder named in `corpora/pretraining.json`. Raw locations are in
[docs/data.md](../../../docs/data.md#raw-data). Nine ids have a builder but no shipped split (the
evaluation sources `seed`, `bnci2014_008`, `bnci2014_009`, `bnci2015_001`, `nakanishi2015`, and the banks
`chbmit`, `sleep_edfx_cassette`, `sleep_edfx_telemetry`, `bnci2014_004`); `build_store.py` needs `--split` for them.

## Subdirectories

| Directory | One line |
|---|---|
| `banks/` | the ten signal banks: fixed-length records in `manifest.json` + `.npy`, read as crops |

## Files

| File | What it does (one line) |
|---|---|
| `__init__.py` | `FAMILIES` and `build` |
| `common.py` | the generic scan → montage → split → filter/resample → `write_store` path every family except ERP CORE uses |
| `bids_readers.py` | BIDS scan and load (EDF, BDF, EEGLAB, BrainVision): scalp channels, splice cuts, electrode tables |
| `openneuro_bids.py` | the 25 BIDS datasets (OpenNeuro, NEMAR, Lee2021-mobile, PhysioMotion): per-dataset exclusions and coordinate route |
| `erpcore.py` | the six ERP CORE tasks, read straight from the FDT files, coordinates in metres |
| `edf_cnt_lee_stieger.py` | EDF (EEGMMIDB, Schirrmeister2017, Siena, HMC), Neuroscan CNT (SEED, SEED-V), Lee2019 MAT, Stieger2021 MAT |
| `moabb_bnci.py` | MOABB-cached publisher files: BNCI 2014-008/009, 2015-001/013, EPFL P300, Cattan2019, Hinss2021 RSraw, Thielen2021 |
| `trial_stores.py` | trial-released corpora (Nakanishi, Wang2016, BETA, Cho2017, Hinss2021 workload): each trial one recording |
| `faced.py` | FACED BDF files with per-file unit resolution |
| `seediv.py` | SEED-IV video segments |
| `regait.py` | ReGAIT start/stop gait runs read from the publisher ZIPs |
| `mamem.py` | MAMEM I/II, EGI 256 channels on the GSN-HydroCel-256 template |

## common.py
- `SourceRecording` describes one recording without loading it (id, subject, session, run, path, `member`
  inside the file, source rate and sample count, channel names, reference, `channel_identity_source`).
  `Corpus(dataset_id, roots, scan, load, reference)`: `recordings()` sorts the scan by `recording_id` and
  refuses an empty scan or duplicate ids; `load(path, member)` returns float64 µV `[C, T]` at the source rate.
- `split_subjects`: the scanned subject set must equal `split["subjects"]`; only `split["train"]` (pretrain +
  dev) is kept, so test subjects are never decoded.
- `match_montage(names, positions)`: canonical names (`geometry.normalize_channel`) with a position, first
  occurrence wins; at least 4; no two at the same unit position (6 decimals).
- `build_store(corpus, destination, split, *, grain_seconds=4, montage=template_montage, exclude=())`:
  1. channels = sorted intersection of every kept recording's matched names (so store order is alphabetical);
  2. `coordinate_source` = the alphabetically first `channel_identity_source` that is not `channel_names`, else
     the montage route; only `standard_1005` takes the template unit vectors (identical across recordings
     required), anything else takes `unit_sphere(median of the per-recording unit vectors)`;
  3. recordings below 150 Hz are skipped (more than 20 % skipped raises); grains per recording =
     `min(T // span, ceil(T·up/down) // (256·grain))`, zero-grain recordings are skipped and
     `source_sample_count` is truncated to whole grains;
  4. `RecordingRenderer` loads one recording at a time in store order, picks the matched rows, checks the
     sample count, runs `preprocess_recording`, `check_amplitude` (a failure aborts the build) and
     `resample_recording`, then slices `[target_start(start), +256·grain)`;
  5. writes to `<destination>.partial`, renamed on success. The report adds `build_fields` (filter constants,
     split sha256, cohort counts, library versions) and the median |x| range.
- `Corpus.reference` is recorded when a recording's own reference is empty or `"unknown"` (what scans
  fill in when the file names none; e.g. hmc-sleep's EDF headers, whose corpus names the mastoid references).
- `ScanCache`: per-file scan results in JSON, valid while size and `mtime_ns` are unchanged.
  `identifier(text)`: every character outside `[A-Za-z0-9._-]` becomes `-`.

## bids_readers.py
- `eeg_files(root)`: `sub-*/**/eeg/*_eeg.{edf,bdf,set,vhdr}`, never under `derivatives`. `sidecar(path, suffix)`
  walks up to four parent folders for the nearest matching BIDS sidecar.
- `scalp_channels(path, raw)` → `(names, header channels, route)`: `channels.tsv` rows of type EEG not marked bad
  (ds003690 also drops the author list in its `eeg.json`), route `channels_tsv_names`; without a usable table the
  header's EEG typing (`file_header_types`); a table that names Biosemi `A1, B1, …` headers is accepted by row
  order only when an MNE `biosemi16/32/64` layout confirms it (`channels_tsv_positional_mapping_manufacturer_verified`).
- `segments(path, raw)`: EDF+D/BDF+D refused; EEGLAB `boundary` events strictly inside the file and BrainVision
  `New Segment` markers after sample 0 cut the file; a `.fdt` whose size is not `nchan·n_times·4` bytes raises.
- `scan_bids(roots, *, exclude, nominal_rate_tolerance_ppm=0)`: one `SourceRecording` per stretch (member
  `segN` when there are several), subject/session/run from the file name entities, reference from `EEGReference`.
  With a tolerance, a header rate within that many ppm of the sidecar `SamplingFrequency` is replaced by it
  (single-stretch BrainVision only).
- `load_bids(path, member)`: the scan's channels in scan order (MNE reorder raises), ×1e6 to µV, the member's stretch.
- `electrodes_tsv`, `eeglab_chanlocs`: per-recording position tables keyed by canonical name (zero or
  non-finite rows skipped); only directions are used. `electrodes_tsv` walks up from the recording to the
  first folder with a fitting `*_electrodes.tsv`: no key-value entity of the table contradicts the
  recording's (`sub-1` never fits `sub-10`); among fitting tables the most shared entities, then the
  longest name, win.

## openneuro_bids.py
- `SOURCES[dataset_id] = Source(folder, exclude, curator, rate_tolerance_ppm, coordinates)`; `folder` is relative to
  the raw root (`openneuro/dsXXXXXX`, `nemar/nmXXXXXX`, etc.).
- `exclude`: recording ids never opened (ds003004 sub-24, five ds004902 runs with truncated `.fdt`, two ds003825
  runs, a flat ds005620 run, every `acq-tms` recording of ds005620). `curator`: subjects scanned (they are in the
  split cohort) and then dropped (ds003690 AB60, ds003825 01/06/18/23, ds005620 1037).
- Coordinates: template for 22 datasets; `electrodes_tsv` for ds004148 and ds005095, accepted only if the median
  unit-sphere chord to the 10-05 namesakes is ≤ 0.20 over ≥ 16 shared names; `eeglab_chanlocs_als` for ds003004
  (header X/Y/Z rotated ALS → RAS). ds003846 is built at 500 Hz although its headers say 499.99 Hz (100 ppm tolerance).
- 4 s grains; Lee2021-mobile's 100 Hz recordings are skipped by the 150 Hz rule.

## erpcore.py
- `erpcore_<task>` for p3, n170, mmn, n2pc, n400, flanker (the flanker run serves ERN and LRP). Reads
  `MNE-erpcore<task>2021-data/sub-XXX/eeg/sub-XXX_task-<TASK>_eeg.{fdt,json}`, `_channels.tsv`, `_electrodes.tsv`;
  the split must be the 40-person cohort `001`–`040`.
- `FdtRecording`: sample-major little-endian float32, `n_samples = file size / (4·channels)`, must equal
  `RecordingDuration · 1024`; the 30 EEG rows must be `CHANNELS` in file order; unit column → µV factor.
- Own writer: same filter, gate and resampling (1024 → 256 Hz, grain start `source_start // 4`), 4 s grains,
  channel order of the file, coordinates `erpcore_als_mm_to_ras_m` (must be identical for every participant),
  `coordinate_frame="mne-head-ras"`, `coordinate_units="m"`, reference CMS (CAR is added at training time by the QC policy).

## edf_cnt_lee_stieger.py
- EDF (`scan_edf`, `load_edf`, ×1e6): `eegmmidb` (subject = parent folder, 160 Hz), `schirrmeister2017`
  (subject = file stem before `_`, session = parent folder), `siena`, `hmc-sleep` (files listed in `RECORDS`;
  channels `F4-M1, C4-M1, O2-M1, C3-M2` become F4, C4, O2, C3 by suffix stripping). EDF+D refused.
- CNT (`seed`, `seed-v`): `read_raw_cnt(data_format="int32", recompute_n_samples=True)`, ×1e6; the 62 documented
  scalp channels must all be present; CB1/CB2 have no 10-05 position, so 60 are stored; SEED-V's
  `*_repaired.cnt` derivative is skipped by the file-name rule.
- Lee2019 MI/SSVEP/ERP: every MAT struct with a 2-D `x` (`EEG_*_train`, `EEG_*_test`) is one recording; `fs`,
  `chan` from the struct; values are taken as µV; reference "nasion".
- Stieger2021: trials of a run sorted by (run, trial) and spliced on their exact sample overlap
  (`_exact_overlap`, the longest L with `prev[:, -L:] == cur[:, :L]`); a trial shorter than 2001 samples or
  without an exact overlap starts a new segment; member `run<r>:seg<i>`; µV as stored.
- All 4 s grains.

## moabb_bnci.py
- `bnci2014_008/009`, `bnci2015_001` (evaluation sources; no shipped split): 8 ch 256 Hz / 16 ch 256 Hz ×0.1
  to µV, 3 runs per file / 13 ch 512 Hz; each publisher run is a recording.
- `bnci2015_013`: 12 files × runs, 64 ch at 512 Hz (`header.Label` minus the trailing Status).
- `epflp300`: 8 people × 4 sessions × 6 files at 2048 Hz; rows 1–32 of 34 (mastoids last), trailing all-zero
  columns trimmed; one file excluded for amplitude (`EPFL_AMPLITUDE_QUARANTINE`).
- `cattan2019_phmd`: MAT columns time, 16 EEG (µV), stimulus; a recording ends wherever the time step differs
  from 1/512 s by more than 1.01e-8 s.
- `hinss2021_rsraw`: 45 RSraw `.set` files, 500 Hz, 62 channels minus TP10. `thielen2021`: 150 GDF blocks,
  eight amplifier sockets renamed to their scalp sites (`THIELEN_SOCKETS`). All 4 s grains.

## trial_stores.py
Each published trial is one recording; grains never cross trials and the tail is dropped.
- `nakanishi2015` (evaluation source): `eeg [12 targets, 8, 1114, 15 trials]` at 256 Hz, 1 s grains.
- `wang2016`: `data [64, 1500, 40, 6]`, 250 Hz, 6 s trials; `liu2020_beta`: `data.EEG [64, T, 4, 40]`, 250 Hz,
  3 s (S1–S15) or 4 s trials; CB1/CB2 have no 10-05 position, so 62 of the 64 rows (M1/M2 included) are
  stored; 1 s grains.
- `cho2017`: 512 Hz, rows 1–64 × 1/32 to µV (empirical scale); members = each 7 s imagery/movement trial, the rest
  record, two 5 s segments of each of the five noise matrices; 1 s grains.
- `hinss2021_workload_epochs`: publisher 2 s epochs at 250 Hz (1–40 Hz, CAR) from MATB easy/med/diff of sessions
  1–2 and the session-3 test set, one 2 s grain each.

## faced.py
One `sub*/data.bdf` per person, 30 scalp channels (`T3–T6` read as `T7, T8, P7, P8`). `Recording_info.csv` gives
each file's rate and the unit MNE returns: BDF `uV` with CSV `V` → ×1e6; BDF `?V` with CSV `uV` → ×1; anything
else raises. The BDF size must match its header (truncation check). 4 s grains.

## seediv.py
`seed_iv/eeg_raw_data/{1,2,3}/*.mat`: 15 people per session, the 24 members `<name>_eeg<k>` are separate
recordings at 200 Hz; 62 rows, 60 stored (no CB1/CB2). 4 s grains.

## regait.py
`ReGAIT_ErrP/{start,stop}_gait_zenodo_*/*.zip` (one per person `Rxx`): every `Rxx_<yyyymmdd>_openloop_<n>.mat` member (not
`session_trials_*`) is a recording; first 28 rows of `data_EEG` (35 rows, 250 Hz, µV); subject `<batch>_Rxx`
(the split maps it to person `Rxx`); the release must give 211 (start) and 401 (stop) runs. 4 s grains.

## mamem.py
`mamem1`/`mamem2`: the Figshare files listed in `FILES`, each `eeg` matrix (257 rows; row 257 is the zero VREF)
one recording at 250 Hz, rows 1–256 = E1–E256. Positions: `geometry.gsn_hydrocel_256_positions` (fiducial
head frame), stored as the median unit directions. Training reads the template's own-frame directions instead
(`Store.coordinates` → `geometry.gsn_hydrocel_256_unit`). 1 s grains.
