# opview/data/builders/banks

Signal banks: sources kept as whole records (a file, a trial or an epoch) instead of a grain grid.
`build(dataset_id, raw_root, split, destination)` (reached through `builders.build` and
`scripts/build_store.py`) asks the family module for a `Bank` and `writer.write_bank` writes
`destination/<dataset_id>/manifest.json` plus one float32 `[C, samples]` `<recording_id>.npy` per accepted
record (µV, 256 Hz). `opview.data.quality.scan_bank` scans them in 1 s grains and
`opview.data.banks.SignalBankIndex` reads them as fixed-length crops; six of the ten banks are in the
pretraining corpus.

## Files

| File | What it does (one line) |
|---|---|
| `__init__.py` | `FAMILIES` (10 ids) and `build` |
| `writer.py` | shared filter → amplitude gate → resample → `.npy` + manifest path |
| `bnci2014004.py`, `chbmit.py`, `sleepedfx.py` | evaluation sources (BCI IV-2b, CHB-MIT, Sleep-EDFx cassette/telemetry); no shipped split, not in the corpus |
| `mi_bmpi.py`, `dong2023.py`, `milimb.py`, `mamem3.py`, `ds003810.py`, `dicis.py` | the six corpus banks |

## Per bank

| Bank | Raw (under the raw root) | One record = | Channels, coordinates | Rate | Filter before the gate | Crop in `banks.py` |
|---|---|---|---|---|---|---|
| `bnci2014_004` | `moabb/MNE-bnci-data/~bci/database/004-2014/B0{1–9}{E,T}.mat` | 1750 samples (7 s) from each trial onset of each run; trials must not overlap | 3 bipolar (`bipolar_C3/Cz/C4`), none | 250 | standard | not opened |
| `chbmit` | `physionet/chbmit/1.0.0`, the 686 `RECORDS` | a whole EDF | each record's own rows, the meaning of each row (bipolar, referenced, unresolved `01`) stored per record; no `channel_names`; none | 256 | standard | not opened |
| `sleep_edfx_cassette`, `_telemetry` | `physionet/sleep-edfx/1.0.0/sleep-{cassette,telemetry}`, 153 / 44 PSG files | a whole night | `EEG Fpz-Cz`, `EEG Pz-Oz`, none | 100 | Butterworth-4 0.1–45 Hz, no notch | not opened |
| `mi_bmpi` | `mi_bmpi/D0{1–8}_s{1,2}.set` (HDF5; optional intact copy at `mi_bmpi/recovered/D03_s1.set`) | one 3.5 s epoch, 448 samples, [−1, 2.5) s around MI onset | 13 central, `standard_1005_raw` metres | 128 | none (publisher 1–45 Hz FIR + CAR) | 3 s, every sample |
| `dong2023` | `dong2023_zenodo_18847318/S1–S59.mat`, `eegdata [8, 1250, 40, 4]` | one 5 s trial (target, block) | 8 occipital, none (rows 4/5 are PO5/PO6 or PO7/PO8 depending on the document) | 250 | standard | 5 s (one per record) |
| `milimb_eeg` | `milimb_eeg/x8psbz3f6x-2.zip`, 7440 CSVs | one 4 s CSV, 500 samples | 16 (column 5 is FC6), `standard_1005_raw` metres | 125 | none (publisher 5–50 Hz + 60 Hz notch) | 4 s (one per record) |
| `mamem3` | `moabb/MNE-mamem3-data/<figshare id>`, 121 files `U0ss{a–e}{i,ii}`, `U0ssx` | a whole file (session halves not joined) | 14 Emotiv (+ Status dropped), `template_head_frame(·, "standard_1020")` metres | 128 | Butterworth-4 0.1–60 Hz, notches 50/60 Hz Q30 | 32 s, every 1 s |
| `ds003810` | `ds003810/sub-*/eeg/*_task-MIvsRest_run-[0-4]_eeg.edf`, 50 runs | a whole run | 15 (T3–T6 names), `template_head_frame(·, "standard_1005")` metres | 125 | Butterworth-4 0.1–45 Hz, no notch | 32 s, every 1 s |
| `dicis_eegfmmi` | `dicis_eegfmmi/2sdzh8dgvt-1/Data/subject XX/{left,right,neutral}.csv` | one of 200 trials × 384 samples (3 s) per CSV | 14 EPOC+, `template_head_frame(·, "standard_1020")` metres | 128 | per-trial channel demean, then the MAMEM III filter | 3 s (one per record) |

"Standard" is `preprocess.preprocess_recording` (0.1–75 Hz, notches 50/60 Hz). Units: CSV/MAT/EDF values are
taken as µV (ds003810's empty EDF unit fields are read as µV, as its `channels.tsv` declares; DICIS assumes gain 1);
Sleep-EDF and CHB-MIT rows must declare µV. Person ids: `chb21` is `chb01`; Sleep-EDF `SC<nn>`/`ST<nn>`;
MAMEM III `"1"`–`"11"`; MILimb `S1`–`S60`; DICIS `AB, CD, EF, GH`.

The recorded coordinates are template metres, not the 0.085 m sphere of the stores: `standard_1005_raw` has radii
0.083–0.110 m, and `template_head_frame` puts the origin between the preauricular points (Cz at radius 0.14 m,
directions a median 26° and up to 33° off). Training never reads them: `opview.data.banks.bank_coordinates`
gives every bank with coordinates `standard_1005_085` of its channel names, for batches and for the QC repair alike.

## writer.py
- `BankRecord(recording_id, subject_id, source_rate_hz, source_samples, load, fields)`; `Bank(subjects, records,
  filter, header, passband_hz, notch_hz)` where `records(keep)` yields the records of the people in `keep`.
- Filters: `standard_filter` (= `preprocess_recording`, needs > 150 Hz), `no_filter`, `bandpass(low, high, notch)`
  (Butterworth-4 SOS `sosfiltfilt`, then `iirnotch` Q30 `filtfilt`; no Nyquist check, for banks below 150 Hz).
- `resample(values, rate)`: `preprocess.resample_recording`, except 125 Hz, which runs
  `resample_poly(·, 256, 125)` with `design_locked_fir(256, 125)` (5121 taps) because `resample_ratio` caps up at 128.
- `_render`: the loaded array must be finite `[C, source_samples]`; filter; `check_amplitude` (median |x| in
  [0.5, 200] µV). A failure keeps the row with `status="amplitude_quarantine"` and no `.npy`; otherwise the
  resampled float32 array is saved and the row gets `status="accepted"`, `signal_path`, `samples` (at 256 Hz).
- `write_bank(dataset_id, bank, split, destination)`: the bank's cohort must equal `split["subjects"]`; only
  `split["train"]` people are decoded; `partition` = `pretrain` if the person is in `split["pretrain"]`, else `dev`;
  needs at least one accepted record; writes into `<destination>.partial` and renames.
- Manifest: `dataset_id`; the header (`format`: `coordinate_free_*` or `named_montage_*`, `channel_names`,
  `channel_positions_xyz`, `coordinate_frame/units`, `source_reference`, `source_rate_hz`, `preprocessing_contract`,
  `source_to_microvolts_factor`); `split` (the whole split file); `records` (per row: `recording_id`, `subject_id`,
  `partition`, the family's fields such as `session_id`, `source_path`, `source_start_sample`, then
  `source_samples`, `source_rate_hz`, `median_abs_uv`, `status`, `signal_path`, `samples`, `sample_rate_hz`,
  `signal_unit`); `accepted_records`, `quarantined_records`, `stored_subjects`, `independent_hours` (accepted source
  seconds / 3600). The returned report adds the filter band, rates and `build_fields(split)`.
