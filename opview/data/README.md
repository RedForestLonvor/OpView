# opview/data

Everything between raw EEG files and model input. `builders/` turns raw recordings into
continuous stores (`x.npy`, float32 `[grains, C, grain·256]`, µV at 256 Hz) and signal banks
(`manifest.json` plus one float32 `[C, samples]` `.npy` per record); `quality.py` writes a QC
overlay `.npz` per store and bank; `supports.py`, `banks.py` and `sampler.py` turn stores, banks and
overlays into training batches (`[B, C, T]` µV, electrode positions `[C, 3]` in metres on the 0.085 m
sphere, bucket number) for `opview/pretrain` and the calibration scripts. `compass_datasets.py` turns raw
evaluation data into Compass caches and 256 Hz cells for `scripts/build_cells.py` and
`scripts/extract_features.py`. Paths, the corpus and the evaluation table are in
[docs/data.md](../../docs/data.md).

Pretraining path: raw → `builders.build` → store / bank → `python -m opview.data.quality` (overlay) →
`supports.open_corpus` (buckets, train/held rows) → `sampler.MixedUpdateSampler` (indices) →
`sampler.SupportBatcher.batch` (repaired signal, xyz) → `opview.pretrain.train`.
Evaluation path: raw → `compass_datasets.build_cache` → cache → `compass_datasets.load` → `Cell` →
`compass_datasets.referenced` (the evaluation reference of the dataset and view).

## Subdirectories

| Directory | One line |
|---|---|
| `builders/` | raw corpora → stores (one module per source family) and `builders/banks/` → signal banks |
| `corpora/` | the pretraining corpus JSON, QC policies and the 61 subject-split files |

## Files

| File | What it does (one line) |
|---|---|
| `__init__.py` | empty |
| `store.py` | `Store` (memory-mapped reader) and `write_store` (writer) of a continuous store |
| `preprocess.py` | store filter (0.1–75 Hz, 50/60 Hz notches), amplitude gate, locked polyphase resampling to 256 Hz |
| `geometry.py` | every electrode chart: template positions, unit/0.085 m spheres, the MAMEM I/II chart, batch-time scaling, evaluation exceptions |
| `quality.py` | bad-channel scan of stores and banks, support admission, spherical-spline repair and CAR; QC CLI |
| `supports.py` | record-local supports (buckets) of a store and `open_corpus`, the corpus → rows entry point |
| `banks.py` | fixed-length crops of a signal bank as one bucket per bank; bank coordinates from channel names |
| `sampler.py` | mixed-source update sampler, statistics sampler, and the batcher that reads rows |
| `splits.py` | 70/15/15 subject splits per study, seeded by a hash |
| `compass_datasets.py` | 13 evaluation datasets: raw → Compass cache → `Cell`; the evaluation reference |
| `chbmit_corrected.py` | the corrected CHB-MIT cache (29,410 windows); read only with `chbmit_build="corrected"` |
| `dev_cells.py` | the four development cells of the development panel (Lee2019 MI/ERP/SSVEP, FACED): raw → cache → `DevCell` |

CHB-MIT has three builds (`compass_datasets.CHBMIT_BUILDS`: cache file, row count): `paper` (the unmodified
Compass generator, 27,436), `aligned` (that generator with its seizure-time parsing fixed, `chbmit_aligned.npz`,
29,841) and `corrected` (`chbmit_corrected.py`, 29,410).

## store.py
Store format; see [docs/data.md](../../docs/data.md#pretraining-stores) for the file list.
- `Store(root)` reads `manifest.json`: `window_seconds` is the grain length (4 s; 1 s for trial
  stores and MAMEM I/II; 2 s for `hinss2021_workload_epochs`), `sample_count` the grain samples.
  File names may be overridden by `manifest["files"][role]["name"]` for schema compatibility.
  `x` is memory-mapped; `subject_codes`, `recording_codes`, `source_start_sample` (source-rate
  index of each grain) are loaded; channel names are upper-cased;
  `source_spans[code] = round(source_rate · grain_seconds)`. Raises if `x.shape` disagrees with the manifest.
- `coordinates()`: float32 copy, unit vectors (`coordinate_units == "unit_sphere"`) or metres (`"m"`, ERP CORE);
  the stored array except for `GSN_HEAD_FRAME_STORES` (`mamem1`, `mamem2`), which return
  `geometry.gsn_hydrocel_256_unit(channel_names)` instead of the head-frame directions they recorded.
  Batches (`SupportBatcher`) and the QC repair (`QualityIndex`) read coordinates only through it.
- `contiguous(start, n)` joins grains of one gap-free run into `[C, n·grain_samples]`; only tests use it.
- `write_store(destination, *, dataset_id, recordings, channel_names, channel_coordinates, coordinate_frame,
  coordinate_units, coordinate_source, grain_seconds, preprocessing_contract_id, render, sample_rate_hz=256)`:
  recordings sorted by `recording_id`, subject codes by sorted subject id; per recording the grid
  `start = 0, span, 2·span, …` while `start + span ≤ source_sample_count` (the tail is dropped);
  `render(recording, start, span)` must return a finite `[C, grain·256]` array. `valid_samples` and
  `channel_valid` are written full (kept for store schema compatibility). The manifest lists sha256 and size of each file.
  Refuses an existing destination.

## preprocess.py
The store contract `bandpass_0p1_75hz_notch_50_60hz_v1`, applied per whole recording at its source rate.
- `preprocess_recording(values [C, T], rate)` (float64): needs `rate > 150` Hz and `T ≥ 64`;
  Butterworth order 4 band-pass 0.1–75 Hz as SOS with `sosfiltfilt`, then for 50 and 60 Hz below
  Nyquist `iirnotch(Q=30)` with `filtfilt`.
- `check_amplitude(values, recording_id)`: median |x| over all samples must lie in [0.5, 200] µV,
  else `ImplausibleAmplitude` (builders abort the store; bank writer quarantines the record).
- `resample_ratio(rate)` → exact `(up, down)` with `up/down = 256/rate`, `up ≤ 128`
  (1000 → (32, 125), 500 → (64, 125), 250 → (128, 125), 200 → (32, 25), 160 → (8, 5), 512 → (1, 2));
  125 Hz needs up = 256 and raises (the bank writer handles it).
- `design_locked_fir(up, down)`: `firwin(2·10·max(up, down) + 1, 1/max(up, down), window=("kaiser", 5))`.
- `resample_recording`: `resample_poly(x, up, down, window=fir, padtype="line")` in float64, one cast to float32; identity at 256 Hz.
- `target_start(s, rate) = s·up // down`: 256 Hz index of a source sample; exact on the grain grid.

## geometry.py
The rule: every coordinate a model reads is an electrode direction × 0.085 m. Template stores record
`standard_1005_unit` directions and are scaled at batch time (`to_head_085`); ds003004 and ds005095 record the
median of their recordings' measured directions; the ERP CORE stores record measured head-frame metres at radius
0.085 m; MAMEM I/II are read as `gsn_hydrocel_256_unit` (`Store.coordinates`); the five banks with coordinates are
read as `standard_1005_085` of their channel names (`banks.bank_coordinates`); `dong2023` has none.
- `normalize_channel(name)`: drop one leading `EEG `/`EEG-`/`EEG_`, spaces and edge dots, upper-case, drop one
  suffix `-M1 -M2 -A1 -A2 -REF -AVG` (`EEG Fc5.` → `FC5`, `F4-M1` → `F4`); a bipolar `FP1-F7` stays whole.
- `standard_1005_raw(names)`: MNE `standard_1005` positions in metres in the montage's own frame
  (MNE labels it `mri`; roughly centred on the head sphere, not the fiducial head frame); `KeyError` on unknown names.
- `unit_sphere` (float32 directions; what template stores record), `sphere_085` (direction × 0.085 m,
  raises on zero/non-finite rows), `standard_1005_unit`, `standard_1005_085` (the evaluation chart).
- `template_head_frame(names, montage)`: positions after `info.set_montage`, i.e. the fiducial head frame
  (origin about 4 cm below and 3.7 cm behind the template centre; Cz at radius 0.14 m; the banks' directions
  a median 26° and up to 33° off). Banks MAMEM III, DICIS (`standard_1020`) and ds003810 (`standard_1005`) store these metres;
  `gsn_hydrocel_256_positions` (E1–E256) uses it for the MAMEM I/II stores, which then record their unit
  directions. Training reads none of them (see the rule above).
- `gsn_hydrocel_256_unit(names)`: GSN-HydroCel-256 directions in the template's own frame (MNE
  `make_standard_montage(...).get_positions()`), float32 unit vectors; `KeyError` on unknown names. A median
  19.7° (at most 31.2°) from the head-frame directions the MAMEM I/II stores recorded.
- `to_head_085(xyz, units)`: batch-time rule for `Store.coordinates()`, `unit_sphere` × 0.085 in float32, `m`
  unchanged, anything else raises.
- `erpcore_als_mm_to_ras_m`: `(x, y, z)_RAS = (−y, x, z)_ALS / 1000`.
- `bipolar_midpoint_085(names)`: mean of the two `standard_1005_085` ends of each `A-B`, rescaled to 0.085 m (CHB-MIT, Sleep-EDF cells).
- `seed_publisher_chart(locs)`: `read_custom_montage(head_size=0.085)`, 62 channels in file order, names upper-cased.

## quality.py
- `detect_bad_channels(x [W, C, T], *, gross_uv, flat_ptp_uv)`: a channel of a window is bad if any sample is
  non-finite, or max|x| or peak-to-peak > `gross_uv`, or peak-to-peak < `flat_ptp_uv` (non-finite set to 0 first).
- `scan_store(store, policy, output, *, gross_uv, flat_ptp_uv, max_bad_fraction, chunk_rows=64)`: one mask per
  stored grain; capacity = `floor(max_bad_fraction · C)` if `policy["interpolate"]` else 0; `keep` = bad count ≤
  capacity. Interpolation or CAR require `derivation == "common_monopolar"`. Writes `<output>/<dataset_id>.npz`
  (`keep [grains]`, `bad_channels_packed [grains, ceil(C/8)]` little-endian bits, `report_json` with the policy).
- `QualityIndex(path, store)`: checks dataset id and `x` shape; `car` and `interpolate` come from the overlay's
  copy of the policy, not from `qc_policies.json`.
  `valid_starts(starts, grains)` keeps a start iff its grains share one recording, their source starts step by
  exactly one span, all are kept, and the OR of their masks has ≤ capacity channels.
  `signal(start, grains)` → float32 `[C, grains·grain_samples]`: the union of bad channels is replaced once by
  MNE `_make_interpolation_matrix(good_xyz, bad_xyz) @ x_good` (sphere at the origin; matrices cached for 256
  patterns), then `x -= x.mean(axis=0)` if `car`; raises on non-finite output. It trusts the caller to pass an admitted start.
- `scan_bank(manifest, output, …)`: accepted records in 1 s grains (256 samples), a shorter tail is its own
  grain; capacity = `floor(max_bad_fraction · C)` when the manifest has coordinates (`format` not `coordinate_free*`), else 0;
  never CAR; ignores `qc_policies.json`.
- `BankQualityIndex(path, manifest)`: `valid_starts(record_id, offsets, samples)` keeps crops whose 1 s grains
  `[s//256, (s+samples−1)//256]` are all kept with a repairable union; `signal(record_id, start, samples)` repairs
  with `banks.bank_coordinates`, never CARs.
- The overlays depend on geometry only through "has coordinates" (bank capacity) and the policy's `interpolate`
  (store capacity); coordinate values enter only the repair at read time (MNE normalises them to directions).
- CLI: `python -m opview.data.quality --corpus --store-root --policies --output [--gross-uv 5000 --flat-ptp-uv 0.01
  --max-bad-fraction 0.1]` writes stores to `<output>/` and banks to `<output>/banks/`.

## supports.py
- `record_local_supports(store, quality, rule="default")`: inside each recording, every maximal run of kept
  grains of length L seconds is dropped if L < 2 s (`default`) or < 1 s (`single_second`, Waveform); otherwise
  support = min(32 s, L) and there is one start per grain from the run start to `run end − support` (a run under
  32 s gives exactly one support, the whole run). Buckets are keyed by support length and named
  `<dataset_id>::s<support samples>`; `quality.valid_starts` then drops supports with a gap or too many bad
  channels. Bucket hours = union of the admitted supports. Returns buckets (shortest first) and a count summary.
- `RecordLocalSupports.signal(i)` = `quality.signal(starts[i], support_grains)`; `coordinates()` is unscaled.
- `MultiCorpusSupports(indices)`: one flat row index over buckets (`bounds[i] = (start, stop)`); names must be unique.
- `open_corpus(corpus, store_root, quality_root, *, rule, split_root=corpora/splits)` → `(supports, train, held,
  summaries)`. A store support is a training row iff its subject is in the split's `pretrain` list, otherwise held
  (dev; test subjects are absent from stores). A store subject in neither `pretrain` nor `dev` raises. Banks
  follow all store buckets (`quality_root/banks/<id>.npz`, record `partition` decides). Used by
  `opview.pretrain.train.prepare` (which `scripts/fit_calibration.py` and `scripts/fit_relation_tables.py` call
  to rebuild a view's training windows).

## banks.py
- Crop length `SUPPORT_SECONDS`: `mi_bmpi` 3 s, `dong2023` 5 s, `milimb_eeg` 4 s, `dicis_eegfmmi` 3 s,
  `mamem3` 32 s, `ds003810` 32 s; other bank ids raise `KeyError` (the evaluation banks are never opened).
- `bank_coordinates(manifest)`: `geometry.standard_1005_085(channel_names)`, or None when `format` starts with
  `coordinate_free`. The `channel_positions_xyz` the manifests record (fiducial head frame for MAMEM III, DICIS
  and ds003810; unscaled `standard_1005_raw` metres for MI-BMPI and MILimb) are never read.
- `SignalBankIndex(manifest, *, quality)`: one bucket named `<dataset_id>`; accepted records only; crops start every
  sample for `mi_bmpi` and every 256 samples otherwise, `1 + (samples − crop) // stride` per record; a row is
  `(record, offset)`. `partition_rows("pretrain"|"dev")` applies the overlay; `signal(row)` reads through it;
  `coordinates()` is `bank_coordinates(manifest)`. An accepted record shorter than one crop raises, naming it.
- `open_signal_banks(paths, quality)` → `(MultiCorpusSupports, train rows, held rows)`.

## sampler.py
- `allocate_batch_counts(scores, total)`: one per bucket plus a largest-remainder split of the rest by score.
- `resource_batch_size(spec, cost_budget, max_batch, unique_cap=False)`: `floor(cost_budget / (C·T))` in
  `[1, max_batch]`; with `unique_cap` also ≤ `floor(hours·3600·256 / T)`.
- `bucket_weights(shares, specs)`: source = bucket name before `::`; its share is split over its buckets by hours,
  then renormalised. A bucket without a share raises, and so does a source with a positive share but no training
  bucket.
- `MixedUpdateSampler(specs, weights, *, seed, updates_per_epoch, windows_per_update, cost_budget, max_batch,
  max_repeat_factor=8)`: per epoch `U·W` windows go to buckets by `weight / samples`, at least one each (so each bucket's share of
  signal time ≈ its weight); construction fails if a bucket would be drawn more than 8× its unique signal per epoch.
  Iteration: `torch.Generator` seeded `seed + 1009·epoch`, the bucket labels are permuted and cut into updates of
  exactly W; inside an update each bucket's windows are drawn uniformly with replacement and chunked into
  micro-batches of its resource size. Yields lists of micro-batches of flat indices. `bucket(row)` gives the
  position in `specs` of a flat row's bucket (the trainer weighs micro-batches by `windows × window_signal`).
- `ResourceBatchSampler(..., alpha=0.5)`: bucket-pure batches, counts ∝ hours^alpha; base of `opview.pretrain.statistics.CoveringSampler`.
- `SupportBatcher(corpus, rows)` (rows sorted): `specs()` lists only buckets with rows, hours = union of those rows.
  Offsets include empty buckets, so sampler indices over `specs()` map to the right bucket. `batch(indices, device)`
  → `(float32 [B, C, T], xyz [C, 3] or None, number)`, where `number` indexes `corpus.indices`, not `specs()`;
  store xyz = `to_head_085(Store.coordinates())`, bank xyz = `bank_coordinates` (already at 0.085 m),
  `dong2023` None. Mixed buckets raise.

## splits.py
- `three_way_split(dataset_id, subjects, *, study, study_subjects, subject_to_study)`: cohort = study persons
  sorted as strings; `count = max(1, round(0.15·n))`; permutation `numpy.random.default_rng(seed)` with `seed` =
  first 8 bytes (big-endian) of `sha256("opview-pretraining-subject-split-v1|<study>|three-way-70-15-15-v1")`;
  first `count` persons test, next `count` dev, rest pretrain; each local subject follows its person.
- `study_id`: `erpcore_*` → `erpcore`; `STUDY_GROUPS` (lee2019, eyebci, hinss2021_rsraw, mamem); else the dataset id.
  `study_person`: `PERSON_PATTERNS` reduce Lee2019 / Eye-BCI / ERP CORE ids to `str(int(number))`; others unchanged.
- `study_splits(cohorts)`, `resplit(split)` (from the file's own fields), `split_sha256` (sha256 of
  `canonical_json_bytes`: sorted keys, compact, ASCII, trailing newline), `read_split`, `write_split`.
  Schema and producers: [corpora/splits/README.md](corpora/splits/README.md).

## compass_datasets.py
Raw → cache → `Cell`, one branch per dataset; protocol table in [docs/data.md](../../docs/data.md#evaluation-cells).
- `Cell`: `x` float32 `[N, C, T]` µV at 256 Hz; `y` int64 (SEED-VIG float64 PERCLOS, Things-EEG2 image index);
  `subjects` int64; `xyz` float32 `[C, 3]` m; `usage` (SEED, CHB-MIT); `meta` = name, channel/class names, and
  `PROTOCOLS[name]` (task, metric, split); `image_features` (Things-EEG2). Unpacks as `x, y, subjects, xyz, usage, meta`.
- `load(name, cache=None, *, chbmit_build="paper")` (default `$OPVIEW_CACHE_ROOT` or `data/caches` / `CACHE_FILES[name]`;
  CHB-MIT: `CHBMIT_BUILDS[chbmit_build][0]`):

  | Dataset | Cache → cell |
  |---|---|
  | bnci2014001, bnci2014004 | `compass_resample(x, 250, 4)`: MNE FFT resample to 256 Hz, first 1024 samples (2b: session `3test` rows only) |
  | bnci2015001 | first 2560 samples, `polyphase_256(·, 512)` → 1280 |
  | bnci2014008 / bnci2014009 | first 256 samples / as cached |
  | nakanishi2015 | as cached |
  | eegmat | `resample_poly(·, 64, 125)` → 1024; chart from the cache |
  | seed | `polyphase_256(·, 200)`; chart from `SEED_coordinates.npz` beside the cache (order checked); `usage` |
  | chbmit | as cached; `bipolar_midpoint_085`; must hold the build's row count, 27,436 (`paper`), 29,841 (`aligned`) or 29,410 (`corrected`); `meta["build"]` |
  | seed_vig / sleepedf / tuab | `polyphase_256` from 200 / 100 (×1e6, volts) / 250 Hz → 2048 / 7680 / 2560 |
  | things_eeg2 | cut to whole seconds, `polyphase_256(·, 1000)`, `image_features` |

  Charts are `standard_1005_085` unless listed; Sleep-EDF uses `bipolar_midpoint_085`.
- `referenced(cell, rule)` → (cell, record): the evaluation reference, one of `REFERENCES`. `recorded`: the cell
  itself. `car`: `x − x.mean(axis=1)` in float32, Compass's `Preprocessor.common_average_reference` bit for bit.
  `car_rescaled`: that times k = median over windows of √mean(x²) over channels × samples of the loaded cell divided
  by the same median after CAR (float64, every window, no labels), the product in float32, so the median window RMS
  is the recorded one. A referenced cell is a shallow copy with only `x` replaced; the loaded cell is untouched.
  record = `{rule, k (None unless car_rescaled), cell_sha256 of the cell returned}`; any other rule is a `ValueError`.
- `reference_rule(table, dataset, view)`: the rule of the eval config's `reference` table
  ([configs/eval/README.md](../../configs/eval/README.md)): a dataset maps to one rule or to one per view; a
  dataset or view not named reads `recorded`. `extract_features.py` (per view) and `finetune_compass.py` (its view)
  both call it, so frozen and fine-tuned models read the same input.
- `cell_sha256(cell)`: sha256 of the name, channel names and x shape, then dtype, shape and bytes of x, y, subjects,
  xyz, usage and image features (`cell.json`'s hash).
- `polyphase_256(x, rate, scale=1)`: `resample_poly(float32(x·scale), 256, rate)` 128 rows at a time.
- `build_cache(name, raw_root, output_dir, *, chbmit_build="paper")`: CHB-MIT `aligned` runs the same generator
  with its summary read through `_single_spaced_summary` (one space after `Time:` on seizure-time lines; the
  generator reads seconds with `split(' ')[0]`, which fails on the 20 PhysioNet lines with two or three spaces
  in chb12 and chb20, and its swallowed error pairs the following lines out of order) and does not write
  `CHB_MIT.pkl`; `corrected` calls `chbmit_corrected.build`. Otherwise it runs the vendored Compass generator (`third_party/compass`, loaded by
  file; MOABB downloads replaced by lookups in the raw tree; the first session renamed `0train`; 2014-009 epochs
  [−0.2, 0.8) s cut to 256 samples), MOABB epochs for Nakanishi (tmin/tmax 0.15/4.15 s offsets) and 2b (registered
  interval), both band-passed 0.5–45 Hz by MOABB, or a re-implemented generator:
  `seed_vig_data` (each recording reshaped to 885 × 1600 × 17 → `[N, 17, 1600]` at 200 Hz, PERCLOS),
  `sleepedf_data` (Fpz-Cz, Pz-Oz, 30 s epochs from the start, W/N1/N2/N3+N4/REM, others dropped, persons renumbered
  0–77), `tuab_data` (train+eval, abnormal = 1, 21 channels, MNE resample to 250 Hz, first 180 s in 10 s windows,
  subject codes by first appearance), `things_eeg2_data` (repetition mean per training image, CLIP features).

## chbmit_corrected.py
`build(raw, output)` → `output/chbmit_corrected.npz` (`x` float32 `[N, 18, 1024]` µV, `y`, `subject_ids` "01"–"23", `usage`).
- `parse_summary`: file clock times unwrapped past midnight: files are in recording order, a start up to
  `OVERLAP` = 5 min before the previous file's end overlaps it, an earlier clock adds a day; seizures paired by file
  and number, checked against the WFDB `.seizures` annotations when the summary does not number them consistently.
  chb19's first seizure is dropped.
- Per seizure g: control = the 600 s before onset if ≥ 90 % covered, else the 600 s after offset, else none; ictal
  = [onset, offset) in 4 s windows. A window is kept if fully covered, finite and not flat on every channel; control
  windows must not overlap any seizure. `usage` = train for the first included seizure's ictal windows and the first
  control segment, test otherwise.
- `channel_plan`: each of the 18 targets from its bipolar row, else as the difference of two rows sharing one
  partner (exactly one way allowed); chb12_28/29 row 9 `01` is O1. `SourceReader` reads µV with pyedflib.

## dev_cells.py
External evaluation cells outside EEG-FM-Compass (Lee2019 MI/ERP/SSVEP and FACED).
- Cache `<caches>/<task>/`: `x.npy` float32 `[N, C, T]` µV at 256 Hz, `rows.npz` (`y`, `subjects`, `session`,
  `run` 0 offline / 1 online, `onset` s, FACED `video`), `cell.json` (channel and class names, preprocessing
  contract, rows per subject and class, rows available before selection, the selection rule). Rows sorted by
  subject, session, run, onset. `load(task, caches)` → `DevCell` (`x` memory-mapped, `standard_1005_085` chart,
  `meta` task classification, metric balanced accuracy).
- Every recording: `preprocess_recording` → `check_amplitude` → `resample_recording` at its source rate (the
  store contract), then windows from `target_start` of the event sample.
- Lee2019 (`lee_subject`): `sess0{1,2}_subjNN_EEG_{MI,ERP,SSVEP}.mat`, structs `EEG_*_train` (offline) then
  `EEG_*_test` (online); signal by `load_lee2019` (62 channels, µV), events `t` (0-based 1000 Hz sample where the
  publisher's `smt` epochs start), labels `y_dec − 1` named by the struct's class table (MI right/left, ERP
  target/nontarget, SSVEP up/left/right/down), checked against `y_class`. MI, SSVEP [0, 4) s, every trial; ERP
  [0, 1) s, 400 flashes per subject (`ERP_PER_SUBJECT`), each class in proportion, `evenly_spaced` in recording order.
- FACED (`faced_subject`): `faced_corpus` signal (the store's 30 scalp channels, units per Recording_info.csv),
  `evt.bdf` annotations; `faced_clips` = video trigger 1–28 directly followed by 101 (start) and 102 (end);
  `check_faced_clips` = 28 clips, each video once, length within 1.5 s of Stimuli_info.xlsx (video 22: 83 s for
  subjects 36–60). Label = valence (videos 1–12 negative, 13–16 neutral, 17–28 positive). Consecutive 4 s windows
  from the clip start, remainder dropped; 8 per clip kept (`FACED_WINDOWS_PER_CLIP`), evenly spaced.
- `build(task, raw_root, caches, workers)`: subjects in parallel into `<task>.pieces/<subject>.npz` (kept on a
  rerun), then assembled in row order into `<task>.partial/`, renamed to `<task>/`.

