# opview/data/corpora/splits

One subject split per pretraining source (`<dataset_id>.json`, 61 files corresponding to the stores and banks of
`../pretraining.json`). Each file assigns every person of the source's study to test, dev or pretrain
(15 / 15 / 70 %). Builders read it to decide whom to decode, `opview.data.supports.open_corpus` reads it to
decide which store rows train. Produced by `opview.data.splits`; the rule is summarised in
[docs/data.md](../../../../docs/data.md#subject-splits).

## Schema
Canonical JSON on one line (sorted keys, compact separators, ASCII, trailing newline; `splits.canonical_json_bytes`).

| Field | Meaning |
|---|---|
| `schema`, `policy` | `opview_pretraining_subject_split_three_way_v1`, `study_subject_70_15_15_v1` |
| `dataset_id` | the source; equals the file name |
| `subjects` | sorted local subject ids of the source as its builder scans them (e.g. `subj01`, `S001`, `start_R01`) |
| `study_id` | the draw this file belongs to: the dataset id, or a shared study (`lee2019`, `eyebci`, `erpcore`, `hinss2021_rsraw`, `mamem`, `regait_uncertainty`) |
| `study_subjects` | sorted person ids of the whole study, including people absent from this source |
| `subject_to_study` | local id → person id (`subj07` → `7`, `start_R01` → `R01`; identity for single-dataset studies) |
| `pretrain`, `dev`, `test` | local ids per partition |
| `train`, `held_out` | `sorted(pretrain + dev)` and `test` |

Shared draws: Lee2019 MI/ERP/SSVEP, Eye-BCI `nm000136/227/265/310`, the six ERP CORE tasks, the two Hinss2021
sets, MAMEM 1–3 and the two ReGAIT sets; a person has the same partition in every file of a study. A source with
few people can have an empty partition (`nm000310`: 10 / 0 / 1 of its 11 people; `regait_start`: no test person).

## How the files are produced
`splits.three_way_split` (one source) or `splits.study_splits` (many at once): persons sorted as strings,
`count = max(1, round(0.15 · n))`, permutation from `numpy.random.default_rng` seeded with the first 8 bytes of
`sha256("opview-pretraining-subject-split-v1|<study_id>|three-way-70-15-15-v1")`; first `count` test, next
`count` dev. `splits.resplit(file)` regenerates any file byte for byte from its own `subjects`, `study_id`,
`study_subjects` and `subject_to_study` (`tests/test_splits.py`). `study_splits` derives study and person ids from
`STUDY_GROUPS` and `PERSON_PATTERNS`, which do not cover ReGAIT, so the two ReGAIT files regenerate only through `resplit`.

## How they are consumed
- Store builders (`builders/common.split_subjects`, `erpcore.build_task`): the scanned cohort must equal `subjects`;
  only `train` people are decoded, so test people never enter a store.
- Bank writer (`builders/banks/writer.write_bank`): same cohort check; each record's `partition` is `pretrain`
  or `dev`; the whole split is embedded in the bank manifest.
- Store reports record `split_sha256` of the file (`subject_split_manifest_sha256`).
- Training (`supports.open_corpus`): a store support trains iff its subject is in `pretrain`; every other stored
  subject is held out. No other field is read at training time; banks use the `partition` written at build time.
