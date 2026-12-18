# opview/data/corpora

Data that defines the pretraining corpus: which stores and banks exist, where they sit under
`--store-root`, which split file each uses, how much training signal each view takes from each source,
and how QC treats each store. Readers: `opview.pretrain.train.view_corpus` (config key `"corpus":
"pretraining"`), `opview.data.supports.open_corpus` (split files), `python -m opview.data.quality`
(both JSONs), `scripts/build_store.py` (destination folder and split), `scripts/fit_calibration.py` and
`scripts/fit_relation_tables.py`. For the full source list and per-view shares in percent, see
[docs/data.md](../../../docs/data.md#pretraining-corpus).

## Subdirectories

| Directory | One line |
|---|---|
| `splits/` | one subject-split JSON per pretraining corpus source (61) |

## Files

| File | What it does (one line) |
|---|---|
| `pretraining.json` | 55 continuous stores, 6 signal banks, and per-view signal-time shares (zero exposure to all 13 EEG-FM-Compass benchmarks) |
| `qc_policies.json` | repair / CAR / derivation policy of each store |

## pretraining.json
- `stores`: list of `{dataset_id, store, split}`. `store` is the store directory relative to `--store-root`
  (its parent, e.g. `shards_nonbids`, is the folder the store was built into); `split` is a file name in
  `splits/`. The store directory's own `manifest.json` must carry the same `dataset_id`.
- `banks`: list of `{dataset_id, bank}`; `bank` is the bank directory (holding `manifest.json`) relative to
  `--store-root`.
- `weights`: `{view: {dataset_id: share}}` for `waveform`, `dynamics`, `frequency`, `relation`, `projective`.
  Each map sums to 1 and is a share of training signal time. A view opens only the sources in its map:
  Relation has 60 (no `dong2023`, which has no coordinates), Projective 59 (also no `hmc-sleep`), the others 61.
  `opview.data.sampler.bucket_weights` splits a source's share over its training buckets by their hours
  (a source with a positive share and no training bucket raises).

## qc_policies.json
`{dataset_id: {"interpolate": bool, "car": bool, "derivation": str}}` for the stores; read by
`quality.scan_store` (through the CLI's `--policies`), which copies the policy into the overlay's
`report_json`. Training (`QualityIndex`) reads the copy, so an edit takes effect only after the overlays are rewritten.
- `interpolate`: repair capacity `floor(max_bad_fraction · C)` channels per support (default 10 %); false → 0,
  i.e. a grain with any bad channel is rejected.
- `car`: subtract the channel mean after repair. True for `ds001787`, `ds003969`, `nakanishi2015`, the six `erpcore_*` and
  `regait_start`, `regait_stop`.
- `derivation`: `common_monopolar` for monopolar stores; `hmc-sleep` is `mixed_mastoid_referential` with neither
  repair nor CAR (`scan_store` refuses repair or CAR on anything but `common_monopolar`).
- Banks have no entry: `quality.scan_bank` repairs a bank iff its manifest has coordinates and never applies CAR.
