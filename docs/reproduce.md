# Reproducing OpView

## Pretraining

The five OpView encoders are trained by one script, one config per view in `configs/pretrain/`:

| Config | View | Objective | Supports | Micro-batch (`cost_budget`, `max_batch`) |
|---|---|---|---|---|
| `waveform` | Waveform | granular 250-ms masked reconstruction | runs of at least 1 s | 1,720,320, 16 |
| `dynamics` | Dynamics | future-change prediction | runs of at least 2 s | 1,966,080, 1 |
| `frequency` | Frequency | power-only autoencoder | runs of at least 2 s | 2,072,576, 16 |
| `relation` | Relation | cross-spectral autoencoder | runs of at least 2 s | 3,440,640, 8 |
| `projective` | Projective | full-input autoencoder | runs of at least 2 s | 4,128,768, 8 |

Every view reads `opview/data/corpora/pretraining.json` (55 stores and 6 signal banks,
excluding all 13 EEG-FM-Compass evaluation datasets; per-view source shares in
`docs/data.md`) and runs 30,000 updates of 32 windows: linear warm-up over 1,500 updates, then
cosine to zero at 30,000, AdamW (lr 4e-4, weight decay 0.05), gradient clipping at 1.0, bf16
autocast on CUDA, a checkpoint every 5,000 updates.

`configs/pretrain_mae/` holds the 25%-masked versions of Frequency, Relation, and Projective
(identical hyperparameters plus a `mask` field, 30,000 updates). A
quarter of each view's units is hidden in every atom (Frequency: channel × 1 Hz groups;
Relation: log-chart diagonals and channel pairs per band; Projective: 62.5 ms tokens, half in
125 ms pairs); the loss is the hidden error plus 0.25 times the visible error, and the log adds
`mask_*` terms (hidden fraction, hidden error over baselines). Masks, constraints and the
leak-free input paths are described in `opview/models/README.md`; evaluation and export run on fully visible inputs. Optional `mask_fraction` (fixed) or `mask_ramp_updates` with
`mask_start_fraction` (a linear rise to `mask_fraction`) change the hidden fraction; absent, the
runs are those of the shipped files bit for bit (`configs/pretrain_mae/README.md`, with the caps).

`configs/pretrain_control/frequency_target.json` is a control, not a view: the Waveform encoder trained to
predict the Frequency view's target ("operator as target") on the masked Frequency run's windows; it is run
and evaluated like a view at two readout widths (`configs/pretrain_control/README.md`,
`configs/eval/compass_frequency_target_k32768.json`, `configs/eval/compass_frequency_target_k8192.json`).

```
python scripts/pretrain.py configs/pretrain/dynamics.json \
    --store-root <stores> --quality-root <quality> --output runs/dynamics [--device cuda] [--full-checkpoints]
```

- `--store-root` holds the built stores and banks at the relative paths named in the corpus
  JSON (`shards_nonbids/lee2019-mi`, `banks_short/dong2023`, ...); see `docs/data.md`.
- `--quality-root` holds the QC overlays: `<dataset>.npz` per store and `banks/<dataset>.npz`
  per bank. They are written by
  `python -m opview.data.quality --corpus opview/data/corpora/pretraining.json --store-root <stores> --policies opview/data/corpora/qc_policies.json --output <quality>`
  (thresholds 5000 µV gross, 0.01 µV flat, at most 10 % repaired channels).
- A checkpoint `step_XXXXXXXX.pt` is written every `checkpoint_every` updates and at the last
  one, in the release format `{view, resolved_config, target_statistics, model, global_step}`
  read by `opview.models.build.load` (`weights_only=True`). `--full-checkpoints` also writes
  `resume_XXXXXXXX.pt` (model, optimizer, schedule, RNG and sampler state) at every epoch
  boundary, i.e. every 1,000 updates. Those at release checkpoints are kept; any other one
  replaces the previous one once it is completely written. `--resume <resume file>` continues
  from it, bitwise on CPU and statistically on CUDA (see the end of this section).

What one run does, in order:

1. Opens the stores and banks of the sources the view has a share for. Every good-grain run
   inside one recording becomes supports of `min(32 s, run)`, one start per grain, grouped into
   buckets `<dataset>::s<samples>`; supports are read through the QC overlay (spherical-spline
   repair of the bad-channel union, then common-average reference for the CAR sources).
   Pretrain subjects train, dev subjects are held out; test subjects are absent from the stores,
   and a store subject in neither list stops the run. Electrode positions follow the rule in
   `docs/data.md#coordinates` (all at 0.085 m).
2. Seeds Python, NumPy and torch with `seed`, then builds the model.
3. Projective only: drops the training supports of small buckets that have fewer than two valid
   tokens. Splits each source's share between its training buckets by their hours (a source
   with a share but no training bucket stops the run); Frequency then converts these
   signal-time weights to delivery weights (each bucket's mean consumed fraction over the
   support cycle).
4. Fits the target statistics on training rows only. Batches are counted by bucket hours^0.5,
   and every bucket contributes `min(windows, max(draw, 32))` distinct windows drawn without
   replacement (`statistics.minimum_windows`); a bucket with no more windows than its draw
   contributes each once.
5. Trains. Each update holds exactly 32 windows: per epoch (1,000 updates) the windows are
   allocated to buckets so that each bucket's share of signal time equals its weight, shuffled,
   and cut into updates; inside an update the windows of one bucket form micro-batches of at
   most `floor(cost_budget / (channels x samples))` (capped by `max_batch` and by the bucket's
   unique time). The update's loss is the mean of the micro-batch mean losses, each micro-batch
   weighted by the signal time it holds (windows x support samples; for Frequency the support's
   mean consumed length), so every second of signal counts equally and each bucket's share of
   the objective equals its configured signal-time share. A micro-batch without any valid target
   is left out and the weights are renormalised over the rest. Most micro-batches hold one
   window, so the batch references inside a micro-batch's loss (retention, slot and Projective
   trivial terms) are mostly per window. No layer uses batch statistics, so splitting one
   bucket's windows into micro-batches does not change what each micro-batch computes. If the
   clipped gradient norm is not finite, the gradients are zeroed and the optimizer and schedule do
   not step for that update (it is logged and counted); the run stops after 20 such updates in a
   row or 200 in total.

Training is reproducible statistically, not bitwise (CUDA mask generator and drop-path, bf16);
on CPU a resumed run matches an uninterrupted one bitwise. Coordinate embeddings and Frequency
bin embeddings are computed in float32 outside bf16 autocast.

## Evaluation

Frozen EEG-FM-Compass probing of the 13 Compass datasets, five views and three arms (`T`
trained, `RC` the same architecture with `random_init(view, config, config["seed"])` and the
trained checkpoint's target statistics, `O` the view's operator), cross-subject and
within-subject, three head seeds. Settings: `configs/eval/compass.json`. Every arm reaches the
probe through the same fixed-width readout, a coordinate-hashed count sketch, calibrated
separately for each arm: k = 32768 columns for waveform and dynamics, 8192 for frequency and
projective, the same for all arms of a view (`configs/eval/README.md` gives the comparison that set
them). Relation reads every support of 4, 2 and 1 s that tiles the window, 8192 columns per support
(k = 24576; a support that does not tile the window gives zero columns), and its operator arm reads
every atom's state; the earlier single-support readout stays selectable for ablations
(`sketch.relation` in `configs/eval/compass.json`).

0. Add the Relation (support, K) tables that evaluation montages need at any support that tiles
   their windows and pretraining did not produce (e.g. 3 or 8 channels), fitted on Relation's own
   training windows only (point-montage stores with the montage's channel names, restricted to
   them; random channel subsets for bipolar montages; `--montage NAME SAMPLES CH1,CH2,...` adds a
   montage that has no cell):

   ```
   python scripts/fit_relation_tables.py --checkpoint <relation step>.pt --store-root <stores> \
       --quality-root <quality> --caches <cache dir> --output <weights>/relation.pt
   ```

1. Calibrate the readout of each view: T, RC and O on the same 4 s crops of the windows the view
   was trained on (`train.prepare` with the checkpoint's config: the view's own sources, pretrain
   subjects, QC repair, coordinates and, for Relation's hmc-sleep, its signed measurement; buckets
   in proportion to their share of the training signal). For Relation, calibrate the checkpoint
   written by step 0:

   ```
   python scripts/fit_calibration.py --checkpoint <view>.pt --store-root <stores> \
       --quality-root <quality> --output calibration/<view>.npz
   ```

2. Extract the sketch features of each dataset (its cell is read by
   `opview.data.compass_datasets.load`; CHB-MIT defaults to `--chbmit-build aligned` (29,841 windows); `paper` and `corrected` are also selectable). Each view reads the cell under the evaluation reference the
   config's `reference` table gives the dataset and view (`compass_datasets.referenced`; the rule is in
   [docs/data.md](data.md#evaluation-reference)), recorded with its k and hash in every sidecar. A view that
   cannot read the dataset's montage or window length
   (Projective on fewer than 4 channels, Relation on fewer than 3, no Frequency atom or Relation
   support for the window) is recorded n/a with that reason; any other error stops the script:

   ```
   python scripts/extract_features.py --dataset bnci2014008 --checkpoints <dir of view.pt> \
       --calibration calibration --out features
   ```

3. Probe with the closed-form Ridge readout and multi-view calibrated fusion (`R-cal` and `uniform`, Tables 1–2; pass `--ea` for per-subject feature standardization and `--protocol within` for within-subject probing), or with the official EEG-FM-Compass neural head (`scripts/evaluate_compass.py`):

   ```
   python scripts/evaluate_ridge_fusion.py --features features --dataset bnci2014001 --arm T --out results/ridge [--ea] [--protocol cross|within]
   python scripts/evaluate_compass.py --features features --out results/compass [--shard 0/4]
   ```

   `results/compass/summary.csv` gives per dataset, protocol, transform, view and metric the
   mean and sd over head seeds of T, RC and O, and the seed-paired T-RC and T-O differences, for
   the runs the config plans; runs not extracted, not run, stale, n/a or failed are named in its
   notes. Extraction reuses an output only while the hashes of cell, checkpoint and calibration
   and the sketch settings still match. A probe run is reused only while the hashes of its
   features and every setting its result depends on still match: the probe recipe, `probe.rng`,
   `probe.epoch_eval`, the dataset's within-subject split and the device type (`--device`, which
   `--summary-only` also uses). Views and arms that were not extracted are not probed; failed runs
   are kept until `--retry-failed`.

Protocols (Compass): cross-subject is leave-one-subject-out, or ten subject folds for Sleep-EDF
and TUAB; SEED and CHB-MIT use their official `usage` rows. Within-subject uses the first
fraction of each class of each subject (Compass Table 15; SEED-VIG a random 10 %), or `usage`;
it is n/a for TUAB (none in Compass) and Things-EEG2 (one row per image label leaves no test
rows). Both protocols report, per view, the transforms listed in `transforms.<view>`: `raw` (rows
as extracted), `zscore` (each column standardised with the mean and population std of the fold's
training rows, std floored at 1e-6) and `colstd` (`zscore` multiplied by 1/√D with D the view's
width, so a training row has mean squared norm 1); the shipped config runs `raw` only (the official Compass head on raw extracted features) and extracts with
`sketch.standardize` set to `none` for every view and arm family
([configs/eval/README.md](../configs/eval/README.md#values)). Metrics: balanced
accuracy (classification), RMSE and correlation (SEED-VIG), 2-way and global top-5 accuracy
(Things-EEG2). The probe is the unchanged Compass head and trainer in `third_party/compass`: the
head is Dropout(0.5) + Linear for classification and matching and, for SEED-VIG, Compass's
regression MLP (Linear(D, 512), ELU, Dropout, Linear(512, 512), ELU, Dropout, Linear(512, 1));
AdamW (lr 1e-3, weight decay 0.01), batch 32, 20 epochs with the learning rate set once per
epoch (epoch 1 at 1e-3, epochs 2-5 at about 0.2/0.4/0.6/0.8 x 1e-3, epochs 6-20 a cosine from 1e-3
down to about 1.2e-5), no class weights, and the head after epoch 20 scored. Dropout draws differ
between CPU and CUDA, so run it on CUDA.
Every random part of a run follows from its head seed: Compass's `set_seed(seed)` (Python,
NumPy, torch) runs before the splits, so the ten subject folds of Sleep-EDF and TUAB (NumPy's
global generator in `KFold(shuffle=True)`), the random SEED-VIG few-shot rows and the random
negatives of the Things-EEG2 2-way accuracy (Python's `random`) are fixed per seed, and the arms
of one seed share them. Arrays larger than `--memory-limit` (default 4 GiB; Sleep-EDF's are
12.7 GiB) are memory-mapped; raise the limit when RAM allows.

## Fine-tuning

Compass full fine-tuning of any view's encoder (`--view waveform|dynamics|frequency|relation|projective`), cross-subject (`--mode cross`) or within-subject (`--mode within`, plus optional `--train-subject-fraction 0.1` scarce-label controls), arms `T` (the checkpoint) and `RC`
(`random_init(view, config, config["seed"])` with the checkpoint's target statistics, as the frozen RC arm), on
raw windows of a cell, three head seeds. There is no operator arm: it has nothing to train.

```
python scripts/finetune_compass.py --dataset bnci2014001 --view dynamics --checkpoints <dir of view.pt> \
    --calibration calibration --out results/finetune [--mode cross|within] [--arms T RC] [--seeds 0 1 2] [--folds N] [--ea]
```

Each fold is kept as it finishes; a rerun of the same command continues after the last kept fold from the
random state that fold ended with, and writes the record an uninterrupted run writes.

The model (`opview/eval/plugins/OpViewFinetune`) is the encoder, the readout of `extract_features.py`
(k = 32768, the view's calibration, `--standardize none` by default: no centre and one RMS scale per block)
and Compass's Dropout(0.5) + Linear head. The sketch is a fixed linear map, so the gradient of the loss reaches
the encoder through it; before any step the plugin's features equal the extracted ones. The encoder's weights
train with its drop-path off (eval mode), for T and RC alike; this departs from Compass, which puts the whole
model in train mode every epoch. The encoder's only train/eval difference is stochastic depth (drop-path 0 to
0.1), because keeping stochastic depth active during fine-tuning destabilizes pretrained trunks. Everything else is Compass's own loop, unchanged: `set_seed`, a
throwaway model, the official splits, then per fold a fresh model from the checkpoint, the official
`create_dataloaders` on the windows, `train_model` and the final-epoch `evaluate_model`. The windows are
read as for extraction (256 Hz, µV, the cell's electrode positions) and under the same evaluation reference as
frozen Dynamics (`--reference rule`, the default: the config's `reference` table; `--reference` with `recorded`,
`car` or `car_rescaled` names one; `--car`, the earlier flag, means `car`). The identity records the rule, k and
the referenced cell's hash. Compass's other preprocessing is not applied; `--ea` adds its cross-subject Euclidean
alignment after the reference (per subject, rescaled to the cell's microvolt scale; on the rank-deficient
average-referenced cells, on the non-null eigenspace).

Recipe (`opview.eval.finetune.FINETUNE_RECIPE`), all from `third_party/compass/run_finetuning.py`'s parser
defaults, which its `full` strategy runs with: 20 epochs (line 98), batch 16 (82), head dropout 0.5 (103),
AdamW (124), learning rate 1e-3 (129) for encoder and head alike (`utils/optimizer.py` 145–172: one parameter
group without `filter_bias_and_bn`), weight decay 0.01 (134), eps 1e-8 (139), scheduler on (161) with 5 warm-up
epochs (166) and `min_lr` 1e-6 (171), set once per epoch after it (`utils/trainer.py` 305), no class weights
(119), no label smoothing (114), no gradient clipping (186); the test score is the final epoch's
(`run_finetuning.py` 352–367; the paper, arXiv 2601.17883 v3, p. 16). The paper names no learning rate: it
says each model's fine-tuning hyperparameters were tuned separately; upstream's per-model configs (BNCI2014004
and BNCI2015001 few-shot at commit 680b12b, not vendored) give the foundation models 1e-4 to 5e-3. The recipe
was fixed at the parser defaults before any fine-tuning result; there is one recipe and no flag to change it.

## External evaluation panel

The external panel evaluates every encoder on four labelled datasets outside EEG-FM-Compass (`docs/data.md#external-evaluation-cells`). Relation first needs the tables of the two development montages (62 channels at 1 and
4 s, 30 channels at 4 s), added in step 0 of the evaluation with:

```
python scripts/fit_relation_tables.py ... \
    --montage lee2019 1024 Fp1,Fp2,F7,F3,Fz,F4,F8,FC5,FC1,FC2,FC6,T7,C3,Cz,C4,T8,TP9,CP5,CP1,CP2,CP6,TP10,P7,P3,Pz,P4,P8,PO9,O1,Oz,O2,PO10,FC3,FC4,C5,C1,C2,C6,CP3,CPz,CP4,P1,P2,POz,FT9,FTT9h,TTP7h,TP7,TPP9h,FT10,FTT10h,TPP8h,TP8,TPP10h,F9,F10,AF7,AF3,AF4,AF8,PO3,PO4 \
    --montage lee2019_erp 256 Fp1,Fp2,F7,F3,Fz,F4,F8,FC5,FC1,FC2,FC6,T7,C3,Cz,C4,T8,TP9,CP5,CP1,CP2,CP6,TP10,P7,P3,Pz,P4,P8,PO9,O1,Oz,O2,PO10,FC3,FC4,C5,C1,C2,C6,CP3,CPz,CP4,P1,P2,POz,FT9,FTT9h,TTP7h,TP7,TPP9h,FT10,FTT10h,TPP8h,TP8,TPP10h,F9,F10,AF7,AF3,AF4,AF8,PO3,PO4 \
    --montage faced 1024 Fp1,Fp2,Fz,F3,F4,F7,F8,FC1,FC2,FC5,FC6,Cz,C3,C4,T7,T8,CP1,CP2,CP5,CP6,Pz,P3,P4,P7,P8,PO3,PO4,Oz,O1,O2
```

Then, per view and arm (T with the trained checkpoint, RC with the same checkpoint, O), with the view's calibration:

```
python scripts/evaluate_dev_panel.py --view dynamics --arm T --checkpoint <weights>/dynamics.pt \
    --calibration calibration/dynamics.npz --name opview --caches <dev caches> --out results/dev_panel
python scripts/evaluate_dev_panel.py --summary --out results/dev_panel
```

Readouts on the six fixed subject folds (`opview/eval/dev_panel.py`): the closed-form ridge with nested penalty
choice and the identity metrics (`--readouts ridge`), and the official Compass head of `evaluate_compass.py` for
each of the view's transforms and head seeds (`--readouts head`). The summary tabulates balanced accuracy per
view, arm, transform and task and reports, per view, the transform rule: `zscore` replaces `colstd` only when the
four-task mean averaged over T, RC and O is at least 0.5 points higher. By default, standard evaluation reads raw extracted features.

