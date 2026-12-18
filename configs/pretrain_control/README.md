# configs/pretrain_control

Control runs. A control is not a view of the model: it is trained by `scripts/pretrain.py` and
evaluated through the readout like one, to isolate one design choice of a view.

| File | Controls | Input and encoder | Target and loss |
|---|---|---|---|
| `frequency_target.json` | masked Frequency (`configs/pretrain_mae/frequency.json`, weights `mask25_30k`): the operator as the encoder's input | the Waveform view's: the window divided by its visible RMS, 25 % of the channel × 250 ms atoms hidden, Waveform tokens and trunk (192 wide, 8 blocks, 8 heads) | the Frequency view's reconstruction target of the whole support (standardised log power of every channel, one-hertz group and atom under the Frequency training tables; hidden samples included); mean squared error over every bin, the Frequency autoencoder's loss |

`frequency_target` ("operator as target") asks whether self-supervision inside the operator's
output differs from predicting that output from the raw signal. The file is
`configs/pretrain_mae/frequency.json` with `view` `frequency_target`, the `model` block of
`configs/pretrain/waveform.json`, no `mask` field (the Waveform mask is part of the step, as for
the Waveform view) and its own `origin`; nothing else differs (`tests/test_frequency_target.py`).
The run therefore reads the Frequency view's sources and shares (`steps.data_view`), supports of
at least 2 s, the same 32 windows in every update (seed 0), the Frequency support cycle (32, 1,
32, 2, 32, 4, 32, 32 s; atoms of 1, 2 or 4 s) with its delivery weights, and fits the same target
statistics, AdamW, and cosine schedule. One linear head per atom size reads the concatenated
macro states of an atom's seconds and predicts the log power of the normalised window; the scale
the tokenizer divided out is put back analytically (below). Its random-initialisation arm is the
same architecture at `seed`, whose encoder is the Waveform view's initial encoder of that seed.
Model and step: `opview/models/README.md`, `opview/pretrain/README.md`.

## Launch checklist

1. Train using `scripts/pretrain.py`:

   ```
   python scripts/pretrain.py configs/pretrain_control/frequency_target.json --store-root <stores> --quality-root <quality> --output <run> --device cuda --full-checkpoints
   ```

2. At the first checkpoint, check that the fitted target tables equal the `target_statistics` of the
   masked Frequency checkpoint (`mask25_30k`). The sources, statistics windows and fitting code are
   the same, so on the same machine this prints `True`. If it prints `False` the two runs do not
   share a target scale: stop the run and find out why before going on.

   ```
   python -c "import sys, torch; a, b = (torch.load(p, map_location='cpu', weights_only=True)['target_statistics'] for p in sys.argv[1:]); print(all(torch.equal(a[k][n], b[k][n]) for k in ('256', '512', '1024') for n in ('pair_scale', 'log_power_mean', 'log_power_scale')))" <masked Frequency>/step_00030000.pt <run>/step_00005000.pt
   ```

3. Evaluate like any view. The export is the encoder's states (`macro` and `micro` blocks, as for
   the Waveform view), never the head. Copy the last checkpoint to `<weights>/frequency_target.pt`,
   calibrate once, then extract and probe at both readout widths, each in its own folders
   (`configs/eval/README.md`): 32768 columns, the Waveform view's width, and 8192, the width the
   Frequency view is read at.

   ```
   python scripts/fit_calibration.py --checkpoint <weights>/frequency_target.pt --store-root <stores> --quality-root <quality> --output <calibration>/frequency_target.npz
   python scripts/extract_features.py --dataset <dataset> --checkpoints <weights> --calibration <calibration> --out <features>_k32768 --config configs/eval/compass_frequency_target_k32768.json
   python scripts/evaluate_compass.py --features <features>_k32768 --out <results>_k32768 --config configs/eval/compass_frequency_target_k32768.json
   python scripts/extract_features.py --dataset <dataset> --checkpoints <weights> --calibration <calibration> --out <features>_k8192 --config configs/eval/compass_frequency_target_k8192.json
   python scripts/evaluate_compass.py --features <features>_k8192 --out <results>_k8192 --config configs/eval/compass_frequency_target_k8192.json
   ```

## Reading its numbers

- Amplitude. The Waveform input carries no absolute amplitude (each window is divided by its visible
  RMS), while the Frequency target moves with it (a doubled window raises the standardised target of
  the test windows by about 1.5 units). The objective does not ask the encoder to guess it: the head
  predicts the log power of the normalised window, ln|Z|², and the prediction in the target's
  coordinates is `(softplus(ln|Z|² + 2 ln(rms / 10) − 2 ln pair) − mean) / scale`, exact for an exact
  head at every scale (`tests/test_frequency_target.py`). What remains is in the features: the
  exported states carry no absolute amplitude, as for the Waveform view, while the Frequency view's do.
- The masked Frequency loss is hidden error + 0.25 × visible error over hidden (channel, 1 Hz)
  units. Here the hidden units are waveform atoms and every target bin depends on hidden and
  visible samples alike, so every bin counts once: the loss of the unmasked Frequency autoencoder.
