# opview/eval/plugins/OpViewFinetune

The Compass model for full fine-tuning on raw evaluation windows. `opview/eval/finetune.py` builds it through
`import_model("OpViewFinetune", data, finetune_strategy="full", dropout_rate=0.5)`: once as the throwaway model
right after `set_seed`, then once per split inside Compass's `process_all_splits_dl`, so every fold starts from
the checkpoint (T) or the same seeded initialisation (RC). `data` is the `EEGData` from `finetune.cell_data`,
with `eeg_data [N, C, T]` (µV, 256 Hz) and the attribute `opview_encoder` (a `finetune.Encoder`: view, arm,
checkpoint, frozen `Readout`, encoder options, `xyz [C, 3]`). A batch is `[b, C, T]` float32; the output is
`[b, classes]`.

| File | What it does (one line) |
|---|---|
| `Loader_OpViewFinetune.py` | `Loader_OpViewFinetune(ModelLoader)`: trainable encoder in eval mode → fixed count sketch → Compass's task head |

## Loader_OpViewFinetune.py
- `Loader_OpViewFinetune(eeg_dataset, finetune_strategy="full", dropout_rate=0.5)` raises unless the strategy is `full`, the data carry `opview_encoder` and `eeg_data` is `[N, C, T]` with one position per channel.
- `main_model` = `readout.load_arm(view, arm, checkpoint, "cpu")`: T the checkpoint, RC `random_init(view, config, config["seed"])` with the checkpoint's target statistics. It is built inside `torch.random.fork_rng`, so neither arm draws from torch's global generator: for one seed the head initialisation, the shuffles and the head dropout masks of T and RC are the same. `xyz` is a non-persistent buffer that moves with the model.
- `feature_dim = readout.width` (32768 for Dynamics); `set_task_head` gives flatten → Dropout(0.5) → Linear(k, n_classes), n_classes counted over all rows of the dataset. `apply_finetune_strategy("full")` makes every parameter trainable; the encoder's SSL heads (`head`, `bandpower_head`, `latent_interface`) receive no gradient and AdamW skips them.
- `train(mode)`: Compass calls `model.train()` every epoch and `model.eval()` to evaluate. The head follows; the encoder stays in eval mode, so its drop-path (the only layer whose train and eval modes differ: no dropout, no batch statistics) is off while its weights train. This departs from Compass and is disclosed in [docs/reproduce.md](../../../../docs/reproduce.md#fine-tuning): on 2026-09-03 a pretrained trunk in train mode made the fine-tuning loss rise at every learning rate tried.
- `features(x)` = `readout.differentiable(export.encode(view, main_model, x, xyz, **options)["tokens"])`: the extraction readout as a differentiable float32 `[b, k]`. Before any step it equals `scripts/extract_features.py`'s features for the same checkpoint, calibration and sketch settings (`tests/test_finetune.py`). `forward(x) = task_head(features(x))`.
- It imports `utils.ModelLoader`, so it loads only after `opview.eval.compass` has put `third_party/compass` on `sys.path`.
