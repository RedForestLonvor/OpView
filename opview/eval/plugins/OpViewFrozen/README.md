# opview/eval/plugins/OpViewFrozen

The Compass model for pre-computed feature vectors. `opview/eval/head.py` builds it through
`import_model("OpViewFrozen", data, finetune_strategy="head_only", dropout_rate=0.5)`: once as the
throwaway head right after `set_seed`, then once per split inside Compass's `process_all_splits_dl`.
`data` is the `EEGData` from `compass.feature_data`, with `eeg_data [N, D, 1]`. A batch is
`[b, D, 1]` float32; the output is `[b, classes]`, `[b, 1]` (regression) or `[b, D_img]` (matching).

| File | What it does (one line) |
|---|---|
| `Loader_OpViewFrozen.py` | `Loader_OpViewFrozen(ModelLoader)`: `nn.Identity` encoder and Compass's task head |

## Loader_OpViewFrozen.py
- `Loader_OpViewFrozen(eeg_dataset, finetune_strategy="head_only", dropout_rate=0.5)` raises unless the strategy is `head_only` and `eeg_data` is 3-D with a last axis of 1. It sets `main_model = nn.Identity()`, `feature_dim = D` and calls Compass's `set_task_head`:
  - classification: `LinearLayers` = flatten → Dropout(0.5) → Linear(D, n_classes), where n_classes is the number of distinct labels over all rows of the dataset, not of the fold;
  - matching: flatten → Dropout(0.5) → Linear(D, D_img), D_img the width of the image features;
  - regression: `RegressionLayers` = Linear(D, 512) → ELU → Dropout(0.5) → Linear(512, 512) → ELU → Dropout(0.5) → Linear(512, 1), a two-hidden-layer MLP, not a linear probe.
- `apply_finetune_strategy("head_only")` leaves only head parameters trainable (Identity has none). `forward(x) = task_head(x)`.
- Head parameters are drawn from torch's global generator at construction; that is why `head.run_probe` builds a throwaway instance right after seeding, as Compass's `run_single_seed` does.
- It imports `utils.ModelLoader`, so it loads only after `opview.eval.compass` has put `third_party/compass` on `sys.path`.
