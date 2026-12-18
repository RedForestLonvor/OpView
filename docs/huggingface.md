# Hugging Face release

The released model corresponds to the 30k checkpoint set (Waveform masked reconstruction, Dynamics future-change
prediction, Frequency, Relation and Projective autoencoders) together with its readout calibrations. `scripts/export_hf.py` turns one checkpoint set into a Hugging Face model folder,
`scripts/push_to_hub.py` uploads it, and `opview.hub.from_pretrained` loads it again. Nothing here changes a
weight: every tensor in the folder equals its source checkpoint bit for bit.

Optional dependencies: `pip install -e ".[hub]"` (`huggingface_hub`, `safetensors`). Without `safetensors` the
export writes `torch.save` files instead; without `huggingface_hub` local folders still load.

## Export and check

```bash
python scripts/export_hf.py                       # 30k → outputs/hf/opview-30k
python scripts/export_hf.py --set mask25_30k      # masked F, R, P → outputs/hf/opview-mask25_30k
python scripts/export_hf.py --check outputs/hf/opview-30k
```

Options: `--out` (must be absent or empty; `outputs/` is ignored by git), `--format auto|safetensors|torch`
(`auto`: `safetensors` when importable), `--repo-id` (the id the model card's example loads; default the folder
name) and `--code-url` (a git URL for the card's install line; default a sentence without a link).

The export, per view of the set:

1. checks the checkpoint (`<view>.pt`; Relation `relation.pt`, which carries the tables of the evaluation
   montages) and the calibration (`calibration/<set>/<view>.npz`) against their sha256 and size in
   `weights/MANIFEST.tsv` and `weights/calibration/MANIFEST.tsv`, and that the calibration's `meta` names
   the checkpoint's sha256 (as `scripts/extract_features.py` does);
2. writes the view with `opview.hub.write_view` and the calibration with `count_sketch.save_calibration`
   (local paths in provenance reduced to file names: the calibration `meta` and Relation's `evaluation_tables`);
3. then `LICENSE`, `README.md` (the model card) and `config.json`, and runs the check.

The check (also `--check FOLDER`): every file's sha256 and size equal `config.json`'s list; no JSON or Markdown
file and no calibration `meta` holds an absolute local path (`/home/`, `/media/`, `/mnt/`, `/root/`, `/Users/`,
`/tmp/`) or an IPv4 address; every view read back with `read_view` equals its source checkpoint exactly (every
tensor's dtype, shape and bits, the target statistics, `resolved_config`, `global_step`, Relation's redacted
`evaluation_tables`) and loads strictly; every calibration array equals its source.

One checkpoint set per folder. The masked set holds only Frequency, Relation and Projective and goes to a
repository of its own.

## The folder

| Path | What |
|---|---|
| `README.md` | the model card: [huggingface_model_card.md](huggingface_model_card.md) with the fields in `{{...}}` filled in (set, parameter counts rebuilt from the exported weights, files and sizes, Relation tables, format, code commit, install line, repo id) |
| `LICENSE` | the repository's MIT licence |
| `config.json` | `checkpoint_set`, `views`, `format` (`safetensors` or `torch`), `code_commit` and `code_tree_clean` of the exporting tree, `input` (µV, 256 Hz, `[B, C, T]`, positions), `readout` (the `sketch` section of `configs/eval/compass.json`), `per_view` (objective, step, parameters, feature width, training config and code snapshot from the manifest, file names, source and calibration paths in this repository with sha256 and size; Relation: its (support, anchors) tables), `files` (sha256 and size of every other file) |
| `<view>/model.safetensors` or `<view>/model.pt` | the state dict as `model.<key>` and the target-statistics tensors as `target_statistics.<path>` |
| `<view>/config.json` | `view`, `global_step`, `resolved_config`, the target statistics with tensor references, Relation's `evaluation_tables` |
| `<view>/calibration.npz` | the readout calibration of the T, RC and O arms (`count_sketch.load_calibration`) |

Sizes of the 30k folder: 88 MB in all, 15 to 20 MB of weights per view; the calibrations and configs are below
100 kB each.

## Upload

The owner runs this; nothing in the repository logs in or uploads on its own.

```bash
huggingface-cli login            # or export HF_TOKEN=...
python scripts/push_to_hub.py --folder outputs/hf/opview-30k --repo-id OWNER/NAME           # private
python scripts/push_to_hub.py --folder outputs/hf/opview-mask25_30k --repo-id OWNER/NAME-mask25
```

`push_to_hub.py` calls `HfApi().create_repo(repo_id, private=..., exist_ok=True)` (private unless `--public`;
an existing repository keeps its visibility), creates the `--revision` branch if it is given (a new branch starts
from the files of `main`, so files the folder does not hold stay there), and `upload_folder` in one commit. It uses whatever credentials `huggingface_hub` finds and never reads, prints or
stores a token. The repository ID is public once visibility is set to public (`--public`).

## Load

```python
from opview.hub import from_pretrained

model = from_pretrained("outputs/hf/opview-30k")        # or a repo id, revision="..."
model.encoders["relation"]                                 # frozen torch module, eval mode
features = model.features("relation", x_uv, ["Fz", "C3", "Cz", "C4", "Pz", "O1", "O2", "Oz"])   # [B, 24576]
```

`from_pretrained(source, views=None, revision=None, device="cpu")` reads a local folder, or downloads
`config.json` and the requested views of a repo id with `huggingface_hub.snapshot_download`. `features` is the T
arm of `scripts/extract_features.py` with the folder's readout settings (bit for bit, `tests/test_hub.py`): µV
windows `[B, C, T]`, resampled to 256 Hz when `sample_rate` differs, positions from 10-05 channel names (or
`xyz`). What it leaves to the caller: filtering (the pretraining stores were band-passed 0.1–75 Hz with 50 and
60 Hz notches over whole recordings, `opview.data.preprocess`), the evaluation reference (`car_rescaled` on
three datasets, `opview.data.compass_datasets.referenced` on a `Cell`), cutting recordings into windows the view
can read (`features.readout.window_options`), and the RC and O arms, which `readout.load_arm` builds from the
original `.pt` checkpoint files. A Relation montage needs the (support, anchors) tables listed in
`relation/config.json`; `scripts/fit_relation_tables.py` adds others to a `.pt` checkpoint, which is then
exported again.

## Release checks

- `scripts/export_hf.py --check` verifies file SHA-256 checksums, exact tensor parity, and ensures no
  exported JSON, Markdown, or calibration metadata contains absolute local paths or IP addresses.
- Pretraining datasets listed in `docs/data.md` retain their respective original licenses.
