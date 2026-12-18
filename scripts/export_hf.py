"""Assemble a Hugging Face model folder from one checkpoint set of ``weights/``, or check such a folder.

Per view of the set (``<view>.pt``; Relation ``relation.pt``, carrying the evaluation montages' tables) the
checkpoint and its calibration (``calibration/<set>/<view>.npz``) must match their sha256 and size in
``weights/MANIFEST.tsv`` and ``weights/calibration/MANIFEST.tsv``, and the calibration must name the
checkpoint's sha256. The folder gets, in the format of ``opview.hub`` (``safetensors`` when the package is
importable, else ``torch``): ``<view>/model.*``, ``<view>/config.json``, ``<view>/calibration.npz`` (local paths in
provenance reduced to file names), ``LICENSE``, ``README.md`` (the model card ``docs/huggingface_model_card.md``
with parameter counts, files and sizes filled in) and ``config.json`` (set, views, format, code commit, readout
settings of ``configs/eval/compass.json``, per-view provenance, every file's sha256 and size). One set per folder:
``--set mask25_30k`` writes the masked Frequency, Relation and Projective into their own folder.

After writing, ``check`` reloads every view and requires every tensor, the statistics, the configs and the
calibration arrays to equal the source files exactly, every file to match ``config.json``, and no text file to
hold an absolute local path or an IP address. ``--check FOLDER`` runs only that.

Usage: python scripts/export_hf.py [--set 30k] [--out outputs/hf/opview-30k] [--repo-id ID] [--code-url URL]
       python scripts/export_hf.py --check outputs/hf/opview-30k
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch

from opview.features.count_sketch import load_calibration, save_calibration
from opview.hub import FORMATS, VIEWS, read_view, redact_paths, redact_payload_metadata, write_view
from opview.models.build import from_payload

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights"
LEAKS = re.compile(r"(?<![\w.])/(?:home|media|mnt|root|Users|tmp)/|\b(?:\d{1,3}\.){3}\d{1,3}\b")
SET_NOTES = {
    "30k": "This folder holds the primary five-view release (`30k`): Waveform masked reconstruction, Dynamics "
           "future-change prediction, and Frequency, Relation, and Projective autoencoders.",
    "mask25_30k": "This folder holds the 25%-masked variant set (`mask25_30k`): Frequency, Relation, and Projective "
                  "pretrained as masked autoencoders (25% of operator units hidden) under the same architecture, "
                  "61-source zero-exposure corpus, and 30,000-step schedule as the primary autoencoders (Waveform "
                  "and Dynamics are shared with the primary `30k` set).",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 26), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest(path: Path) -> dict[str, dict]:
    """Rows of a MANIFEST.tsv keyed by ``repo_path``."""
    with path.open(newline="") as handle:
        return {row["repo_path"]: row for row in csv.DictReader(handle, delimiter="\t")
                if row["repo_path"] != "not in git"}


def _logical_key(path: Path, weights_root: Path | None = None) -> str:
    base = Path(weights_root or WEIGHTS).resolve()
    rel = path.resolve().relative_to(base).as_posix()
    return f"weights/{rel}"


def verified(path: Path, rows: dict, weights_root: Path | None = None) -> dict:
    """The manifest row of ``path`` after checking its sha256 and size."""
    key = _logical_key(path, weights_root)
    if key not in rows:
        raise KeyError(f"{key} is not in the manifest")
    digest, size = sha256(path), path.stat().st_size
    if digest != rows[key]["sha256"] or size != int(rows[key]["bytes"]):
        raise ValueError(f"{key}: sha256 {digest} and {size} bytes, the manifest says {rows[key]['sha256']} and "
                         f"{rows[key]['bytes']}")
    return rows[key]


def sources(checkpoint_set: str, weights_root: Path | None = None) -> dict[str, tuple[Path, Path]]:
    """``{view: (checkpoint, calibration)}`` of the set, in ``VIEWS`` order."""
    base = Path(weights_root or WEIGHTS)
    out = {view: (base / checkpoint_set / f"{view}.pt", base / "calibration" / checkpoint_set / f"{view}.npz")
           for view in VIEWS}
    out = {view: paths for view, paths in out.items() if paths[0].exists()}
    if not out:
        raise FileNotFoundError(f"no checkpoint in {base / checkpoint_set}")
    return out


def same(a, b, where: str) -> None:
    """Raise unless ``a`` and ``b`` are equal in structure, types, dtypes, shapes and every bit."""
    if isinstance(a, torch.Tensor):
        equal = (isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape
                 and torch.equal(a.contiguous().reshape(-1).view(torch.uint8),
                                 b.contiguous().reshape(-1).view(torch.uint8)))
    elif isinstance(a, np.ndarray):
        equal = isinstance(b, np.ndarray) and a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    elif isinstance(a, dict):
        if not isinstance(b, dict) or set(a) != set(b):
            raise ValueError(f"{where}: keys differ")
        for key in a:
            same(a[key], b[key], f"{where}.{key}")
        return
    elif isinstance(a, list):
        if not isinstance(b, list) or len(a) != len(b):
            raise ValueError(f"{where}: lengths differ")
        for index, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{where}.{index}")
        return
    else:
        equal = type(a) is type(b) and (a == b or a != a and b != b)
    if not equal:
        raise ValueError(f"{where} differs from the source")


def git_commit() -> tuple[str, bool]:
    """HEAD of the code repository and whether its tracked files are unmodified."""
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True)
    status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True,
                            text=True, check=True)
    return head.stdout.strip(), not status.stdout.strip()


def table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows])


def megabytes(size: int) -> str:
    return f"{size / 1e6:.1f} MB"


def model_card(template: str, config: dict, source: str, code_url: str | None) -> str:
    views = config["per_view"]
    view_rows = [[view.capitalize(), info["objective"], f"{info['parameters']:,}", f"{info['feature_width']:,}",
                  megabytes(config["files"][info["files"]["weights"]]["bytes"])] for view, info in views.items()]
    files = [[f"`{path}`", megabytes(entry["bytes"]) if entry["bytes"] >= 1e5 else f"{entry['bytes'] / 1e3:.1f} kB"]
             for path, entry in config["files"].items()]
    install = ("Install the `opview` package from the code repository with the optional `hub` dependencies:\n\n"
               f"```bash\npip install \"opview[hub] @ git+{code_url}\"\n```" if code_url else
               "Install the `opview` package from the official repository (`pip install -e \".[hub]\"`).")
    tables = config["per_view"].get("relation", {}).get("tables")
    fields = dict(set_note=SET_NOTES.get(config["checkpoint_set"], f"Checkpoint set `{config['checkpoint_set']}`."),
                  install=install, source=source, format=config["format"], code_commit=config["code_commit"],
                  checkpoint_set=config["checkpoint_set"],
                  total_parameters=f"{sum(info['parameters'] for info in views.values()):,}",
                  views_table=table(["View", "Objective", "Parameters", "Feature width", "Weights"], view_rows),
                  files_table=table(["File", "Size"], files),
                  relation_tables=", ".join(f"({s}, {k})" for s, k in tables) if tables else "no Relation tables")
    for name, value in fields.items():
        template = template.replace("{{" + name + "}}", value)
    if "{{" in template:
        raise ValueError(f"unfilled field in the model card: {template[template.index('{{'):][:40]}")
    return template


def export(checkpoint_set: str, out: Path, *, fmt: str = "auto", repo_id: str | None = None,
           code_url: str | None = None, weights_root: Path | None = None,
           eval_config: Path = ROOT / "configs/eval/compass.json",
           template: Path = ROOT / "docs/huggingface_model_card.md") -> dict:
    """Write and check the folder; returns its ``config.json``."""
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    if fmt == "auto":
        fmt = "safetensors" if importlib.util.find_spec("safetensors") else "torch"
    checkpoints = manifest(WEIGHTS / "MANIFEST.tsv")
    calibrations = manifest(WEIGHTS / "calibration/MANIFEST.tsv")
    readout = json.loads(eval_config.read_text())["sketch"]
    commit, clean = git_commit()
    per_view = {}
    for view, (checkpoint, calibration) in sources(checkpoint_set, weights_root).items():
        row = verified(checkpoint, checkpoints, weights_root)
        calibration_row = verified(calibration, calibrations, weights_root)
        arrays, meta = load_calibration(calibration)
        if meta.get("checkpoint_sha256") != row["sha256"]:
            raise ValueError(f"{calibration} was not fitted on {checkpoint}")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if payload["view"] != view:
            raise ValueError(f"{checkpoint} holds {payload['view']}, not {view}")
        files = write_view(payload, out, fmt)
        save_calibration(out / view / "calibration.npz", arrays, redact_paths(meta))
        k = readout["k"][view]
        info = dict(objective=row["objective_mask"], global_step=payload["global_step"],
                    trained_config=row["config"],
                    feature_width=k["encoder"] if isinstance(k, dict) else k,
                    files=dict(weights=files[0].relative_to(out).as_posix(), config=f"{view}/config.json",
                               calibration=f"{view}/calibration.npz"),
                    source=dict(path=row["repo_path"], sha256=row["sha256"], bytes=int(row["bytes"])),
                    calibration_source=dict(path=calibration_row["repo_path"], sha256=calibration_row["sha256"],
                                            bytes=int(calibration_row["bytes"])))
        if view == "relation":
            pooled = payload["target_statistics"]["pooled"]
            info["tables"] = sorted([t["support_seconds"], t["anchors"]] for t in pooled)
        per_view[view] = info
    shutil.copyfile(ROOT / "LICENSE", out / "LICENSE")
    config = dict(name="OpView", checkpoint_set=checkpoint_set, views=list(per_view), format=fmt,
                  code_commit=commit, code_tree_clean=clean,
                  input=dict(unit="microvolt", sample_rate_hz=256, layout="[B, C, T]",
                             electrode_positions="standard_1005 direction of each channel name x 0.085 m"),
                  readout=readout, per_view=per_view)
    config["files"] = listing(out)
    for view, info in per_view.items():
        info["parameters"] = parameters(out, view, fmt)
    (out / "README.md").write_text(model_card(template.read_text(), config, repo_id or out.name, code_url))
    config["files"] = listing(out)
    (out / "config.json").write_text(json.dumps(config, indent=1) + "\n")
    check(out, weights_root=weights_root)
    return config


def listing(folder: Path) -> dict[str, dict]:
    """sha256 and size of every file but ``config.json`` at the top."""
    return {path.relative_to(folder).as_posix(): dict(sha256=sha256(path), bytes=path.stat().st_size)
            for path in sorted(folder.rglob("*")) if path.is_file() and path != folder / "config.json"}


def parameters(folder: Path, view: str, fmt: str) -> int:
    """Parameters of the encoder rebuilt from the folder (training-only heads included)."""
    return sum(p.numel() for p in from_payload(read_view(folder, view, fmt))[1].parameters())


def _resolve_source(repo_path: str, weights_root: Path | None) -> Path:
    if weights_root is not None and repo_path.startswith("weights/"):
        return Path(weights_root) / repo_path.removeprefix("weights/")
    return ROOT / repo_path


def check(folder: Path, *, weights_root: Path | None = None) -> None:
    """Every file as ``config.json`` lists it, no local path or address in text, every view equal to its source."""
    folder = Path(folder)
    config = json.loads((folder / "config.json").read_text())
    if listing(folder) != config["files"]:
        raise ValueError(f"{folder}: files differ from config.json")
    texts = [folder / "config.json"] + [folder / name for name in config["files"] if name.endswith((".json", ".md"))]
    for path in texts:
        if LEAKS.search(path.read_text()):
            raise ValueError(f"{path} holds a local path or an address: {LEAKS.search(path.read_text()).group(0)}")
    for view, info in config["per_view"].items():
        source = _resolve_source(info["source"]["path"], weights_root)
        if sha256(source) != info["source"]["sha256"]:
            raise ValueError(f"{source} is not the file this folder was exported from")
        expected = redact_payload_metadata(torch.load(source, map_location="cpu", weights_only=True))
        exported = read_view(folder, view, config["format"])
        same(exported, expected, view)
        from_payload(exported)
        arrays, meta = load_calibration(folder / view / "calibration.npz")
        if LEAKS.search(json.dumps(meta)):
            raise ValueError(f"{view}/calibration.npz: meta holds a local path or an address")
        source_cal = _resolve_source(info["calibration_source"]["path"], weights_root)
        source_arrays, source_meta = load_calibration(source_cal)
        same({arm: {key: [c.mu, np.asarray(c.scale), c.count] for key, c in blocks.items()}
              for arm, blocks in arrays.items()},
             {arm: {key: [c.mu, np.asarray(c.scale), c.count] for key, c in blocks.items()}
              for arm, blocks in source_arrays.items()}, f"{view} calibration")
        same(meta, redact_paths(source_meta), f"{view} calibration meta")
    print(f"{folder}: {len(config['files'])} files match config.json; {', '.join(config['per_view'])} equal their "
          f"sources ({config['format']})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", default="30k", help="checkpoint set under weights/ (default: 30k)")
    parser.add_argument("--weights-root", type=Path, default=None,
                        help="directory holding <set>/<view>.pt and calibration/<set>/<view>.npz (default: weights/)")
    parser.add_argument("--out", help="output folder (default outputs/hf/opview-<set>); must be absent or empty")
    parser.add_argument("--format", choices=("auto",) + tuple(FORMATS), default="auto",
                        help="auto: safetensors when importable, else torch")
    parser.add_argument("--repo-id", help="the repo id the model card's example loads (default: the output folder)")
    parser.add_argument("--code-url", help="git URL of the code repository for the card's install line")
    parser.add_argument("--check", metavar="FOLDER", help="only check an exported folder")
    args = parser.parse_args()
    if args.check:
        check(Path(args.check), weights_root=args.weights_root)
        return
    out = Path(args.out or ROOT / "outputs" / "hf" / f"opview-{args.set}")
    config = export(args.set, out, fmt=args.format, repo_id=args.repo_id, code_url=args.code_url,
                    weights_root=args.weights_root)
    print(f"{out}: {config['format']}, views {', '.join(config['views'])}, "
          f"{sum(v['parameters'] for v in config['per_view'].values()):,} parameters", flush=True)


if __name__ == "__main__":
    main()
