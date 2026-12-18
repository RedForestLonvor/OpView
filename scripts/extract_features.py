"""Stream one evaluation dataset through every view and arm into fixed-width sketch features.

Writes ``<out>/<dataset>/<view>_<arm>.npy`` (float32 ``[N, k]`` memory maps, k per view) with a ``.json``
sidecar each, and once per dataset ``y.npy``, ``subjects.npy``, ``usage.npy`` (SEED, CHB-MIT),
``image_features.npy`` (Things-EEG2) and ``cell.json`` (task, metric, split method, CHB-MIT build
and ``cell_sha256``, a hash of the cell's arrays and channel names). A view that cannot read the
dataset's montage or window length (``not_readable``: Projective on fewer than 4 channels or a
montage without a scalp chart, Relation on fewer than 3 channels, no Frequency atom or Relation
support for the window) gets a sidecar with ``status: n/a`` and that reason; any other error
stops the script. Each arm reads the windows with ``readout.arm_options`` (Relation: the config's
``sketch.relation`` switches) and applies its calibration as ``sketch.standardize`` sets for its
family and view; ``sketch.k.<view>`` is a number or one per family (``encoder``, ``operator``).
Every view reads the cell under the evaluation reference the config's ``reference`` table gives the
dataset and view (``compass_datasets.reference_rule``; ``recorded``, ``car`` or ``car_rescaled``,
applied by ``compass_datasets.referenced``); ``cell.json`` and the labels describe the cell as loaded.
A sidecar records the hashes of the cell, checkpoint, calibration and feature file, the reference
(rule, k and the referenced cell's hash) and the sketch settings; on a rerun an output is reused
only when all of them still match, otherwise it is recomputed. The labels of a folder that already
holds features are never rewritten: a different cell there is an error.

Usage: python scripts/extract_features.py --dataset bnci2014008 --checkpoints <dir of view.pt> \
           --calibration <dir of view.npz> --out features [--views ...] [--arms T RC O]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from opview.data import compass_datasets
from opview.data.compass_datasets import cell_sha256
from opview.features.count_sketch import load_calibration
from opview.features.readout import (ARMS, FAMILY, Readout, arm_options, arm_tokens, block_widths, load_arm,
                                     standardize_setting, window_options)
from opview.operators.scalp_harmonics import resolve_chart


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 26), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_cell(cell, folder: Path) -> str:
    """Write the cell's labels and ``cell.json`` unless the folder already holds this cell; returns its hash.

    A folder that holds features of a different cell is refused rather than relabelled."""
    identity = cell_sha256(cell)
    existing = folder / "cell.json"
    if existing.exists():
        if json.loads(existing.read_text()).get("cell_sha256") == identity:
            return identity
        features = sorted(f for f in folder.glob("*.npy") if f.stem.rsplit("_", 1)[-1] in ARMS)
        if features:
            raise ValueError(f"{folder} holds features of a different cell ({features[0].name}, ...); "
                             "extract into a new --out or remove them")
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "y.npy", cell.y)
    np.save(folder / "subjects.npy", cell.subjects)
    optional = dict(usage=None if cell.usage is None else np.asarray(cell.usage).astype("U10"),
                    image_features=None if getattr(cell, "image_features", None) is None
                    else np.asarray(cell.image_features, dtype=np.float32))
    for name, array in optional.items():   # a file of an earlier cell must not outlive it
        if array is None:
            (folder / f"{name}.npy").unlink(missing_ok=True)
        else:
            np.save(folder / f"{name}.npy", array)
    meta = {k: cell.meta[k] for k in ("name", "task", "metric", "split_method", "channel_names", "build")
            if k in cell.meta}
    meta.update(rows=int(len(cell.y)), channels=int(cell.x.shape[1]), samples=int(cell.x.shape[2]),
                subjects=int(len(np.unique(cell.subjects))), cell_sha256=identity)
    existing.write_text(json.dumps(meta, indent=1))
    return identity


def not_readable(view: str, xyz: np.ndarray, samples: int) -> str | None:
    """Why ``view`` cannot read this montage and window length (the only cases that become n/a), or None."""
    try:
        window_options(view, samples)                       # no Frequency atom or Relation support fits
        if view == "relation" and len(xyz) < 3:
            raise ValueError("relation needs at least 3 channels")
        if view == "projective":
            resolve_chart(torch.as_tensor(np.asarray(xyz, dtype=np.float32)))   # at least 4 channels, a chart
    except ValueError as error:
        return str(error)
    return None


def sketch_identity(k: int, seed: int, widths: dict, standardize: str) -> dict:
    """The sketch settings a feature file depends on; ``standardize`` is named only when it is not the
    per-dimension default, so features extracted before the switch existed keep their identity."""
    identity = dict(k=k, seed=seed, widths=widths)
    return identity if standardize == "dimension" else dict(identity, standardize=standardize)


def reusable(sidecar: Path, expected: dict, reason: str | None = None) -> bool:
    """An earlier output still stands: same hashes and sketch settings, and either the same n/a ``reason`` or
    (``reason`` None) an ok output whose feature file is the one recorded."""
    if not sidecar.exists():
        return False
    note = json.loads(sidecar.read_text())
    if any(note.get(k) != v for k, v in expected.items()):
        return False
    if reason is not None:
        return note.get("status") == "n/a" and note.get("reason") == reason
    features = sidecar.with_suffix(".npy")
    return (note.get("status") == "ok" and features.exists()
            and features.stat().st_size == note.get("feature_bytes"))


def extract(cell, view: str, arm: str, options: dict, checkpoint: Path, calibration: dict, widths: dict, k: int,
            seed: int, folder: Path, device: str, cost_budget: int, standardize: str = "dimension") -> dict:
    """Write one ``<view>_<arm>.npy`` read with the arm's ``options`` and ``standardize``; returns its sidecar."""
    samples = int(cell.x.shape[2])
    model, config = load_arm(view, arm, checkpoint, device)
    readout = Readout(view, arm, calibration, widths, seed, options, standardize)
    if readout.width != k:
        raise ValueError(f"{view} {arm}: sketch widths sum to {readout.width}, not k = {k}")
    xyz = torch.as_tensor(np.asarray(cell.xyz, dtype=np.float32), device=device)
    rows = len(cell.y)
    batch = max(1, cost_budget // (cell.x.shape[1] * samples))
    partial = folder / f"{view}_{arm}.partial.npy"
    out = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=(rows, readout.width))
    empty: dict[str, int] = {}
    timing = dict(encode=0.0, sketch=0.0)
    start = 0
    while start < rows:
        stop = min(start + batch, rows)
        try:
            began = time.time()
            x = torch.as_tensor(np.asarray(cell.x[start:stop], dtype=np.float32), device=device)
            tokens = arm_tokens(view, arm, model, config, x, xyz, options)
            if x.is_cuda:
                torch.cuda.synchronize()
            timing["encode"] += time.time() - began
        except torch.OutOfMemoryError:
            if batch == 1:
                raise
            batch = max(1, batch // 2)
            torch.cuda.empty_cache()
            continue
        began = time.time()
        values, missing = readout(tokens)
        timing["sketch"] += time.time() - began
        out[start:stop] = values
        for name, count in missing.items():
            empty[name] = empty.get(name, 0) + count
        start = stop
        del tokens
    out.flush()
    del out
    final = folder / f"{view}_{arm}.npy"
    partial.rename(final)
    return dict(status="ok", view=view, arm=arm, shape=[rows, readout.width], options=options,
                rows_without_valid_token=empty, batch=batch, feature_sha256=sha256(final),
                feature_bytes=final.stat().st_size, seconds={k: round(v, 1) for k, v in timing.items()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=compass_datasets.DATASETS)
    parser.add_argument("--checkpoints", required=True, help="directory holding <view>.pt")
    parser.add_argument("--calibration", required=True, help="directory holding <view>.npz")
    parser.add_argument("--out", default="features")
    parser.add_argument("--config", default="configs/eval/compass.json")
    parser.add_argument("--cache", help="the dataset's cache file (default: $OPVIEW_CACHE_ROOT/<cache name>)")
    parser.add_argument("--chbmit-build", choices=tuple(compass_datasets.CHBMIT_BUILDS), default=None,
                        help="CHB-MIT only: 'aligned' = chbmit_aligned.npz, the generator with its seizure-time "
                             "parsing fixed, 29,841 windows (default); 'paper' = unmodified "
                             "Compass generator (27,436 windows); 'corrected' = "
                             "chbmit_corrected.npz, 29,410 windows")
    parser.add_argument("--views", nargs="*", help="default: the config's views")
    parser.add_argument("--arms", nargs="*", help="default: the config's arms")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cost-budget", type=int, default=1 << 21, help="channels x samples per encoder batch")
    args = parser.parse_args()
    if args.chbmit_build is not None and args.dataset != "chbmit":
        parser.error("--chbmit-build applies to chbmit only")
    args.chbmit_build = args.chbmit_build or ("aligned" if args.dataset == "chbmit" else "paper")

    settings = json.loads(Path(args.config).read_text())
    config = settings["sketch"]
    folder = Path(args.out) / args.dataset
    began = time.time()
    cell = compass_datasets.load(args.dataset, args.cache, chbmit_build=args.chbmit_build)
    identity = write_cell(cell, folder)
    print(f"{args.dataset}: {cell.x.shape} loaded in {time.time() - began:.0f}s", flush=True)
    references = {}                         # rule -> (referenced cell, record), each rule applied once
    for view in args.views or settings["views"]:
        rule = compass_datasets.reference_rule(settings.get("reference", {}), args.dataset, view)
        if rule not in references:
            references[rule] = compass_datasets.referenced(cell, rule)
            print(f"{args.dataset}: reference {rule}, k {references[rule][1]['k']}", flush=True)
        view_cell, reference = references[rule]
        calibration_path = Path(args.calibration) / f"{view}.npz"
        calibration, calibration_meta = load_calibration(calibration_path)
        checkpoint = Path(args.checkpoints) / f"{view}.pt"
        checkpoint_digest, calibration_digest = sha256(checkpoint), sha256(calibration_path)
        if calibration_meta.get("checkpoint_sha256") != checkpoint_digest:
            raise ValueError(f"{calibration_path} was not fitted with {checkpoint}")
        reason = not_readable(view, cell.xyz, int(cell.x.shape[2]))
        for arm in args.arms or settings["arms"]:
            sidecar = folder / f"{view}_{arm}.json"
            family = FAMILY[arm]
            k = config["k"][view][family] if isinstance(config["k"][view], dict) else config["k"][view]
            options = None if reason else arm_options(view, arm, int(cell.x.shape[2]), config.get("relation", {}))
            widths = config["widths"][family][view] if reason else block_widths(config["widths"][family][view], options)
            standardize = standardize_setting(config, view, arm)
            expected = dict(cell_sha256=identity, reference=reference, checkpoint_sha256=checkpoint_digest,
                            calibration_sha256=calibration_digest,
                            sketch=sketch_identity(k, config["seed"], widths, standardize))
            if reusable(sidecar, expected, reason):
                continue
            began = time.time()
            if reason is None:
                note = extract(view_cell, view, arm, options, checkpoint, calibration, config["widths"], k,
                               config["seed"], folder, args.device, args.cost_budget, standardize)
            else:
                (folder / f"{view}_{arm}.npy").unlink(missing_ok=True)
                note = dict(status="n/a", view=view, arm=arm, reason=reason)
            note.update(expected, checkpoint=str(checkpoint), calibration=str(calibration_path),
                        wall_seconds=round(time.time() - began, 1))
            sidecar.write_text(json.dumps(note, indent=1))
            print(view, arm, note["status"], note.get("shape", note.get("reason")), note.get("seconds", ""),
                  f"{note['wall_seconds']}s", flush=True)
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
