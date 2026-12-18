"""The development panel of one view and arm: sketch features of the four development cells, then the readouts
of ``opview.eval.dev_panel``; or, with ``--summary``, the table and transform choice over every result in ``--out``.

Features go through ``scripts/extract_features.py``'s own ``extract`` with the sketch of ``--config``
(``configs/eval/compass.json``; each arm read with ``readout.arm_options``, Relation with ``sketch.relation``, and
its family's ``sketch.standardize``) into ``<out>/features/<name>_<view>/<task>/<view>_<arm>.npy``; an output whose
cell, checkpoint, calibration and sketch hashes still match is reused. Readouts (``--readouts``): ``ridge`` = the closed-form ridge over the six
subject folds plus the identity metrics; ``head`` = the official Compass head on the same folds for every
transform of ``transforms.<view>`` and every ``probe.seeds`` head seed (``probe.rng``, ``probe.epoch_eval``).
Writes ``<out>/<name>_<view>.json`` after every task, with four-task means once all four are in; tasks of an
earlier file with the same arm, hashes, standardize setting and readout settings are kept. ``--arm RC``
is the random initialisation ``readout.load_arm`` builds from the checkpoint's config and statistics, ``O`` the
view's operator; each arm reads its own section of the calibration.

Usage: python scripts/evaluate_dev_panel.py --view dynamics --arm T --checkpoint <dynamics>.pt \
           --calibration <dynamics>.npz --name opview --caches <dev caches> --out <dir> [--readouts ridge head]
       python scripts/evaluate_dev_panel.py --summary --out <dir>
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch

from opview.data import dev_cells
from opview.eval import dev_panel
from opview.features.count_sketch import load_calibration
from opview.features.readout import FAMILY, arm_options, block_widths, standardize_setting

_spec = importlib.util.spec_from_file_location("extract_features", Path(__file__).with_name("extract_features.py"))
extract_features = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(extract_features)
VIEWS = ("waveform", "dynamics", "frequency", "relation", "projective")


def task_features(cell, args, sketch: dict, calibration: dict, provenance: dict, folder: Path) -> dict:
    """The sidecar of ``<folder>/<view>_<arm>.npy``, extracted unless an output of the same identity exists."""
    view, arm, family, samples = args.view, args.arm, FAMILY[args.arm], int(cell.x.shape[2])
    identity = extract_features.write_cell(cell, folder)
    reason = extract_features.not_readable(view, cell.xyz, samples)
    k = sketch["k"][view][family] if isinstance(sketch["k"][view], dict) else sketch["k"][view]
    options = None if reason else arm_options(view, arm, samples, sketch.get("relation", {}))
    widths = sketch["widths"][family][view] if reason else block_widths(sketch["widths"][family][view], options)
    standardize = standardize_setting(sketch, view, arm)
    expected = dict(cell_sha256=identity, checkpoint_sha256=provenance["checkpoint_sha256"],
                    calibration_sha256=provenance["calibration_sha256"],
                    sketch=extract_features.sketch_identity(k, sketch["seed"], widths, standardize))
    sidecar = folder / f"{view}_{arm}.json"
    if not extract_features.reusable(sidecar, expected, reason):
        began = time.time()
        if reason is None:
            note = extract_features.extract(cell, view, arm, options, Path(args.checkpoint), calibration,
                                            sketch["widths"], k, sketch["seed"], folder, args.device, args.cost_budget,
                                            standardize)
        else:
            note = dict(status="n/a", view=view, arm=arm, reason=reason)
        note.update(expected, wall_seconds=round(time.time() - began, 1))
        sidecar.write_text(json.dumps(note, indent=1))
    return json.loads(sidecar.read_text())


def four_task_means(result: dict) -> dict:
    tasks = [t for t in result["tasks"].values() if t["status"] == "ok"]
    out = {}
    if tasks and all("ridge" in t for t in tasks):
        out["ridge"] = dict(
            balanced_accuracy=float(np.mean([t["ridge"]["cross_subject"]["balanced_accuracy"] for t in tasks])),
            subject_variance_fraction=float(np.mean([t["ridge"]["variance_fraction"]["subject"] for t in tasks])),
            label_variance_fraction=float(np.mean([t["ridge"]["variance_fraction"]["label"] for t in tasks])),
            subject_identification=float(np.mean([t["ridge"]["subject_identification"]["accuracy"] for t in tasks])))
    if tasks and all("head" in t for t in tasks):
        out["head"] = {transform: float(np.mean([t["head"][transform]["balanced_accuracy"] for t in tasks]))
                       for transform in tasks[0]["head"]}
    return dict(out, tasks=len(tasks))


def evaluate(args) -> None:
    settings = json.loads(Path(args.config).read_text())
    sketch = settings["sketch"]
    checkpoint, calibration_path = Path(args.checkpoint), Path(args.calibration)
    calibration, calibration_meta = load_calibration(calibration_path)
    provenance = dict(checkpoint=str(checkpoint), checkpoint_sha256=extract_features.sha256(checkpoint),
                      calibration=str(calibration_path), calibration_sha256=extract_features.sha256(calibration_path))
    if calibration_meta.get("checkpoint_sha256") != provenance["checkpoint_sha256"]:
        raise ValueError(f"{calibration_path} was not fitted with {checkpoint}")
    transforms, seeds = settings["transforms"][args.view], args.seeds or settings["probe"]["seeds"]
    result = dict(name=args.name, view=args.view, arm=args.arm, **provenance,
                  standardize=standardize_setting(sketch, args.view, args.arm), panel=dev_panel.SETTINGS,
                  readouts=args.readouts, head=dict(transforms=transforms, seeds=seeds, rng=settings["probe"]["rng"],
                                                    epoch_eval=settings["probe"]["epoch_eval"]),
                  device=args.device, tasks={})
    output = Path(args.out) / f"{args.name}_{args.view}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():                     # keep the other tasks of an earlier run with the same settings
        previous = json.loads(output.read_text())
        previous.setdefault("standardize", "dimension")   # files written before the switch read per dimension
        if all(previous.get(k) == result[k] for k in ("arm", "checkpoint_sha256", "calibration_sha256", "standardize",
                                                       "panel", "readouts", "head")):
            result["tasks"] = {t: v for t, v in previous["tasks"].items() if t not in args.tasks}
    for task in args.tasks:
        cell = dev_cells.load(task, args.caches)
        folder = Path(args.out) / "features" / f"{args.name}_{args.view}" / task
        note = task_features(cell, args, sketch, calibration, provenance, folder)
        y, subjects = np.asarray(cell.y), np.asarray(cell.subjects)
        entry = dict(rows=int(len(y)), subjects=int(len(np.unique(subjects))), class_counts=np.bincount(y).tolist(),
                     cell_sha256=note["cell_sha256"], status=note["status"], sketch=note["sketch"],
                     extraction=dict(seconds=note.get("seconds"), wall_seconds=note.get("wall_seconds"),
                                     rows_without_valid_token=note.get("rows_without_valid_token")))
        del cell
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
        if note["status"] != "ok":
            entry["reason"] = note.get("reason")
        else:
            x = np.load(folder / f"{args.view}_{args.arm}.npy")
            if "ridge" in args.readouts:
                began = time.time()
                entry["ridge"] = dev_panel.evaluate(x, y, subjects, args.device)
                entry["ridge_seconds"] = round(time.time() - began, 1)
            if "head" in args.readouts:
                began = time.time()
                entry["head"] = dev_panel.official_head(x, y, subjects, transforms, seeds, rng=settings["probe"]["rng"],
                                                        epoch_eval=settings["probe"]["epoch_eval"], device=args.device)
                entry["head_seconds"] = round(time.time() - began, 1)
            del x
            if args.drop_features:
                (folder / f"{args.view}_{args.arm}.npy").unlink()
                (folder / f"{args.view}_{args.arm}.json").unlink()
        result["tasks"][task] = entry
        line = [task, entry["status"], f"extract {entry['extraction']['wall_seconds']}s"]
        if "ridge" in entry:
            r = entry["ridge"]
            line += [f"ridge BA {r['cross_subject']['balanced_accuracy']:.4f}",
                     f"subject share {r['variance_fraction']['subject']:.3f}",
                     f"label share {r['variance_fraction']['label']:.4f}",
                     f"subject id {r['subject_identification']['accuracy']:.3f}", f"{entry['ridge_seconds']}s"]
        if "head" in entry:
            line += [f"head {t} {v['balanced_accuracy']:.4f}" for t, v in entry["head"].items()]
            line.append(f"{entry['head_seconds']}s")
        print(*line, flush=True)
        output.write_text(json.dumps(result, indent=1))
    if set(result["tasks"]) == set(dev_cells.TASKS):
        result["mean"] = four_task_means(result)
        print("four-task mean", json.dumps(result["mean"]), flush=True)
    output.write_text(json.dumps(result, indent=1))


def summarise(out: Path) -> dict:
    """Balanced accuracy per (name, view, arm, readout, transform, task) and the four-task means of every complete
    result in ``out``, and per view ``dev_panel.transform_choice`` over the arms' head results (one file per arm)."""
    rows, views = [], {}
    for path in sorted(out.glob("*.json")):
        result = json.loads(path.read_text())
        if "tasks" not in result or "mean" not in result:
            continue
        key = dict(name=result["name"], view=result["view"], arm=result["arm"],
                   standardize=result.get("standardize", "dimension"))
        for task, entry in result["tasks"].items():
            if "ridge" in entry:
                rows.append(dict(key, readout="ridge", transform="zscore", task=task,
                                 balanced_accuracy=entry["ridge"]["cross_subject"]["balanced_accuracy"]))
            for transform, value in entry.get("head", {}).items():
                rows.append(dict(key, readout="head", transform=transform, task=task,
                                 balanced_accuracy=value["balanced_accuracy"], sd=value["sd"]))
        if "ridge" in result["mean"]:
            rows.append(dict(key, readout="ridge", transform="zscore", task="mean",
                             balanced_accuracy=result["mean"]["ridge"]["balanced_accuracy"]))
        for transform, value in result["mean"].get("head", {}).items():
            rows.append(dict(key, readout="head", transform=transform, task="mean", balanced_accuracy=value))
            views.setdefault(result["view"], {}).setdefault(result["arm"], []).append((path.name, transform, value))
    choice = {}
    for view, arms in sorted(views.items()):
        files = {arm: sorted({name for name, _, _ in entries}) for arm, entries in arms.items()}
        means = {arm: {t: v for _, t, v in entries} for arm, entries in arms.items()}
        if all(len(f) == 1 for f in files.values()) and all({"colstd", "zscore"} <= set(m) for m in means.values()):
            choice[view] = dict(dev_panel.transform_choice(means), files=files, complete=set(arms) == {"T", "RC", "O"})
        else:
            choice[view] = dict(files=files, note="needs one result per arm with colstd and zscore head runs")
    summary = dict(rows=rows, transform_choice=choice)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--summary", action="store_true", help="only summarise the results in --out")
    parser.add_argument("--view", choices=VIEWS)
    parser.add_argument("--arm", choices=("T", "RC", "O"))
    parser.add_argument("--checkpoint")
    parser.add_argument("--calibration", help="the view's calibration .npz, fitted with --checkpoint")
    parser.add_argument("--name", help="arm name in the output file, e.g. opview, baseline_s0, random, operator")
    parser.add_argument("--caches", help="folder holding the development cells")
    parser.add_argument("--out", required=True)
    parser.add_argument("--tasks", nargs="*", default=list(dev_cells.TASKS), choices=dev_cells.TASKS)
    parser.add_argument("--readouts", nargs="+", default=["ridge", "head"], choices=("ridge", "head"))
    parser.add_argument("--seeds", nargs="*", type=int, help="head seeds (default: the config's probe.seeds)")
    parser.add_argument("--config", default="configs/eval/compass.json")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cost-budget", type=int, default=1 << 21, help="channels x samples per encoder batch")
    parser.add_argument("--drop-features", action="store_true", help="delete each task's features after its readouts")
    args = parser.parse_args()
    if args.summary:
        print(json.dumps(summarise(Path(args.out))["transform_choice"], indent=1))
        return
    missing = [n for n in ("view", "arm", "checkpoint", "calibration", "name", "caches") if getattr(args, n) is None]
    if missing:
        parser.error(f"missing {missing}")
    evaluate(args)


if __name__ == "__main__":
    main()
