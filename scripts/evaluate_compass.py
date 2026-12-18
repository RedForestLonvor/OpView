"""Frozen Compass probes of every dataset x view x arm x protocol x transform x head seed, then one summary CSV.

The transforms of each view are the config's ``transforms.<view>`` (``raw``, ``colstd``, ``zscore``).

Reads ``<features>/<dataset>/`` as written by ``extract_features.py``; a view and arm without a
sidecar there (not extracted) is not probed. Each run writes
``<out>/runs/<dataset>/<protocol>/<view>_<arm>__<transform>__seed<s>.json`` (per-split Compass
metrics, or the reason it is n/a or failed) together with its identity: the hashes of cell,
checkpoint, calibration and feature file from the sidecar, and every probe setting the result
depends on (``PROBE_RECIPE``, ``probe.rng``, ``probe.epoch_eval``, the dataset's within-subject
split for within runs, and the device type). A run file is reused only while its identity is the
one the present features, config and ``--device`` give; otherwise the run is redone. A failed
run is recorded and not retried unless ``--retry-failed``. Split the suite over processes with
``--shard i/n``. A protocol the config marks n/a for a dataset (``"within": null`` with its
``within_na`` reason) is recorded as n/a without probing.
``<out>/summary.csv`` covers the runs the config plans on every dataset with a ``cell.json``:
per dataset, protocol, transform, view and reported metric, the mean and sd over head seeds of
each arm (the split-mean metric; classification and matching in percent) and the seed-paired
differences T-RC and T-O. Runs that are not extracted, not run, stale, n/a or failed are left out
of the numbers and named in ``notes``; run files the config does not plan are ignored.

Usage: python scripts/evaluate_compass.py --features features --out results/compass [--shard 0/4]
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from opview.eval.frozen import PROTOCOLS, score
from opview.eval.head import PROBE_RECIPE

REPORTED = {"classification": ("balanced_accuracy",), "regression": ("RMSE", "CORR"),
            "matching": ("v2_top1", "global_top5")}
PERCENT = {"classification": True, "regression": False, "matching": True}
LOWER_IS_BETTER = {"RMSE", "MSE", "MAE"}
FEATURE_IDENTITY = ("status", "cell_sha256", "checkpoint_sha256", "calibration_sha256", "feature_sha256")


def dataset_inputs(folder: Path) -> dict:
    cell = json.loads((folder / "cell.json").read_text())
    optional = {name: np.load(folder / f"{name}.npy") if (folder / f"{name}.npy").exists() else None
                for name in ("usage", "image_features")}
    return dict(cell=cell, targets=np.load(folder / "y.npy"), subjects=np.load(folder / "subjects.npy"), **optional)


def plan(config: dict, dataset: str, protocols, views, arms, seeds) -> list[dict]:
    """One dataset's runs in order: protocols x views x arms x the view's transforms x seeds.

    A ``null`` within-subject split is planned (and recorded n/a) only when it has a ``within_na`` reason."""
    spec = config["datasets"][dataset]
    return [dict(dataset=dataset, protocol=protocol, view=view, arm=arm, transform=transform, seed=int(seed))
            for protocol in protocols if protocol != "within" or spec["within"] is not None or spec.get("within_na")
            for view in views for arm in arms for transform in config["transforms"][view] for seed in seeds]


def sidecar_path(features: Path, run: dict) -> Path:
    return features / run["dataset"] / f"{run['view']}_{run['arm']}.json"


def planned_runs(config: dict, features: Path, args) -> list[dict]:
    """The runs to execute: config datasets with a ``cell.json``, narrowed by the command line, of the
    views and arms that were extracted (have a sidecar)."""
    runs = []
    for dataset in config["datasets"]:
        if (args.datasets and dataset not in args.datasets) or not (features / dataset / "cell.json").exists():
            continue
        runs += [run for run in plan(config, dataset, args.protocols, args.views or config["views"],
                                     args.arms or config["arms"], args.seeds or config["probe"]["seeds"])
                 if sidecar_path(features, run).exists()]
    return runs


def run_path(out: Path, run: dict) -> Path:
    return (out / "runs" / run["dataset"] / run["protocol"]
            / f"{run['view']}_{run['arm']}__{run['transform']}__seed{run['seed']}.json")


def not_applicable(config: dict, run: dict) -> str | None:
    """The config's reason when this protocol does not apply to the dataset."""
    spec = config["datasets"][run["dataset"]]
    return spec.get("within_na") if run["protocol"] == "within" and spec["within"] is None else None


def identity(config: dict, features: Path, run: dict, device: str) -> dict | None:
    """Everything a run's result depends on besides its keys (None: the view and arm were not extracted)."""
    reason = not_applicable(config, run)
    if reason:
        return dict(not_applicable=reason)
    sidecar = sidecar_path(features, run)
    if not sidecar.exists():
        return None
    note = json.loads(sidecar.read_text())
    within = config["datasets"][run["dataset"]]["within"] if run["protocol"] == "within" else None
    return dict(features={key: note.get(key) for key in FEATURE_IDENTITY},
                probe=dict(PROBE_RECIPE, rng=config["probe"]["rng"], epoch_eval=config["probe"]["epoch_eval"],
                           within=within, device=torch.device(device).type))


def current(record: dict, config: dict, features: Path, device: str) -> bool:
    """The run file is the one the present features, config and device would write."""
    expected = identity(config, features, record, device)
    return expected is not None and record.get("identity") == expected


def needs_run(path: Path, config: dict, features: Path, device: str, retry_failed: bool) -> bool:
    """No run file, a stale one, or a failed one that ``--retry-failed`` asks to redo."""
    if not path.exists():
        return True
    record = json.loads(path.read_text())
    return not current(record, config, features, device) or (record["status"] == "failed" and retry_failed)


def load_matrix(path: Path, memory_limit: float) -> np.ndarray:
    """The feature array, read into memory when it fits under ``memory_limit`` GiB, else memory-mapped."""
    matrix = np.load(path, mmap_mode="r")
    return np.array(matrix) if matrix.nbytes <= memory_limit * (1 << 30) else matrix


def execute(run: dict, config: dict, features: Path, inputs: dict, device: str, matrices: dict,
            memory_limit: float) -> dict:
    folder = features / run["dataset"]
    record = dict(run, task=inputs["cell"]["task"], metric=inputs["cell"]["metric"],
                  identity=identity(config, features, run, device))
    reason = not_applicable(config, run)
    if reason:
        return dict(record, status="n/a", reason=reason)
    sidecar = json.loads(sidecar_path(features, run).read_text())
    if sidecar["status"] != "ok":
        return dict(record, status="n/a", reason=sidecar["reason"])
    if sidecar.get("cell_sha256") != inputs["cell"].get("cell_sha256"):
        raise RuntimeError(f"{folder}: {run['view']}_{run['arm']} was extracted from another cell; re-extract it")
    within = config["datasets"][run["dataset"]]["within"]
    if run["protocol"] == "within" and (within == "usage") != (inputs["usage"] is not None):
        raise ValueError(f"{run['dataset']}: the config says within={within!r} but usage.npy is "
                         f"{'present' if inputs['usage'] is not None else 'absent'}")
    path = folder / f"{run['view']}_{run['arm']}.npy"
    if path not in matrices:
        matrices.clear()
        matrices[path] = load_matrix(path, memory_limit)
    matrix = matrices[path]
    if matrix.shape[0] != len(inputs["targets"]) or matrix.shape[0] != len(inputs["subjects"]):
        raise RuntimeError(f"{path}: {matrix.shape[0]} feature rows for {len(inputs['targets'])} labels")
    probe = config["probe"]
    began = time.time()
    try:
        result = score(matrix, inputs["targets"], inputs["subjects"], run["protocol"], run["transform"], run["seed"],
                       method=inputs["cell"]["split_method"], fraction=None if within == "usage" else within,
                       rng=probe["rng"], task=inputs["cell"]["task"], usage=inputs["usage"],
                       image_features=inputs["image_features"], device=device, epoch_eval=probe["epoch_eval"])
    except (ValueError, torch.OutOfMemoryError) as error:   # e.g. a few-shot split without test rows
        return dict(record, status="failed", reason=f"{type(error).__name__}: {error}")
    return dict(record, status="ok", width=int(matrix.shape[1]), seconds=round(time.time() - began, 1), **result)


def summarise(out: Path, config: dict, features: Path, device: str) -> Path:
    """One row per dataset, protocol, transform, view and reported metric of the config's plan; arms as columns."""
    groups: dict[tuple, dict] = {}
    for dataset in config["datasets"]:
        cell = features / dataset / "cell.json"
        if not cell.exists():
            continue
        meta = json.loads(cell.read_text())
        for run in plan(config, dataset, PROTOCOLS, config["views"], config["arms"], config["probe"]["seeds"]):
            key = (dataset, run["protocol"], run["transform"], run["view"])
            group = groups.setdefault(key, dict(task=meta["task"], primary=meta["metric"], arms={}, notes={}))
            path = run_path(out, run)
            record = json.loads(path.read_text()) if path.exists() else None
            if record is None:
                note = "not run" if sidecar_path(features, run).exists() else "not extracted"
            elif not current(record, config, features, device):
                note = "stale run file (its features or settings changed)"
            elif record["status"] != "ok":
                note = f"{record['status']}: {record['reason']}"
            else:
                group["arms"].setdefault(run["arm"], {})[run["seed"]] = record["mean"]
                continue
            group["notes"].setdefault((run["arm"], note), []).append(run["seed"])
    rows = []
    for (dataset, protocol, transform, view), group in sorted(groups.items()):
        task = group["task"]
        scale = 100.0 if PERCENT[task] else 1.0
        for metric in REPORTED[task]:
            row = dict(dataset=dataset, task=task, protocol=protocol, transform=transform, view=view, metric=metric,
                       primary=metric == group["primary"], higher_is_better=metric not in LOWER_IS_BETTER)
            values = {arm: {seed: scale * means[metric] for seed, means in seeds.items() if metric in means}
                      for arm, seeds in group["arms"].items()}
            for arm in ("T", "RC", "O"):
                series = list(values.get(arm, {}).values())
                row[f"{arm}_mean"] = round(float(np.mean(series)), 4) if series else ""
                row[f"{arm}_sd"] = round(float(np.std(series)), 4) if series else ""
                row[f"{arm}_seeds"] = len(series)
            for other in ("RC", "O"):
                shared = sorted(set(values.get("T", {})) & set(values.get(other, {})))
                diffs = [values["T"][s] - values[other][s] for s in shared]
                row[f"T_minus_{other}_mean"] = round(float(np.mean(diffs)), 4) if diffs else ""
                row[f"T_minus_{other}_sd"] = round(float(np.std(diffs)), 4) if diffs else ""
            row["notes"] = "; ".join(f"{arm} seed {','.join(map(str, sorted(seeds)))} {note}"
                                     for (arm, note), seeds in sorted(group["notes"].items()))
            rows.append(row)
    path = out / "summary.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["dataset"])
        writer.writeheader()
        writer.writerows(rows)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", default="features")
    parser.add_argument("--out", default="results/compass")
    parser.add_argument("--config", default="configs/eval/compass.json")
    parser.add_argument("--datasets", nargs="*")
    parser.add_argument("--views", nargs="*")
    parser.add_argument("--arms", nargs="*")
    parser.add_argument("--protocols", nargs="*", default=list(PROTOCOLS))
    parser.add_argument("--seeds", nargs="*", type=int)
    parser.add_argument("--shard", default="0/1", help="i/n: run every n-th planned run starting at i")
    parser.add_argument("--retry-failed", action="store_true", help="redo runs recorded as failed")
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--device", default="cuda", help="also decides which run files the summary counts")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--memory-limit", type=float, default=4.0,
                        help="GiB up to which a feature array is read into memory")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    config = json.loads(Path(args.config).read_text())
    features, out = Path(args.features), Path(args.out)
    if not args.summary_only:
        index, count = (int(v) for v in args.shard.split("/"))
        inputs: dict[str, dict] = {}
        matrices: dict[Path, np.ndarray] = {}
        for number, run in enumerate(planned_runs(config, features, args)):
            if number % count != index:
                continue
            path = run_path(out, run)
            if not needs_run(path, config, features, args.device, args.retry_failed):
                continue
            if run["dataset"] not in inputs:
                inputs = {run["dataset"]: dataset_inputs(features / run["dataset"])}
            record = execute(run, config, features, inputs[run["dataset"]], args.device, matrices, args.memory_limit)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(record, indent=1))
            primary = record.get("mean", {}).get(record["metric"])
            print(run["dataset"], run["protocol"], run["view"], run["arm"], run["transform"], run["seed"],
                  record["status"], "" if primary is None else round(primary, 4), record.get("seconds", ""),
                  flush=True)
    print(summarise(out, config, features, args.device))


if __name__ == "__main__":
    main()
