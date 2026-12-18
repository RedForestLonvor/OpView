"""Compass full fine-tuning of the Dynamics encoder (arms T and RC) on one evaluation dataset, cross-subject folds.

Per arm and head seed, one seeded Compass run (``opview.eval.finetune.run``) writes
``<out>/<dataset>/<view>_<arm>__seed<s>.json``: per fold the final-epoch test metrics, Compass's last-epoch
training metrics, the per-epoch training log, the wall seconds of every epoch and of the fold and the fold's peak
CUDA memory; their mean over folds; the summed fold seconds and the largest fold peak; and the run's identity
(hashes of the cell, checkpoint and calibration, the reference, the alignment if any, the sketch settings, the
recipe, the encoder mode, the folds and the device type). A file with the same identity and status ok is kept;
anything else is run again. ``--folds N`` runs the first N folds, which are exactly those folds of the full run.

Every fold is also kept as it finishes, in ``<view>_<arm>__seed<s>.folds/fold<k>.json``: its result, the
generator states it ended with, and the run's identity without ``folds`` (a fold does not depend on how many
follow it). A rerun takes the longest prefix of folds 0, 1, ... with that identity, restores the states the
last of them ended with and runs the rest, so the record is the one an uninterrupted run writes; only the
measured seconds and memory differ, as they do between any two runs.

Two operational flags, outside every identity: ``--stop-file PATH`` (repeatable) ends the process before the next
fold when any of the files exists, after the folds already kept, so a rerun resumes; ``--wait-free-gib X`` waits
before each fold until the CUDA device has X GiB free (``cudaMemGetInfo``, what nvidia-smi shows), checking every
60 s and logging each wait. Each record names the ``machine`` (host name) it ran on. ``--summary-only`` writes
``<out>/summary.csv`` and nothing else: per dataset and view, of the complete runs (all folds), each arm's
per-seed fold-mean balanced accuracy (percent), their mean and population sd, the seed-paired T - RC (mean and
sd), the number of distinct identities, the machines and the summed hours.

The cell is first re-referenced as frozen extraction reads it for the same view (``compass_datasets.referenced``):
``--reference rule`` (default) takes the rule of the eval config's ``reference`` table for the dataset and
``--view``, ``recorded``, ``car`` or ``car_rescaled`` names one. ``car`` subtracts the channel mean at every sample
(Compass's ``Preprocessor.common_average_reference``, bitwise on float32); ``car_rescaled`` then multiplies the cell
by one constant k that restores its median window RMS as loaded. ``--car`` is the deprecated spelling of
``--reference car``. The identity records the reference (rule, k and the referenced cell's
``compass_datasets.cell_sha256``).

``--ea`` then aligns the referenced cell with Compass's Euclidean alignment in its cross-subject mode
(``third_party/compass/utils/preprocessing.py``, ``Preprocessor.EA`` with ``task_mode='Cross'``): every subject's
trials are multiplied by the inverse square root of that subject's mean trial covariance, labels unused, the test
subject's own trials included, as Compass does. Aligned trials have unit mean channel variance, so they are then
multiplied by one constant per cell, the root mean channel variance before alignment over subjects, which keeps the
microvolt scale the operators and calibrations expect. After ``car`` or ``car_rescaled`` the trials have rank C - 1
and ``R^-1/2`` does not exist, so the alignment takes the inverse square root on R's non-null eigenspace (eigenvalues
below 1e-8 of the largest map to 0): each subject's aligned trials have mean covariance I - 11^T / C, times the same
constant squared. The identity records the alignment rule, so EA and non-EA records never mix.

The readout is ``extract_features.py``'s: k, seed and widths from the eval config's ``sketch``, the view's
calibration, and ``--standardize`` (default ``none``, the development panel's choice for Dynamics; the shipped
``compass.json`` still reads ``dimension``). The calibration must have been fitted on the checkpoint.

Usage: python scripts/finetune_compass.py --dataset bnci2014001 --checkpoints <dir of view.pt> \
           --calibration <dir of view.npz> --out results/finetune [--arms T RC] [--seeds 0 1 2] [--folds N] \
           [--stop-file PATH ...] [--wait-free-gib X] [--reference rule|recorded|car|car_rescaled] [--ea]
       python scripts/finetune_compass.py --out results/finetune --summary-only
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import socket
import time
from pathlib import Path

import numpy as np
import torch

from opview.data import compass_datasets
from opview.eval import finetune
from opview.features.count_sketch import STANDARDIZE, load_calibration


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 26), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cell_digest(cell) -> str:
    """Hash of the windows, labels, subjects and positions the runs read."""
    digest = hashlib.sha256(json.dumps([cell.name, list(cell.channel_names), list(cell.x.shape)]).encode())
    for array in (cell.x, cell.y, cell.subjects, cell.xyz):
        digest.update(np.ascontiguousarray(array).reshape(-1).view(np.uint8))
    return digest.hexdigest()


def kept_folds(folder: Path, identity: dict, limit: int | None) -> tuple[list[dict], dict | None]:
    """Results of the longest prefix of fold files with this identity (at most ``limit``) and the generator states
    the last of them ended with."""
    results, state = [], None
    while limit is None or len(results) < limit:
        path = folder / f"fold{len(results):03d}.json"
        note = json.loads(path.read_text()) if path.exists() else {}
        if note.get("identity") != identity:
            break
        results.append(note["result"])
        state = note["rng"]
    return results, state


def keep_fold(folder: Path, identity: dict, index: int, result: dict, rng: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    partial = folder / f"fold{index:03d}.partial.json"
    partial.write_text(json.dumps(dict(identity=identity, fold=index, result=result, rng=rng)))
    partial.rename(folder / f"fold{index:03d}.json")


class Stopped(Exception):
    """A stop file exists."""


EA_RULE = "compass Preprocessor.EA, Cross mode, per subject; x root mean channel variance before alignment"
EA_PSEUDO_RULE = ("compass Preprocessor.EA, Cross mode, per subject, R^-1/2 on R's non-null eigenspace (eigenvalues "
                  "below 1e-8 of the largest as 0); x root mean channel variance before alignment")
NULL_TOLERANCE = 1e-8   # eigenvalues below this fraction of the largest count as zero in the pseudo-inverse root


def pseudo_inverse_root(matrix: np.ndarray) -> np.ndarray:
    """``V diag(λ^-1/2) V^T`` of a symmetric matrix, with 0 for eigenvalues below ``NULL_TOLERANCE`` of the
    largest: the inverse square root on its non-null eigenspace, 0 on the rest."""
    values, vectors = np.linalg.eigh(matrix)
    kept = values >= NULL_TOLERANCE * values.max()
    inverse = np.zeros_like(values)
    inverse[kept] = values[kept] ** -0.5
    return (vectors * inverse) @ vectors.T


def euclidean_aligned(x: np.ndarray, subjects: np.ndarray, pseudo: bool = False) -> np.ndarray:
    """``x`` [N, C, T] aligned per subject as Compass's ``Preprocessor.EA`` does (``np.cov`` of each trial, their
    mean ``R``, every trial multiplied by ``R^-1/2``), then scaled by sqrt(mean over subjects of mean diag R).
    ``pseudo`` takes ``pseudo_inverse_root(R)`` instead, for trials of deficient rank (after ``car`` or
    ``car_rescaled``)."""
    from scipy.linalg import fractional_matrix_power
    out = np.empty(x.shape, dtype=np.float64)
    variances = []
    for subject in np.unique(subjects):
        rows = np.flatnonzero(subjects == subject)
        reference = np.mean([np.cov(trial) for trial in x[rows].astype(np.float64)], axis=0)
        variances.append(float(np.mean(np.diag(reference))))
        root = pseudo_inverse_root(reference) if pseudo else fractional_matrix_power(reference, -0.5)
        for row in rows:
            out[row] = np.dot(root, x[row].astype(np.float64))
    return (np.real(out) * np.sqrt(np.mean(variances))).astype(np.float32)


def free_gib(device: str) -> float:
    return torch.cuda.mem_get_info(torch.device(device))[0] / 2 ** 30


def stamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def before_fold(args, label: str):
    """The check made before every fold: stop files, then free device memory."""
    def check(index: int) -> None:
        for stop in args.stop_file:
            if Path(stop).exists():
                raise Stopped(f"{stamp()} {label} fold {index}: {stop} exists, stopping")
        while args.wait_free_gib is not None and (free := free_gib(args.device)) < args.wait_free_gib:
            print(f"{stamp()} {label} fold {index}: {free:.2f} GiB free < {args.wait_free_gib}, waiting 60 s",
                  flush=True)
            time.sleep(60)
    return check


def summarise(out: Path) -> Path:
    """``<out>/summary.csv`` over the complete runs (``folds`` None) of every dataset folder under ``out``."""
    rows = []
    for folder in sorted(p for p in out.iterdir() if p.is_dir()):
        records = [json.loads(p.read_text()) for p in sorted(folder.glob("*__seed*.json"))]
        records = [r for r in records if r.get("status") == "ok" and r["identity"].get("folds") is None]
        base = folder.name.removesuffix("_within")
        metric = compass_datasets.PROTOCOLS.get(base, ("classification", "balanced_accuracy", "LOSO"))[1]
        scale = 1.0 if metric == "RMSE" else 100.0
        for view in sorted({r["view"] for r in records}):
            runs = [r for r in records if r["view"] == view]
            arms = {arm: {r["seed"]: scale * r["mean"][metric] for r in runs
                          if r["arm"] == arm and metric in r.get("mean", {})}
                    for arm in ("T", "RC")}
            row = dict(dataset=folder.name, view=view, folds=" ".join(sorted({str(len(r["splits"])) for r in runs})))
            for arm, seeds in arms.items():
                values = [seeds[seed] for seed in sorted(seeds)]
                row[f"{arm}_seeds"] = " ".join(f"{seed}:{seeds[seed]:.2f}" for seed in sorted(seeds))
                row[f"{arm}_mean"] = round(float(np.mean(values)), 4) if values else ""
                row[f"{arm}_sd"] = round(float(np.std(values)), 4) if values else ""
            diffs = [arms["T"][seed] - arms["RC"][seed] for seed in sorted(set(arms["T"]) & set(arms["RC"]))]
            row.update(T_minus_RC_mean=round(float(np.mean(diffs)), 4) if diffs else "",
                       T_minus_RC_sd=round(float(np.std(diffs)), 4) if diffs else "", paired_seeds=len(diffs),
                       identities=len({json.dumps(r["identity"], sort_keys=True) for r in runs}),
                       machines=" ".join(sorted({r.get("machine", "?") for r in runs})),
                       hours=round(sum(r["seconds"] for r in runs) / 3600, 2))
            rows.append(row)
    path = out / "summary.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["dataset"])
        writer.writeheader()
        writer.writerows(rows)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=compass_datasets.DATASETS)
    parser.add_argument("--checkpoints", help="directory holding <view>.pt")
    parser.add_argument("--calibration", help="directory holding <view>.npz")
    parser.add_argument("--out", default="results/finetune")
    parser.add_argument("--config", default="configs/eval/compass.json",
                        help="read for its sketch and reference sections")
    parser.add_argument("--cache", help="the dataset's cache file (default: $OPVIEW_CACHE_ROOT/<cache name>)")
    parser.add_argument("--view", default="dynamics",
                        choices=("waveform", "dynamics", "frequency", "relation", "projective"))
    parser.add_argument("--arms", nargs="*", default=["T", "RC"], choices=("T", "RC"))
    parser.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    parser.add_argument("--folds", type=int, help="run only the first N folds")
    parser.add_argument("--mode", default="cross", choices=("cross", "within"),
                        help="cross-subject (default) or within-subject fine-tuning")
    parser.add_argument("--within-fraction", type=float, default=None,
                        help="within-subject calibration fraction (default: datasets.<name>.within in --config)")
    parser.add_argument("--train-subject-fraction", type=float, default=None,
                        help="optional fraction in (0, 1] of training labels per subject for scarce-label controls")
    parser.add_argument("--chbmit-build", default="aligned", choices=tuple(compass_datasets.CHBMIT_BUILDS),
                        help="CHB-MIT cache build (default: aligned, 29,841 windows)")
    parser.add_argument("--standardize", default="none", choices=STANDARDIZE)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--stop-file", action="append", default=[], help="stop before the next fold if it exists")
    parser.add_argument("--wait-free-gib", type=float, help="before each fold wait for this much free device memory")
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--reference", choices=("rule",) + compass_datasets.REFERENCES,
                        help="the cell's reference: 'rule' (default) = the eval config's reference table for the "
                             "dataset and view, or the rule named (see above)")
    parser.add_argument("--car", action="store_true", help="deprecated: --reference car")
    parser.add_argument("--ea", action="store_true", help="Compass's cross-subject Euclidean alignment after the "
                        "reference, rescaled to the cell's microvolt scale (see above)")
    args = parser.parse_args()
    if args.summary_only:
        print(summarise(Path(args.out)))
        return
    if not (args.dataset and args.checkpoints and args.calibration):
        parser.error("--dataset, --checkpoints and --calibration are required unless --summary-only")
    if args.car and args.reference not in (None, "car"):
        parser.error(f"--car means --reference car, not {args.reference}")

    torch.set_num_threads(args.threads)
    settings = json.loads(Path(args.config).read_text())
    sketch = settings["sketch"]
    rule = args.reference or ("car" if args.car else "rule")
    if rule == "rule":
        rule = compass_datasets.reference_rule(settings.get("reference", {}), args.dataset, args.view)
    recipe = dict(finetune.FINETUNE_RECIPE)
    checkpoint = Path(args.checkpoints) / f"{args.view}.pt"
    calibration = Path(args.calibration) / f"{args.view}.npz"
    checkpoint_digest = sha256(checkpoint)
    if load_calibration(calibration)[1].get("checkpoint_sha256") != checkpoint_digest:
        raise ValueError(f"{calibration} was not fitted with {checkpoint}")
    began = time.time()
    cell = (compass_datasets.load(args.dataset, args.cache, chbmit_build=args.chbmit_build)
            if args.dataset == "chbmit" else compass_datasets.load(args.dataset, args.cache))
    print(f"{args.dataset}: {cell.x.shape} loaded in {time.time() - began:.0f}s", flush=True)
    folder = Path(args.out) / (args.dataset if args.mode == "cross" else f"{args.dataset}_within")
    folder.mkdir(parents=True, exist_ok=True)
    inputs = dict(cell_sha256=cell_digest(cell), checkpoint_sha256=checkpoint_digest,
                  calibration_sha256=sha256(calibration))
    if args.dataset == "chbmit" and args.chbmit_build != "paper":
        inputs["chbmit_build"] = args.chbmit_build
    began = time.time()
    cell, inputs["reference"] = compass_datasets.referenced(cell, rule)
    print(f"{args.dataset}: reference {rule}, k {inputs['reference']['k']}, in {time.time() - began:.0f}s", flush=True)
    if args.ea:
        began = time.time()
        cell.x = euclidean_aligned(cell.x, np.asarray(cell.subjects), pseudo=rule != "recorded")
        inputs["ea"] = EA_PSEUDO_RULE if rule != "recorded" else EA_RULE
        print(f"{args.dataset}: aligned in {time.time() - began:.0f}s", flush=True)
    for arm in args.arms:
        spec = finetune.encoder(args.view, arm, checkpoint, calibration, sketch, int(cell.x.shape[2]), cell.xyz,
                                args.standardize)
        for seed in args.seeds:
            path = folder / f"{args.view}_{arm}__seed{seed}.json"
            sketch_identity = dict(k=spec.readout.width, seed=spec.readout.seed, widths=spec.readout.widths,
                                   standardize=spec.readout.standardize)
            identity = dict(inputs, sketch=sketch_identity, recipe=recipe, encoder_mode=finetune.ENCODER_MODE,
                            folds=args.folds, device=torch.device(args.device).type)
            within_fraction = args.within_fraction
            if args.mode == "within" and within_fraction is None:
                cfg_within = settings.get("datasets", {}).get(args.dataset, {}).get("within")
                within_fraction = None if cfg_within in (None, "usage") else float(cfg_within)
            if args.mode != "cross":
                identity.update(task_mode=args.mode, within_fraction=within_fraction)
            if args.train_subject_fraction is not None:
                identity["train_subject_fraction"] = args.train_subject_fraction
            if path.exists():
                record = json.loads(path.read_text())
                if record.get("status") == "ok" and record.get("identity") == identity:
                    continue
            fold_folder = path.with_suffix(".folds")
            fold_identity = {key: value for key, value in identity.items() if key != "folds"}
            done, state = kept_folds(fold_folder, fold_identity, args.folds)
            if done:
                print(f"{path.name}: {len(done)} folds kept, continuing", flush=True)
            try:
                splits = finetune.run(cell, spec, seed, folds=args.folds, recipe=recipe, device=args.device,
                                      start=(done, state) if done else None,
                                      before_fold=before_fold(args, f"{args.dataset} {arm} seed {seed}"),
                                      on_fold=lambda index, result, rng: keep_fold(fold_folder, fold_identity,
                                                                                   index, result, rng),
                                      mode=args.mode, within_fraction=within_fraction,
                                      train_subject_fraction=args.train_subject_fraction)
            except Stopped as stop:
                print(stop, flush=True)
                return
            keys = sorted(set.intersection(*(set(s["metrics"]) for s in splits)))
            record = dict(status="ok", dataset=args.dataset, view=args.view, arm=arm, seed=seed, identity=identity,
                          checkpoint=str(checkpoint), calibration=str(calibration), splits=splits,
                          mean={k: float(np.mean([s["metrics"][k] for s in splits])) for k in keys},
                          seconds=round(sum(s["seconds"] for s in splits), 1), machine=socket.gethostname())
            if torch.device(args.device).type == "cuda":
                record.update(gpu=torch.cuda.get_device_name(args.device),
                              peak_memory_gib={kind: max(s["peak_memory_gib"][kind] for s in splits)
                                               for kind in ("allocated", "reserved")})
            path.write_text(json.dumps(record, indent=1))
            metric = cell.meta.get("metric", "balanced_accuracy")
            print(args.dataset, args.mode, args.view, arm, seed, f"folds {len(splits)}",
                  f"{metric}={round(record['mean'].get(metric, float('nan')), 4)}", f"{record['seconds']}s",
                  flush=True)


if __name__ == "__main__":
    main()
