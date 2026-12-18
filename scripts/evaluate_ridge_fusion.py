"""Closed-form Ridge probing and multi-view calibrated fusion (``R-cal`` and ``uniform``) on extracted
EEG-FM-Compass features across all 13 benchmark datasets (Tables 1 and 2).

Reads ``<features>/<dataset>/{cell.json,y.npy,subjects.npy[,usage.npy]}`` and every extracted ``<view>_<arm>.npy``
whose sidecar status is ``ok``. Evaluates each readable view individually and fuses all readable views with
temperature-calibrated simplex weights (``R-cal``, fitted strictly on each fold's training subjects via inner
cross-validation) and equal weights (``uniform``).

Supports classification (balanced accuracy; AUROC for binary tasks), SEED-VIG vigilance regression (RMSE and
Pearson r), and Things-EEG2 image-concept retrieval (2-way and top-5 accuracy), both without alignment and with
per-subject feature standardization (``--ea``), across subjects (``--protocol cross``) and within subject
(``--protocol within``).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from opview.eval import compass, fusion, head, ridge
from opview.hub import VIEWS


def _compass_splits(matrix, y, subjects, usage, task: str, method: str, seed: int, protocol: str,
                    fraction: float | None) -> list[dict]:
    data = head.feature_data(matrix, y, subjects, task, usage, None)
    with head._quiet():
        head.official.set_seed(seed)
        head.import_model("OpViewFrozen", data, **head.official.build_model_import_kwargs(head.probe_args(seed)))
        return compass.cross_splits(data, method) if protocol == "cross" else compass.within_splits(data, fraction)


def _score_cls(y: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    out = dict(balanced_accuracy=100.0 * ridge.bac(y, probs))
    if probs.shape[1] == 2 and len(np.unique(y)) == 2:
        out["auroc"] = 100.0 * float(roc_auc_score(y, probs[:, 1]))
    return out


def _score_reg(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    err = pred - y
    r = float(np.corrcoef(pred, y)[0, 1]) if np.std(pred) > 0 and np.std(y) > 0 else float("nan")
    return dict(RMSE=float(np.sqrt(np.mean(err ** 2))), pearson_r=r)


def evaluate_dataset(features_root: Path, dataset: str, arm: str, config_path: Path, out_root: Path, *,
                     protocol: str = "cross", ea: bool = False, seeds: list[int] | None = None,
                     inner_blocks: bool = False, reuse_gram: bool = False, device: str = "cpu") -> Path:
    folder = features_root / dataset
    cell = json.loads((folder / "cell.json").read_text())
    task = cell["task"]
    y_raw = np.load(folder / "y.npy")
    subjects = np.load(folder / "subjects.npy", allow_pickle=False)
    usage = np.load(folder / "usage.npy", allow_pickle=False) if (folder / "usage.npy").exists() else None

    names, raw_matrices, matrices, sidecars = [], [], [], {}
    for view in VIEWS:
        note_path = folder / f"{view}_{arm}.json"
        if not note_path.exists():
            continue
        sidecar = json.loads(note_path.read_text())
        if sidecar.get("status") != "ok":
            continue
        if sidecar.get("cell_sha256") != cell.get("cell_sha256"):
            raise ValueError(f"{note_path} cell_sha256 does not match {folder / 'cell.json'}")
        names.append(view)
        mat = np.load(folder / f"{view}_{arm}.npy", mmap_mode="r")
        raw_matrices.append(mat)
        matrices.append(ridge.SubjectStandardised(mat, subjects) if ea else mat)
        sidecars[view] = {k: sidecar.get(k) for k in ("feature_sha256", "checkpoint_sha256", "calibration_sha256",
                                                      "sketch", "shape")}
    if len(matrices) < 1:
        raise ValueError(f"{dataset} {arm}: no extracted views with status='ok' in {folder}")

    cfg = json.loads(config_path.read_text())
    fraction = None
    if protocol == "within":
        within = cfg["datasets"][dataset]["within"]
        if within is None:
            raise ValueError(f"{dataset}: no within-subject protocol defined")
        fraction = None if within == "usage" else float(within)

    seeds = seeds if seeds is not None else ([0, 1, 2] if cell["split_method"] != "LOSO" else [0])
    suffix = ("_within" if protocol == "within" else "") + ("_ea" if ea else "")
    out_dir = out_root / f"{dataset}{suffix}" / arm
    out_dir.mkdir(parents=True, exist_ok=True)
    inner = "subjects" if protocol == "cross" else ("blocks" if inner_blocks else "trials")

    last_path = out_dir / "summary.json"
    seed_reports = []
    for seed in seeds:
        began = time.time()
        if task == "classification":
            y = y_raw.astype(np.int64)
            splits = _compass_splits(raw_matrices[0], y, subjects, usage, task, cell["split_method"], seed, protocol,
                                     fraction)
            folds = []
            for idx, sp in enumerate(splits):
                fit, query = np.flatnonzero(sp["train_mask"]), np.flatnonzero(sp["test_mask"])
                try:
                    if len(matrices) >= 2:
                        res = fusion.evaluate_classification_fold(matrices, y, subjects, fit, query, device=device,
                                                                  inner=inner, reuse=reuse_gram)
                        metrics = {
                            "R-cal": _score_cls(y[query], res["mixed"]["R-cal"]["test"]),
                            "uniform": _score_cls(y[query], res["mixed"]["uniform"]["test"]),
                            **{f"view_{v}": _score_cls(y[query], res["experts"][:, j]) for j, v in enumerate(names)},
                        }
                        weights = dict(zip(names, map(float, res["mixed"]["R-cal"]["weights"])))
                        temps = dict(zip(names, map(float, res["mixed"]["R-cal"]["temperatures"])))
                    else:
                        probs = ridge.softmax(ridge.expert(matrices[0], y, fit, query, int(y.max()) + 1, device))
                        metrics = {f"view_{names[0]}": _score_cls(y[query], probs)}
                        weights, temps = {names[0]: 1.0}, {names[0]: 1.0}
                except ValueError as err:
                    if protocol != "within":
                        raise
                    folds.append(dict(fold=idx, status="n/a", reason=str(err)))
                    continue
                folds.append(dict(fold=idx, held_subjects=sorted(map(str, np.unique(subjects[query]))),
                                  train_rows=int(len(fit)), test_rows=int(len(query)),
                                  weights=weights, temperatures=temps, metrics=metrics))
            scored = [f for f in folds if "metrics" in f]
            primary = "auroc" if dataset == "bnci2014009" and "auroc" in next(iter(scored[0]["metrics"].values())) \
                else "balanced_accuracy"
            mean = {sys_name: float(np.mean([f["metrics"][sys_name][primary] for f in scored]))
                    for sys_name in scored[0]["metrics"]}
        elif task == "regression":
            y = y_raw.astype(np.float64)
            splits = _compass_splits(raw_matrices[0], y, subjects, usage, task, cell["split_method"], seed, protocol,
                                     fraction)
            banks = [ridge.GramBank(m, np.arange(len(y)), targets=y, device="cpu")
                     if len(y) > m.shape[1] else None for m in matrices]
            folds = []
            for idx, sp in enumerate(splits):
                fit, query = np.flatnonzero(sp["train_mask"]), np.flatnonzero(sp["test_mask"])
                experts = np.stack([ridge.regression_expert(m, y, fit, query, device=device, bank=b)
                                    for m, b in zip(matrices, banks)], 1)
                metrics = {f"view_{v}": _score_reg(y[query], experts[:, j]) for j, v in enumerate(names)}
                weights = {}
                if len(matrices) >= 2 and protocol == "cross":
                    pos = np.full(len(y), -1)
                    pos[fit] = np.arange(len(fit))
                    oof = np.full((len(fit), len(matrices)), np.nan)
                    for rest, held in ridge.subject_partitions(fit, subjects):
                        for j, (m, b) in enumerate(zip(matrices, banks)):
                            oof[pos[held], j] = ridge.regression_expert(m, y, rest, held, device=device, bank=b)
                    mixed = fusion.mix_regression(oof, experts, y[fit])
                    metrics["R-cal"] = _score_reg(y[query], mixed["R-cal"]["test"])
                    metrics["uniform"] = _score_reg(y[query], mixed["uniform"]["test"])
                    weights = dict(zip(names, map(float, mixed["R-cal"]["weights"])))
                elif len(matrices) >= 2:
                    metrics["uniform"] = _score_reg(y[query], experts.mean(1))
                folds.append(dict(fold=idx, held_subjects=sorted(map(str, np.unique(subjects[query]))),
                                  train_rows=int(len(fit)), test_rows=int(len(query)),
                                  weights=weights, metrics=metrics))
            primary = "RMSE"
            mean = {sys_name: {m_key: float(np.nanmean([f["metrics"][sys_name][m_key] for f in folds]))
                               for m_key in ("RMSE", "pearson_r")}
                    for sys_name in folds[0]["metrics"]}
        elif task == "matching":
            image = np.load(folder / "image.npy")
            clip = np.asarray(np.load(folder / "clip.npy", mmap_mode="r"), dtype=np.float64)
            test_bank = np.asarray(np.load(folder / "test_clip.npy"), dtype=np.float64)
            usage_str = np.asarray(usage).astype(str)
            every = np.arange(len(usage_str))
            fit_all = every[usage_str == "train"]
            people = sorted(set(subjects.astype(str).tolist()), key=lambda s: int(s))
            sub_str = subjects.astype(str)
            banks = [ridge.GramBank(m, fit_all, targets=clip, device="cpu") for m in matrices]
            folds = []
            for idx, person in enumerate(people):
                fit = fit_all[sub_str[fit_all] != person]
                query = every[(sub_str == person) & (usage_str == "test")]
                test_preds = [b.expert(fit, query) for b in banks]
                metrics = {}
                for v, pred in zip(names, test_preds):
                    cos = ridge.unit_norm(pred) @ ridge.unit_norm(test_bank).T
                    sc = ridge.things_scores(cos, image[query])
                    metrics[f"view_{v}"] = {k: float(val.mean()) for k, val in sc.items()}
                weights = {}
                if len(matrices) >= 2:
                    ids, cls = np.unique(image[fit], return_inverse=True)
                    first = np.array([fit[np.flatnonzero(cls == c)[0]] for c in range(len(ids))])
                    candidates = clip[first]
                    pos = np.full(len(usage_str), -1)
                    pos[fit] = np.arange(len(fit))
                    oof_preds = [np.full((len(fit), clip.shape[1]), np.nan, dtype=np.float32) for _ in matrices]
                    for rest, held in ridge.subject_partitions(fit, subjects):
                        for j, b in enumerate(banks):
                            oof_preds[j][pos[held]] = b.expert(rest, held)
                    mixed = fusion.mix_matching(oof_preds, test_preds, candidates, cls, test_bank)
                    for r_name in ("R-cal", "uniform"):
                        sc = ridge.things_scores(mixed[r_name]["scores"], image[query])
                        metrics[r_name] = {k: float(val.mean()) for k, val in sc.items()}
                    weights = dict(zip(names, map(float, mixed["R-cal"]["weights"])))
                folds.append(dict(fold=idx, held_subjects=[person], train_rows=int(len(fit)),
                                  test_rows=int(len(query)), weights=weights, metrics=metrics))
            primary = "two_way"
            mean = {sys_name: float(np.mean([f["metrics"][sys_name]["two_way"] for f in folds]))
                    for sys_name in folds[0]["metrics"]}
        else:
            raise ValueError(f"unsupported task {task!r}")

        report = dict(dataset=dataset, arm=arm, seed=seed, protocol=protocol, ea=ea, primary_metric=primary,
                      views=names, mean=mean, folds=folds, sidecars=sidecars,
                      seconds=round(time.time() - began, 1))
        (out_dir / f"seed{seed}.json").write_text(json.dumps(report, indent=1))
        seed_reports.append(report)

    summary = dict(dataset=dataset, arm=arm, protocol=protocol, ea=ea, seeds=seeds, views=names,
                   per_seed={str(r["seed"]): r["mean"] for r in seed_reports})
    last_path.write_text(json.dumps(summary, indent=1))
    return last_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", required=True, type=Path, help="extracted features root (<features>/<dataset>)")
    parser.add_argument("--dataset", required=True, help="dataset name (e.g. bnci2014001, tuab, seed_vig, things_eeg2)")
    parser.add_argument("--arm", default="T", help="arm to evaluate (T, RC, or O)")
    parser.add_argument("--config", default=Path("configs/eval/compass.json"), type=Path)
    parser.add_argument("--out", default=Path("outputs/ridge_fusion"), type=Path)
    parser.add_argument("--protocol", default="cross", choices=("cross", "within"))
    parser.add_argument("--ea", action="store_true", help="standardize each feature column per subject before probing")
    parser.add_argument("--seeds", type=int, nargs="+", help="outer split seeds (default: [0] for LOSO, [0,1,2] for 10-fold)")
    parser.add_argument("--inner-blocks", action="store_true", help="use contiguous temporal blocks for within-subject inner CV")
    parser.add_argument("--reuse-gram", action="store_true", help="reuse outer dual kernel across inner CV folds")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    path = evaluate_dataset(args.features, args.dataset, args.arm, args.config, args.out,
                            protocol=args.protocol, ea=args.ea, seeds=args.seeds,
                            inner_blocks=args.inner_blocks, reuse_gram=args.reuse_gram, device=args.device)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
