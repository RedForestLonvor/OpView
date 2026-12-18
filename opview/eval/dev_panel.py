"""Closed-form ridge readout and identity metrics of the development panel.

Cross-subject: ``FOLDS`` subject folds (the sorted subject ids permuted by ``FOLD_SEED``, position mod
``FOLDS``). In each outer fold the penalty is chosen from ``ALPHAS`` x width by ``INNER_FOLDS`` subject
folds of the training subjects (seed ``FOLD_SEED + 1 + fold``), then the ridge is refitted on all training
rows. Every fit standardises the columns on its own training rows (a column constant there is dropped),
weights the classes to equal total weight, fits an unpenalised intercept and predicts the class of the
largest one-hot score; the metric is balanced accuracy.

Identity, on columns standardised over all rows: the fraction of the total sum of squares between
subjects, and between labels; and a ridge subject classifier whose rows are ``IDENTITY_ROWS`` windows per
subject (evenly spaced in recording order), cut per subject into ``BLOCKS`` contiguous blocks: trained on
four blocks of every subject (penalty by leave-one-block-out on those four), tested on the fifth.

Fits run in the dual: ``K = Z Z^T`` of the training rows, accumulated over column chunks on ``device``
in float32, and one Cholesky solve per penalty (float64 on the host if float32 fails).

Official head: the unchanged Compass probe of ``opview.eval.head`` (``scripts/evaluate_compass.py``'s head,
epochs, optimiser and last-epoch rule) on the same six subject folds, per feature transform and head seed.
``transform_choice`` is the panel's rule between ``colstd`` and ``zscore`` for a view.
"""
from __future__ import annotations

import numpy as np
import torch

FOLDS = 6
INNER_FOLDS = 5
FOLD_SEED = 20261106
ALPHAS = 10.0 ** np.arange(-3.0, 3.01, 0.5)      # times the feature width
BLOCKS = 5
IDENTITY_ROWS = 100
COLUMN_CHUNK = 2048
STD_FLOOR = 1e-6


def subject_folds(subjects: np.ndarray, folds: int, seed: int) -> np.ndarray:
    """Fold of each row: the sorted subject ids permuted by ``default_rng(seed)``, position mod ``folds``."""
    ids = np.unique(subjects)
    if len(ids) < folds:
        raise ValueError(f"{len(ids)} subjects cannot fill {folds} folds")
    fold_of = np.empty(len(ids), dtype=np.int64)
    fold_of[np.random.default_rng(seed).permutation(len(ids))] = np.arange(len(ids)) % folds
    return fold_of[np.searchsorted(ids, subjects)]


def time_blocks(subjects: np.ndarray, blocks: int) -> np.ndarray:
    """Block of each row: each subject's rows, in row order, cut into ``blocks`` contiguous parts of equal size."""
    out = np.empty(len(subjects), dtype=np.int64)
    for subject in np.unique(subjects):
        rows = np.flatnonzero(subjects == subject)
        if len(rows) < blocks:
            raise ValueError(f"subject {subject}: {len(rows)} rows cannot fill {blocks} blocks")
        out[rows] = np.arange(len(rows)) * blocks // len(rows)
    return out


def spaced_rows(subjects: np.ndarray, per_subject: int) -> np.ndarray:
    """At most ``per_subject`` rows of each subject, at the centres of equal parts of its rows (row order kept)."""
    keep = []
    for subject in np.unique(subjects):
        rows = np.flatnonzero(subjects == subject)
        k = min(len(rows), per_subject)
        keep.append(rows[((np.arange(k) + 0.5) * len(rows) / k).astype(np.int64)])
    return np.concatenate(keep)


def balanced_accuracy(y: np.ndarray, prediction: np.ndarray) -> float:
    """Mean recall over the classes present in ``y``."""
    return float(np.mean([np.mean(prediction[y == c] == c) for c in np.unique(y)]))


def class_weights(y: np.ndarray) -> np.ndarray:
    """``n / (classes x n_class)`` per row: every class carries the same total weight, the mean weight is 1."""
    classes, index, counts = np.unique(y, return_inverse=True, return_counts=True)
    return len(y) / (len(classes) * counts[index].astype(np.float64))


def _chunks(x: np.ndarray, rows: np.ndarray, device):
    for start in range(0, x.shape[1], COLUMN_CHUNK):
        yield torch.from_numpy(np.asarray(x[rows, start:start + COLUMN_CHUNK], dtype=np.float32)).to(device)


def _standardise(block: torch.Tensor, fit_rows: int) -> torch.Tensor:
    """Columns z-scored with the mean and population std of the first ``fit_rows`` rows; constant columns -> 0."""
    head = block[:fit_rows].double()
    mean, std = head.mean(0), head.std(0, correction=0)
    scale = torch.where(std > STD_FLOOR, 1.0 / std.clamp_min(STD_FLOOR), torch.zeros_like(std))
    return ((block.double() - mean) * scale).float()


def ridge_scores(x: np.ndarray, train: np.ndarray, test: np.ndarray, y: np.ndarray, alphas,
                 device="cpu") -> tuple[np.ndarray, np.ndarray]:
    """``(scores [alphas, test, classes], classes)`` of the class-weighted ridge classifier fitted on ``train``.

    Minimises ``sum_i w_i |Y_i - b - z_i B|^2 + alpha |B|^2`` (``Y`` one-hot, ``z`` the standardised row).
    """
    classes, target = np.unique(y[train], return_inverse=True)
    weight = torch.as_tensor(class_weights(y[train]), device=device)
    root = weight.sqrt().float()[:, None]
    n = len(train)
    gram = torch.zeros((n, n), dtype=torch.float32, device=device)
    cross = torch.zeros((len(test), n), dtype=torch.float32, device=device)
    for block in _chunks(x, np.concatenate([train, test]), device):
        z = _standardise(block, n)
        z -= (weight.float() @ z[:n]) / weight.sum().float()
        left = z[:n] * root
        gram += left @ left.T
        cross += z[n:] @ left.T
    onehot = torch.zeros((n, len(classes)), dtype=torch.float64, device=device)
    onehot[torch.arange(n), torch.as_tensor(target, device=device)] = 1.0
    offset = (weight @ onehot) / weight.sum()
    rhs = ((onehot - offset) * weight.sqrt()[:, None]).float()
    diagonal = gram.diagonal().clone()
    out = []
    for alpha in alphas:
        gram.diagonal().copy_(diagonal + float(alpha))
        factor, info = torch.linalg.cholesky_ex(gram)
        if int(info) == 0:
            dual = torch.cholesky_solve(rhs, factor)
        else:                               # on the host: a float64 copy of K would double the device memory
            dual = torch.cholesky_solve(rhs.double().cpu(), torch.linalg.cholesky(gram.double().cpu())).float()
            dual = dual.to(device)
        del factor
        out.append((cross @ dual).double() + offset)
    scores = torch.stack(out).cpu().numpy()
    del gram, cross, out
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()                # K and its factor (2 n^2 floats) go back to other jobs on the GPU
    return scores, classes


def select_and_fit(x: np.ndarray, train: np.ndarray, test: np.ndarray, y: np.ndarray, inner: np.ndarray,
                   device) -> dict:
    """The penalty with the best mean inner balanced accuracy over the ``inner`` groups, refitted on ``train``."""
    alphas = ALPHAS * x.shape[1]
    inner_scores = np.zeros(len(alphas))
    groups = np.unique(inner)
    for group in groups:
        held = train[inner == group]
        scores, classes = ridge_scores(x, train[inner != group], held, y, alphas, device)
        inner_scores += [balanced_accuracy(y[held], classes[s.argmax(1)]) for s in scores]
    best = int(np.argmax(inner_scores))
    scores, classes = ridge_scores(x, train, test, y, alphas[best:best + 1], device)
    return dict(prediction=classes[scores[0].argmax(1)], alpha_over_width=float(ALPHAS[best]),
                inner_balanced_accuracy=(inner_scores / len(groups)).round(5).tolist())


def cross_subject(x: np.ndarray, y: np.ndarray, subjects: np.ndarray, device="cpu") -> dict:
    """Balanced accuracy over ``FOLDS`` subject folds (mean over folds, and pooled over all rows)."""
    folds = subject_folds(subjects, FOLDS, FOLD_SEED)
    prediction = np.empty_like(y)
    out = []
    for fold in range(FOLDS):
        train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        fit = select_and_fit(x, train, test, y, subject_folds(subjects[train], INNER_FOLDS, FOLD_SEED + 1 + fold),
                             device)
        prediction[test] = fit.pop("prediction")
        out.append(dict(test_subjects=np.unique(subjects[test]).tolist(), n_train=int(len(train)),
                        n_test=int(len(test)), balanced_accuracy=balanced_accuracy(y[test], prediction[test]), **fit))
    return dict(balanced_accuracy=float(np.mean([f["balanced_accuracy"] for f in out])),
                balanced_accuracy_pooled=balanced_accuracy(y, prediction), folds=out)


def variance_fractions(x: np.ndarray, groupings: dict[str, np.ndarray], device="cpu") -> dict[str, float]:
    """Per grouping, the between-group share of the total sum of squares of the columns standardised over all rows."""
    rows = np.arange(len(x))
    codes = {name: torch.as_tensor(np.unique(group, return_inverse=True)[1], device=device)
             for name, group in groupings.items()}
    total, between = 0.0, dict.fromkeys(groupings, 0.0)
    for block in _chunks(x, rows, device):
        z = _standardise(block, len(rows)).double()
        total += float((z * z).sum())
        for name, code in codes.items():
            count = torch.bincount(code).double()
            sums = torch.zeros((len(count), z.shape[1]), dtype=torch.float64, device=device).index_add_(0, code, z)
            between[name] += float(((sums * sums).sum(1) / count).sum())
    return {name: value / total for name, value in between.items()}


def subject_identification(x: np.ndarray, subjects: np.ndarray, device="cpu") -> dict:
    """Accuracy of the ridge subject classifier across contiguous time blocks."""
    keep = spaced_rows(subjects, IDENTITY_ROWS)
    blocks = time_blocks(subjects[keep], BLOCKS)
    out = []
    for block in range(BLOCKS):
        train, test = keep[blocks != block], keep[blocks == block]
        fit = select_and_fit(x, train, test, subjects, blocks[blocks != block], device)
        out.append(dict(block=block, accuracy=float(np.mean(fit.pop("prediction") == subjects[test])), **fit))
    return dict(accuracy=float(np.mean([b["accuracy"] for b in out])), chance=1.0 / len(np.unique(subjects)),
                rows=int(len(keep)), rows_per_subject=IDENTITY_ROWS, blocks=out)


def evaluate(x: np.ndarray, y: np.ndarray, subjects: np.ndarray, device="cpu") -> dict:
    """The panel's numbers for one task's feature matrix ``[N, D]`` (rows of a subject in recording order)."""
    return dict(cross_subject=cross_subject(x, y, subjects, device),
                variance_fraction=variance_fractions(x, {"subject": subjects, "label": y}, device),
                subject_identification=subject_identification(x, subjects, device))


def head_splits(subjects: np.ndarray) -> list[dict]:
    """The six subject folds as Compass splits."""
    folds = subject_folds(subjects, FOLDS, FOLD_SEED)
    return [dict(train_mask=folds != f, test_mask=folds == f, fold_idx=f) for f in range(FOLDS)]


def official_head(x: np.ndarray, y: np.ndarray, subjects: np.ndarray, transforms, seeds, *, rng: str = "per_run",
                  epoch_eval: bool = False, device="cuda") -> dict:
    """Per transform: the Compass probe's balanced accuracy (mean over folds) per head seed, their mean and sd."""
    from .head import probe

    splits = head_splits(subjects)
    out = {}
    for transform in transforms:
        runs = []
        for seed in seeds:
            folds = probe(x, y, subjects, lambda _data: splits, transform, int(seed), rng, task="classification",
                          device=device, epoch_eval=epoch_eval)
            values = [f["metrics"]["balanced_accuracy"] for f in folds]
            runs.append(dict(seed=int(seed), balanced_accuracy=float(np.mean(values)), folds=values))
        means = [r["balanced_accuracy"] for r in runs]
        out[transform] = dict(balanced_accuracy=float(np.mean(means)), sd=float(np.std(means)), seeds=runs)
    return out


def transform_choice(four_task: dict[str, dict[str, float]], margin: float = 0.005) -> dict:
    """``colstd`` or ``zscore`` for one view from each arm's four-task mean balanced accuracy per transform: the
    mean over arms of zscore must exceed that of colstd by at least ``margin`` (0.5 points), else colstd."""
    colstd = float(np.mean([arm["colstd"] for arm in four_task.values()]))
    zscore = float(np.mean([arm["zscore"] for arm in four_task.values()]))
    return dict(arms=sorted(four_task), colstd=colstd, zscore=zscore, zscore_minus_colstd=zscore - colstd,
                margin=margin, choice="zscore" if zscore - colstd >= margin else "colstd")


SETTINGS = dict(folds=FOLDS, inner_folds=INNER_FOLDS, fold_seed=FOLD_SEED, alphas_over_width=ALPHAS.tolist(),
                blocks=BLOCKS, identity_rows_per_subject=IDENTITY_ROWS, std_floor=STD_FLOOR,
                class_weights="balanced", intercept=True)
