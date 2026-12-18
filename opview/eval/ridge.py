"""Closed-form class-balanced and multi-output Ridge readouts, exact primal Gram reuse, and per-subject feature
standardization used across all 13 EEG-FM-Compass evaluation datasets.

The ridge estimator z-scores each feature column using the training rows' mean and population standard deviation
(floored at ``1e-6``) and solves the L2-regularized problem with penalty ``alpha * nu`` where ``nu`` is the mean
squared norm of the z-scored training rows (``alpha = 1.0``). Classification uses class-balanced row weights
``n / (C * n_c)`` over one-hot targets; regression and CLIP-embedding retrieval use unweighted centered targets.
``expert`` solves identically in the dual (``n_fit <= d``) or primal (``n_fit > d``) space.
"""
from __future__ import annotations

import numpy as np
import torch

ALPHA = 1.0
STD_FLOOR = 1e-6
GPU_BUDGET: float | None = None


class SubjectStandardised:
    """Per-subject feature standardization ('With alignment' for frozen probing): ``(x - mean_s) / max(std_s, 1e-6)``
    with sample std (``ddof=1``) computed across each subject's unlabeled rows in the evaluation cell."""

    def __init__(self, x, subjects: np.ndarray, chunk: int = 4096):
        self.x, self.shape, self.dtype = x, x.shape, np.float32
        ids, self.index = np.unique(np.asarray(subjects).astype(str), return_inverse=True)
        self.mean = np.empty((len(ids), x.shape[1]), dtype=np.float32)
        self.std = np.empty((len(ids), x.shape[1]), dtype=np.float32)
        for k in range(len(ids)):
            rows = np.flatnonzero(self.index == k)
            for c0 in range(0, x.shape[1], chunk):
                block = np.asarray(x[rows, c0:c0 + chunk], dtype=np.float64)
                self.mean[k, c0:c0 + chunk] = block.mean(0)
                sd = block.std(0, ddof=1) if len(rows) > 1 else np.zeros(block.shape[1], dtype=np.float64)
                self.std[k, c0:c0 + chunk] = np.maximum(sd, STD_FLOOR)

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, rows) -> np.ndarray:
        if isinstance(rows, tuple):
            row_sel, rest = rows[0], rows[1:]
        else:
            row_sel, rest = rows, ()
        idx = np.arange(self.shape[0])[row_sel]
        if idx.ndim == 0:
            k = int(self.index[idx])
            out = ((np.asarray(self.x[idx], dtype=np.float32) - self.mean[k]) / self.std[k]).astype(np.float32)
            return out[rest] if rest else out
        block = np.array(self.x[idx], dtype=np.float32)
        owner = self.index[idx]
        for k in np.unique(owner):
            at = owner == k
            block[at] -= self.mean[k]
            block[at] /= self.std[k]
        return block[(slice(None), *rest)] if rest else block


def subject_partitions(rows: np.ndarray, subjects: np.ndarray):
    """Subject-disjoint inner CV splits of ``rows``: up to 3 groups of training subjects (permuted with seed 0)."""
    ids = np.unique(subjects[rows])
    if len(ids) < 2:
        raise ValueError("subject-disjoint inner validation requires at least two subjects")
    order = np.random.default_rng(0).permutation(ids)
    for held in np.array_split(order, min(3, len(ids))):
        mask = np.isin(subjects[rows], held)
        yield rows[~mask], rows[mask]


def trial_partitions(rows: np.ndarray, y: np.ndarray):
    """Within-subject class-stratified inner CV folds (``StratifiedKFold``, shuffled, ``random_state=0``)."""
    from sklearn.model_selection import StratifiedKFold

    folds = min(3, int(np.bincount(y[rows]).min()))
    if folds < 2:
        raise ValueError("a calibration class has fewer than two trials")
    for train, held in StratifiedKFold(folds, shuffle=True, random_state=0).split(rows, y[rows]):
        yield rows[train], rows[held]


def block_partitions(rows: np.ndarray, y: np.ndarray):
    """Within-subject contiguous temporal-block inner CV folds for windows cut from continuous recordings."""
    folds = min(3, int(np.bincount(y[rows]).min()))
    if folds < 2:
        raise ValueError("a calibration class has fewer than two trials")
    fold_of = np.empty(len(rows), dtype=np.int64)
    for c in np.unique(y[rows]):
        for k, chunk in enumerate(np.array_split(np.flatnonzero(y[rows] == c), folds)):
            fold_of[chunk] = k
    for k in range(folds):
        yield rows[fold_of != k], rows[fold_of == k]


def standardised(x, fit: np.ndarray, rows: np.ndarray, device, chunk: int = 2048):
    """Yield float64 column chunks of ``x[rows]`` z-scored with the mean and population std of ``x[fit]``."""
    nf = len(fit)
    if not np.array_equal(rows[:nf], fit):
        raise ValueError("rows must start with the fit rows")
    sub = np.asarray(x[rows])
    for start in range(0, x.shape[1], chunk):
        block = torch.as_tensor(sub[:, start:start + chunk], dtype=torch.float64, device=device)
        part = block[:nf]
        mean, std = part.mean(0), part.std(0, correction=0).clamp_min(STD_FLOOR)
        yield (block - mean) / std


def fit_statistics(x, fit: np.ndarray, device, row_chunk: int = 2048):
    """Float64 column mean and population std (floored at ``STD_FLOOR``) of ``x[fit]``."""
    total = torch.zeros(x.shape[1], dtype=torch.float64, device=device)
    square = torch.zeros(x.shape[1], dtype=torch.float64, device=device)
    for start in range(0, len(fit), row_chunk):
        block = torch.as_tensor(np.asarray(x[fit[start:start + row_chunk]]), dtype=torch.float64, device=device)
        total += block.sum(0)
        square += (block * block).sum(0)
    mean = total / len(fit)
    return mean, (square / len(fit) - mean * mean).clamp_min(0).sqrt().clamp_min(STD_FLOOR)


def _cpu_solve(matrix: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    return torch.cholesky_solve(rhs, torch.linalg.cholesky(matrix))


def build_kernel(x, fit: np.ndarray, rows: np.ndarray, device, block: int = 2048, chunk: int = 1024) -> torch.Tensor:
    """CPU float64 linear kernel ``[len(rows), len(rows)]`` of ``x[rows]`` z-scored by ``x[fit]``."""
    nf, n = len(fit), len(rows)
    if not np.array_equal(rows[:nf], fit):
        raise ValueError("rows must start with the fit rows")
    sub = np.asarray(x[rows])
    chunks = [np.ascontiguousarray(sub[:, c0:c0 + chunk]) for c0 in range(0, x.shape[1], chunk)]
    del sub
    stats = []
    for part in chunks:
        values = torch.as_tensor(part[:nf], dtype=torch.float64, device=device)
        stats.append((values.mean(0), values.std(0, correction=0).clamp_min(STD_FLOOR)))
        del values
    kernel = torch.empty(n, n, dtype=torch.float64)
    for r0 in range(0, n, block):
        acc = torch.zeros(min(block, n - r0), n, dtype=torch.float64, device=device)
        for part, (mean, std) in zip(chunks, stats):
            z = (torch.as_tensor(part, device=device).double() - mean) / std
            acc.addmm_(z[r0:r0 + block], z.T)
            del z
        kernel[r0:r0 + block] = acc.cpu()
        del acc
    return kernel


def dual_solve(kernel: torch.Tensor, fit_at: np.ndarray, query_at: np.ndarray, labels: np.ndarray, classes: int,
               alpha: float = ALPHA) -> np.ndarray:
    """Class-balanced dual ridge on a precomputed float64 CPU kernel."""
    labels_t = torch.as_tensor(labels)
    targets = torch.nn.functional.one_hot(labels_t, classes).to(torch.float64)
    counts = targets.sum(0)
    if bool((counts == 0).any()):
        raise ValueError("a class is missing from the training rows")
    root = (len(labels) / (classes * counts[labels_t])).sqrt()
    f = torch.as_tensor(fit_at)
    k = kernel[f[:, None], f[None, :]]
    scale = k.diagonal().mean()
    if scale <= 0:
        return np.zeros((len(query_at), classes))
    sym = k * root[:, None] * root[None, :]
    del k
    sym = (sym + sym.T) / 2
    sym.diagonal().add_(alpha * scale)
    beta = root[:, None] * _cpu_solve(sym, root[:, None] * targets)
    del sym
    return (kernel[torch.as_tensor(query_at)[:, None], f[None, :]] @ beta).numpy()


def primal(x, targets: torch.Tensor, root: torch.Tensor, fit: np.ndarray, query: np.ndarray, device,
           alpha: float = ALPHA, row_chunk: int = 2048) -> np.ndarray:
    """Class-balanced primal ridge streamed by row chunks."""
    d = x.shape[1]
    mean, std = fit_statistics(x, fit, device, row_chunk=row_chunk)
    gram = torch.zeros(d, d, dtype=torch.float64, device=device)
    cross = torch.zeros(d, targets.shape[1], dtype=torch.float64, device=device)
    norms = 0.0
    for start in range(0, len(fit), row_chunk):
        z = (torch.as_tensor(np.asarray(x[fit[start:start + row_chunk]]), dtype=torch.float64, device=device)
             - mean) / std
        r = root[start:start + row_chunk, None]
        norms += float((z * z).sum())
        gram.addmm_((z * r).T, z * r)
        cross.addmm_((z * r).T, r * targets[start:start + row_chunk])
    if norms <= 0:
        return np.zeros((len(query), targets.shape[1]))
    gram.diagonal().add_(alpha * norms / len(fit))
    weights = torch.cholesky_solve(cross, torch.linalg.cholesky(gram))
    del gram
    out = [((torch.as_tensor(np.asarray(x[query[start:start + row_chunk]]), dtype=torch.float64, device=device)
             - mean) / std) @ weights for start in range(0, len(query), row_chunk)]
    return torch.cat(out).cpu().numpy()


def _dual_tiled(x, targets, root, fit, query, device, alpha: float) -> np.ndarray:
    rows = np.concatenate([fit, query])
    nf = len(fit)
    kernel = build_kernel(x, fit, rows, device)
    root_c, targets_c = root.cpu(), targets.cpu()
    k = kernel[:nf, :nf]
    scale = k.diagonal().mean()
    if scale <= 0:
        return np.zeros((len(query), targets.shape[1]))
    sym = k * root_c[:, None] * root_c[None, :]
    sym = (sym + sym.T) / 2
    sym.diagonal().add_(alpha * scale)
    beta = root_c[:, None] * _cpu_solve(sym, root_c[:, None] * targets_c)
    return (kernel[nf:, :nf] @ beta).numpy()


def _primal_tiled(x, targets, root, fit, query, device, alpha: float, block: int = 2048,
                  row_chunk: int = 1024) -> np.ndarray:
    d = x.shape[1]
    sub = np.ascontiguousarray(np.asarray(x[fit]))
    mean, std = fit_statistics(sub, np.arange(len(fit)), device)
    gram = torch.empty(d, d, dtype=torch.float64)
    cross = torch.zeros(d, targets.shape[1], dtype=torch.float64, device=device)
    norms = 0.0
    for j0 in range(0, d, block):
        acc = torch.zeros(min(block, d - j0), d, dtype=torch.float64, device=device)
        for start in range(0, len(fit), row_chunk):
            r = root[start:start + row_chunk, None]
            z = (torch.as_tensor(sub[start:start + row_chunk], dtype=torch.float64, device=device) - mean) / std * r
            acc.addmm_(z[:, j0:j0 + block].T, z)
            if j0 == 0:
                norms += float(((z / r) ** 2).sum())
                cross.addmm_(z.T, r * targets[start:start + row_chunk])
            del z
        gram[j0:j0 + block] = acc.cpu()
        del acc
    del sub
    if norms <= 0:
        return np.zeros((len(query), targets.shape[1]))
    gram.diagonal().add_(alpha * norms / len(fit))
    weights = _cpu_solve(gram, cross.cpu()).to(device)
    del gram
    out = [((torch.as_tensor(np.asarray(x[query[start:start + row_chunk]]), dtype=torch.float64, device=device)
             - mean) / std) @ weights for start in range(0, len(query), row_chunk)]
    return torch.cat(out).cpu().numpy()


def expert(x, y: np.ndarray, fit: np.ndarray, query: np.ndarray, classes: int, device="cpu",
           alpha: float = ALPHA, mode: str | None = None) -> np.ndarray:
    """Class-balanced ridge logits ``[len(query), classes]`` fitted on ``fit`` in float64."""
    labels = torch.as_tensor(y[fit], device=device)
    targets = torch.nn.functional.one_hot(labels, classes).to(torch.float64)
    counts = targets.sum(0)
    if bool((counts == 0).any()):
        raise ValueError("a class is missing from the training rows")
    root = (len(fit) / (classes * counts[labels])).sqrt()
    rows = np.concatenate([fit, query])
    nf = len(fit)
    mode = mode or ("dual" if nf <= x.shape[1] else "primal")
    if GPU_BUDGET is not None and mode == "dual" and 4 * len(rows) ** 2 * 8 > GPU_BUDGET:
        return _dual_tiled(x, targets, root, fit, query, device, alpha)
    if GPU_BUDGET is not None and mode == "primal" and 3 * x.shape[1] ** 2 * 8 > GPU_BUDGET:
        return _primal_tiled(x, targets, root, fit, query, device, alpha)
    if mode == "dual":
        kernel = torch.zeros(len(rows), len(rows), dtype=torch.float64, device=device)
        for z in standardised(x, fit, rows, device):
            kernel.addmm_(z, z.T)
        k = kernel[:nf, :nf]
        scale = k.diagonal().mean()
        if scale <= 0:
            return np.zeros((len(query), classes))
        sym = k * root[:, None] * root[None, :]
        sym = (sym + sym.T) / 2
        sym.diagonal().add_(alpha * scale)
        beta = root[:, None] * torch.cholesky_solve(root[:, None] * targets, torch.linalg.cholesky(sym))
        return (kernel[nf:, :nf] @ beta).cpu().numpy()
    return primal(x, targets, root, fit, query, device, alpha)


def regression_dual(x, targets: np.ndarray, fit: np.ndarray, query: np.ndarray, device="cpu",
                    alpha: float = ALPHA) -> np.ndarray:
    """Dual ridge regression on centered targets (single- or multi-output)."""
    t = np.asarray(targets, dtype=np.float64).reshape(len(targets), -1)
    rows = np.concatenate([fit, query])
    kernel = build_kernel(x, fit, rows, device)
    nf = len(fit)
    k = kernel[:nf, :nf].clone()
    scale = k.diagonal().mean()
    tmean = t[fit].mean(0)
    if scale <= 0:
        return np.broadcast_to(tmean, (len(query), t.shape[1])).copy()
    k = (k + k.T) / 2
    k.diagonal().add_(alpha * scale)
    beta = torch.cholesky_solve(torch.as_tensor(t[fit] - tmean, dtype=torch.float64), torch.linalg.cholesky(k))
    return (kernel[nf:, :nf] @ beta).numpy() + tmean


class GramBank:
    """Exact primal Gram reuse across outer/inner CV folds when ``n_fit > d`` (TUAB, Sleep-EDFx, SEED-VIG,
    Things-EEG2). Accumulates per-class (or regression) sufficient statistics over ``base`` rows once and
    subtracts held-out rows analytically for each fold."""

    def __init__(self, x, base: np.ndarray, labels: np.ndarray | None = None, classes: int | None = None,
                 targets: np.ndarray | None = None, device="cpu", row_chunk: int = 2048):
        if (labels is None) == (targets is None):
            raise ValueError("provide either labels (classification) or targets (regression)")
        self.x, self.device, self.row_chunk = x, device, row_chunk
        self.base = np.asarray(base)
        self.regression = targets is not None
        self.labels = None if self.regression else np.asarray(labels).astype(np.int64)
        self.targets = None if not self.regression else np.asarray(targets, dtype=np.float64).reshape(len(x), -1)
        self.classes = 1 if self.regression else int(classes)
        self.shift = self._mean(self.base)
        self.moments = self._moments(self.base)

    def _rows(self, rows: np.ndarray):
        for start in range(0, len(rows), self.row_chunk):
            ordered = np.sort(rows[start:start + self.row_chunk])
            yield ordered, torch.as_tensor(np.asarray(self.x[ordered]), dtype=torch.float64, device=self.device)

    def _mean(self, rows: np.ndarray) -> torch.Tensor:
        total = torch.zeros(self.x.shape[1], dtype=torch.float64, device=self.device)
        for _, block in self._rows(rows):
            total += block.sum(0)
        return total / len(rows)

    def _moments(self, rows: np.ndarray, weights: np.ndarray | None = None) -> dict:
        d, groups = self.x.shape[1], self.classes
        out: dict = dict(count=np.zeros(groups),
                         first=torch.zeros(groups, d, dtype=torch.float64, device=self.device),
                         diag=torch.zeros(groups, d, dtype=torch.float64, device=self.device))
        if weights is None:
            out["second"] = [torch.zeros(d, d, dtype=torch.float64, device=self.device) for _ in range(groups)]
        else:
            out["weighted"] = torch.zeros(d, d, dtype=torch.float64, device=self.device)
        if self.regression:
            k = self.targets.shape[1]
            out.update(tsum=np.zeros(k), cross=torch.zeros(d, k, dtype=torch.float64, device=self.device))
        for ordered, block in self._rows(rows):
            block = block - self.shift
            if self.regression:
                out["tsum"] += self.targets[ordered].sum(0)
                out["cross"].addmm_(block.T, torch.as_tensor(self.targets[ordered], device=self.device))
            lab = np.zeros(len(ordered), dtype=np.int64) if self.regression else self.labels[ordered]
            for c in np.unique(lab):
                part = block if self.regression else block[torch.as_tensor(lab == c, device=self.device)]
                out["count"][c] += len(part)
                out["first"][c] += part.sum(0)
                out["diag"][c] += (part * part).sum(0)
                if weights is None:
                    out["second"][c].addmm_(part.T, part)
                else:
                    out["weighted"].addmm_(part.T, part, alpha=float(weights[c]))
        return out

    def expert(self, fit: np.ndarray, query: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
        inside = np.isin(self.base, fit)
        if inside.sum() != len(fit):
            raise ValueError("fit must be a subset of base rows")
        left = self.base[~inside]
        d = self.x.shape[1]
        count = (np.array([float(len(fit))]) if self.regression else
                 np.bincount(self.labels[fit], minlength=self.classes).astype(np.float64))
        if (count == 0).any():
            raise ValueError("a class is missing from the training rows")
        n = count.sum()
        w = np.ones(1) if self.regression else n / (self.classes * count)
        base = self.moments
        held = self._moments(left, weights=w) if len(left) else None
        first = base["first"] - held["first"] if held is not None else base["first"]
        diag = (base["diag"] - held["diag"] if held is not None else base["diag"]).sum(0)
        mean = first.sum(0) / n
        var = (diag / n - mean * mean).clamp_min(0)
        std = var.sqrt().clamp_min(STD_FLOOR)
        moment = held.pop("weighted").neg_() if held is not None else torch.zeros(d, d, dtype=torch.float64,
                                                                                  device=self.device)
        for g in range(self.classes):
            moment.add_(base["second"][g], alpha=float(w[g]))
        wt = torch.as_tensor(w, dtype=torch.float64, device=self.device)
        weighted = (wt[:, None] * first).sum(0)
        total = float((w * count).sum())
        moment.addr_(weighted, mean, alpha=-1).addr_(mean, weighted, alpha=-1).addr_(mean, mean, alpha=total)
        moment.div_(std[:, None]).div_(std[None, :])
        nu = float((var / (std * std)).sum())
        if nu <= 0:
            return np.zeros((len(query), self.targets.shape[1] if self.regression else self.classes))
        moment.diagonal().add_(alpha * nu)
        if self.regression:
            tsum = base["tsum"] - (held["tsum"] if held is not None else 0)
            tmean = tsum / n
            cross = base["cross"] - (held["cross"] if held is not None else 0)
            right = (cross - torch.outer(mean, torch.as_tensor(tsum, device=self.device))) / std[:, None]
        else:
            right = torch.stack([float(w[g]) * (first[g] - count[g] * mean) for g in range(self.classes)], 1) / std[:, None]
        del held
        factor = torch.linalg.cholesky(moment)
        del moment
        weights = torch.cholesky_solve(right, factor)
        del factor
        position = {r: i for i, r in enumerate(query)}
        out = np.empty((len(query), weights.shape[1]))
        for ordered, block in self._rows(query):
            out[[position[r] for r in ordered]] = (((block - self.shift - mean) / std) @ weights).cpu().numpy()
        return out + (tmean if self.regression else 0)


def regression_expert(x, targets: np.ndarray, fit: np.ndarray, query: np.ndarray, device="cpu",
                      alpha: float = ALPHA, bank: GramBank | None = None) -> np.ndarray:
    """Closed-form ridge regression (dual when ``len(fit) <= d``, primal ``GramBank`` when ``len(fit) > d``)."""
    t = np.asarray(targets, dtype=np.float64)
    out_dim = 1 if t.ndim == 1 else t.shape[1]
    if len(fit) > x.shape[1]:
        bank = bank or GramBank(x, np.arange(len(x)), targets=t, device="cpu")
        res = bank.expert(fit, query, alpha=alpha)
    else:
        res = regression_dual(x, t, fit, query, device=device, alpha=alpha)
    return res[:, 0] if t.ndim == 1 and out_dim == 1 else res


def softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - values.max(-1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(-1, keepdims=True)


def bac(y: np.ndarray, scores: np.ndarray) -> float:
    prediction = scores.argmax(-1)
    return float(np.mean([np.mean(prediction[y == c] == c) for c in np.unique(y)]))


def unit_norm(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def things_probs(pred: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    """Softmax over candidate CLIP vectors of cosine similarity ``unit(pred) @ unit(candidates).T``."""
    return softmax(unit_norm(np.asarray(pred, dtype=np.float64)) @ unit_norm(np.asarray(candidates, dtype=np.float64)).T)


def things_scores(scores_or_cos: np.ndarray, truth: np.ndarray, seeds: tuple[int, ...] = (0, 1, 2)) -> dict[str, np.ndarray]:
    """Per-row 2-way accuracy (all 199 negatives), sampled 2-way accuracy, and top-5 accuracy (%) on Things-EEG2."""
    true = scores_or_cos[np.arange(len(truth)), truth]
    others = scores_or_cos.shape[1] - 1
    two_way = (scores_or_cos < true[:, None]).sum(1) / others
    rank = (scores_or_cos > true[:, None]).sum(1)
    sampled = []
    for s in seeds:
        rng = np.random.default_rng(s)
        neg = rng.integers(0, others, len(truth))
        neg = neg + (neg >= truth)
        sampled.append((true > scores_or_cos[np.arange(len(truth)), neg]).astype(float))
    return dict(two_way=100.0 * two_way, sampled_two_way=100.0 * np.mean(sampled, 0),
                top5=100.0 * (rank < 5).astype(float))
