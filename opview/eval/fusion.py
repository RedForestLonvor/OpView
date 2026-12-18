"""Multi-view readout combination rules (Appendix F): calibrated view weights (``R-cal``) and equal weights
(``uniform``), fitted strictly on training-subject out-of-fold predictions.

- Classification (and retrieval cast as candidate-image classification): per-view temperature ``T_v > 0`` fitted on
  each view's inner out-of-fold probabilities by minimizing class-balanced negative log-likelihood (``log T_v`` in
  ``[-7, 7]``), followed by simplex weights ``w_v >= 0.002`` minimizing class-balanced NLL of the calibrated mixture
  with L2 regularization ``0.01`` toward uniform weights (``SLSQP``).
- Regression: per-view affine recalibration ``a_v + b_v * y_hat`` fitted by least squares on inner out-of-fold
  predictions, followed by simplex weights ``w_v >= 0.002`` minimizing variance-normalized MSE plus the same L2
  anchor toward uniform weights.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from opview.eval import ridge

LOWER = 0.002
L2 = 0.01
RULES = ("R-cal", "uniform", "R-ll", "R-bac")


def calibrated_probs(p: np.ndarray, temperature: float) -> np.ndarray:
    """``softmax(log(p) / T)`` along the last axis."""
    return ridge.softmax(np.log(np.clip(p, 1e-300, None)) / temperature)


def fit_temperature(p: np.ndarray, y: np.ndarray) -> float:
    """Temperature ``T > 0`` minimizing class-balanced negative log-likelihood of ``p [n, C]`` on ``y``."""
    counts = np.bincount(y, minlength=p.shape[1])
    weight = 1.0 / (p.shape[1] * np.maximum(counts[y], 1))

    def loss(log_t: float) -> float:
        q = calibrated_probs(p, float(np.exp(log_t)))
        return float(-(weight * np.log(np.clip(q[np.arange(len(y)), y], 1e-300, None))).sum())

    return float(np.exp(minimize_scalar(loss, bounds=(-7.0, 7.0), method="bounded", options=dict(xatol=1e-6)).x))


def fit_simplex_weights(oof: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Simplex weights ``[V]`` from out-of-fold expert probabilities ``[n, V, C]``."""
    views, classes = oof.shape[1], oof.shape[2]
    true = oof[np.arange(len(y)), :, y]
    counts = np.bincount(y, minlength=classes)
    row_weight = 1.0 / (classes * np.maximum(counts[y], 1))
    anchor = np.full(views, 1.0 / views)

    def objective(theta):
        q = true @ theta + 1e-12
        value = float(-row_weight @ np.log(q) + L2 / 2 * np.sum((theta - anchor) ** 2))
        gradient = -(true.T @ (row_weight / q)) + L2 * (theta - anchor)
        return value, gradient

    answer = minimize(objective, anchor, method="SLSQP", jac=True, bounds=[(LOWER, 1.0)] * views,
                      constraints={"type": "eq", "fun": lambda t: t.sum() - 1.0, "jac": lambda t: np.ones_like(t)},
                      options={"ftol": 1e-12, "maxiter": 2000})
    theta = np.asarray(answer.x)
    if not answer.success or abs(theta.sum() - 1) > 1e-8 or (theta < LOWER - 1e-9).any():
        raise ValueError(f"simplex weight optimization failed: {answer.message}")
    return theta


def mix_classification(oof: np.ndarray, experts: np.ndarray, fit_y: np.ndarray) -> dict[str, dict]:
    """Combine per-view class probabilities ``oof [n_fit, V, C]`` and ``experts [n_query, V, C]``."""
    classes = oof.shape[2]
    out: dict[str, dict] = {}
    theta_ll = fit_simplex_weights(oof, fit_y)
    out["R-ll"] = dict(weights=theta_ll, test=(theta_ll[None, :, None] * experts).sum(1),
                       oof=(theta_ll[None, :, None] * oof).sum(1))
    temps = np.array([fit_temperature(oof[:, v], fit_y) for v in range(oof.shape[1])])
    cal_oof = np.stack([calibrated_probs(oof[:, v], t) for v, t in enumerate(temps)], 1)
    cal_test = np.stack([calibrated_probs(experts[:, v], t) for v, t in enumerate(temps)], 1)
    theta_cal = fit_simplex_weights(cal_oof, fit_y)
    out["R-cal"] = dict(weights=theta_cal, temperatures=temps,
                        test=(theta_cal[None, :, None] * cal_test).sum(1),
                        oof=(theta_cal[None, :, None] * cal_oof).sum(1))
    gain = np.array([max(0.0, ridge.bac(fit_y, oof[:, v]) - 1.0 / classes) for v in range(oof.shape[1])])
    theta_bac = gain / gain.sum() if gain.sum() > 0 else np.full(len(gain), 1.0 / len(gain))
    out["R-bac"] = dict(weights=theta_bac, test=(theta_bac[None, :, None] * experts).sum(1),
                        oof=(theta_bac[None, :, None] * oof).sum(1))
    out["uniform"] = dict(weights=np.full(oof.shape[1], 1.0 / oof.shape[1]),
                          test=experts.mean(1), oof=oof.mean(1))
    return out


def mix_regression(oof: np.ndarray, experts: np.ndarray, fit_y: np.ndarray) -> dict[str, dict]:
    """Combine per-view scalar predictions ``oof [n_fit, V]`` and ``experts [n_query, V]`` via ``R-cal`` and
    ``uniform``."""
    views = oof.shape[1]
    t = np.asarray(fit_y, dtype=np.float64)
    a, b = np.zeros(views), np.zeros(views)
    for v in range(views):
        var = oof[:, v].var()
        b[v] = float(np.mean((oof[:, v] - oof[:, v].mean()) * (t - t.mean())) / var) if var > 0 else 0.0
        a[v] = float(t.mean() - b[v] * oof[:, v].mean())
    cal_oof, cal_test = a + b * oof, a + b * experts
    scale = max(float(t.var()), 1e-12)
    anchor = np.full(views, 1.0 / views)

    def objective(theta):
        err = cal_oof @ theta - t
        value = float(np.mean(err * err) / scale + L2 / 2 * np.sum((theta - anchor) ** 2))
        gradient = 2 * (cal_oof.T @ err) / len(t) / scale + L2 * (theta - anchor)
        return value, gradient

    answer = minimize(objective, anchor, method="SLSQP", jac=True, bounds=[(LOWER, 1.0)] * views,
                      constraints={"type": "eq", "fun": lambda q: q.sum() - 1.0, "jac": lambda q: np.ones_like(q)},
                      options={"ftol": 1e-12, "maxiter": 2000})
    theta = np.asarray(answer.x)
    if not answer.success or abs(theta.sum() - 1) > 1e-8 or (theta < LOWER - 1e-9).any():
        raise ValueError(f"regression simplex weight fit failed: {answer.message}")
    return {
        "R-cal": dict(weights=theta, scale=b, offset=a, test=cal_test @ theta, oof=cal_oof @ theta),
        "uniform": dict(weights=anchor, test=experts.mean(1), oof=oof.mean(1)),
    }


def mix_matching(oof_pred: list[np.ndarray], test_pred: list[np.ndarray], train_candidates: np.ndarray,
                 fit_classes: np.ndarray, test_bank: np.ndarray) -> dict[str, dict]:
    """Combine per-view CLIP predictions on Things-EEG2 via ``R-cal`` (candidate-image classification over cosine
    similarities) and ``uniform`` (equal-weight mean of L2-normalized predicted CLIP embeddings)."""
    oof_probs = np.stack([ridge.things_probs(p, train_candidates) for p in oof_pred], 1)
    test_probs = np.stack([ridge.things_probs(p, test_bank) for p in test_pred], 1)
    mixed = mix_classification(oof_probs, test_probs, fit_classes)
    equal_vec = np.mean([ridge.unit_norm(np.nan_to_num(p)) for p in test_pred], 0)
    equal_cos = ridge.unit_norm(equal_vec) @ ridge.unit_norm(test_bank).T
    return {
        "R-cal": dict(weights=mixed["R-cal"]["weights"], temperatures=mixed["R-cal"]["temperatures"],
                      scores=mixed["R-cal"]["test"]),
        "uniform": dict(weights=np.full(len(test_pred), 1.0 / len(test_pred)), scores=equal_cos),
    }


def evaluate_classification_fold(views: list, y: np.ndarray, subjects: np.ndarray, fit: np.ndarray,
                                 query: np.ndarray, device="cpu", inner: str = "subjects",
                                 reuse: bool = False) -> dict:
    """Run one outer classification fold across ``views``: inner OOF ridge probabilities, ``mix_classification``
    (``R-cal``, ``uniform``, ``R-ll``, ``R-bac``), and outer test ridge probabilities."""
    clock = time.time()
    classes = int(y.max()) + 1
    position = np.full(len(y), -1)
    position[fit] = np.arange(len(fit))
    oof = np.full((len(fit), len(views), classes), np.nan)
    splits = list(ridge.subject_partitions(fit, subjects) if inner == "subjects" else
                  ridge.block_partitions(fit, y) if inner == "blocks" else ridge.trial_partitions(fit, y))
    reused = {}
    for v, x in enumerate(views):
        if reuse and max(len(rest) for rest, _ in splits) <= x.shape[1]:
            whole = len(fit) <= x.shape[1]
            rows = np.concatenate([fit, query]) if whole else fit
            kernel = ridge.build_kernel(x, fit, rows, device)
            for rest, held in splits:
                oof[position[held], v] = ridge.softmax(
                    ridge.dual_solve(kernel, position[rest], position[held], y[rest], classes, ridge.ALPHA))
            if whole:
                reused[v] = ridge.dual_solve(kernel, np.arange(len(fit)), np.arange(len(fit), len(rows)),
                                             y[fit], classes, ridge.ALPHA)
            del kernel
            continue
        for rest, held in splits:
            oof[position[held], v] = ridge.softmax(ridge.expert(x, y, rest, held, classes, device))
    if not np.isfinite(oof).all():
        raise ValueError("every training row requires an out-of-fold prediction")
    oof_sec = time.time() - clock
    clock = time.time()
    logits = np.stack([reused[v] if v in reused else ridge.expert(x, y, fit, query, classes, device)
                       for v, x in enumerate(views)], 1)
    experts = ridge.softmax(logits)
    outer_sec = time.time() - clock
    clock = time.time()
    mixed = mix_classification(oof, experts, y[fit])
    mix_sec = time.time() - clock
    return dict(oof=oof, logits=logits, experts=experts, mixed=mixed,
                seconds=dict(oof=oof_sec, outer=outer_sec, mix=mix_sec))
