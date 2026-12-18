"""Classical within-subject checks of the Lee2019 development cells, in the protocol of Lee et al. 2019
(GigaScience 8(5), giz002): per subject and session, fit on the offline run, test on the online run.

- MI: 20 motor channels, 8-30 Hz (5th-order Butterworth), [1, 3.5) s, CSP (2 filters per class), log-variance, LDA.
- SSVEP: multichannel CCA on 10 occipital channels against sines and cosines at f and 2f over [0, 4) s
  (training-free, every trial), and shrinkage LDA on log power at f and 2f.
- ERP: mean amplitude in ten consecutive intervals (25-26 samples) of [0, 1) s on all channels, shrinkage LDA; balanced accuracy
  and AUC per epoch, and the latency of the largest target-minus-nontarget deflection at Pz.

Usage: python scripts/check_dev_cells.py --caches <dev caches> [--out checks.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.signal import butter, sosfiltfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import roc_auc_score

from opview.data import dev_cells
from opview.eval.dev_panel import balanced_accuracy

RATE = 256
MOTOR = ["FC5", "FC3", "FC1", "FC2", "FC4", "FC6", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
         "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6"]
OCCIPITAL = ["P7", "P3", "Pz", "P4", "P8", "PO9", "O1", "Oz", "O2", "PO10"]
SSVEP_HZ = {"down": 5.45, "right": 6.67, "left": 8.57, "up": 12.0}     # Lee et al. 2019, stimulus positions


def runs(task: str, caches: Path):
    cell = dev_cells.load(task, caches)
    with np.load(caches / task / "rows.npz") as rows:
        session, run = rows["session"], rows["run"]
    for subject in np.unique(cell.subjects):
        for s in (1, 2):
            train = np.flatnonzero((cell.subjects == subject) & (session == s) & (run == 0))
            test = np.flatnonzero((cell.subjects == subject) & (session == s) & (run == 1))
            yield cell, subject, s, train, test


def csp_features(x: np.ndarray, filters: np.ndarray) -> np.ndarray:
    projected = np.einsum("fc,nct->nft", filters, x)
    variance = projected.var(-1)
    return np.log(variance / variance.sum(1, keepdims=True))


def check_mi(caches: Path) -> dict:
    sos = butter(5, (8, 30), btype="bandpass", fs=RATE, output="sos")
    out = {1: [], 2: []}
    for cell, subject, session, train, test in runs("lee2019_mi", caches):
        picks = [cell.channel_names.index(c) for c in MOTOR]
        x = sosfiltfilt(sos, np.asarray(cell.x[np.concatenate([train, test])][:, picks], dtype=np.float64), axis=-1)
        x = x[..., RATE:int(3.5 * RATE)]
        xtr, xte, ytr, yte = x[:len(train)], x[len(train):], cell.y[train], cell.y[test]
        covariance = [np.mean([t @ t.T / np.trace(t @ t.T) for t in xtr[ytr == c]], axis=0) for c in (0, 1)]
        _, vectors = eigh(covariance[0], covariance[0] + covariance[1])
        filters = vectors[:, [0, 1, -2, -1]].T
        lda = LinearDiscriminantAnalysis().fit(csp_features(xtr, filters), ytr)
        out[session].append(float(np.mean(lda.predict(csp_features(xte, filters)) == yte)))
    return {f"session{s}": float(np.mean(v)) for s, v in out.items()} | {"subjects": len(out[1])}


def canonical_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Largest canonical correlation of the columns of ``a`` and ``b`` (both [samples, variables])."""
    qa, _ = np.linalg.qr(a - a.mean(0))
    qb, _ = np.linalg.qr(b - b.mean(0))
    return float(np.linalg.svd(qa.T @ qb, compute_uv=False)[0])


def references(frequency: float, samples: int) -> np.ndarray:
    t = np.arange(samples) / RATE
    return np.stack([f(2 * np.pi * h * frequency * t) for h in (1, 2) for f in (np.sin, np.cos)], axis=1)


def check_ssvep(caches: Path) -> dict:
    cca = {1: [], 2: []}
    lda = {1: [], 2: []}
    for cell, subject, session, train, test in runs("lee2019_ssvep", caches):
        picks = [cell.channel_names.index(c) for c in OCCIPITAL]
        rows = np.concatenate([train, test])
        x = np.asarray(cell.x[rows][:, picks], dtype=np.float64)
        x -= x.mean(-1, keepdims=True)
        frequencies = [SSVEP_HZ[name] for name in cell.class_names]
        refs = [references(f, x.shape[-1]) for f in frequencies]
        predicted = [int(np.argmax([canonical_correlation(trial.T, ref) for ref in refs])) for trial in x]
        cca[session].append(float(np.mean(np.asarray(predicted) == cell.y[rows])))
        spectrum = np.abs(np.fft.rfft(x * np.hanning(x.shape[-1]), axis=-1)) ** 2
        bins = np.fft.rfftfreq(x.shape[-1], 1 / RATE)
        power = np.log(np.stack([spectrum[..., np.abs(bins - h * f) <= 0.25].mean(-1)
                                 for f in frequencies for h in (1, 2)], axis=-1)).reshape(len(rows), -1)
        model = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(power[:len(train)], cell.y[train])
        lda[session].append(balanced_accuracy(cell.y[test], model.predict(power[len(train):])))
    return {"cca": {f"session{s}": float(np.mean(v)) for s, v in cca.items()},
            "shrinkage_lda_band_power": {f"session{s}": float(np.mean(v)) for s, v in lda.items()}}


def check_erp(caches: Path) -> dict:
    accuracy, auc, difference = [], [], []
    cell = dev_cells.load("lee2019_erp", caches)
    target = cell.class_names.index("target")
    with np.load(caches / "lee2019_erp" / "rows.npz") as rows:
        run = rows["run"]
    pz = cell.channel_names.index("Pz")
    for subject in np.unique(cell.subjects):
        train = np.flatnonzero((cell.subjects == subject) & (run == 0))
        test = np.flatnonzero((cell.subjects == subject) & (run == 1))
        x = np.asarray(cell.x[np.concatenate([train, test])], dtype=np.float64)
        features = np.stack([part.mean(-1) for part in np.array_split(x, 10, axis=-1)], -1).reshape(len(x), -1)
        y = (cell.y[np.concatenate([train, test])] == target).astype(int)
        model = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(features[:len(train)], y[:len(train)])
        accuracy.append(balanced_accuracy(y[len(train):], model.predict(features[len(train):])))
        auc.append(roc_auc_score(y[len(train):], model.decision_function(features[len(train):])))
        difference.append(x[y == 1, pz].mean(0) - x[y == 0, pz].mean(0))
    grand = np.mean(difference, axis=0)
    return {"balanced_accuracy": float(np.mean(accuracy)), "auc": float(np.mean(auc)), "subjects": len(accuracy),
            "pz_peak_ms": float(np.argmax(grand) / RATE * 1000), "pz_peak_uv": float(grand.max())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--caches", required=True)
    parser.add_argument("--out")
    args = parser.parse_args()
    caches = Path(args.caches)
    result = {}
    for name, check in (("lee2019_mi", check_mi), ("lee2019_ssvep", check_ssvep), ("lee2019_erp", check_erp)):
        result[name] = check(caches)
        print(name, json.dumps(result[name]), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
