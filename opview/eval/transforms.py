"""The feature protocols: ``raw`` (as exported), ``zscore`` (per-column z-score fitted on the fold's training
rows), ``colstd`` (that z-score x 1/sqrt(width)) and ``ea`` (per-column z-score inside each subject, fitted on
that subject's own rows; transductive)."""
from __future__ import annotations

import numpy as np

EPSILON = 1e-6   # absolute std floor: sketch column stds are about 1e-2 to 1, so it acts on train-constant columns
TRANSFORMS = ("raw", "colstd", "zscore", "ea")
COLUMN_CHUNK = 2048
CHUNK_VALUES = 1 << 27


class ColumnStandardiser:
    """``colstd`` (``zscore`` with ``scaled=False``) of one fold: float64 mean and population std of each
    column over ``train_rows``.

    Applied row-wise as ``((x - mean) / std * 1/sqrt(width))`` (``zscore``: without the factor) in float64,
    cast to float32, which equals transforming the whole matrix at once.
    """

    def __init__(self, matrix: np.ndarray, train_rows, scaled: bool = True) -> None:
        rows = np.asarray(train_rows)
        width = int(matrix.shape[1])
        self.mean = np.empty((1, width))
        self.std = np.empty((1, width))
        # Column blocks of at most ~CHUNK_VALUES float64 values (columns are reduced independently, so the
        # block width does not change the result); a memory-mapped matrix is read one block at a time.
        chunk = max(1, min(COLUMN_CHUNK, CHUNK_VALUES // max(1, len(rows))))
        for start in range(0, width, chunk):
            part = np.asarray(matrix[rows, start:start + chunk], dtype=np.float32).astype(np.float64)
            self.mean[:, start:start + chunk] = part.mean(0, keepdims=True)
            self.std[:, start:start + chunk] = np.maximum(part.std(0, ddof=0, keepdims=True), EPSILON)
        self.weight = 1.0 / np.sqrt(width) if scaled else 1.0

    def __call__(self, values: np.ndarray, indices=None) -> np.ndarray:
        out = np.array(values, dtype=np.float64)        # in place on one copy: the same operations, a third of the time
        out -= self.mean
        out /= self.std
        out *= self.weight
        return out.astype(np.float32)


class SubjectStandardiser:
    """``ea``: the paper's feature EA. Each column is standardised inside each subject with the mean and unbiased
    std (floor ``EPSILON``) of that subject's own rows, labels unused, no 1/sqrt(width) factor.

    Transductive: a test subject's unlabelled rows set its statistics, so the transform does not depend on the
    fold. Applied row-wise, given each row's matrix index, in float64 and cast to float32.
    """

    def __init__(self, matrix: np.ndarray, subjects) -> None:
        subjects = np.asarray(subjects)
        if len(subjects) != matrix.shape[0]:
            raise ValueError(f"{len(subjects)} subject labels for {matrix.shape[0]} rows")
        width = int(matrix.shape[1])
        names, self.row_subject = np.unique(subjects, return_inverse=True)
        self.mean = np.empty((len(names), width))
        self.std = np.empty((len(names), width))
        for index, name in enumerate(names):
            rows = np.flatnonzero(self.row_subject == index)
            if len(rows) < 2:
                raise ValueError(f"subject {name!r} has {len(rows)} row; its std is undefined")
            chunk = max(1, min(COLUMN_CHUNK, CHUNK_VALUES // len(rows)))
            for start in range(0, width, chunk):
                part = np.asarray(matrix[rows, start:start + chunk], dtype=np.float32).astype(np.float64)
                self.mean[index, start:start + chunk] = part.mean(0)
                self.std[index, start:start + chunk] = np.maximum(part.std(0, ddof=1), EPSILON)

    def __call__(self, values: np.ndarray, indices) -> np.ndarray:
        subject = self.row_subject[np.asarray(indices)]
        return ((values - self.mean[subject]) / self.std[subject]).astype(np.float32)


def fold_transform(matrix: np.ndarray, protocol: str, train_rows, subjects=None):
    """The per-row transform of one fold: None for ``raw``, a ``ColumnStandardiser`` for ``colstd`` and ``zscore``,
    a ``SubjectStandardiser`` of ``subjects`` for ``ea``."""
    if protocol == "raw":
        return None
    if protocol in ("colstd", "zscore"):
        return ColumnStandardiser(matrix, train_rows, scaled=protocol == "colstd")
    if protocol == "ea":
        if subjects is None:
            raise ValueError("ea needs the subject of every row")
        return SubjectStandardiser(matrix, subjects)
    raise ValueError(f"unknown protocol {protocol!r}")
