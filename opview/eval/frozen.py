"""Frozen probing of one feature matrix under the two Compass protocols: cross-subject and within-subject."""
from __future__ import annotations

import numpy as np

from opview.eval.compass import cross_splits, within_splits
from opview.eval.head import probe

PROTOCOLS = ("cross", "within")


def split_maker(protocol: str, method: str = "LOSO", fraction: float | None = None):
    """The split function of a protocol: ``cross`` (``LOSO`` or ``10-fold``) or ``within`` (fraction, or usage)."""
    if protocol == "cross":
        return lambda data: cross_splits(data, method)
    if protocol == "within":
        return lambda data: within_splits(data, fraction)
    raise ValueError(f"unknown protocol {protocol!r}")


def score(matrix: np.ndarray, targets, subjects, protocol: str, transform: str, seed: int, *, method: str = "LOSO",
          fraction: float | None = None, rng: str = "per_run", task: str = "classification", usage=None,
          image_features=None, device: str = "cuda", epoch_eval: bool = False) -> dict:
    """Per-split metrics of one seeded probe run and their mean over splits."""
    splits = probe(matrix, targets, subjects, split_maker(protocol, method, fraction), transform, seed, rng,
                   task=task, usage=usage, image_features=image_features, device=device, epoch_eval=epoch_eval)
    keys = sorted(set.intersection(*(set(s["metrics"]) for s in splits)))
    return dict(splits=splits, mean={k: float(np.mean([s["metrics"][k] for s in splits])) for k in keys})
