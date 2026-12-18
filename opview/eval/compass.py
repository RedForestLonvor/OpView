"""The vendored EEG-FM-Benchmark loop (third_party/compass, commit 680b12b), the frozen-feature plugin and the
fine-tuning plugin.

Compass imports its own modules as top-level ``utils`` and ``models``, so its directory goes on
``sys.path``. The plugins live in ``opview/eval/plugins`` under the directory names Compass's
loader expects.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

COMPASS_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "compass"
if str(COMPASS_ROOT) not in sys.path:
    sys.path.insert(0, str(COMPASS_ROOT))

import models.DL  # noqa: E402
import run_finetuning as official  # noqa: E402
import utils.trainer as trainer  # noqa: E402
from models.config import MODEL_CATEGORY  # noqa: E402
from utils.EEGDataLoader import EEGData  # noqa: E402
from utils.logger import Logger  # noqa: E402
from utils.model_loader import import_model  # noqa: E402

PLUGINS = str(Path(__file__).resolve().parent / "plugins")
if PLUGINS not in models.DL.__path__:
    models.DL.__path__.append(PLUGINS)
MODEL_CATEGORY["OpViewFrozen"] = "DL"
MODEL_CATEGORY["OpViewFinetune"] = "DL"

TASKS = ("classification", "regression", "matching")
__all__ = ["official", "trainer", "EEGData", "Logger", "import_model", "feature_data", "cross_splits",
           "within_splits"]


def feature_data(matrix: np.ndarray, targets, subjects, task: str = "classification", usage=None,
                 image_features=None, name: str = "cell") -> EEGData:
    """An ``EEGData`` over fixed features ``[N, D]`` (a memory map stays a memory map).

    ``targets``: class labels (classification; matching: the image identity) or regression values.
    """
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}")
    targets = np.asarray(targets)
    width = int(matrix.shape[1])
    data = EEGData(name, np.empty((0, width, 1), dtype=np.float32), np.empty(0, dtype=np.int64),
                   [f"feature_{i}" for i in range(width)], 1, dataset_type=task,
                   is_binary=task == "classification" and len(np.unique(targets)) == 2)
    data.eeg_data = matrix[:, :, None]
    data.labels = None if task == "regression" else targets.astype(np.int64)
    data.regression_values = targets.astype(np.float64) if task == "regression" else None
    data.img_feature = None if image_features is None else np.asarray(image_features, dtype=np.float32)
    data.subject_ids = np.asarray(subjects)
    data.usage = None if usage is None else np.asarray(usage).astype("U10")
    return data


def cross_splits(data: EEGData, method: str = "LOSO") -> list[dict]:
    """Official cross-subject folds: ``LOSO`` (numeric subject order) or ``10-fold`` (subjects shuffled with NumPy's
    global generator, as ``run_single_seed`` does right after seeding).

    With a ``usage`` column (SEED, CHB-MIT) a fold trains on the training subjects' ``train`` rows
    and tests on the held-out subjects' ``test`` rows.
    """
    return official.split_dataset_cross(data, method)


def within_splits(data: EEGData, fraction: float | None) -> list[dict]:
    """Official within-subject folds: the first ``fraction`` of each class per subject (regression: a random
    ``fraction`` from NumPy's global generator), or the ``usage`` column when the data carry one."""
    if (fraction is None) == (data.usage is None):
        raise ValueError("give exactly one of fraction and usage")
    return official.split_dataset_fewshot(data, train_percentage=0.3 if fraction is None else fraction)
