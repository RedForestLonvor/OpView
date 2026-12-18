"""The Compass probe on fixed features: its recipe, the two RNG contracts, and the row loaders.

``per_run``: one seeded run over all folds in order, as Compass's own ``run_single_seed``
(seed, throwaway head, splits, folds). ``per_fold``: the splits of that same run, then one
seeded run per fold (seed, throwaway head, one fold). Splits that draw random numbers (ten
subject folds, the regression few-shot split) are drawn where ``run_single_seed`` draws them.
A fold's ``colstd`` or ``zscore`` is fitted on its training rows inside ``create_dataloaders``, which
leaves the random sequence untouched; ``ea`` is fitted there too, on every subject's own rows.

The trainer evaluates the test fold after every epoch but never selects on it; with
``epoch_eval=False`` those evaluations are skipped. Each skipped evaluation still opens its
loader as often as the evaluation would (a DataLoader iterator draws its base seed from torch's
global generator), so training and the final metrics are unchanged; for matching only the
2-way and 10-way negatives of the final evaluation come from a different Python random state.
"""
from __future__ import annotations

import os
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from typing import Callable
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from opview.eval.compass import Logger, feature_data, import_model, official, trainer
from opview.eval.transforms import fold_transform

# Every recipe value passed to Compass. Class weights and gradient clipping keep Compass's defaults (off):
# its parser reads them with type=bool, so no command-line value can switch them off.
PROBE_RECIPE = dict(epochs=20, batch_size=32, dropout_rate=0.5, optimizer_type="adamw", lr=1e-3, weight_decay=0.01,
                    warmup_epochs=5, min_lr=1e-6)
RNG_CONTRACTS = ("per_run", "per_fold")


def probe_args(seed: int, dataset: str = "cell"):
    """Compass CLI arguments of ``PROBE_RECIPE`` for one seed; everything not named keeps the Compass default."""
    flags = ["--dataset", dataset, "--model_name", "OpViewFrozen", "--task_mode", "Cross",
             "--finetune_strategy", "head_only", "--seeds", str(seed), "--dataloader_workers", "0"]
    for key, value in PROBE_RECIPE.items():
        flags += [f"--{key}", str(value)]
    return official.create_parser().parse_args(flags)


class Rows(Dataset):
    """Rows of a fold as ``[D, 1]`` features (read in batches); ``tensors[1]`` holds the targets for Compass."""

    def __init__(self, matrix, targets: torch.Tensor, indices, transform=None, image_features=None):
        self.matrix = matrix
        self.indices = np.asarray(indices)
        self.transform = transform
        self.tensors = (None, targets[torch.as_tensor(self.indices, dtype=torch.long)])
        self.images = None if image_features is None else torch.as_tensor(image_features[self.indices])

    def __len__(self):
        return len(self.indices)

    def __getitems__(self, positions):
        rows = np.asarray(self.matrix[self.indices[positions]], dtype=np.float32)
        if self.transform is not None:
            rows = self.transform(rows, self.indices[positions])
        batch = (torch.from_numpy(rows.reshape(len(positions), -1, 1)), self.tensors[1][positions])
        return batch if self.images is None else (*batch, self.images[positions])


def _batch(items):
    return items


def _skipped_evaluation(model, dataloader, criterion, task_type, *args, **kwargs) -> dict:
    """Consume the evaluation's draws from torch's global generator (one per loader pass), compute nothing."""
    for _ in range(2 if task_type == "matching" else 1):
        iter(dataloader)
    return {"loss": 0.0}


def _quiet() -> ExitStack:
    stack = ExitStack()
    sink = stack.enter_context(open(os.devnull, "w"))
    stack.enter_context(redirect_stdout(sink))
    stack.enter_context(redirect_stderr(sink))
    return stack


def _targets(task: str, targets) -> torch.Tensor:
    return torch.as_tensor(np.asarray(targets), dtype=torch.float32 if task == "regression" else torch.long)


def run_probe(matrix: np.ndarray, targets, subjects, make_splits: Callable, transform: str, seed: int, *,
              task: str = "classification", usage=None, image_features=None, device: str = "cuda",
              epoch_eval: bool = False) -> tuple[list[dict], list[dict]]:
    """One seeded Compass run: ``(splits, per-split results)``; ``make_splits(data)`` runs after the throwaway head."""
    data = feature_data(matrix, targets, subjects, task, usage, image_features)
    target_tensor = _targets(task, targets)
    args = probe_args(seed)

    def create_dataloaders(eeg_data, train_mask, test_mask, batch_size, device_, num_workers=0, pin_memory=None):
        train_rows = np.flatnonzero(train_mask)
        rows_transform = fold_transform(matrix, transform, train_rows, subjects)
        sets = [Rows(matrix, target_tensor, rows, rows_transform, data.img_feature)
                for rows in (train_rows, np.flatnonzero(test_mask))]
        return tuple(DataLoader(d, batch_size=batch_size, shuffle=i == 0, num_workers=0, collate_fn=_batch,
                                pin_memory=False if pin_memory is None else pin_memory, drop_last=False)
                     for i, d in enumerate(sets))

    with _quiet() as stack:
        stack.enter_context(patch.object(official, "create_dataloaders", create_dataloaders))
        if not epoch_eval:
            stack.enter_context(patch.object(trainer, "evaluate_model", _skipped_evaluation))
        official.set_seed(seed)
        model = import_model("OpViewFrozen", data, **official.build_model_import_kwargs(args))
        splits = make_splits(data)
        if not splits or any(not np.any(s["train_mask"]) or not np.any(s["test_mask"]) for s in splits):
            raise ValueError("a split has no training or no test rows")
        results, _, _ = official.process_all_splits_dl(splits, model, data, task, data.is_binary,
                                                       torch.device(device), args, Logger(verbose=False))
    return splits, results


def probe(matrix: np.ndarray, targets, subjects, make_splits: Callable, transform: str, seed: int, rng: str, *,
          task: str = "classification", usage=None, image_features=None, device: str = "cuda",
          epoch_eval: bool = False) -> list[dict]:
    """Per-split final-epoch test metrics of the probe under the ``per_run`` or ``per_fold`` contract."""
    options = dict(task=task, usage=usage, image_features=image_features, device=device, epoch_eval=epoch_eval)
    if rng == "per_run":
        splits, results = run_probe(matrix, targets, subjects, make_splits, transform, seed, **options)
    elif rng == "per_fold":
        data = feature_data(matrix, targets, subjects, task, usage, image_features)
        with _quiet():
            official.set_seed(seed)
            import_model("OpViewFrozen", data, **official.build_model_import_kwargs(probe_args(seed)))
            splits = make_splits(data)
        results = [run_probe(matrix, targets, subjects, lambda _data, s=split: [s], transform, seed, **options)[1][0]
                   for split in splits]
    else:
        raise ValueError(f"unknown rng contract {rng!r}")
    subjects = np.asarray(subjects)
    out = []
    for split, result in zip(splits, results):
        held = np.unique(subjects[split["test_mask"]]).tolist()
        out.append(dict(test_subjects=held, n_train=int(np.sum(split["train_mask"])),
                        n_test=int(np.sum(split["test_mask"])),
                        metrics={k: float(v) for k, v in result["final_metrics"].items()}))
    return out
