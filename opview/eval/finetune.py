"""Compass full fine-tuning of one view's encoder through its fixed count-sketch readout, on raw evaluation windows.

The vendored loop runs unchanged: ``set_seed``, a throwaway model, the official cross-subject splits, then
``process_all_splits_dl`` (per fold a fresh ``OpViewFinetune`` model from the checkpoint, the official
``create_dataloaders`` on the raw windows, ``train_model`` and the final-epoch ``evaluate_model``). Only the
recipe values in ``FINETUNE_RECIPE`` are passed; everything else keeps the Compass default. The encoder sits
inside the plugin as ``main_model`` with its weights trainable and its stochastic layers (drop-path) in eval
mode; the sketch between encoder and head is the frozen readout of ``scripts/extract_features.py``, so the
features at initialisation are the extracted ones. With ``epoch_eval=False`` the per-epoch test evaluations are
skipped as in ``head.run_probe`` (same random sequence, same final metrics).

``process_all_splits_dl`` is called once per fold, in order. Between two folds of its own loop nothing draws a
random number, so this is the same run; it lets each fold be kept as it finishes, with the generator states it
ends with (``rng_state``). A run that resumes after the first j folds restores the states fold j - 1 ended with
and continues: every later fold makes the draws of an uninterrupted run (Compass seeds once per run, so a fold's
head, shuffles and dropout masks depend on the folds before it).
"""
from __future__ import annotations

import random
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from opview.eval.compass import EEGData, Logger, cross_splits, import_model, official, trainer, within_splits
from opview.eval.head import _quiet, _skipped_evaluation
from opview.features.count_sketch import load_calibration
from opview.features.readout import Readout, arm_options, standardize_setting

# Every recipe value passed to Compass: the defaults of run_finetuning.create_parser, the parser Compass's "full"
# strategy runs with. Class weights, label smoothing and gradient clipping keep the parser defaults (off).
FINETUNE_RECIPE = dict(epochs=20, batch_size=16, dropout_rate=0.5, optimizer_type="adamw", lr=1e-3, weight_decay=0.01,
                       warmup_epochs=5, min_lr=1e-6)
ENCODER_MODE = "eval"   # the encoder's train/eval mode while its weights train (plugin ``train``)


@dataclass
class Encoder:
    """What the plugin builds in every fold: one view and arm of a checkpoint and its frozen readout."""

    view: str
    arm: str
    checkpoint: Path
    readout: Readout
    options: dict
    xyz: np.ndarray


def encoder(view: str, arm: str, checkpoint: str | Path, calibration: str | Path, sketch_settings: dict, samples: int,
            xyz: np.ndarray, standardize: str | None = None) -> Encoder:
    """The T or RC encoder of a checkpoint, read as ``extract_features.py`` reads windows of ``samples``: the arm's
    options, the calibration file, ``sketch_settings`` (the eval config's ``sketch``: k, seed, widths) and
    ``standardize`` (None: ``sketch.standardize`` of the config)."""
    if arm not in ("T", "RC"):
        raise ValueError(f"only the encoder arms T and RC fine-tune, not {arm!r}")
    options = arm_options(view, arm, samples, sketch_settings.get("relation", {}))
    standardize = standardize or standardize_setting(sketch_settings, view, arm)
    readout = Readout(view, arm, load_calibration(calibration)[0], sketch_settings["widths"], sketch_settings["seed"],
                      options, standardize)
    k = sketch_settings["k"][view]
    k = k["encoder"] if isinstance(k, dict) else k
    if readout.width != k:
        raise ValueError(f"{view} {arm}: sketch widths sum to {readout.width}, not k = {k}")
    return Encoder(view, arm, Path(checkpoint), readout, options, np.asarray(xyz, dtype=np.float32))


def cell_data(cell, spec: Encoder) -> EEGData:
    """The cell's raw windows as a Compass ``EEGData`` (no copy) carrying the encoder the plugin builds."""
    task = cell.meta["task"]
    if task not in ("classification", "regression", "matching"):
        raise ValueError(f"unsupported task {task!r}")
    y = np.asarray(cell.y)
    data = EEGData(cell.name, np.empty((0,) + cell.x.shape[1:], dtype=np.float32), np.empty(0, dtype=np.int64),
                   list(cell.channel_names), 256, dataset_type=task, split_method=cell.meta["split_method"],
                   is_binary=task == "classification" and len(np.unique(y)) == 2)
    data.eeg_data = cell.x
    data.labels = None if task == "regression" else y.astype(np.int64)
    data.regression_values = y.astype(np.float64) if task == "regression" else None
    image_features = getattr(cell, "image_features", None)
    data.img_feature = None if image_features is None else np.asarray(image_features, dtype=np.float32)
    data.subject_ids = np.asarray(cell.subjects)
    usage = getattr(cell, "usage", None)
    data.usage = None if usage is None else np.asarray(usage).astype("U10")
    data.opview_encoder = spec
    return data


def finetune_args(seed: int, recipe: dict = FINETUNE_RECIPE, *, mode: str = "cross", dataloader_workers: int = 0):
    """Compass CLI arguments of the recipe for one seed; everything not named keeps the Compass default."""
    task_mode = {"cross": "Cross", "within": "Fewshot"}[mode]
    flags = ["--dataset", "cell", "--model_name", "OpViewFinetune", "--task_mode", task_mode, "--finetune_strategy",
             "full", "--seeds", str(seed), "--dataloader_workers", str(dataloader_workers)]
    for key, value in recipe.items():
        flags += [f"--{key}", str(value)]
    return official.create_parser().parse_args(flags)


def rng_state() -> dict:
    """The generator states a fold can draw from: Python, NumPy, torch CPU and every CUDA device, as JSON lists."""
    python, numpy = random.getstate(), np.random.get_state()
    return dict(python=[python[0], list(python[1]), python[2]],
                numpy=[numpy[0], numpy[1].tolist(), int(numpy[2]), int(numpy[3]), float(numpy[4])],
                torch=torch.get_rng_state().tolist(),
                cuda=[s.tolist() for s in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else [])


def set_rng_state(state: dict) -> None:
    """Restore ``rng_state()``; CUDA states need the same number of visible devices."""
    python, numpy = state["python"], state["numpy"]
    random.setstate((python[0], tuple(python[1]), python[2]))
    np.random.set_state((numpy[0], np.asarray(numpy[1], dtype=np.uint32), *numpy[2:]))
    torch.set_rng_state(torch.tensor(state["torch"], dtype=torch.uint8))
    devices = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if len(state["cuda"]) != devices:
        raise ValueError(f"the state holds {len(state['cuda'])} CUDA generators, {devices} devices are visible")
    if devices:
        torch.cuda.set_rng_state_all([torch.tensor(s, dtype=torch.uint8) for s in state["cuda"]])


def run(cell, spec: Encoder, seed: int, *, folds: int | None = None, recipe: dict = FINETUNE_RECIPE,
        device: str = "cuda", epoch_eval: bool = False, start: tuple[list[dict], dict] | None = None,
        before_fold=None, on_fold=None, mode: str = "cross", within_fraction: float | None = None,
        train_subject_fraction: float | None = None, dataloader_workers: int = 0) -> list[dict]:
    """One seeded Compass run over the cell's cross-subject or within-subject folds (the first ``folds`` of them);
    per fold the final-epoch test metrics, Compass's last-epoch training metrics, the per-epoch training loss and
    metrics, the wall seconds of every epoch and of the fold and, on CUDA, the fold's peak memory. Compass's own
    output goes to ``/dev/null``; the callbacks keep stdout.

    ``start = (results of the first j folds, rng_state() after fold j - 1)`` from an earlier run of the same
    settings skips those folds and continues from that state. ``before_fold(index)`` is called before and
    ``on_fold(index, result, rng_state())`` after every fold run here; neither may draw a random number (an
    exception from either ends the run with the folds already passed to ``on_fold``)."""
    data = cell_data(cell, spec)
    args = finetune_args(seed, recipe, mode=mode, dataloader_workers=dataloader_workers)
    cuda = torch.device(device).type == "cuda"
    marks: list[float] = []

    def timed_train(*a, **kw):
        marks.append(time.perf_counter())
        return original_train(*a, **kw)

    def timed_update(*a, **kw):
        marks.append(time.perf_counter())
        return original_update(*a, **kw)

    original_train, original_update = official.train_model, trainer.update_optimization_params
    with ExitStack() as stack:
        stack.enter_context(patch.object(official, "train_model", timed_train))
        stack.enter_context(patch.object(trainer, "update_optimization_params", timed_update))
        if not epoch_eval:
            stack.enter_context(patch.object(trainer, "evaluate_model", _skipped_evaluation))
        with _quiet():                       # Compass's own output; the callbacks below keep stdout
            official.set_seed(seed)
            model = import_model("OpViewFinetune", data, **official.build_model_import_kwargs(args))
            if mode == "cross":
                splits = cross_splits(data, data.split_method)[:folds]
                if train_subject_fraction is not None:
                    if not (0.0 < train_subject_fraction <= 1.0):
                        raise ValueError(f"train_subject_fraction must be in (0, 1], got {train_subject_fraction}")
                    rng_sub = np.random.RandomState(seed)
                    sub_keep = np.zeros(len(data.subject_ids), dtype=bool)
                    stratified_cls = (getattr(data, "labels", None) is not None) and (data.dataset_type == "classification")
                    has_usage = getattr(data, "usage", None) is not None
                    for sub in np.unique(data.subject_ids):
                        sub_idx = (np.where((data.subject_ids == sub) & (data.usage == "train"))[0]
                                   if has_usage else np.where(data.subject_ids == sub)[0])
                        if stratified_cls:
                            sub_labels = data.labels[sub_idx]
                            for lab in np.unique(sub_labels):
                                lab_idx = sub_idx[sub_labels == lab]
                                sub_keep[lab_idx[:max(1, int(len(lab_idx) * train_subject_fraction))]] = True
                        else:
                            k_keep = max(1, min(int(len(sub_idx) * train_subject_fraction), max(1, len(sub_idx) - 1)))
                            sub_keep[rng_sub.permutation(sub_idx)[:k_keep]] = True
                    splits = [dict(s, train_mask=(s["train_mask"] & sub_keep)) for s in splits]
            elif mode == "within":
                splits = within_splits(data, within_fraction)[:folds]
            else:
                raise ValueError(f"unknown mode {mode!r}")
        results = list(start[0]) if start else []
        if len(results) > len(splits):
            raise ValueError(f"{len(results)} earlier folds for a run of {len(splits)}")
        if results:
            set_rng_state(start[1])
        subjects = np.asarray(cell.subjects)
        for index in range(len(results), len(splits)):
            split = splits[index]
            if before_fold is not None:
                before_fold(index)
            marks.clear()
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            began = time.perf_counter()
            with _quiet():
                (result,), _, _ = official.process_all_splits_dl([split], model, data, data.dataset_type,
                                                                 data.is_binary, torch.device(device), args,
                                                                 Logger(verbose=False))
            fold = dict(test_subjects=np.unique(subjects[split["test_mask"]]).tolist(),
                        n_train=int(np.sum(split["train_mask"])), n_test=int(np.sum(split["test_mask"])),
                        metrics={k: float(v) for k, v in result["final_metrics"].items()},
                        train_metrics={k: float(v) for k, v in result["final_train_metrics"].items()},
                        train_log=[{k: float(v) for k, v in epoch.items()} for epoch in result["train_log"]["metrics"]],
                        epoch_seconds=np.diff(marks).round(2).tolist(),
                        seconds=round(time.perf_counter() - began, 1))
            if cuda:
                fold["peak_memory_gib"] = dict(allocated=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                                               reserved=round(torch.cuda.max_memory_reserved() / 2 ** 30, 2))
            results.append(fold)
            if on_fold is not None:
                on_fold(index, fold, rng_state())
    return results
