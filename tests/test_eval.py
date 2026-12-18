"""Frozen Compass probing: transforms, official splits, the RNG contracts, and the three task types."""
import numpy as np
import pytest
import torch

from opview.eval.compass import cross_splits, feature_data, official, within_splits
from opview.eval.frozen import score
from opview.eval.head import Rows, probe
from opview.eval.transforms import fold_transform


def data(task="classification", rows=60, width=12, seed=0, usage=None):
    rng = np.random.default_rng(seed)
    subjects = np.repeat([1, 2, 3], rows // 3)
    if task == "regression":
        targets = rng.random(rows)
    elif task == "matching":       # two rows per label, so a 30 % few-shot split keeps test rows
        targets = np.tile(np.repeat(np.arange(rows // 6), 2), 3)
    else:
        targets = np.tile([0, 1], rows // 2)
    matrix = rng.normal(size=(rows, width)).astype(np.float32)
    matrix[:, 0] += 2.0 * (targets if task != "matching" else rng.random(rows))
    images = rng.normal(size=(rows, 6)).astype(np.float32) if task == "matching" else None
    return matrix, targets, subjects, images


def test_colstd_rows_equal_whole_matrix_transform():
    matrix, *_ = data()
    train = np.arange(40)
    transform = fold_transform(matrix, "colstd", train)
    whole = matrix.astype(np.float32)
    part = whole[train].astype(np.float64)
    expected = (((whole - part.mean(0)) / np.maximum(part.std(0), 1e-6)) / np.sqrt(12)).astype(np.float32)
    assert np.array_equal(transform(matrix[[5, 50, 7]]), expected[[5, 50, 7]])
    assert fold_transform(matrix, "raw", train) is None


def test_column_transform_is_the_reference_expression_bitwise():
    rng = np.random.default_rng(5)
    matrix = (rng.normal(size=(64, 300)) * rng.uniform(0.01, 10, size=300)).astype(np.float32)
    for name in ("colstd", "zscore"):
        transform = fold_transform(matrix, name, np.arange(40))
        expected = (((matrix[40:] - transform.mean) / transform.std) * transform.weight).astype(np.float32)
        assert np.array_equal(transform(matrix[40:]).view(np.uint32), expected.view(np.uint32))
    values = matrix[:3].astype(np.float64)
    transform(values)
    assert np.array_equal(values, matrix[:3].astype(np.float64))


def test_zscore_is_colstd_without_the_width_factor():
    matrix, *_ = data()
    train, rows = np.arange(40), matrix[[5, 50, 7]]
    colstd, zscore = (fold_transform(matrix, name, train) for name in ("colstd", "zscore"))
    part = matrix[train].astype(np.float64)
    standard = (rows - part.mean(0)) / np.maximum(part.std(0), 1e-6)
    assert np.array_equal(colstd(rows), (standard * (1.0 / np.sqrt(12))).astype(np.float32))   # as before zscore
    assert np.array_equal(zscore(rows), standard.astype(np.float32))
    assert np.allclose(zscore(rows), colstd(rows) * np.sqrt(12), rtol=1e-6, atol=1e-6)


def test_ea_standardises_each_subject_with_its_own_rows():
    matrix, targets, subjects, _ = data()
    matrix[subjects == 2] = matrix[subjects == 2] * 5.0 + 3.0
    ea = fold_transform(matrix, "ea", np.arange(40), subjects)
    assert fold_transform(matrix, "ea", np.arange(10), subjects).mean.tobytes() == ea.mean.tobytes()   # fold-free
    whole = torch.from_numpy(matrix.copy())                       # the paper's align_within_subject, in torch
    for subject in np.unique(subjects):
        piece = whole[torch.from_numpy(subjects == subject)]
        whole[torch.from_numpy(subjects == subject)] = (piece - piece.mean(0, keepdim=True)) / piece.std(
            0, keepdim=True).clamp_min(1e-6)
    picked = np.array([5, 50, 7, 25])
    assert np.allclose(ea(matrix[picked], picked), whole.numpy()[picked], rtol=1e-5, atol=1e-5)
    rows = Rows(matrix, torch.as_tensor(targets), np.arange(10, 30), ea)
    x, _ = rows.__getitems__([3, 0])
    assert np.array_equal(x.numpy().reshape(2, -1), ea(matrix[[13, 10]], [13, 10]))
    with pytest.raises(ValueError):
        fold_transform(matrix, "ea", np.arange(40))


def test_rows_batches_equal_item_stacking():
    matrix, targets, *_ = data()
    rows = Rows(matrix, torch.as_tensor(targets), np.arange(10, 30))
    x, y = rows.__getitems__([3, 0, 7])
    assert torch.equal(x, torch.stack([torch.from_numpy(matrix[i].reshape(-1, 1)) for i in (13, 10, 17)]))
    assert torch.equal(y, torch.as_tensor(targets[[13, 10, 17]]))


def test_official_splits():
    matrix, targets, subjects, _ = data()
    cell = feature_data(matrix, targets, subjects)
    loso = cross_splits(cell, "LOSO")
    assert [int(subjects[s["test_mask"]][0]) for s in loso] == [1, 2, 3]
    within = within_splits(cell, 0.3)
    assert all(s["train_mask"].sum() == 6 and len(np.unique(subjects[s["train_mask"] | s["test_mask"]])) == 1
               for s in within)
    usage = np.where(np.arange(60) % 4 == 0, "test", "train")
    with_usage = feature_data(matrix, targets, subjects, usage=usage)
    assert all((usage[s["test_mask"]] == "test").all() and (usage[s["train_mask"]] == "train").all()
               for s in cross_splits(with_usage, "LOSO") + within_splits(with_usage, None))
    official.set_seed(4)
    first = [s["test_subjects"].tolist() for s in cross_splits(cell, "3-fold")]
    official.set_seed(4)
    assert first == [s["test_subjects"].tolist() for s in cross_splits(cell, "3-fold")]
    assert sorted(sum(first, [])) == [1, 2, 3]


@pytest.mark.parametrize("task", ["classification", "regression", "matching"])
def test_probe_runs_every_task(task):
    matrix, targets, subjects, images = data(task)
    out = score(matrix, targets, subjects, "cross", "raw", 0, task=task, image_features=images, device="cpu")
    key = {"classification": "balanced_accuracy", "regression": "RMSE", "matching": "v2_top1"}[task]
    assert len(out["splits"]) == 3 and np.isfinite(out["mean"][key])
    within = score(matrix, targets, subjects, "within", "colstd", 0, fraction=0.3, task=task, image_features=images,
                   device="cpu")
    assert len(within["splits"]) == 3


def test_skipped_epoch_evaluations_and_per_fold_contract_keep_the_random_sequence():
    matrix, targets, subjects, _ = data(rows=90)
    make = lambda cell: cross_splits(cell, "LOSO")  # noqa: E731
    full = probe(matrix, targets, subjects, make, "raw", 1, "per_run", device="cpu", epoch_eval=True)
    skipped = probe(matrix, targets, subjects, make, "raw", 1, "per_run", device="cpu", epoch_eval=False)
    assert [s["metrics"] for s in full] == [s["metrics"] for s in skipped]
    per_fold = probe(matrix, targets, subjects, make, "raw", 1, "per_fold", device="cpu")
    single = probe(matrix, targets, subjects, lambda cell: [make(cell)[1]], "raw", 1, "per_run", device="cpu")
    assert per_fold[1]["metrics"] == single[0]["metrics"]
