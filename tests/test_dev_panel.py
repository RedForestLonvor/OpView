"""Development panel: subject folds, time blocks, variance fractions, the dual ridge, FACED clips, cell loading."""
import json

import numpy as np
import pytest
import torch
from sklearn.linear_model import Ridge

from opview.data import dev_cells
from opview.eval import dev_panel


def test_subject_folds_follow_sorted_ids_and_seed():
    subjects = np.repeat([7, 3, 11, 5, 2, 9, 4, 8], 3)
    folds = dev_panel.subject_folds(subjects, 3, 42)
    ids = np.unique(subjects)
    expected = np.empty(len(ids), dtype=int)
    expected[np.random.default_rng(42).permutation(len(ids))] = np.arange(len(ids)) % 3
    assert (folds == expected[np.searchsorted(ids, subjects)]).all()
    for subject in ids:
        assert len(set(folds[subjects == subject])) == 1
    assert sorted(np.bincount(expected)) == [2, 3, 3]
    shuffled = np.random.default_rng(0).permutation(len(subjects))
    assert (dev_panel.subject_folds(subjects[shuffled], 3, 42) == folds[shuffled]).all()
    with pytest.raises(ValueError):
        dev_panel.subject_folds(np.array([1, 2]), 3, 0)


def test_time_blocks_are_contiguous_equal_parts_per_subject():
    subjects = np.array([1] * 10 + [2] * 7 + [3] * 5)
    blocks = dev_panel.time_blocks(subjects, 5)
    assert blocks[:10].tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    assert blocks[10:17].tolist() == [0, 0, 1, 2, 2, 3, 4]
    assert blocks[17:].tolist() == [0, 1, 2, 3, 4]
    interleaved = np.array([1, 2, 1, 2, 1, 2, 1, 2, 1, 2])
    assert dev_panel.time_blocks(interleaved, 5)[interleaved == 1].tolist() == [0, 1, 2, 3, 4]
    with pytest.raises(ValueError):
        dev_panel.time_blocks(np.array([1, 1, 1]), 5)


def test_spaced_rows_and_evenly_spaced():
    subjects = np.array([4] * 10 + [2] * 3)
    assert dev_panel.spaced_rows(subjects, 4).tolist() == [10, 11, 12, 1, 3, 6, 8]
    assert dev_cells.evenly_spaced(10, 4).tolist() == [1, 3, 6, 8]
    assert dev_cells.evenly_spaced(8, 8).tolist() == list(range(8))
    with pytest.raises(ValueError):
        dev_cells.evenly_spaced(3, 4)


def test_balanced_accuracy_and_class_weights():
    y = np.array([0, 0, 0, 1])
    assert dev_panel.balanced_accuracy(y, np.array([0, 0, 0, 0])) == 0.5
    assert dev_panel.balanced_accuracy(y, np.array([0, 0, 1, 1])) == pytest.approx((2 / 3 + 1) / 2)
    weights = dev_panel.class_weights(y)
    assert weights.tolist() == pytest.approx([2 / 3, 2 / 3, 2 / 3, 2.0])
    assert weights.mean() == pytest.approx(1.0) and weights[y == 0].sum() == pytest.approx(weights[y == 1].sum())


def test_variance_fractions_against_direct_sums():
    rng = np.random.default_rng(1)
    subjects = np.repeat(np.arange(6), 20)
    labels = np.tile([0, 1, 2, 2], 30)
    x = rng.normal(size=(120, 4100)).astype(np.float32) + rng.normal(size=(6, 4100)).astype(np.float32)[subjects]
    x[:, 5] = 3.0                                                          # a constant column is dropped
    got = dev_panel.variance_fractions(x, {"subject": subjects, "label": labels})
    z = x.astype(np.float64)
    std = z.std(0)
    z = np.where(std > 1e-6, (z - z.mean(0)) / np.where(std > 1e-6, std, 1), 0)
    for name, group in (("subject", subjects), ("label", labels)):
        between = sum((group == g).sum() * np.square(z[group == g].mean(0)).sum() for g in np.unique(group))
        assert got[name] == pytest.approx(between / np.square(z).sum(), rel=1e-5)
    assert 0.4 < got["subject"] < 0.6 and got["label"] < 0.05
    indicator = np.eye(6, dtype=np.float32)[subjects]
    assert dev_panel.variance_fractions(indicator, {"subject": subjects})["subject"] == pytest.approx(1.0)


def test_ridge_scores_equal_weighted_sklearn_ridge():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(90, 2500)).astype(np.float32) * rng.uniform(0.5, 3, size=2500).astype(np.float32)
    y = rng.choice(3, size=90, p=[0.6, 0.3, 0.1])
    x[:, :40] += y[:, None].astype(np.float32)
    x[:, 7] = 1.0
    train, test = np.arange(70), np.arange(70, 90)
    alphas = [25.0, 2500.0]
    scores, classes = dev_panel.ridge_scores(x, train, test, y, alphas)
    tr = x[train].astype(np.float64)
    mean, std = tr.mean(0), tr.std(0)
    scale = np.where(std > 1e-6, 1 / np.where(std > 1e-6, std, 1), 0)
    z_train, z_test = (tr - mean) * scale, (x[test] - mean) * scale
    onehot = (y[train][:, None] == classes[None]).astype(np.float64)
    for a, alpha in enumerate(alphas):
        reference = Ridge(alpha=alpha).fit(z_train, onehot, sample_weight=dev_panel.class_weights(y[train]))
        assert np.allclose(scores[a], reference.predict(z_test), atol=2e-4)


def test_ridge_float64_fallback_gives_the_same_scores(monkeypatch):
    rng = np.random.default_rng(7)
    x = rng.normal(size=(60, 700)).astype(np.float32)
    y = np.repeat([0, 1], 30)
    train, test = np.arange(0, 60, 2), np.arange(1, 60, 2)
    expected, _ = dev_panel.ridge_scores(x, train, test, y, [70.0, 7000.0])
    failing = lambda a: (a, torch.ones((), dtype=torch.int32))
    monkeypatch.setattr(torch.linalg, "cholesky_ex", failing)
    fallback, _ = dev_panel.ridge_scores(x, train, test, y, [70.0, 7000.0])
    assert np.allclose(fallback, expected, atol=1e-4)


def test_cross_subject_and_identification_on_planted_structure():
    rng = np.random.default_rng(3)
    subjects = np.repeat(np.arange(12), 30)
    y = np.tile([0, 1, 1], 120)
    signal = rng.normal(size=(2, 3000))
    x = (rng.normal(size=(360, 3000)) + 1.5 * signal[y]).astype(np.float32)
    result = dev_panel.cross_subject(x, y, subjects)
    assert result["balanced_accuracy"] > 0.95 and len(result["folds"]) == dev_panel.FOLDS
    for fold in result["folds"]:
        assert fold["n_train"] + fold["n_test"] == 360 and fold["alpha_over_width"] in dev_panel.ALPHAS
    assert sorted(s for f in result["folds"] for s in f["test_subjects"]) == list(range(12))
    offsets = rng.normal(size=(12, 3000))
    identified = dev_panel.subject_identification((x + 2 * offsets[subjects]).astype(np.float32), subjects)
    assert identified["accuracy"] > 0.95 and identified["chance"] == pytest.approx(1 / 12)
    assert identified["rows"] == 360 and len(identified["blocks"]) == dev_panel.BLOCKS
    anonymous = dev_panel.subject_identification(rng.normal(size=(360, 3000)).astype(np.float32), subjects)
    assert anonymous["accuracy"] < 0.25


def test_faced_clips_and_their_checks():
    events = ["100", "100", "201", "202", "91", "101", "92", "5", "101", "102", "Start Impedance", "3", "101",
              "Stop Impedance", "102"]
    onsets = np.arange(len(events), dtype=float) * 10
    assert dev_cells.faced_clips(events, onsets) == [(5, 80.0, 90.0)]
    durations = dev_cells.FACED_SECONDS
    clips = [(v, 1000.0 * v, 1000.0 * v + durations[v - 1] + 0.4) for v in range(1, 29)]
    dev_cells.check_faced_clips(clips, 3)
    with pytest.raises(ValueError):
        dev_cells.check_faced_clips(clips[:-1], 3)
    long_22 = [(v, s, s + 83.2) if v == 22 else (v, s, e) for v, s, e in clips]
    dev_cells.check_faced_clips(long_22, 40)
    with pytest.raises(ValueError):
        dev_cells.check_faced_clips(long_22, 61)
    assert [dev_cells.valence(v) for v in (1, 12, 13, 16, 17, 28)] == [0, 0, 1, 1, 2, 2]


def test_dev_cell_loads_a_cache_folder(tmp_path):
    folder = tmp_path / "faced"
    folder.mkdir()
    x = np.random.default_rng(4).normal(size=(6, 3, 1024)).astype(np.float32)
    np.save(folder / "x.npy", x)
    np.savez(folder / "rows.npz", y=np.array([0, 1, 2, 0, 1, 2]), subjects=np.array([0, 0, 0, 1, 1, 1]))
    (folder / "cell.json").write_text(json.dumps({"channel_names": ["Fz", "Cz", "Pz"],
                                                  "class_names": list(dev_cells.FACED_CLASSES)}))
    cell = dev_cells.load("faced", tmp_path)
    xs, y, subjects, xyz, usage, meta = cell
    assert np.array_equal(xs, x) and xyz.shape == (3, 3) and usage is None
    assert np.allclose(np.linalg.norm(xyz, axis=1), 0.085)
    assert meta["metric"] == "balanced_accuracy" and meta["class_names"] == ["negative", "neutral", "positive"]


def test_head_splits_are_the_subject_folds():
    subjects = np.repeat(np.arange(13), 4)
    splits = dev_panel.head_splits(subjects)
    folds = dev_panel.subject_folds(subjects, dev_panel.FOLDS, dev_panel.FOLD_SEED)
    assert len(splits) == dev_panel.FOLDS
    for f, split in enumerate(splits):
        assert (split["test_mask"] == (folds == f)).all() and (split["train_mask"] == ~split["test_mask"]).all()


def test_official_head_scores_every_transform_and_seed():
    rng = np.random.default_rng(6)
    subjects = np.repeat(np.arange(12), 16)
    y = np.tile([0, 1], 96)
    x = rng.normal(size=(192, 64)).astype(np.float32)
    x[:, :4] += 3.0 * y[:, None]
    result = dev_panel.official_head(x, y, subjects, ["raw", "zscore"], [0, 1], device="cpu")
    assert sorted(result) == ["raw", "zscore"]
    for value in result.values():
        assert [s["seed"] for s in value["seeds"]] == [0, 1]
        assert all(len(s["folds"]) == dev_panel.FOLDS for s in value["seeds"])
        assert value["balanced_accuracy"] > 0.65
        assert value["balanced_accuracy"] == pytest.approx(np.mean([s["balanced_accuracy"] for s in value["seeds"]]))


def test_transform_choice_keeps_colstd_under_half_a_point():
    arms = {"T": {"colstd": 0.700, "zscore": 0.710}, "RC": {"colstd": 0.650, "zscore": 0.652},
            "O": {"colstd": 0.600, "zscore": 0.606}}
    choice = dev_panel.transform_choice(arms)
    assert choice["zscore_minus_colstd"] == pytest.approx(0.006) and choice["choice"] == "zscore"
    arms["O"]["zscore"] = 0.600
    assert dev_panel.transform_choice(arms)["choice"] == "colstd"
    assert dev_panel.transform_choice({"T": {"colstd": 0.7, "zscore": 0.6}})["choice"] == "colstd"
