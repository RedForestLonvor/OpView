"""Closed-form Ridge readouts (dual, primal, GramBank), per-subject standardization, and R-cal multi-view fusion."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from opview.eval import fusion, ridge

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ridge_dual_primal_and_gram_bank_agree():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(80, 16)).astype(np.float32)
    y = rng.permutation(np.array([0] * 30 + [1] * 35 + [2] * 15, dtype=np.int64))
    fit = np.arange(0, 65)
    query = np.arange(65, 80)
    dual_out = ridge.expert(x, y, fit, query, classes=3, device="cpu", mode="dual")
    primal_out = ridge.expert(x, y, fit, query, classes=3, device="cpu", mode="primal")
    bank_out = ridge.GramBank(x, np.arange(80), labels=y, classes=3, device="cpu").expert(fit, query)
    np.testing.assert_allclose(dual_out, primal_out, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(primal_out, bank_out, rtol=1e-9, atol=1e-9)


def test_regression_dual_and_gram_bank_agree():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(70, 12)).astype(np.float32)
    y = (x[:, 0] * 1.5 - 0.8 * x[:, 3] + 0.1 * rng.normal(size=70)).astype(np.float64)
    fit, query = np.arange(0, 55), np.arange(55, 70)
    dual_pred = ridge.regression_dual(x, y, fit, query, device="cpu")[:, 0]
    bank = ridge.GramBank(x, np.arange(70), targets=y, device="cpu")
    bank_pred = ridge.regression_expert(x, y, fit, query, device="cpu", bank=bank)
    np.testing.assert_allclose(dual_pred, bank_pred, rtol=1e-9, atol=1e-9)


def test_subject_standardised_centers_and_scales_per_subject():
    rng = np.random.default_rng(11)
    x = rng.normal(size=(30, 10)).astype(np.float32)
    subjects = np.repeat(["s1", "s2", "s3"], 10)
    x[subjects == "s2"] = x[subjects == "s2"] * 8.0 - 5.0
    wrapped = ridge.SubjectStandardised(x, subjects, chunk=4)
    full = wrapped[np.arange(30)]
    for s in ("s1", "s2", "s3"):
        part = full[subjects == s]
        np.testing.assert_allclose(part.mean(0), 0.0, atol=1e-5)
        np.testing.assert_allclose(part.std(0, ddof=1), 1.0, atol=1e-5)
    np.testing.assert_array_equal(wrapped[:, :4], full[:, :4])
    assert wrapped[:, :, None].shape == (30, 10, 1)


def test_rcal_upweights_informative_view_over_noise():
    rng = np.random.default_rng(3)
    y = np.tile([0, 1, 2], 40)
    good_logits = np.eye(3)[y] * 3.0 + 0.2 * rng.normal(size=(120, 3))
    noisy_logits = rng.normal(size=(120, 3))
    oof = np.stack([ridge.softmax(good_logits[:90]), ridge.softmax(noisy_logits[:90])], axis=1)
    test = np.stack([ridge.softmax(good_logits[90:]), ridge.softmax(noisy_logits[90:])], axis=1)
    mixed = fusion.mix_classification(oof, test, y[:90])
    w = mixed["R-cal"]["weights"]
    assert w.sum() == pytest.approx(1.0)
    assert (w >= fusion.LOWER - 1e-9).all()
    assert w[0] > 0.80 and w[1] < 0.20
    assert ridge.bac(y[90:], mixed["R-cal"]["test"]) >= ridge.bac(y[90:], mixed["uniform"]["test"])


def test_evaluate_ridge_fusion_script_end_to_end(tmp_path):
    mod = _load_script("evaluate_ridge_fusion")
    rng = np.random.default_rng(9)
    ds_dir = tmp_path / "features" / "bnci2014001"
    ds_dir.mkdir(parents=True)
    n = 80
    subjects = np.repeat([1, 2, 3, 4], 20)
    y = np.tile([0, 1], n // 2).astype(np.int64)
    np.save(ds_dir / "y.npy", y)
    np.save(ds_dir / "subjects.npy", subjects)
    (ds_dir / "cell.json").write_text(json.dumps(dict(task="classification", split_method="LOSO", cell_sha256="abc")))
    for i, view in enumerate(("waveform", "dynamics", "frequency")):
        feat = rng.normal(size=(n, 8)).astype(np.float32)
        if i == 1:
            feat[:, 0] += 3.0 * y
        np.save(ds_dir / f"{view}_T.npy", feat)
        (ds_dir / f"{view}_T.json").write_text(json.dumps(dict(status="ok", cell_sha256="abc", feature_sha256=f"h{i}")))
    out_summary = mod.evaluate_dataset(tmp_path / "features", "bnci2014001", "T",
                                       ROOT / "configs" / "eval" / "compass.json", tmp_path / "out", ea=True)
    summary = json.loads(out_summary.read_text())
    assert summary["views"] == ["waveform", "dynamics", "frequency"]
    scores = summary["per_seed"]["0"]
    assert scores["R-cal"] > scores["uniform"] and scores["view_dynamics"] > 90.0
