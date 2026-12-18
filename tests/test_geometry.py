"""Coordinates: the store charts, the evaluation charts and the named exceptions."""
from pathlib import Path

import numpy as np
import pytest

from opview.data import geometry

CHARTS = np.load(Path(__file__).parent / "fixtures" / "data_charts.npz")


def chart(key):
    return [str(n) for n in CHARTS[f"{key}_names"]], CHARTS[f"{key}_xyz"]


@pytest.mark.parametrize("store", [str(s) for s in CHARTS["standard_1005_stores"]])
def test_standard_1005_store_charts_bitwise(store):
    names, xyz = chart(f"store_{store}")
    assert np.array_equal(geometry.standard_1005_unit(names), xyz)
    trainer = geometry.to_head_085(xyz, "unit_sphere")
    assert np.abs(trainer - geometry.standard_1005_085(names)).max() < 1e-8


@pytest.mark.parametrize("cell", ["bnci2014001", "bnci2014004", "bnci2014008", "bnci2014009", "bnci2015001",
                                  "nakanishi2015"])
def test_eval_charts_bitwise(cell):
    names, xyz = chart(f"eval_{cell}")
    assert np.array_equal(geometry.standard_1005_085(names), xyz)


def test_chbmit_bipolar_midpoints():
    names, xyz = chart("eval_chbmit")
    assert np.array_equal(geometry.bipolar_midpoint_085(names), xyz)
    with pytest.raises(KeyError):
        geometry.standard_1005_085(names)


def test_seed_needs_its_publisher_chart():
    names, xyz = chart("eval_seed")
    assert xyz.shape == (62, 3) and np.allclose(np.linalg.norm(xyz, axis=1), 0.085, atol=1e-3)
    with pytest.raises(KeyError):
        geometry.standard_1005_085(names)


def test_erpcore_head_frame_metres():
    assert np.array_equal(geometry.erpcore_als_mm_to_ras_m(CHARTS["erpcore_als_mm"]), CHARTS["erpcore_store_m"])
    assert np.array_equal(geometry.to_head_085(CHARTS["erpcore_store_m"], "m"), CHARTS["erpcore_store_m"])
    with pytest.raises(ValueError):
        geometry.to_head_085(CHARTS["erpcore_store_m"], "mm")


def test_channel_name_normalisation():
    assert geometry.normalize_channel(" Fp1 ") == geometry.normalize_channel("FP1")
    assert np.array_equal(geometry.standard_1005_unit(["fp1", "Cz"]), geometry.standard_1005_unit(["FP1", "CZ"]))
