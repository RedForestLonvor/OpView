"""Filtering, amplitude gate and locked polyphase resampling against golden outputs of the reference store producer."""
from pathlib import Path

import numpy as np
import pytest

from opview.data import preprocess

GOLDEN = np.load(Path(__file__).parent / "fixtures" / "data_preprocess.npz")
RATES = sorted(int(k.split("_")[1]) for k in GOLDEN.files if k.startswith("input_"))


@pytest.mark.parametrize("rate", RATES)
def test_matches_v1_producer(rate):
    filtered = preprocess.preprocess_recording(GOLDEN[f"input_{rate}"].astype(np.float64), float(rate))
    assert preprocess.check_amplitude(filtered, "r") == pytest.approx(float(GOLDEN[f"median_{rate}"]), abs=0)
    out = preprocess.resample_recording(filtered, float(rate))
    assert out.dtype == np.float32 and np.array_equal(out, GOLDEN[f"output_{rate}"])


def test_amplitude_gate_refuses():
    with pytest.raises(preprocess.ImplausibleAmplitude):
        preprocess.check_amplitude(np.full((2, 512), 1e4), "loud")
    with pytest.raises(preprocess.ImplausibleAmplitude):
        preprocess.check_amplitude(np.full((2, 512), 1e-3), "flat")


def test_grain_start_mapping():
    assert preprocess.resample_ratio(1000.0) == (32, 125)
    assert preprocess.target_start(4000, 1000.0) == 1024
    assert preprocess.target_start(1024, 256.0) == 1024
