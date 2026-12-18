"""Frequency operator and its phase coherence against the original code's outputs."""
import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch

from opview.operators.spectral import frequency_operator, phase_coherence

FIXTURE = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "frequency_coherence.pt"
DATA = torch.load(FIXTURE, weights_only=True)


def sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def signal(case, edge):
    """The fixture windows: white noise plus a channel-common component (legacy RandomState stream)."""
    rs = np.random.RandomState(case["seed"])
    shape = (case["batch"], case["channels"], case["samples"])
    x = rs.standard_normal(shape).astype(np.float32) * np.float32(20.0)
    x = x + rs.standard_normal((shape[0], 1, shape[2])).astype(np.float32) * np.float32(15.0)
    if edge:
        x[0] = x[0, :1]
        x[1, 3] = 0.0
        x[2] = 0.0
        x[3] = x[3] * np.float32(1e-6)
    assert sha(x) == case["input_sha256"]
    return torch.as_tensor(np.ascontiguousarray(x))


@pytest.mark.parametrize("name", list(DATA["cases"]))
def test_operator_and_coherence_match_original(name):
    case = DATA["cases"][name]
    operator = frequency_operator(signal(case, name.startswith("edge")))
    assert sha(operator.flatten(1).numpy()) == case["operator_sha256"]
    if "operator" in case:
        assert torch.equal(operator.flatten(1), case["operator"])
    coherence = phase_coherence(operator)
    assert coherence.shape == (case["batch"], {256: 75, 512: 150, 1024: 300}[case["samples"]])
    assert np.array_equal(coherence, case["coherence"].numpy())


def test_coherence_is_the_resultant_length():
    case = DATA["cases"]["edge_c8_1s"]
    x = signal(case, True).double()
    spectrum = torch.fft.rfft(x / 10.0, dim=-1, norm="ortho")[..., 1:76]
    unit = spectrum / spectrum.abs().clamp_min(1e-20)
    resultant = unit.mean(1).abs()
    coherence = phase_coherence(frequency_operator(signal(case, True)))
    assert np.allclose(coherence[[0, 1, 3]], resultant[[0, 1, 3]].numpy(), atol=1e-5)
    assert np.allclose(coherence[0], 1.0, atol=1e-6) and np.all(coherence[2] == 0.0)
    assert np.allclose(phase_coherence(frequency_operator(signal(DATA["cases"]["c1_1s"], False))), 1.0)
