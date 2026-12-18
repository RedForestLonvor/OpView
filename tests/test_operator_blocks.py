"""Operator arm against the reference operator arrays (real cell rows, computed on CUDA), and its token layout."""
from pathlib import Path

import numpy as np
import pytest
import torch

from opview.features.operator_blocks import moments, operator_flat, operator_tokens
from opview.features.readout import window_options
from opview.operators.spectral import frequency_operator as v1_frequency_operator

DATA = torch.load(Path(__file__).resolve().parent / "fixtures" / "operator_reference.pt", weights_only=True)
VIEWS = dict(W="waveform", D="dynamics", F="frequency", P="projective", R="relation")
# CPU against CUDA: one float32 ulp, except the phase coherence of near-zero bins.
CASES = [(name, letter) for name, entry in DATA.items() for letter in entry["operators"]]


def v1_block(letter, reference, channels):
    """Reference operator block packing: the frequency operator becomes [power, resultant]."""
    if letter != "F":
        return reference
    tokens = reference.reshape(len(reference), channels, -1, 3)
    return np.concatenate((tokens[..., 0].reshape(len(reference), -1),
                           tokens[..., 1].astype(np.float64).mean(1).astype(np.float32)), 1)


@pytest.mark.parametrize("name,letter", CASES)
def test_operator_matches_v1(name, letter):
    entry = DATA[name]
    x, xyz = entry["x"], entry["xyz"]
    options = dict(support_seconds=x.shape[-1] // 256, max_anchors=12, states="pooled") if letter == "R" else {}
    got = operator_flat(operator_tokens(VIEWS[letter], x, xyz, **options)).numpy()
    expected = v1_block(letter, entry["operators"][letter].numpy(), x.shape[1])
    assert got.shape == expected.shape
    if letter == "F":
        power = x.shape[1] * (got.shape[1] // (x.shape[1] + 1))
        assert np.allclose(got[:, :power], expected[:, :power], rtol=1e-6, atol=1e-6)
        assert np.abs(got[:, power:] - expected[:, power:]).max() < 1e-3
    else:
        assert np.allclose(got, expected, rtol=1e-6, atol=1e-6)


def test_frequency_operator_generalises_the_v1_atoms():
    x = DATA["2b"]["x"]
    tokens = operator_tokens("frequency", x, DATA["2b"]["xyz"])
    assert torch.equal(tokens["power"].states[..., 0].reshape(len(x), 3, -1), v1_frequency_operator(x)[..., 0])
    five = operator_tokens("frequency", torch.cat((x, x[..., :256]), -1), DATA["2b"]["xyz"])
    assert five["power"].states.shape[1] == 3 * 375 and five["coherence"].states.shape[1] == 375


def test_token_layout_and_validity():
    entry = DATA["008"]
    x, xyz = entry["x"], entry["xyz"]
    for view, blocks in (("waveform", {"moments": (8, 512)}), ("dynamics", {"moments": (8, 288)}),
                         ("projective", {"moments": (1, 242)}),
                         ("frequency", {"power": (8 * 75, 1), "coherence": (75, 1)})):
        tokens = operator_tokens(view, x, xyz)
        assert {name: tuple(block.states.shape[1:]) for name, block in tokens.items()} == blocks
        for block in tokens.values():
            assert block.valid.shape == block.states.shape[:2] and block.index.shape[0] == block.states.shape[1]
            assert block.xyz is None or block.xyz.shape == (block.states.shape[1], 3)
    pooled = operator_tokens("relation", x, xyz, support_seconds=1, states="pooled")
    assert [block.states.shape[1] for block in pooled.values()] == [6 * 9, 6 * 9, 6, 6]
    local = operator_tokens("relation", x, xyz, support_seconds=1)
    assert {name: tuple(block.index.shape) for name, block in local.items()} == {"shape": (6 * 9, 3), "scale": (6, 2)}


def test_relation_local_states_are_the_atoms_the_pooled_states_summarise():
    """2b rows at 1 s: 7 atoms per window, K = 2; shape keys (atom, band, coordinate), scale keys (atom, band)."""
    x, xyz = DATA["2b"]["x"], DATA["2b"]["xyz"]
    local = operator_tokens("relation", x, xyz, support_seconds=1)
    pooled = operator_tokens("relation", x, xyz, support_seconds=1, states="pooled")
    shape, scale = local["shape"], local["scale"]
    assert shape.states.shape == (len(x), 7 * 6 * 4, 1) and scale.states.shape == (len(x), 7 * 6, 1)
    assert torch.equal(shape.index[:5], torch.tensor([[0, 0, 0], [0, 0, 1], [0, 0, 2], [0, 0, 3], [0, 1, 0]]))
    assert torch.equal(scale.index[:7], torch.tensor([[0, b] for b in range(6)] + [[1, 0]]))
    valid = scale.valid.reshape(len(x), 7, 6)
    for name, block, width in (("shape", shape, 4), ("scale", scale, 1)):
        values = block.states.reshape(len(x), 7, 6, width)
        mean, std = moments(values, valid[..., None], 1, sample_std=False)
        assert torch.equal(mean.reshape(len(x), -1), pooled[f"{name}_mean"].states[..., 0])
        assert torch.equal(std.reshape(len(x), -1), pooled[f"{name}_std"].states[..., 0])


def test_window_options():
    assert window_options("frequency", 1280) == {"atom_samples": 256}
    assert window_options("frequency", 2560) == {"atom_samples": 512}
    assert window_options("frequency", 2048) == {"atom_samples": 1024}
    # Every Compass window length: 256 (008, 009, SEED, Things-EEG2), 1024, 1280 (2015-001), 2048 (SEED-VIG),
    # 2560 (TUAB), 7680 (Sleep-EDF); 512 and 3840 (15 s) as further lengths.
    tiling = {256: (1,), 512: (2, 1), 1024: (4, 2, 1), 1280: (2, 1), 2048: (4, 2, 1), 2560: (4, 2, 1),
              3840: (2, 1), 7680: (4, 2, 1)}
    for samples, supports in tiling.items():
        assert window_options("relation", samples) == {"supports": supports}
        assert window_options("relation", samples, "longest") == {"support_seconds": supports[0]}
    with pytest.raises(ValueError, match="no relation support"):
        window_options("relation", 300)
    assert window_options("waveform", 256) == {}
