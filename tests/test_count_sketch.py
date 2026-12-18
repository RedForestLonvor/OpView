"""Count sketch: equal to the reference projection on W/D/F token grids, vectorised rows, calibration."""
import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch

from opview.features import count_sketch as cs
from opview.features.export import TokenBlock

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "count_sketch_reference.pt"
DATA = torch.load(FIXTURE, weights_only=False)
V1_BLOCKS = {"waveform": {"macro": "waveform_macro", "micro": "waveform_micro"}, "dynamics": {"dense": "dynamics"},
             "frequency": {"dense": "frequency"}}


def grid_index(*sizes):
    axes = np.meshgrid(*[np.arange(n) for n in sizes], indexing="ij")
    return np.stack([axis.reshape(-1) for axis in axes], axis=1)


def v2_tokens(view, native, shapes, xyz):
    """Reference flat rows laid out as token blocks (channel-major; Frequency index = (group, atom))."""
    rows, offset, blocks = native.shape[0], 0, {}
    layout = [("macro", shapes["dense"]), ("micro", shapes["dense_micro"])] if view == "waveform" \
        else [("dense", shapes["dense"])]
    for name, shape in layout:
        channels, *grid, dim = shape
        size = int(np.prod(shape))
        states = native[:, offset:offset + size].reshape(rows, -1, dim)
        index = np.tile(grid_index(*grid), (channels, 1))
        points = np.repeat(xyz, int(np.prod(grid)), axis=0)
        blocks[name] = TokenBlock(torch.from_numpy(states), torch.from_numpy(np.any(states != 0, axis=2)),
                                  torch.from_numpy(points), torch.from_numpy(index))
        offset += size
    return blocks


@pytest.mark.parametrize("name", list(DATA["cases"]))
def test_sketch_equals_v1_projection(name):
    case = DATA["cases"][name]
    view, shapes, k = case["view"], case["shapes"], case["k"]
    width = sum(int(np.prod(s)) for s in shapes.values())
    native = np.random.RandomState(case["input_seed"]).standard_normal((3, width)).astype(np.float32)
    native[1, :192] = 0.0
    native[2, 192 * 5:192 * 7] = 0.0
    assert hashlib.sha256(native.tobytes()).hexdigest() == case["input_sha256"]
    blocks = V1_BLOCKS[view]
    widths = {block: k // len(blocks) for block in blocks}
    calibration = {block: cs.Calibration(mu=DATA["calibrations"][v1]["mu"].numpy(),
                                         scale=DATA["calibrations"][v1]["scale"]) for block, v1 in blocks.items()}
    out, empty = cs.sketch(view, v2_tokens(view, native, shapes, DATA["xyz"].numpy()), widths, calibration,
                           seed=DATA["seed"])
    assert np.array_equal(out, case["expected"].numpy())
    assert all(count == 0 for count in empty.values())


def test_per_dimension_scale_and_chunking_equal_per_row_sketch():
    rng = np.random.default_rng(0)
    states = rng.normal(size=(7, 30, 16))
    keys = rng.integers(-90, 90, size=(30, 4))
    mask = rng.random((7, 30)) > 0.3
    mask[3] = False
    calibration = cs.Calibration(mu=rng.normal(size=16), scale=rng.uniform(0.5, 2.0, size=16))
    old = cs.CHUNK_VALUES
    try:
        cs.CHUNK_VALUES = 30 * 16 * 2            # chunks of two rows
        out = cs.project_tokens(states, keys, mask, seed=3, block="b", k=64, calibration=calibration)
    finally:
        cs.CHUNK_VALUES = old
    bucket, sign = cs.hash_table("b", keys, 16, 64, 3)
    for row in range(7):
        z = np.where(mask[row][:, None], (states[row] - calibration.mu) / calibration.scale, 0.0)
        total = np.bincount(bucket.reshape(-1), weights=(z * sign).reshape(-1), minlength=64)
        expected = total / np.sqrt(float(mask[row].sum())) if mask[row].any() else np.zeros(64)
        assert np.array_equal(out[row], expected.astype(np.float32))


def test_columns_follow_physical_coordinates():
    xyz = DATA["xyz"].numpy()
    order = np.random.RandomState(0).permutation(len(xyz))
    states = np.random.RandomState(1).standard_normal((1, len(xyz) * 9, 192))
    calibration = cs.Calibration(mu=np.zeros(192), scale=1.0)
    first = cs.project_tokens(states, cs.token_coordinates("dynamics", cs.quantise_xyz(xyz), n_patches=9), None,
                              seed=1, block="dynamics", k=64, calibration=calibration)
    permuted = states.reshape(1, len(xyz), 9, 192)[:, order].reshape(1, -1, 192)
    second = cs.project_tokens(permuted, cs.token_coordinates("dynamics", cs.quantise_xyz(xyz[order]), n_patches=9),
                               None, seed=1, block="dynamics", k=64, calibration=calibration)
    assert np.allclose(first, second, atol=1e-6)


def test_calibration_fit_and_file(tmp_path):
    rng = np.random.default_rng(2)
    fit = cs.CalibrationFit()
    states = rng.normal(3.0, 2.0, size=(50, 6, 4))
    valid = rng.random((50, 6)) > 0.2
    fit.update("dense@atom256", states[:20], valid[:20])
    fit.update("dense@atom256", states[20:], valid[20:])
    calibration = fit.finish()["dense@atom256"]
    assert calibration.count == int(valid.sum())
    assert np.allclose(calibration.mu, states[valid].mean(0))
    assert np.allclose(calibration.scale, states[valid].std(0))
    path = cs.save_calibration(tmp_path / "v.npz", {"encoder": {"dense@atom256": calibration}}, {"view": "frequency"})
    loaded, meta = cs.load_calibration(path)
    assert meta == {"view": "frequency"}
    assert np.array_equal(loaded["encoder"]["dense@atom256"].scale, calibration.scale)


def test_namespaces_keep_v1_names():
    assert cs.namespace("waveform", "macro") == "waveform_macro"
    assert cs.namespace("dynamics", "dense") == "dynamics"
    assert cs.namespace("relation", "anchor", "operator") == "operator_relation_anchor"


def test_standardize_dimension_is_the_fitted_calibration_and_none_its_rms_scale_by_hand():
    rng = np.random.default_rng(4)
    states = rng.normal(2.0, 3.0, size=(5, 12, 6))
    keys = rng.integers(-90, 90, size=(12, 3))
    mask = rng.random((5, 12)) > 0.25
    mask[2] = False
    calibration = cs.Calibration(mu=rng.normal(size=6), scale=rng.uniform(0.1, 5.0, size=6), count=40)
    assert cs.standardization(calibration) is calibration
    assert cs.standardization(calibration, "dimension") is calibration
    plain = cs.standardization(calibration, "none")
    rms = float(np.sqrt(np.mean(calibration.scale ** 2)))
    assert np.array_equal(plain.mu, np.zeros(6)) and plain.scale == rms and plain.count == 40
    out = cs.project_tokens(states, keys, mask, seed=5, block="b", k=16, calibration=plain)
    bucket, sign = cs.hash_table("b", keys, 6, 16, 5)
    for row in range(5):                      # h = sum_i sum_j sign(i, j) Z_ij / s e_bucket(i, j) / sqrt(N_valid)
        expected = np.zeros(16)
        for i in np.flatnonzero(mask[row]):
            for j in range(6):
                expected[bucket[i, j]] += sign[i, j] * states[row, i, j] / rms
        if mask[row].any():
            expected /= np.sqrt(mask[row].sum())
        assert np.allclose(out[row], expected, rtol=1e-6, atol=1e-6)
    scalar = cs.Calibration(mu=np.ones(6), scale=2.5)
    assert cs.standardization(scalar, "none").scale == 2.5
    with pytest.raises(ValueError):
        cs.standardization(calibration, "block")
