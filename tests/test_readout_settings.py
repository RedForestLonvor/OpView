"""Relation's readout switches (one or all supports, pooled or local operator states) and the per-view feature
transforms of the probe plan."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from opview.data.geometry import standard_1005_085
from opview.features import count_sketch as cs
from opview.features import readout
from opview.features.export import encode
from opview.features.operator_blocks import operator_tokens
from opview.models.build import random_init

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = json.loads((ROOT / "configs" / "eval" / "compass.json").read_text())
SKETCH = SETTINGS["sketch"]
NEW = SKETCH["relation"]
OLD = {"encoder_supports": "longest", "operator_supports": "longest", "operator_states": "pooled"}
# The single-support readout before the switches (configs/eval/compass.json at 50c986a).
OLD_WIDTHS = {"encoder": {"anchor": 4096, "summary": 2048, "scale": 2048},
              "operator": {"shape_mean": 2048, "shape_std": 2048, "scale_mean": 2048, "scale_std": 2048}}
NAMES = ["FZ", "C3", "CZ", "C4", "PZ"]   # K = 4, 4, 3 at 4, 2, 1 s: tables the fixture statistics hold


@pytest.fixture(scope="module")
def setup():
    """A seeded Relation model, calibrations of every key, and three 8 s windows of five channels."""
    record = torch.load(ROOT / "tests" / "fixtures" / "views.pt", weights_only=False)["relation"]
    model = random_init("relation", record["config"], 0)
    model.install_statistics(record["statistics"])
    model.eval().requires_grad_(False)
    rng = np.random.default_rng(0)
    encoder = {f"{block}@support{s}": cs.Calibration(mu=0.1 * rng.normal(size=192), scale=rng.uniform(0.5, 2, 192))
               for s in (1, 2, 4) for block in ("anchor", "summary", "scale")}
    blocks = ("shape", "scale", "shape_mean", "shape_std", "scale_mean", "scale_std")
    operator = {f"{block}@support{s}": cs.Calibration(mu=rng.normal(size=1), scale=rng.uniform(0.5, 2, 1))
                for s in (1, 2, 4) for block in blocks}
    calibration = {"encoder": encoder, "random": encoder, "operator": operator}
    xyz = torch.as_tensor(standard_1005_085(NAMES), dtype=torch.float32)
    x = 20 * torch.randn(3, len(NAMES), 2048, generator=torch.Generator().manual_seed(1))
    return record["config"], model, calibration, xyz, x


def features(setup, arm, samples, relation, tokens=None):
    """``(readout, tokens, rows)`` of the first ``samples`` of the windows under one setting."""
    config, model, calibration, xyz, x = setup
    options = readout.arm_options("relation", arm, samples, relation)
    reader = readout.Readout("relation", arm, calibration, SKETCH["widths"], SKETCH["seed"], options)
    if tokens is None:
        tokens = readout.arm_tokens("relation", arm, None if arm == "O" else model, config, x[..., :samples], xyz,
                                    options)
    return reader, tokens, reader(tokens)[0]


def columns(reader, rows):
    """Each block's columns of the sketch rows."""
    out, start = {}, 0
    for block, width in reader.widths.items():
        out[block] = rows[:, start:start + width]
        start += width
    return out


def test_widths_of_every_setting():
    def resolved(arm, relation, samples=1024):
        return readout.block_widths(SKETCH["widths"][readout.FAMILY[arm]]["relation"],
                                    readout.arm_options("relation", arm, samples, relation))

    assert resolved("T", OLD) == OLD_WIDTHS["encoder"] and resolved("O", OLD) == OLD_WIDTHS["operator"]
    assert resolved("O", dict(OLD, operator_states="local")) == {"shape": 6144, "scale": 2048}
    encoder, operator = resolved("T", NEW), resolved("O", NEW)
    assert encoder == {f"{block}@support{s}": width for s in (4, 2, 1)
                       for block, width in OLD_WIDTHS["encoder"].items()}
    assert operator == {f"{block}@support{s}": width for s in (4, 2, 1) for block, width in (("shape", 6144),
                                                                                            ("scale", 2048))}
    assert sum(encoder.values()) == sum(operator.values()) == SKETCH["k"]["relation"] == 24576
    assert resolved("RC", NEW, 256) == encoder and resolved("O", NEW, 1280) == operator   # the same for every window


def test_support4_tokens_equal_the_single_support_export(setup):
    config, model, _, xyz, x = setup
    multi = readout.arm_tokens("relation", "T", model, config, x[..., :1024], xyz, {"supports": (4, 2, 1)})
    with torch.no_grad():
        single = encode("relation", model, x[..., :1024], xyz, support_seconds=4)["tokens"]
    for name, block in single.items():
        new = multi[f"{name}@support4"]
        assert torch.equal(new.states, block.states) and torch.equal(new.valid, block.valid)
        assert torch.equal(new.index, block.index) and (block.xyz is None) == (new.xyz is None)
        assert block.xyz is None or torch.equal(new.xyz, block.xyz)


def test_operator_settings_and_their_local_states(setup):
    config, _, _, xyz, x = setup
    window = x[..., :1024]
    read = [readout.arm_tokens("relation", "O", None, config, window, xyz,
                               readout.arm_options("relation", "O", 1024, relation))
            for relation in (OLD, dict(OLD, operator_states="local"), NEW)]
    assert set(read[0]) == {"shape_mean", "shape_std", "scale_mean", "scale_std"}
    assert set(read[1]) == {"shape", "scale"}
    assert list(read[2]) == [f"{block}@support{s}" for s in (4, 2, 1) for block in ("shape", "scale")]
    for s, atoms, anchors in ((4, 1, 4), (2, 3, 4), (1, 7, 3)):
        single = operator_tokens("relation", window, xyz, support_seconds=s, max_anchors=14)
        for name, block in single.items():
            new = read[2][f"{name}@support{s}"]
            assert torch.equal(new.states, block.states) and torch.equal(new.valid, block.valid)
            assert torch.equal(new.index, block.index)
        assert read[2][f"shape@support{s}"].states.shape == (3, atoms * 6 * anchors ** 2, 1)
        assert read[2][f"scale@support{s}"].index.shape == (atoms * 6, 2)
    assert all(torch.equal(read[1][name].states, read[2][f"{name}@support4"].states) for name in ("shape", "scale"))


@pytest.mark.parametrize("arm", ["T", "RC", "O"])
def test_supports_that_do_not_tile_the_window_keep_zero_columns(setup, arm):
    for samples, absent in ((2048, ()), (1280, (4,)), (256, (4, 2))):
        reader, tokens, rows = features(setup, arm, samples, NEW)
        assert rows.shape == (3, 24576)
        for block, part in columns(reader, rows).items():
            if int(block.rsplit("@support", 1)[1]) in absent:
                assert tokens[block].states.shape[1] == 0 and not part.any()
            else:
                assert tokens[block].states.shape[1] > 0 and np.abs(part).sum(1).min() > 0


@pytest.mark.parametrize("arm", ["T", "O"])
def test_each_support_is_divided_by_the_square_root_of_its_own_valid_tokens(setup, arm):
    """Columns of every support block = signed, calibrated hashed sum over its valid tokens / sqrt(their count)."""
    _, tokens, _ = features(setup, arm, 2048, NEW)
    block = "shape@support1" if arm == "O" else "anchor@support1"
    tokens[block].valid = tokens[block].valid.clone()
    tokens[block].valid[0, :tokens[block].valid.shape[1] // 15] = False        # row 0 loses its first atom
    reader, _, rows = features(setup, arm, 2048, NEW, tokens)
    counts = {name: tokens[name].valid.sum(1).tolist() for name in tokens}
    if arm == "O":   # atoms x 6 bands x K² at 4, 2, 1 s (15, 7 and 3 atoms; K = 3, 4, 4)
        assert [counts[f"shape@support{s}"][1] for s in (1, 2, 4)] == [15 * 6 * 9, 7 * 6 * 16, 3 * 6 * 16]
        assert counts["shape@support1"][0] == 14 * 6 * 9
    for name, part in columns(reader, rows).items():
        token, calibration = tokens[name], reader.calibration[name]
        z = (token.states.numpy().astype(np.float64) - calibration.mu) / calibration.scale
        bucket, sign = cs.hash_table(cs.namespace("relation", name, reader.family), cs.token_keys("relation", token),
                                     z.shape[-1], part.shape[1], SKETCH["seed"])
        expected = np.zeros(part.shape)
        for row, valid in enumerate(token.valid.numpy()):
            np.add.at(expected[row], bucket[valid].reshape(-1), (sign[valid] * z[row][valid]).reshape(-1))
            expected[row] /= np.sqrt(max(valid.sum(), 1))
        assert np.allclose(part, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("samples,support", [(1024, 4), (1280, 2), (256, 1)])
def test_old_settings_reproduce_the_single_support_readout_bit_for_bit(setup, samples, support):
    """The longest support with pooled operator states gives the readout before the switches: the export at that
    support, block widths and namespaces as before (``relation_anchor``, ``operator_relation_shape_mean``, ...),
    calibration ``<block>@support<s>``."""
    config, model, calibration, xyz, x = setup
    window = x[..., :samples]
    with torch.no_grad():
        before = {"T": encode("relation", model, window, xyz, support_seconds=support)["tokens"],
                  "O": operator_tokens("relation", window, xyz, support_seconds=support, max_anchors=14,
                                       states="pooled")}
    before["RC"] = before["T"]
    for arm in ("T", "RC", "O"):
        family, section = readout.FAMILY[arm], readout.CALIBRATION_ARM[arm]
        reader, tokens, rows = features(setup, arm, samples, OLD)
        assert reader.widths == OLD_WIDTHS[family] and list(tokens) == list(before[arm])
        expected, _ = cs.sketch("relation", before[arm], OLD_WIDTHS[family],
                                {b: calibration[section][f"{b}@support{support}"] for b in OLD_WIDTHS[family]},
                                seed=20260916, arm=family)
        assert rows.shape == (3, 8192) and np.array_equal(rows, expected)


def test_transforms_are_planned_per_view():
    spec = importlib.util.spec_from_file_location("evaluate_compass", ROOT / "scripts" / "evaluate_compass.py")
    evaluate_compass = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluate_compass)
    assert all(SETTINGS["transforms"][view] == ["raw"] for view in SETTINGS["views"])   # default frozen readout: raw only (11-09)
    config = dict(SETTINGS, transforms={"waveform": ["raw"], "relation": ["colstd", "zscore"]})
    runs = evaluate_compass.plan(config, "bnci2014004", ["cross", "within"], ["waveform", "relation"], ["T"], [0])
    assert [(r["protocol"], r["view"], r["transform"]) for r in runs] == [
        (protocol, view, transform) for protocol in ("cross", "within")
        for view, transform in (("waveform", "raw"), ("relation", "colstd"), ("relation", "zscore"))]
