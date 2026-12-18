"""Masked Frequency, Relation and Projective: mask off matches the autoencoder baseline bit for bit; without
``mask_fraction`` mask on matches the reference masked steps bit for bit; samplers keep their fractions (capped
where infeasible) and constraints at every fraction; hidden values reach no output or encoder state; tiny training
runs with the mask on, resumable.

``mask_off_reference.pt`` holds the reference training steps of the seed-0 models on one CPU thread: every loss
term, the sha256 and norm of every gradient, and the generator states after the step. ``mask_on_reference.pt``
holds the same steps with the mask on, sampler draws and tiny runs.
"""
import hashlib
import json
import math
from pathlib import Path

import pytest
import torch

from opview.data.geometry import standard_1005_085
from opview.models.build import random_init
from opview.models.frequency import GROUPS, channel_group_mask, interpolation_baselines
from opview.models.relation import chart_unit_counts, chart_unit_mask, fit_table
from opview.models.projective import objective_validity, point_span_mask
from opview.pretrain import train as trainer
from opview.pretrain.steps import MASKS, check_mask, check_mask_schedule, scheduled_fraction, training_step
from test_training import corpus_root  # noqa: F401  (pytest fixture)

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
NAMES = ["Fp1", "Fp2", "C3", "C4", "P3", "P4", "O1", "O2"]
FRACTIONS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)


@pytest.fixture(scope="module")
def views():
    return torch.load(FIXTURES / "views.pt", weights_only=False)


def seeded(view, views):
    model = random_init(view, views[view]["config"], 0)
    model.install_statistics(views[view]["statistics"])
    return model


def field_signal(names, samples, seed, batch=2):
    """A spatially smooth field over sensor noise (valid Projective tokens), as in test_pretrain."""
    xyz = torch.as_tensor(standard_1005_085(names), dtype=torch.float32)
    generator = torch.Generator().manual_seed(seed)
    field = (xyz / xyz.norm(dim=1, keepdim=True)) @ torch.randn(3, 2, generator=generator)
    x = 20 * torch.einsum("cs,bst->bct", field, torch.randn(batch, 2, samples, generator=generator)) \
        + 2 * torch.randn(batch, len(names), samples, generator=generator)
    return x, xyz


# ---------------------------------------------------------------- mask off = autoencoder baseline

def test_mask_names_are_checked():
    for view in ("waveform", "dynamics", "frequency", "relation", "projective"):
        check_mask(view, "none")
    for view, name in MASKS.items():
        check_mask(view, name)
        with pytest.raises(ValueError):
            check_mask(view, "unknown")
    with pytest.raises(ValueError):
        check_mask("waveform", "channel_1hz")


def digest(tensor):
    return hashlib.sha256(tensor.detach().contiguous().numpy().tobytes()).hexdigest()


def same_platform(golden):
    """The fixture's torch version and CPU capability: exact comparison of floating-point results."""
    return (golden["torch"], golden["capability"]) == (torch.__version__, torch.backends.cpu.get_cpu_capability())


def assert_recorded_step(record, terms, model, exact):
    """Loss terms and gradients of a step against a record of ``mask_off_reference.pt`` or ``mask_on_reference.pt``."""
    values = {k: float(v.detach()) for k, v in terms.items()}
    if exact:
        assert values == record["terms"]
    else:
        assert values == pytest.approx(record["terms"], rel=1e-5)
    grads = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
    assert set(grads) == set(record["grads"])
    floor = 1e-6 * max(norm for _, norm in record["grads"].values())
    for name, (sha, norm) in record["grads"].items():
        if exact:
            assert digest(grads[name]) == sha, name
        else:
            assert abs(grads[name].double().norm().item() - norm) <= 1e-5 * max(norm, floor), name


@pytest.mark.parametrize("case", ["frequency_8192_1", "frequency_1024_2", "relation_512_1", "relation_256_1",
                                  "projective_1024_1"])
def test_mask_off_is_v2(case, views):
    """Absent and "none" masks give the unmasked autoencoder loss terms and gradients bit for bit, and draw nothing more.

    On the platform the fixture was recorded on (same torch version and CPU capability) terms are
    compared exactly and gradients through sha256. Elsewhere CPU kernels round differently (torch 2.11
    on AVX-512 moves terms by about 1e-7 relative), so terms and gradient norms are compared to 1e-5,
    near-zero gradients on the scale of the largest one. Generator states are always compared exactly.
    """
    golden = torch.load(FIXTURES / "mask_off_reference.pt", weights_only=False)
    record = golden["cases"][case]
    x, xyz = field_signal(NAMES, record["samples"], record["samples"] + record["update"])
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for mask in ({}, {"mask": "none"}):
            model = seeded(record["view"], views).train()
            torch.manual_seed(3)
            generators = torch.Generator().manual_seed(1), torch.Generator().manual_seed(2)
            terms = training_step(record["view"], model, x, xyz, 0, update=record["update"],
                                  mask_generator=generators[0], scale_generator=generators[1], **mask)
            terms["loss"].backward()
            assert_recorded_step(record, terms, model, same_platform(golden))
            assert torch.equal(generators[0].get_state(), record["mask_state"])
            assert torch.equal(generators[1].get_state(), record["scale_state"])
            assert torch.equal(torch.get_rng_state(), record["torch_state"])
    finally:
        torch.set_num_threads(threads)


def test_mask_schedule():
    """Fixed fraction, absent fraction (0.25) and a ramp: exact endpoints, linear, monotone; refusals."""
    mask = {"mask": "chart_unit"}
    assert [scheduled_fraction(mask, k) for k in (1, 7, 60000)] == [0.25] * 3
    assert [scheduled_fraction({**mask, "mask_fraction": 0.1}, k) for k in (1, 60000)] == [0.1, 0.1]
    ramp = {**mask, "mask_fraction": 0.25, "mask_ramp_updates": 15000, "mask_start_fraction": 0.05}
    check_mask_schedule(ramp)
    values = [scheduled_fraction(ramp, k) for k in range(1, 15011)]
    assert values[0] == 0.05 and values[14999] == 0.25 and set(values[14999:]) == {0.25}
    assert all(a <= b for a, b in zip(values, values[1:])) and len(set(values[:15000])) == 15000
    assert values == pytest.approx([0.05 + 0.2 * min(1, k / 14999) for k in range(15010)], abs=1e-15)
    assert scheduled_fraction({**mask, "mask_ramp_updates": 2, "mask_start_fraction": 0.1}, 2) == 0.25
    for bad in ({"mask_fraction": 0.1}, {**mask, "mask_fraction": 0.0}, {**mask, "mask_fraction": 1.0},
                {**mask, "mask_ramp_updates": 1, "mask_start_fraction": 0.1},
                {**mask, "mask_ramp_updates": 10.0, "mask_start_fraction": 0.1},
                {**mask, "mask_ramp_updates": 10}, {**mask, "mask_ramp_updates": 10, "mask_start_fraction": 0.3},
                {**mask, "mask_start_fraction": 0.1}):
        with pytest.raises(ValueError):
            check_mask_schedule(bad)
    for good in ({}, mask, {**mask, "mask_fraction": 0.4}, {**mask, "mask_ramp_updates": 0}):
        check_mask_schedule(good)


@pytest.mark.parametrize("view", sorted(MASKS))
def test_mae_configs_differ_from_base_in_mask_only(view):
    """The shipped masked configs match the base pretraining configs plus a mask field."""
    base = json.loads((ROOT / "configs" / "pretrain" / f"{view}.json").read_text())
    mae = json.loads((ROOT / "configs" / "pretrain_mae" / f"{view}.json").read_text())
    assert mae.pop("mask") == MASKS[view] and "mask" not in base
    assert (mae["steps"], mae["schedule_steps"], mae["checkpoint_every"]) == (30000, 30000, 5000)
    assert mae == base


# ---------------------------------------------------------------- mask on without mask_fraction = reference

@pytest.fixture(scope="module")
def mask_on():
    return torch.load(FIXTURES / "mask_on_reference.pt", weights_only=False)


@pytest.mark.parametrize("case", ["frequency_8192_1", "frequency_1024_2", "relation_512_1", "relation_256_1",
                                  "projective_1024_1"])
def test_default_fraction_steps_match_reference(case, views, mask_on):
    """Mask on without ``mask_fraction`` (and with the fraction a config without one schedules): reference
    loss terms, gradients and generator states."""
    record = mask_on["cases"][case]
    view, mask = record["view"], MASKS[record["view"]]
    x, xyz = field_signal(NAMES, record["samples"], record["samples"] + record["update"])
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for fraction in ({}, {"mask_fraction": scheduled_fraction({"mask": mask}, record["update"])}):
            model = seeded(view, views).train()
            torch.manual_seed(3)
            generators = torch.Generator().manual_seed(1), torch.Generator().manual_seed(2)
            terms = training_step(view, model, x, xyz, 0, update=record["update"], mask_generator=generators[0],
                                  scale_generator=generators[1], mask=mask, **fraction)
            terms["loss"].backward()
            assert_recorded_step(record, terms, model, same_platform(mask_on))
            assert digest(generators[0].get_state()) == record["mask_state"]
            assert digest(generators[1].get_state()) == record["scale_state"]
            assert digest(torch.get_rng_state()) == record["torch_state"]
    finally:
        torch.set_num_threads(threads)


def test_default_fraction_samplers_match_reference(mask_on):
    """The three samplers at their default fraction draw the reference masks and leave their generator states."""
    for name, record in mask_on["samplers"].items():
        size = int(name.split("_")[1]) if "_" in name else None
        generator = torch.Generator().manual_seed({"frequency": 100, "relation": 200}.get(name.split("_")[0], 300)
                                                  + (size or 0))
        if name.startswith("frequency"):
            hidden = channel_group_mask(4, size, generator)
        elif name.startswith("relation"):
            assert chart_unit_counts(size) == record["counts"]
            hidden = chart_unit_mask(4, size, generator)
        else:
            hidden = point_span_mask(record["valid"], generator)
        assert torch.equal(hidden, record["mask"]), name
        assert digest(generator.get_state()) == record["state"], name


def log_fields(line):
    """``step ...`` log line -> {key: printed value}, without the wall-clock ``s/update``."""
    words = line.split()
    fields = dict(zip(words[::2], words[1::2], strict=True))
    fields.pop("s/update")
    return fields


@pytest.mark.parametrize("view", sorted(MASKS))
def test_default_fraction_runs_match_reference(view, mask_on, corpus_root, capsys):  # noqa: F811
    """Reference tiny runs (config without ``mask_fraction``): every logged value, ``mask_scheduled`` 0.25 added,
    and every final weight bitwise; off the recording platform only the realized fractions."""
    record = mask_on["runs"][view]
    path = corpus_root / "corpora" / "toy_corpus.json"
    corpus = json.loads(path.read_text())
    for name in MASKS:
        corpus["weights"][name] = corpus["weights"]["dynamics"]
    path.write_text(json.dumps(corpus))
    torch.set_num_threads(2)
    model = trainer.train(record["config"], output=corpus_root / view, store_root=corpus_root / "stores",
                          quality_root=corpus_root / "quality", device="cpu", log_every=1)
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("step ")]
    assert len(lines) == len(record["lines"])
    exact = same_platform(mask_on)
    for line, recorded in zip(lines, record["lines"]):
        fields, expected = log_fields(line), log_fields(recorded)
        assert fields.pop("mask_scheduled") == "0.2500"
        if not exact:
            fields = {k: v for k, v in fields.items() if k == "step" or k.startswith("mask_fraction")}
            expected = {k: v for k, v in expected.items() if k == "step" or k.startswith("mask_fraction")}
        assert fields == expected
    if exact:
        assert {k: digest(v) for k, v in model.state_dict().items()} == {k: v[0] for k, v in record["state"].items()}


# ---------------------------------------------------------------- samplers

@pytest.mark.parametrize("channels", [3, 4, 5, 8, 19, 62])
def test_frequency_mask_fraction_and_constraints(channels):
    hidden = channel_group_mask(64, channels, torch.Generator().manual_seed(channels))
    assert hidden.shape == (64, channels, GROUPS) and hidden.dtype == torch.bool
    per_row = hidden.flatten(1).sum(1)
    if channels == 5:  # at most one of five channels per group: 75 of the 94 wanted
        assert bool((per_row == GROUPS).all())
    else:
        assert bool((per_row == math.floor(0.25 * channels * GROUPS + 0.5)).all())
    assert int(hidden.sum(1).max()) <= channels // 3  # >= 2/3 of the channels visible in every group
    assert int(hidden.float().unfold(2, 5, 1).sum(-1).max()) <= 2  # >= 3 of any 5 consecutive groups visible
    for f in range(GROUPS):
        if 3 * f + 2 < GROUPS:
            assert not bool((hidden[:, :, f] & hidden[:, :, 2 * f + 1] & hidden[:, :, 3 * f + 2]).any())
    # Reproducible from the generator state; consumes a fixed number of draws.
    first, second = torch.Generator().manual_seed(1), torch.Generator().manual_seed(1)
    assert torch.equal(channel_group_mask(4, channels, first), channel_group_mask(4, channels, second))
    assert torch.equal(first.get_state(), second.get_state())
    assert not channel_group_mask(2, 2, torch.Generator().manual_seed(0)).any()  # C < 3: nothing to hide


def test_frequency_baselines():
    """Channel baseline: mean of visible nearest channels; frequency baseline: mean of visible ±1 Hz groups."""
    xyz = torch.as_tensor(standard_1005_085(NAMES), dtype=torch.float32)
    power = torch.randn(1, 8, GROUPS, 2, 3, generator=torch.Generator().manual_seed(0))
    hidden = torch.zeros(1, 8, GROUPS, dtype=torch.bool)
    hidden[0, 2, 10] = hidden[0, 2, 11] = hidden[0, 5, 10] = True
    channel, frequency = interpolation_baselines(power, hidden, xyz)
    distance = torch.cdist(xyz, xyz)
    distance.fill_diagonal_(float("inf"))
    near = [c for c in distance[2].topk(4, largest=False).indices.tolist() if c != 5]
    torch.testing.assert_close(channel[0, 2, 10], power[0, near, 10].mean(0))
    torch.testing.assert_close(frequency[0, 2, 10], power[0, 2, 9])  # group 11 is hidden
    torch.testing.assert_close(frequency[0, 2, 11], power[0, 2, 12])
    torch.testing.assert_close(frequency[0, 5, 10], 0.5 * (power[0, 5, 9] + power[0, 5, 11]))


@pytest.mark.parametrize("anchors,expected", [(2, (0, 1)), (3, (0, 2)), (7, (5, 2)), (9, (9, 2)), (14, (22, 4))])
def test_relation_mask_fraction_and_constraints(anchors, expected):
    assert chart_unit_counts(anchors) == expected
    hidden = chart_unit_mask(16, anchors, torch.Generator().manual_seed(anchors))
    k, pairs = anchors, anchors * (anchors - 1) // 2
    assert hidden.shape == (16, 6, k * k)
    diagonal, real, imaginary = hidden[..., :k], hidden[..., k:k + pairs], hidden[..., k + pairs:]
    assert torch.equal(real, imaginary)  # a pair's Re and Im together
    assert bool((diagonal.sum(-1) == expected[1]).all()) and bool((real.sum(-1) == expected[0]).all())
    assert bool((~diagonal).any(-1).all())  # a visible diagonal in every band
    assert bool(((~real).sum(-1) >= 0.75 * pairs).all())  # >= 75 % of the pairs visible
    rows, columns = torch.triu_indices(k, k, offset=1)
    degree = torch.zeros(16, 6, k, dtype=torch.long)
    degree.index_add_(2, rows, real.long()).index_add_(2, columns, real.long())
    assert int(degree.max()) <= (k - 1) // 2  # every anchor keeps half of its pairs visible
    first, second = torch.Generator().manual_seed(3), torch.Generator().manual_seed(3)
    assert torch.equal(chart_unit_mask(2, k, first), chart_unit_mask(2, k, second))
    assert torch.equal(first.get_state(), second.get_state())


def test_relation_mask_fractions_per_support():
    """K = 3, 9, 14 (1, 2, 4 s on montages of at least 15 channels): achieved unit fractions."""
    fractions = {k: sum(chart_unit_counts(k)) / (k * (k + 1) // 2) for k in (3, 9, 14)}
    assert fractions == {3: 2 / 6, 9: 11 / 45, 14: 26 / 105}


def runs_of(row):
    """(start, length) of the hidden runs of a bool row."""
    runs, start = [], None
    for i, flag in enumerate(row.tolist() + [False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            runs.append((start, i - start))
            start = None
    return runs


def test_projective_mask_fraction_and_constraints():
    valid = torch.ones(6, 512, dtype=torch.bool)
    valid[1, 100:140] = False  # a gap of invalid tokens
    valid[2, :] = torch.arange(512) % 7 != 0  # runs of six valid tokens
    valid[3, 300:] = False
    valid = objective_validity(valid)
    hidden = point_span_mask(valid, torch.Generator().manual_seed(0))
    assert not bool((hidden & ~valid).any())
    for row in range(6):
        count = math.floor(0.25 * int(valid[row].sum()) + 0.5)
        assert int(hidden[row].sum()) == count
        runs = runs_of(hidden[row])
        assert all(length <= 2 for _, length in runs)
        assert sum(length == 2 for _, length in runs) == count // 4  # half of the hidden tokens in pairs
        visible = valid[row] & ~hidden[row]
        for start, length in runs:  # a visible valid token on both sides
            assert start >= 1 and start + length < 512 and visible[start - 1] and visible[start + length]
    # Rows too fragmented for any flanked run hide nothing; a row of two valid tokens neither.
    sparse = torch.zeros(2, 64, dtype=torch.bool)
    sparse[0, ::3] = True
    sparse[0, 1::3] = True
    sparse[1, 10:12] = True
    assert not point_span_mask(sparse, torch.Generator().manual_seed(0)).any()
    first, second = torch.Generator().manual_seed(4), torch.Generator().manual_seed(4)
    assert torch.equal(point_span_mask(valid, first), point_span_mask(valid, second))
    assert torch.equal(first.get_state(), second.get_state())


# ---------------------------------------------------------------- samplers at every fraction

def assert_frequency_constraints(hidden, channels):
    assert int(hidden.sum(1).max()) <= channels // 3
    assert int(hidden.float().unfold(2, 5, 1).sum(-1).max()) <= 2
    f = torch.arange(GROUPS // 3)
    assert not bool((hidden[:, :, f] & hidden[:, :, 2 * f + 1] & hidden[:, :, 3 * f + 2]).any())


@pytest.mark.parametrize("channels", [3, 4, 5, 8, 19, 62])
def test_frequency_mask_at_every_fraction(channels):
    """Every constraint at every fraction; a row hides round(f·C·75) units capped at ⌊C/3⌋ per group, at most
    1.5 % of its units short; the draws do not depend on the fraction."""
    default = torch.Generator().manual_seed(channels)
    channel_group_mask(32, channels, default)
    for fraction in FRACTIONS:
        generator = torch.Generator().manual_seed(channels)
        hidden = channel_group_mask(32, channels, generator, fraction=fraction)
        assert torch.equal(generator.get_state(), default.get_state())
        assert_frequency_constraints(hidden, channels)
        wanted = min(math.floor(fraction * channels * GROUPS + 0.5), GROUPS * (channels // 3))
        per_row = hidden.flatten(1).sum(1)
        assert bool((per_row <= wanted).all()) and bool((per_row >= wanted - 0.015 * channels * GROUPS).all())
        if channels in (8, 62):  # exact at these montages, capped at 1/4 (C = 8) and 20/62
            assert bool((per_row == wanted).all())


@pytest.mark.parametrize("anchors", range(2, 15))
def test_relation_mask_at_every_fraction(anchors):
    """Every constraint at every fraction; units round(f·K(K+1)/2), uncapped up to a quarter, capped above at
    ⌊K(K-1)/8⌋ + K - 1 (pairs stay at a quarter, diagonals at K - 1); exact counts drawn; same draws."""
    k, pairs = anchors, anchors * (anchors - 1) // 2
    units = pairs + k
    default = torch.Generator().manual_seed(k)
    chart_unit_mask(16, k, default)
    for fraction in FRACTIONS:
        hidden_pairs, hidden_diagonals = chart_unit_counts(k, fraction)
        wanted = math.floor(fraction * units + 0.5)
        if fraction <= 0.25:
            assert hidden_pairs + hidden_diagonals == wanted
            assert hidden_pairs <= math.floor(fraction * pairs)
        else:
            assert hidden_pairs + hidden_diagonals == min(wanted, pairs // 4 + k - 1)
        generator = torch.Generator().manual_seed(k)
        hidden = chart_unit_mask(16, k, generator, fraction=fraction)
        assert torch.equal(generator.get_state(), default.get_state())
        diagonal, real, imaginary = hidden[..., :k], hidden[..., k:k + pairs], hidden[..., k + pairs:]
        assert torch.equal(real, imaginary)
        assert bool((diagonal.sum(-1) == hidden_diagonals).all()) and bool((real.sum(-1) == hidden_pairs).all())
        assert bool((~diagonal).any(-1).all())
        assert bool(((~real).sum(-1) >= 0.75 * pairs).all())
        rows, columns = torch.triu_indices(k, k, offset=1)
        degree = torch.zeros(16, 6, k, dtype=torch.long)
        degree.index_add_(2, rows, real.long()).index_add_(2, columns, real.long())
        assert int(degree.max()) <= (k - 1) // 2


def test_relation_fractions_per_support():
    """K = 3, 9, 14 at 0.10 and 0.50 (the cap)."""
    def fraction(k, f):
        return sum(chart_unit_counts(k, f)) / (k * (k + 1) // 2)
    assert {k: fraction(k, 0.10) for k in (3, 9, 14)} == {3: 1 / 6, 9: 5 / 45, 14: 11 / 105}
    assert {k: fraction(k, 0.50) for k in (3, 9, 14)} == {3: 2 / 6, 9: 17 / 45, 14: 35 / 105}


def assert_projective_constraints(valid, hidden, fraction):
    assert not bool((hidden & ~valid).any())
    for row in range(valid.shape[0]):
        count = math.floor(fraction * int(valid[row].sum()) + 0.5)
        assert int(hidden[row].sum()) <= count
        runs = runs_of(hidden[row])
        assert all(length <= 2 for _, length in runs) and sum(length == 2 for _, length in runs) <= count // 4
        visible = valid[row] & ~hidden[row]
        for start, length in runs:
            assert start >= 1 and start + length < valid.shape[1] and visible[start - 1] and visible[start + length]


def test_projective_mask_at_every_fraction():
    """Every constraint at every fraction; rows of valid tokens hide exactly round(f·V) up to 0.4 and on average
    at least 90 % of it above, where random placement jams; same draws at every fraction."""
    fragmented = torch.ones(6, 512, dtype=torch.bool)
    fragmented[1, 100:140] = False
    fragmented[2, :] = torch.arange(512) % 7 != 0
    fragmented[3, 300:] = False
    fragmented[4, ::3] = False
    fragmented[5, 400:] = False
    for tokens in (16, 32, 64, 512, None):
        valid = objective_validity(fragmented if tokens is None else torch.ones(32, tokens, dtype=torch.bool))
        default = torch.Generator().manual_seed(5)
        point_span_mask(valid, default)
        for fraction in FRACTIONS:
            generator = torch.Generator().manual_seed(5)
            hidden = point_span_mask(valid, generator, fraction=fraction)
            assert torch.equal(generator.get_state(), default.get_state())
            assert_projective_constraints(valid, hidden, fraction)
            if tokens is not None:
                count = math.floor(fraction * tokens + 0.5)
                if fraction <= 0.4:
                    assert bool((hidden.sum(1) == count).all())
                else:
                    assert float(hidden.sum(1).float().mean()) >= 0.9 * count


@pytest.mark.parametrize("fraction", [0.10, 0.40])
def test_fraction_reaches_every_step(fraction, views):
    """``training_step(mask_fraction=f)`` hides f of the units: Frequency on 8 channels (capped at 1/4),
    Relation at 2 s (K = 7), Projective on 64 tokens."""
    expected = {"frequency": min(fraction, 0.25), "relation": sum(chart_unit_counts(7, fraction)) / 28}
    for view, samples, key in (("frequency", 1024, "mask_fraction"), ("relation", 512, "mask_fraction_2s"),
                               ("projective", 1024, "mask_fraction")):
        x, xyz = field_signal(NAMES, samples, 0)
        torch.manual_seed(3)
        terms = training_step(view, seeded(view, views).train(), x, xyz, 0, update=2, mask=MASKS[view],
                              mask_generator=torch.Generator().manual_seed(1), mask_fraction=fraction,
                              scale_generator=torch.Generator().manual_seed(2))
        assert float(terms[key]) == pytest.approx(expected.get(view, fraction), abs=1e-6 if view in expected else 0.02)


# ---------------------------------------------------------------- hidden values reach nothing

def states_of(model, run):
    """Every forward output and every module output (encoder states) of ``run()``, in call order."""
    seen = []

    def hook(module, args, output):
        for value in (output if isinstance(output, (tuple, list)) else (output,)):
            if torch.is_tensor(value):
                seen.append(value.detach().clone())

    handles = [module.register_forward_hook(hook) for module in model.modules() if module is not model]
    try:
        torch.manual_seed(3)
        output = run()
    finally:
        for handle in handles:
            handle.remove()
    return output, seen


def assert_same(first, second, skip):
    output, states = first
    other, other_states = second
    assert len(states) == len(other_states) > 10
    assert all(torch.equal(a, b) for a, b in zip(states, other_states))
    for key, value in output.items():
        if key not in skip and torch.is_tensor(value):
            assert torch.equal(value, other[key]), key
    assert any(not torch.equal(output[key], other[key]) for key in skip)  # the perturbation did happen


@pytest.mark.parametrize("fraction", [0.10, 0.25, 0.40])
@pytest.mark.parametrize("atom", [1024, 256])
def test_frequency_hidden_values_reach_nothing(atom, fraction, views, monkeypatch):
    """Hidden (channel, group) powers changed in every atom: outputs and all module outputs bitwise unchanged
    (32 s input: 8 atoms of 4 s through the temporal convolution and the atom pairing, or 32 of 1 s)."""
    model = seeded("frequency", views).train()
    x, xyz = field_signal(NAMES, 8192, 0, batch=1)
    hidden = channel_group_mask(1, 8, torch.Generator().manual_seed(0), fraction=fraction)
    power = type(model).power

    def perturbed(self, waveform, atom_samples, units=hidden):
        values, spectrum = power(self, waveform, atom_samples)
        noise = 5 * torch.randn(values.shape, generator=torch.Generator().manual_seed(1))
        return torch.where(units[..., None, None], values + noise, values), spectrum

    def run():
        return model(x, xyz, atom_samples=atom, hidden_units=hidden)

    first = states_of(model, run)
    monkeypatch.setattr(type(model), "power", perturbed)
    assert_same(first, states_of(model, run), skip={"target"})
    # The same change at visible units does reach the encoder.
    monkeypatch.setattr(type(model), "power", lambda self, w, a: perturbed(self, w, a, ~hidden))
    assert not torch.equal(first[0]["hidden"], states_of(model, run)[0]["hidden"])


@pytest.mark.parametrize("fraction", [0.10, 0.25, 0.40])
@pytest.mark.parametrize("names,samples,support", [(NAMES, 512, 2), (NAMES, 256, 1),
                                                   (NAMES + ["Fz", "Cz", "Pz", "Oz", "F3", "F4", "T7", "T8"],
                                                    1024, 4)])
def test_relation_hidden_coordinates_reach_nothing(names, samples, support, fraction, views, monkeypatch):
    """Hidden chart coordinates changed where the mask applies (the standardised chart): outputs and all
    module outputs bitwise unchanged at K = 7 (2 s), 3 (1 s) and 14 (4 s, 16 channels, fitted table)."""
    import opview.models.relation as relation

    model = seeded("relation", views).train()
    x, xyz = field_signal(names, samples, 1)
    if len(names) > 8:
        model.add_table(fit_table(model, field_signal(names, samples, 2, batch=8)[0], xyz, support))
    chart_of = relation.shape_and_scale

    def run():
        return model(x, xyz, support_seconds=support, mask_generator=torch.Generator().manual_seed(4),
                     mask_fraction=fraction)

    first = states_of(model, run)
    hidden = first[0]["hidden_units"]
    assert first[0]["actual_anchors"] == {1: 3, 2: 7, 4: 14}[support] and bool(hidden.any())

    def perturbed(csd, valid, units=hidden):
        chart, scale = chart_of(csd, valid)
        noise = 5 * torch.randn(chart.shape, generator=torch.Generator().manual_seed(1))
        return torch.where(units[:, None], chart + noise, chart), scale

    monkeypatch.setattr(relation, "shape_and_scale", perturbed)
    assert_same(first, states_of(model, run), skip={"shape_target"})
    monkeypatch.setattr(relation, "shape_and_scale", lambda c, v: perturbed(c, v, ~hidden))
    assert not torch.equal(first[0]["representation"], states_of(model, run)[0]["representation"])


@pytest.mark.parametrize("fraction", [0.10, 0.25, 0.40])
def test_projective_hidden_tokens_reach_nothing(fraction, views):
    """Hidden tokens' projector and log RMS changed: outputs and all module outputs bitwise unchanged."""
    model = seeded("projective", views).train()
    x, xyz = field_signal(NAMES, 1024, 2)
    tokens = model.targets(x, xyz)
    valid = objective_validity(tokens.valid)
    hidden = point_span_mask(valid, torch.Generator().manual_seed(0), fraction=fraction)
    generator = torch.Generator().manual_seed(1)
    noise = torch.randn(tokens.projector_vector.shape, generator=generator), torch.randn(valid.shape,
                                                                                        generator=generator)

    def run(where=None):
        projector, log_rms = tokens.projector_vector, tokens.log_chart_rms
        if where is not None:
            projector = torch.where(where[..., None], projector + noise[0], projector)
            log_rms = torch.where(where, log_rms + noise[1], log_rms)
        return lambda: model(projector, log_rms, valid, waveform_uv=x, hidden_tokens=hidden)

    first = states_of(model, run())
    assert_same(first, states_of(model, run(hidden)), skip={"target", "topography_target"})
    assert not torch.equal(first[0]["prediction"], states_of(model, run(valid & ~hidden))[0]["prediction"])


# ---------------------------------------------------------------- tiny runs with the mask on

TINY = {"frequency": {"dim": 16, "heads": 4, "depth": 2, "max_drop_path": 0.0},
        "relation": {"dim": 16, "heads": 2, "max_anchors": 14, "max_drop_path": 0.0, "temporal_depth": 1,
                     "temporal_kernel": 3, "readout_seed": 1},
        "projective": {"dim": 16, "heads": 2, "depth": 2, "max_drop_path": 0.0}}


@pytest.mark.parametrize("schedule", [{}, {"mask_fraction": 0.1},
                                      {"mask_fraction": 0.25, "mask_ramp_updates": 4, "mask_start_fraction": 0.05}],
                         ids=["default", "fixed", "ramp"])
@pytest.mark.parametrize("view", sorted(MASKS))
def test_tiny_masked_run_logs_and_resumes(view, schedule, corpus_root, capsys):  # noqa: F811
    """A few CPU updates with the mask on: finite, the scheduled and realized fractions and the other ``mask_*``
    terms logged, resuming reproduces the run bitwise (for the ramp, from update 2 of 4, mid-ramp)."""
    path = corpus_root / "corpora" / "toy_corpus.json"
    corpus = json.loads(path.read_text())
    corpus["weights"][view] = corpus["weights"]["dynamics"]
    path.write_text(json.dumps(corpus))
    torch.set_num_threads(2)
    config = {"view": view, "model": TINY[view], "mask": MASKS[view], **schedule, "corpus": "toy_corpus",
              "support_rule": "default", "steps": 4, "schedule_steps": 4, "warmup": 1,
              "sampler": {"updates_per_epoch": 2, "windows_per_update": 4, "cost_budget": 10 * 8192 * 2,
                          "max_batch": 2},
              "statistics": {"batches": 4, "minimum_windows": 8}, "checkpoint_every": 2, "seed": 0, "lr": 1e-3,
              "weight_decay": 0.05, "gradient_clip": 1.0}
    roots = dict(store_root=corpus_root / "stores", quality_root=corpus_root / "quality", device="cpu", log_every=1)
    model = trainer.train(config, output=corpus_root / view, full_checkpoints=True, **roots)
    lines = [log_fields(line) for line in capsys.readouterr().out.splitlines() if line.startswith("step ")]
    assert len(lines) == 4 and all(math.isfinite(float(fields["loss"])) for fields in lines)
    for step, fields in enumerate(lines, 1):
        scheduled = float(fields["mask_scheduled"])
        assert scheduled == round(scheduled_fraction(config, step), 4)
        realized = [float(v) for k, v in fields.items() if k.startswith("mask_fraction")]
        assert realized and all(abs(value - scheduled) < 0.1 for value in realized)  # K = 3: 1/6 for 0.1
    if "mask_ramp_updates" in schedule:  # 0.05, 0.1167, 0.1833, 0.25: the masks follow the schedule
        assert [fields["mask_scheduled"] for fields in lines] == ["0.0500", "0.1167", "0.1833", "0.2500"]
        realized = [[float(v) for k, v in fields.items() if k.startswith("mask_fraction")] for fields in lines]
        assert max(realized[0]) < min(realized[-1])
    resumed = trainer.train(config, output=corpus_root / f"{view}_resumed", resume=corpus_root / view /
                            "resume_00000002.pt", **roots)
    for (name, a), b in zip(model.state_dict().items(), resumed.state_dict().values()):
        assert torch.equal(a, b), name
