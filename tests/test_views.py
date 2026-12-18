"""Waveform, Frequency, Relation, and Projective encoders; token blocks through the count sketch.

``views.pt`` holds golden reference outputs for seed-0 random parameters and reference training
statistics; inputs are 1/64 µV integers.
Training steps verify ``training_step`` against golden reference fixtures
(tower loss + slot auxiliary); Relation includes an hmc-sleep batch read through its signed measurement.
"""
from pathlib import Path

import numpy as np
import pytest
import torch

from opview.features import count_sketch as cs
from opview.features.export import encode
from opview.models.build import random_init
from opview.pretrain.steps import training_step

ROOT = Path(__file__).resolve().parents[1]
VIEWS = ("waveform", "frequency", "relation", "projective")
# Frequency: reference fixture includes zero phase columns; summation order differs slightly.
GRADIENT_TOLERANCE = {"waveform": 1e-5, "frequency": 1e-4, "relation": 1e-5, "projective": 1e-5}


@pytest.fixture(scope="module")
def fixture():
    return torch.load(ROOT / "tests" / "fixtures" / "views.pt", weights_only=False)


def seeded_model(view, record):
    model = random_init(view, record["config"], 0)
    model.install_statistics(record["statistics"])
    return model


def assert_close(actual: torch.Tensor, expected: dict, tolerance: float = 1e-5) -> None:
    """Compare against a fixture entry (full tensor, or a fixed-stride sample of it)."""
    if "full" in expected:
        reference = expected["full"]
    else:
        actual, reference = actual.flatten()[::expected["stride"]], expected["sample"]
    assert actual.shape == reference.shape
    if reference.dtype == torch.bool:
        assert torch.equal(actual, reference)
        return
    rms = reference.double().square().mean().sqrt().item()
    assert (actual.double() - reference.double()).abs().max().item() <= tolerance * max(rms, 1e-12)


@pytest.mark.parametrize("view", VIEWS)
def test_export_matches_reference(view, fixture):
    record = fixture[view]
    model = seeded_model(view, record).eval().requires_grad_(False)
    for case in record["export"].values():
        with torch.no_grad():
            out = encode(view, model, case["x"].float() / 64, case["xyz"], **case["options"])
        for key, expected in case["outputs"].items():
            assert_close(out[key], expected)


@pytest.mark.parametrize("view", VIEWS)
def test_training_step_matches_reference(view, fixture):
    record = fixture[view]
    for case in record["train"].values():
        model = seeded_model(view, record).train()
        x = case["x"].float() / 64
        mask = torch.Generator()
        mask.set_state(case["mask_state"])
        if view == "waveform":
            from opview.models.waveform import granular_mask
            again = torch.Generator()
            again.set_state(case["mask_state"])
            assert torch.equal(granular_mask(x.shape[0], x.shape[1], x.shape[2] // 256, again, x.device), case["mask"])
        torch.manual_seed(7)
        terms = training_step(view, model, x, case["xyz"], case["bucket"], update=case["update"], mask_generator=mask,
                              scale_generator=torch.Generator().manual_seed(case["scale_seed"]))
        terms["loss"].backward()
        for key, expected in case["terms"].items():
            assert float(terms[key].detach()) == pytest.approx(float(expected), rel=1e-5), key
        grads = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
        assert set(grads) == set(case["grad_norms"])
        # Near-zero gradients (cancelling contributions) are compared on the scale of the largest one.
        floor = 1e-6 * max(case["grad_norms"].values())
        for name, norm in case["grad_norms"].items():
            assert abs(grads[name].double().norm().item() - norm) <= GRADIENT_TOLERANCE[view] * max(norm, floor), name


def sketch(view, model, x, xyz, options):
    """Every token block of one export through the count sketch at k = 64 (zero centre, unit scale)."""
    with torch.no_grad():
        out = encode(view, model, x, xyz, **options)
    parts = []
    for name, block in out["tokens"].items():
        index = block.index.numpy()
        coords = index if block.xyz is None else np.concatenate((cs.quantise_xyz(block.xyz.numpy()), index), 1)
        width = block.states.shape[-1]
        calibration = cs.Calibration(mu=np.zeros(width), scale=1.0)
        parts.append(cs.project_tokens(block.states.numpy(), coords, block.valid.numpy(), seed=0,
                                       block=f"{view}.{name}", k=64, calibration=calibration))
    return out, np.concatenate(parts, 1)


SKETCH_CASES = {"waveform": (8, 1024, {}), "dynamics": (8, 512, {}), "frequency": (8, 1024, {"atom_samples": 256}),
                "relation": (8, 1024, {"support_seconds": 2}), "projective": (10, 512, {})}


@pytest.mark.parametrize("view", sorted(SKETCH_CASES))
def test_token_blocks_sketch_independent_of_channel_order(view, fixture):
    import json

    from opview.data.geometry import standard_1005_085
    channels, samples, options = SKETCH_CASES[view]
    if view in fixture:
        model = seeded_model(view, fixture[view])
    else:
        model = random_init(view, json.loads((ROOT / "configs" / "pretrain" / f"{view}.json").read_text()), 0)
    model.eval().requires_grad_(False)
    names = ["Fp1", "Fp2", "C3", "C4", "P3", "P4", "O1", "O2", "Fz", "Pz"][:channels]
    xyz = torch.as_tensor(standard_1005_085(names), dtype=torch.float32)
    generator = torch.Generator().manual_seed(11)
    # A spatially smooth field (valid projective tokens) over sensor noise.
    field = (xyz / xyz.norm(dim=1, keepdim=True)) @ torch.randn(3, 2, generator=generator)
    x = 20 * torch.einsum("cs,bst->bct", field, torch.randn(2, 2, samples, generator=generator)) \
        + 2 * torch.randn(2, channels, samples, generator=generator)
    out, first = sketch(view, model, x, xyz, options)
    if view in ("waveform", "dynamics"):
        block = "waveform_macro" if view == "waveform" else "dynamics"
        dense = out["dense"]
        axes = {"n_seconds": dense.shape[2]} if view == "waveform" else {"n_patches": dense.shape[2]}
        expected = cs.token_coordinates(block, cs.quantise_xyz(xyz.numpy()), **axes)
        token = out["tokens"]["macro" if view == "waveform" else "dense"]
        assert np.array_equal(np.concatenate((cs.quantise_xyz(token.xyz.numpy()), token.index.numpy()), 1), expected)
    order = torch.randperm(channels, generator=generator)
    _, second = sketch(view, model, x[:, order], xyz[order], options)
    assert all(bool(block.valid.all()) for block in out["tokens"].values())
    assert first.shape == (2, 64 * len(out["tokens"])) and np.isfinite(first).all()
    assert np.abs(first - second).max() <= 1e-4 * np.abs(first).max()
