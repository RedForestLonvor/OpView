"""Dynamics encoder regression tests, model construction, and checkpoint loading.

``dynamics.pt`` holds golden reference outputs for the seed-0 Dynamics model with
synthetic target statistics; the tests
rebuild that model from the seed.
"""
import json
from pathlib import Path

import pytest
import torch

from opview.features.export import encode, native_flat
from opview.models.build import MODELS, build_model, load, random_init

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
CONFIGS = ROOT / "configs" / "pretrain"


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


@pytest.fixture(scope="module")
def dynamics():
    return torch.load(FIXTURES / "dynamics.pt", weights_only=False)


def seeded_dynamics(record):
    model = random_init("dynamics", record["config"], record["seed"])
    model.install_statistics(record["statistics"])
    return model


@pytest.mark.parametrize("view", sorted(MODELS))
def test_released_format_loads_strictly(view, tmp_path):
    """``load`` reads ``{view, resolved_config, target_statistics, model, global_step}`` into a frozen model."""
    config = json.loads((CONFIGS / f"{view}.json").read_text())
    if view == "dynamics":
        statistics = torch.load(FIXTURES / "dynamics.pt", weights_only=False)["statistics"]
    else:
        statistics = torch.load(FIXTURES / "views.pt", weights_only=False)[view]["statistics"]
    model = random_init(view, config, 1)
    model.install_statistics(statistics)
    path = tmp_path / f"{view}.pt"
    torch.save(dict(view=view, resolved_config=config, target_statistics=statistics, model=model.state_dict(),
                    global_step=0), path)
    loaded_view, loaded, loaded_config = load(path)
    assert loaded_view == view and loaded_config == config and not loaded.training
    assert not any(p.requires_grad for p in loaded.parameters())
    assert list(loaded.state_dict()) == list(build_model(view, config).state_dict())
    assert all(torch.equal(loaded.state_dict()[k], v) for k, v in model.state_dict().items())


def test_dynamics_export_matches_original(dynamics):
    model = seeded_dynamics(dynamics).eval().requires_grad_(False)
    for case in dynamics["export"].values():
        with torch.no_grad():
            out = encode("dynamics", model, case["x"].float() / 64, case["xyz"], **case["options"])
        for key, expected in case["outputs"].items():
            assert_close(out[key], expected)


def test_dynamics_training_step_matches_original(dynamics):
    for case in dynamics["train"].values():
        model = seeded_dynamics(dynamics).train()
        torch.manual_seed(case["global_seed"])
        output = model(case["x"].float() / 64, case["xyz"], corpus_index=case["corpus"])
        terms = model.loss(output)
        terms["loss"].backward()
        for key in ("loss", "trivial_loss", "slot_loss", "retention_loss"):
            assert_close(terms[key].detach(), {"full": case[key]})
        grads = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
        assert set(grads) == set(case["grad_norms"])
        floor = 1e-6 * max(case["grad_norms"].values())
        for name, norm in case["grad_norms"].items():
            assert abs(grads[name].double().norm().item() - norm) <= 1e-5 * max(norm, floor), name


def test_dynamics_export_ignores_target_scales(dynamics):
    case = dynamics["export"]["c8_t144_xyz"]
    model = seeded_dynamics(dynamics).eval().requires_grad_(False)
    x = case["x"].float() / 64
    with torch.no_grad():
        before = encode("dynamics", model, x, case["xyz"])
        model.target_scale.mul_(5.0)
        for name in model.corpus_target_scales.values():
            getattr(model, name).mul_(5.0)
        after = encode("dynamics", model, x, case["xyz"])
    assert torch.equal(before["dense"], after["dense"])


def test_dynamics_statistics_are_copied():
    """Writing to the installed scales leaves the caller's statistics (here the module's fixture) unchanged."""
    record = torch.load(FIXTURES / "dynamics.pt", weights_only=False)
    rows = record["statistics"]["per_corpus"]
    before = [row["scale"].clone() for row in rows]
    model = seeded_dynamics(record)
    for name in model.corpus_target_scales.values():
        getattr(model, name).mul_(5.0)
    assert len(rows) == 2 and all(torch.equal(row["scale"], b) for row, b in zip(rows, before))


def test_dynamics_native_width(dynamics):
    model = seeded_dynamics(dynamics).eval().requires_grad_(False)
    with torch.no_grad():
        out = encode("dynamics", model, torch.randn(1, 4, 512) * 10, None)
    assert native_flat(out).shape == (1, 4 * 32 * 192)


@pytest.mark.parametrize("view", sorted(MODELS))
def test_random_init_is_seed_driven(view):
    config = json.loads((CONFIGS / f"{view}.json").read_text())
    state = torch.get_rng_state()
    first, second, other = (random_init(view, config, seed) for seed in (3, 3, 4))
    assert torch.equal(torch.get_rng_state(), state)
    assert all(torch.equal(p, q) for p, q in zip(first.parameters(), second.parameters()))
    assert any(not torch.equal(p, q) for p, q in zip(first.parameters(), other.parameters()))


def test_bf16_autocast_reads_float32_coordinates_and_frequencies():
    """Under bf16 autocast (CPU here, CUDA in training) the electrode embedding, the spatial bias and the
    Frequency bin embedding run in float32 on unrounded coordinates and bin frequencies."""
    from opview.data.geometry import standard_1005_085
    from opview.models.blocks import CoordinateRelativeBias, ElectrodeCoordinateEmbedding
    from opview.models.frequency import FrequencyEmbedding

    xyz = torch.as_tensor(standard_1005_085(["Fp1", "Fz", "C3", "Cz", "C4", "P3", "Pz", "O2"]))
    assert (xyz.bfloat16().float() - xyz).abs().max() > 1e-4  # what bf16 would have done
    x = torch.randn(1, 8, 1024, generator=torch.Generator().manual_seed(0))
    seen = []

    def record(module, args, output):
        seen.append((type(module).__name__, args[0], output.dtype))

    for view in ("dynamics", "frequency"):
        model = random_init(view, json.loads((CONFIGS / f"{view}.json").read_text()), 0).eval()
        for module in model.modules():
            if isinstance(module, (ElectrodeCoordinateEmbedding, CoordinateRelativeBias, FrequencyEmbedding)):
                module.register_forward_hook(record)
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            model.encode(x, xyz)
    kinds = {name for name, _, _ in seen}
    assert kinds == {"ElectrodeCoordinateEmbedding", "CoordinateRelativeBias", "FrequencyEmbedding"}
    for name, value, dtype in seen:
        assert value.dtype == torch.float32 and dtype == torch.float32, name
        if name == "FrequencyEmbedding":
            assert 64.25 in value.flatten().tolist()  # bf16 would give 64.0 or 64.5
        else:
            assert torch.equal(value, xyz), name
