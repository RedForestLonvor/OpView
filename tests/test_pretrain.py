"""LR schedule and single-step regression tests for all five view objectives."""
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from opview.models.build import random_init
from opview.pretrain.steps import training_step
from opview.pretrain.train import learning_rate_factor

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "pretrain_steps.pt"


@pytest.mark.parametrize("warmup,total", [(4000, 40000), (4000, 80000), (8000, 160000)])
def test_learning_rate_factor(warmup, total):
    assert learning_rate_factor(0, warmup=warmup, total=total) == 1 / warmup
    assert learning_rate_factor(warmup - 1, warmup=warmup, total=total) == 1.0
    assert learning_rate_factor(warmup, warmup=warmup, total=total) == 1.0
    middle = (warmup + total) // 2
    assert learning_rate_factor(middle, warmup=warmup, total=total) == pytest.approx(0.5, abs=1e-12)
    assert learning_rate_factor(total, warmup=warmup, total=total) == 0.0
    assert learning_rate_factor(total + 5, warmup=warmup, total=total) == 0.0
    # D40k stops at step 40000 of an 80000-step cosine
    if total == 80000:
        expected = 0.5 * (1 + math.cos(math.pi * 36000 / 76000))
        assert learning_rate_factor(40000, warmup=warmup, total=total) == expected


def test_learning_rate_cooldown():
    """A cooldown continues the half-cosine at its start and falls linearly to zero at its end."""
    warmup, total, cooldown = 1500, 150_000, (70_000, 75_000)
    before = learning_rate_factor(69_999, warmup=warmup, total=total, cooldown=cooldown)
    assert before == learning_rate_factor(69_999, warmup=warmup, total=total)
    start = learning_rate_factor(70_000, warmup=warmup, total=total)
    assert learning_rate_factor(70_000, warmup=warmup, total=total, cooldown=cooldown) == start
    assert learning_rate_factor(72_500, warmup=warmup, total=total, cooldown=cooldown) == pytest.approx(start / 2)
    assert learning_rate_factor(75_000, warmup=warmup, total=total, cooldown=cooldown) == 0.0


@pytest.fixture(scope="module")
def golden():
    return torch.load(FIXTURE, weights_only=False)


def test_dynamics_step_matches_original(golden):
    """One step of the seed-0 Dynamics model against golden loss, trivial loss, gradient norm, and RNG states."""
    record = torch.load(ROOT / "tests" / "fixtures" / "dynamics.pt", weights_only=False)
    model = random_init("dynamics", record["config"], record["seed"])
    model.install_statistics(record["statistics"])
    state = {k: v.clone() for k, v in model.state_dict().items()}
    for case in golden["dynamics"]:
        model.load_state_dict(state, strict=True)
        model.train()
        model.zero_grad(set_to_none=True)
        torch.manual_seed(case["torch_seed"])
        mask = torch.Generator().manual_seed(case["mask_seed"])
        scale = torch.Generator().manual_seed(case["scale_seed"])
        terms = training_step("dynamics", model, case["x"], case["xyz"], case["bucket"], update=case.get("update", 1),
                              mask_generator=mask, scale_generator=scale)
        terms["loss"].backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        assert float(terms["loss"].detach()) == pytest.approx(case["loss"], rel=1e-5), case["name"]
        assert float(terms["trivial_loss"]) == pytest.approx(case["trivial_loss"], rel=1e-5), case["name"]
        assert float(norm) == pytest.approx(case["gradient_norm"], rel=1e-4), case["name"]
        assert torch.equal(mask.get_state(), case["mask_state"]), case["name"]
        assert torch.equal(torch.get_rng_state(), case["torch_state"]), case["name"]


@pytest.mark.parametrize("view,samples,update", [("waveform", 1024, 4), ("frequency", 2048, 2), ("relation", 2048, 1),
                                                 ("projective", 1024, 1)])
def test_training_step_is_reproducible(view, samples, update):
    """Single training steps for Waveform, Frequency, Relation, and Projective: finite, seeded, deterministic."""
    from opview.data.geometry import standard_1005_085

    record = torch.load(ROOT / "tests" / "fixtures" / "views.pt", weights_only=False)[view]
    xyz = torch.as_tensor(standard_1005_085(["Fp1", "Fp2", "C3", "C4", "P3", "P4", "O1", "O2"]), dtype=torch.float32)
    generator = torch.Generator().manual_seed(5)
    field = (xyz / xyz.norm(dim=1, keepdim=True)) @ torch.randn(3, 2, generator=generator)
    x = 20 * torch.einsum("cs,bst->bct", field, torch.randn(2, 2, samples, generator=generator)) \
        + 2 * torch.randn(2, 8, samples, generator=generator)
    runs = []
    for _ in range(2):
        model = random_init(view, record["config"], 0)
        model.install_statistics(record["statistics"])
        model.train()
        torch.manual_seed(3)
        mask, scale = torch.Generator().manual_seed(1), torch.Generator().manual_seed(2)
        terms = training_step(view, model, x, xyz, 0, update=update, mask_generator=mask, scale_generator=scale)
        terms["loss"].backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        runs.append((float(terms["loss"].detach()), float(terms["trivial_loss"]), float(norm), mask.get_state(),
                     scale.get_state()))
    assert all(math.isfinite(value) and value > 0 for value in runs[0][:3])
    assert runs[0][:3] == runs[1][:3]
    assert torch.equal(runs[0][3], runs[1][3]) and torch.equal(runs[0][4], runs[1][4])


def test_relation_measurements_find_signed_buckets():
    """hmc-sleep buckets get their signed measurement; point montages none; CAR'd derivations are refused."""
    from types import SimpleNamespace

    from opview.data.supports import RecordLocalSupports
    from opview.models.relation import signed_measurement
    from opview.pretrain.statistics import relation_measurements

    def bucket(dataset_id, names, car=False):
        store = SimpleNamespace(dataset_id=dataset_id, channel_names=tuple(names), grain_seconds=1.0,
                                channel_count=len(names), grain_samples=256)
        quality = SimpleNamespace(report={"policy": {"car": car, "interpolate": False}})
        return RecordLocalSupports(store, 4.0, np.zeros(1, dtype=np.int64), 1.0, quality)

    hmc = ("O2", "C3", "C4", "F4")
    corpus = SimpleNamespace(indices=[bucket("lee2019-mi", ("C3", "C4", "CZ")), bucket("hmc-sleep", hmc)])
    found = relation_measurements(SimpleNamespace(corpus=corpus))
    assert list(found) == [1] and found[1] == signed_measurement("hmc-sleep", hmc)
    assert found[1]["signed_pairs"][0] == ["O2", "M1"]
    with pytest.raises(ValueError):
        relation_measurements(SimpleNamespace(corpus=SimpleNamespace(indices=[bucket("hmc-sleep", hmc, car=True)])))


@pytest.mark.parametrize("view", ["projective", "relation"])
def test_empty_micro_batch_is_skipped(view):
    """A micro-batch without any valid target gives constant zero terms; accumulate leaves it out of the mean."""
    from opview.data.geometry import standard_1005_085
    from opview.pretrain.train import accumulate

    record = torch.load(ROOT / "tests" / "fixtures" / "views.pt", weights_only=False)[view]
    model = random_init(view, record["config"], 0)
    model.install_statistics(record["statistics"])
    model.train()
    xyz = torch.as_tensor(standard_1005_085(["Fp1", "Fp2", "C3", "C4", "P3", "P4", "O1", "O2"]), dtype=torch.float32)
    generator = torch.Generator().manual_seed(5)
    field = (xyz / xyz.norm(dim=1, keepdim=True)) @ torch.randn(3, 2, generator=generator)
    valid_batch = 20 * torch.einsum("cs,bst->bct", field, torch.randn(2, 2, 1024, generator=generator)) \
        + 2 * torch.randn(2, 8, 1024, generator=generator)
    batches = {0: valid_batch, 1: torch.zeros(1, 8, 1024)}  # silence: below every validity floor

    def terms_of(indices):
        torch.manual_seed(3)
        return training_step(view, model, batches[indices[0]], xyz, 0, update=1,
                             mask_generator=torch.Generator().manual_seed(1),
                             scale_generator=torch.Generator().manual_seed(2))

    empty = terms_of([1])
    assert not empty["loss"].requires_grad and float(empty["loss"]) == 0.0 and float(empty["trivial_loss"]) == 0.0
    model.zero_grad(set_to_none=True)
    terms_of([0, 0])["loss"].backward()
    alone = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    logged = accumulate([[0, 0], [1]], terms_of, list(model.parameters()), [2 * 1024, 1024])
    mixed = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
    assert set(mixed) == set(alone)
    # The empty micro-batch leaves the mean: the same gradient (up to the rounding of scaling by 2/3, then 3/2).
    worst = max(((mixed[n] - alone[n]).abs().max() / alone[n].abs().max().clamp_min(1e-30)).item()
                for n in alone)
    assert worst <= 1e-4
    assert math.isfinite(float(logged["loss"])) and float(logged["loss"]) > 0
