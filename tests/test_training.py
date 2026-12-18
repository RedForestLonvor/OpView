"""Signal-time micro-batch weighting, non-finite gradient skips, release and resume checkpoints, a tiny run."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from opview.data.geometry import standard_1005_unit
from opview.data.quality import scan_store
from opview.data.sampler import MixedUpdateSampler, bucket_weights
from opview.data.store import Recording, Store, write_store
from opview.data.supports import CorpusSpec
from opview.pretrain import train as trainer
from opview.models.build import load
from opview.pretrain.steps import frequency_delivery_weights, window_signal
from opview.pretrain.train import NonFiniteGuard, accumulate, optimizer_update

ROOT = Path(__file__).resolve().parents[1]


class Tiny(nn.Module):
    """Conv + GroupNorm + LayerNorm + linear head: per-sample normalisation only, like the view models."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(1, 4, 5, padding=2)
        self.group = nn.GroupNorm(2, 4)
        self.layer = nn.LayerNorm(4)
        self.head = nn.Linear(4, 1)

    def per_window(self, x: torch.Tensor) -> torch.Tensor:
        """Mean squared one-step prediction error of each window ``[B, C, T] -> [B]``."""
        b, c, t = x.shape
        h = self.group(self.conv(x.reshape(b * c, 1, t))).transpose(1, 2)
        y = self.head(self.layer(torch.tanh(h))).squeeze(-1)
        return (y - x.reshape(b * c, t).roll(1, -1)).square().reshape(b, c * t).mean(-1)


def gradients(model):
    return [p.grad.clone() for p in model.parameters()]


def sources(shapes, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return [scale * torch.randn(count, c, t, generator=generator, dtype=torch.float64)
            for scale, (count, c, t) in zip((1.0, 30.0, 0.2), shapes)]


def signal_of(windows):
    """Signal time of each micro-batch: windows x samples."""
    return [x.shape[0] * x.shape[-1] for x in windows]


def accumulated(model, windows, empty=()):
    """Accumulate one micro-batch per source; sources listed in ``empty`` return constant (no-target) terms."""
    model.zero_grad(set_to_none=True)
    offsets = np.cumsum([0] + [len(x) for x in windows])
    micro_batches = [list(range(lo, hi)) for lo, hi in zip(offsets[:-1], offsets[1:])]

    def terms_of(indices):
        source = int(np.searchsorted(offsets, indices[0], side="right") - 1)
        if source in empty:
            zero = torch.zeros((), dtype=torch.float64)
            return {"loss": zero, "trivial_loss": zero}
        loss = model.per_window(windows[source]).mean()
        return {"loss": loss, "trivial_loss": loss.detach()}

    logged = accumulate(micro_batches, terms_of, list(model.parameters()), signal_of(windows))
    return logged, (gradients(model) if logged is not None else None)


def reference(model, windows):
    """One graph: the signal-time-weighted mean of the micro-batches' mean losses."""
    model.zero_grad(set_to_none=True)
    weights = torch.tensor(signal_of(windows), dtype=torch.float64)
    loss = (torch.stack([model.per_window(x).mean() for x in windows]) * weights).sum() / weights.sum()
    loss.backward()
    return loss.detach(), gradients(model)


def test_micro_batches_weigh_by_signal_time():
    """Sources of different montages, lengths and window counts: the signal-time-weighted mean of micro-batch losses."""
    torch.manual_seed(1)
    model = Tiny().double()
    windows = sources([(3, 4, 64), (5, 2, 128), (2, 6, 32)])
    logged, accumulated_gradients = accumulated(model, windows)
    loss, expected = reference(model, windows)
    for a, b in zip(accumulated_gradients, expected):
        torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-14)
    assert float(logged["loss"]) == pytest.approx(float(loss), rel=1e-6)  # logged in float32
    assert float(logged["trivial_loss"]) == pytest.approx(float(loss), rel=1e-6)
    # Weighting the micro-batches equally gives another gradient.
    model.zero_grad(set_to_none=True)
    torch.stack([model.per_window(x).mean() for x in windows]).mean().backward()
    assert not all(torch.allclose(a, b) for a, b in zip(accumulated_gradients, gradients(model)))


def test_micro_batch_without_target_leaves_the_mean():
    torch.manual_seed(2)
    model = Tiny().double()
    windows = sources([(3, 4, 64), (5, 2, 128), (2, 6, 32)])
    logged, accumulated_gradients = accumulated(model, windows, empty={1})
    loss, expected = reference(model, [windows[0], windows[2]])
    for a, b in zip(accumulated_gradients, expected):
        torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-14)
    assert float(logged["loss"]) == pytest.approx(float(loss), rel=1e-6)
    assert accumulated(model, windows, empty={0, 1, 2}) == (None, None)


@pytest.mark.parametrize("view", ["waveform", "dynamics", "frequency", "relation", "projective"])
def test_objective_shares_follow_configured_shares(view):
    """Over one epoch of the recorded bucket list restricted to the pretraining corpus, each source's share of the
    objective (its micro-batches' accumulated weight) equals its configured share (total variation < 0.01)."""
    fixture = json.loads((ROOT / "tests" / "fixtures" / "sampler_runs.json").read_text())
    config = json.loads((ROOT / "configs" / "pretrain" / f"{view}.json").read_text())
    corpus = json.loads((ROOT / "opview" / "data" / "corpora" / f"{config['corpus']}.json").read_text())
    shares = corpus["weights"][view]
    specs = [CorpusSpec(**spec) for spec in fixture["dynamics_160000"]["specs"]
             if spec["name"].split("::")[0] in shares]
    present = sorted({spec.name.split("::")[0] for spec in specs})
    configured = torch.tensor([shares[source] for source in present], dtype=torch.float64)
    configured /= configured.sum()
    weights = bucket_weights({source: shares[source] for source in present}, specs)
    if view == "frequency":
        weights = frequency_delivery_weights(weights, specs)
    settings = config["sampler"]
    sampler = MixedUpdateSampler(specs, weights, seed=0, updates_per_epoch=settings["updates_per_epoch"],
                                 windows_per_update=settings["windows_per_update"],
                                 cost_budget=settings["cost_budget"], max_batch=settings["max_batch"])
    credit = [window_signal(view, spec.samples) for spec in specs]
    position = [present.index(spec.name.split("::")[0]) for spec in specs]
    marker = torch.zeros(len(present), dtype=torch.float64, requires_grad=True)
    objective = torch.zeros(len(present), dtype=torch.float64)
    for micro_batches in sampler:
        marker.grad = None
        signal = [len(m) * credit[sampler.bucket(m[0])] for m in micro_batches]
        accumulate(micro_batches, lambda m: {"loss": marker[position[sampler.bucket(m[0])]],
                                             "trivial_loss": marker.detach()[0]}, [marker], signal)
        objective += marker.grad
    assert float(objective.sum()) == pytest.approx(len(sampler))
    assert 0.5 * float((objective / objective.sum() - configured).abs().sum()) < 0.01


def test_non_finite_gradient_skips_the_update():
    model = nn.Linear(3, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    guard = NonFiniteGuard()
    before = [p.detach().clone() for p in model.parameters()]
    model(torch.full((2, 3), float("nan"))).sum().backward()
    norm, applied = optimizer_update(list(model.parameters()), optimizer, scheduler, 1.0, guard, step=1)
    assert not applied and not np.isfinite(norm) and scheduler.last_epoch == 0
    assert all(p.grad is None for p in model.parameters())
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))
    assert (guard.consecutive, guard.total) == (1, 1)
    model(torch.ones(2, 3)).sum().backward()
    norm, applied = optimizer_update(list(model.parameters()), optimizer, scheduler, 1.0, guard, step=2)
    assert applied and scheduler.last_epoch == 1 and (guard.consecutive, guard.total) == (0, 1)
    for step in range(19):
        guard.record(True, step)
    with pytest.raises(RuntimeError, match="20 consecutive"):
        guard.record(True, 99)
    guard = NonFiniteGuard()
    with pytest.raises(RuntimeError, match="200 total"):
        for step in range(400):
            guard.record(step % 2 == 0, step)


NAMES = ["FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2"]


@pytest.fixture()
def corpus_root(tmp_path, monkeypatch):
    """Two toy stores (one 8-channel), pretrain subjects 1/3 and dev subject 2; corpus files under tmp."""
    def render(recording, start, span):
        rng = np.random.default_rng([int(recording.recording_id[1:]), start])
        return (20.0 * rng.standard_normal((channels, span))).astype(np.float32)

    corpus = {"stores": [], "banks": [], "weights": {"dynamics": {"toy": 0.7, "small": 0.3}}}
    (tmp_path / "corpora" / "splits").mkdir(parents=True)
    for name, channels, lengths in (("toy", 10, {"r0": 40, "r1": 32, "r2": 20}), ("small", 8, {"r3": 12, "r4": 8})):
        names = NAMES[:channels]
        recordings = [Recording(r, "2" if r == "r2" else ("3" if r == "r3" else "1"), "s", "1", 256.0, s * 256,
                                "average", r) for r, s in lengths.items()]
        write_store(tmp_path / "stores" / name, dataset_id=name, recordings=recordings, channel_names=names,
                    channel_coordinates=standard_1005_unit(names), coordinate_frame="head",
                    coordinate_units="unit_sphere", coordinate_source="standard_1005", grain_seconds=4,
                    preprocessing_contract_id="test", render=render)
        scan_store(Store(tmp_path / "stores" / name), {"interpolate": True, "car": False,
                                                       "derivation": "common_monopolar"},
                   tmp_path / "quality", gross_uv=5000.0, flat_ptp_uv=0.01, max_bad_fraction=0.1)
        (tmp_path / "corpora" / "splits" / f"{name}.json").write_text(
            json.dumps({"pretrain": ["1", "3"], "dev": ["2"], "test": []}))
        corpus["stores"].append({"dataset_id": name, "store": name, "split": f"{name}.json"})
    (tmp_path / "corpora" / "toy_corpus.json").write_text(json.dumps(corpus))
    monkeypatch.setattr(trainer, "CORPORA", tmp_path / "corpora")
    return tmp_path


CONFIG = {"view": "dynamics", "model": {"dim": 16, "heads": 2, "depth": 2, "max_drop_path": 0.0},
          "corpus": "toy_corpus", "support_rule": "default", "steps": 8, "schedule_steps": 8, "warmup": 1,
          "sampler": {"updates_per_epoch": 2, "windows_per_update": 6, "cost_budget": 10 * 8192 * 2, "max_batch": 2},
          "statistics": {"batches": 4, "minimum_windows": 32}, "checkpoint_every": 6, "seed": 0, "lr": 1e-3,
          "weight_decay": 0.05, "gradient_clip": 1.0}


def test_tiny_dynamics_run_and_resume(corpus_root, monkeypatch):
    torch.set_num_threads(2)
    roots = dict(store_root=corpus_root / "stores", quality_root=corpus_root / "quality", device="cpu", log_every=1)
    run = corpus_root / "run"
    written = []
    save_resume = trainer._save_resume

    def recording(path, state):  # the files present right after each resume file is complete
        save_resume(path, state)
        written.append(sorted(p.name for p in run.glob("resume_*")))

    monkeypatch.setattr(trainer, "_save_resume", recording)
    model = trainer.train(CONFIG, output=run, full_checkpoints=True, **roots)
    # A resume file at every epoch boundary; the previous non-checkpoint one goes only once the next is written.
    assert written == [["resume_00000002.pt"], ["resume_00000002.pt", "resume_00000004.pt"],
                       ["resume_00000004.pt", "resume_00000006.pt"], ["resume_00000006.pt", "resume_00000008.pt"]]
    assert sorted(p.name for p in run.iterdir()) == ["resume_00000006.pt", "resume_00000008.pt",
                                                     "step_00000006.pt", "step_00000008.pt"]
    # Release checkpoints stay loadable with weights_only=True.
    payload = torch.load(run / "step_00000008.pt", weights_only=True)
    assert sorted(payload) == ["global_step", "model", "resolved_config", "target_statistics", "view"]
    view, loaded, _ = load(run / "step_00000008.pt")
    assert view == "dynamics" and payload["global_step"] == 8
    assert all(torch.equal(a, b) for a, b in zip(loaded.state_dict().values(), model.state_dict().values()))
    # Every training bucket (including the 1-window ones) entered the per-bucket statistics.
    numbers = [row["corpus_number"] for row in payload["target_statistics"]["per_corpus"]]
    assert len(numbers) == len(set(numbers)) >= 3
    # Resuming at update 6 reproduces update 8 bitwise (on CPU).
    resumed = trainer.train(CONFIG, output=corpus_root / "resumed", resume=run / "resume_00000006.pt", **roots)
    for (name, a), b in zip(model.state_dict().items(), resumed.state_dict().values()):
        assert torch.equal(a, b), name
    second = torch.load(corpus_root / "resumed" / "step_00000008.pt", weights_only=True)["model"]
    assert all(torch.equal(second[k], payload["model"][k]) for k in payload["model"])
