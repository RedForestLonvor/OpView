"""Pretraining loop: seeded construction, train-only target statistics, mixed-source updates, AdamW.

The data are opened first; then the global RNGs are seeded with ``seed`` and the model is drawn
by ``random_init`` from its own RNG seeded with ``seed``, so the initialisation depends only on
the seed. The target statistics are fitted on the training split. Each update averages the
gradients of several single-bucket micro-batches (32 windows from many sources), weighted by
their signal time, under bf16 autocast on CUDA, then takes one AdamW step with linear warm-up and
cosine decay; an update with a non-finite gradient norm is skipped.
"""
from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch

from opview.data.sampler import MixedUpdateSampler, SupportBatcher, bucket_weights
from opview.data.supports import open_corpus
from opview.pretrain import statistics, steps

CORPORA = Path(__file__).resolve().parents[1] / "data" / "corpora"
SCALE_SEED_OFFSET = 90_007


def learning_rate_factor(step: int, *, warmup: int, total: int, cooldown: tuple[int, int] | None = None) -> float:
    """Linear warm-up over ``warmup`` steps, then half-cosine to zero at ``total``. With ``cooldown`` = (start, end),
    from ``start`` on the factor falls linearly from its half-cosine value at ``start`` to zero at ``end``."""
    if cooldown is not None and step >= cooldown[0]:
        start, end = cooldown
        return learning_rate_factor(start, warmup=warmup, total=total) * max(0.0, (end - step) / (end - start))
    if warmup > 0 and step < warmup:
        return float(step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _rng_state(mask_generator: torch.Generator, scale_generator: torch.Generator) -> dict:
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                mask=mask_generator.get_state(), scale=scale_generator.get_state())


def _restore_rng(state: dict, mask_generator: torch.Generator, scale_generator: torch.Generator) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])
    mask_generator.set_state(state["mask"])
    scale_generator.set_state(state["scale"])


def view_corpus(config: dict) -> tuple[dict, dict[str, float]]:
    """The stores and banks of ``config['corpus']`` that the view reads, and the view's per-source shares
    (a control reads those of the view it controls, ``steps.data_view``)."""
    corpus = json.loads((CORPORA / f"{config['corpus']}.json").read_text())
    shares = dict(corpus["weights"][steps.data_view(config["view"])])
    selected = {"stores": [row for row in corpus["stores"] if row["dataset_id"] in shares],
                "banks": [row for row in corpus.get("banks", []) if row["dataset_id"] in shares]}
    return selected, shares


def prepare(config: dict, store_root: str | Path, quality_root: str | Path, device: torch.device,
            target_statistics: dict | None = None):
    """Open the view's corpus, build the seeded model (``opview.models.build.random_init``), turn the
    source shares into bucket weights, and fit (or reinstall) the target statistics.

    Returns ``(model, batcher, specs, weights, target_statistics, held_rows)``.
    """
    from opview.models.build import random_init

    view, seed = config["view"], int(config["seed"])
    corpus, shares = view_corpus(config)
    supports, train_rows, held_rows, _ = open_corpus(corpus, store_root, quality_root, rule=config["support_rule"],
                                                     split_root=CORPORA / "splits")
    seed_everything(seed)
    model = random_init(view, config, seed).to(device)
    if view == "projective":
        train_rows = steps.admit_projective_rows(model, supports, train_rows, device,
                                                 limit=config["sampler"]["max_batch"])
    batcher = SupportBatcher(supports, train_rows)
    specs = batcher.specs()
    weights = bucket_weights(shares, specs)
    if steps.data_view(view) == "frequency":
        weights = steps.frequency_delivery_weights(weights, specs)
    if target_statistics is None:
        target_statistics = statistics.fit(view, model, batcher, statistics.sampler(view, specs, config), device)
    else:
        model.install_statistics(target_statistics)
    return model, batcher, specs, weights, target_statistics, held_rows


def accumulate(micro_batches: Sequence[Sequence[int]], terms_of: Callable[[Sequence[int]], dict],
               parameters: Sequence[torch.nn.Parameter], signal: Sequence[float]) -> dict[str, torch.Tensor] | None:
    """Back-propagate one update as the signal-time-weighted mean of its micro-batches' mean losses.

    Every micro-batch holds windows of one bucket; ``signal[i]`` is the signal time of micro-batch
    i (windows x ``steps.window_signal``), and its weight is ``signal[i]`` over the update's sum.
    Each second of signal thus counts equally, and over an epoch each bucket's share of the
    objective is its share of drawn signal time, i.e. its configured weight. A micro-batch without
    any valid target (constant loss) is left out and the weights are renormalised over the rest.
    Returns the same weighted means of ``loss`` and ``trivial_loss``, and of every ``mask_*`` term over
    the micro-batches that report it, or None when no micro-batch contributed (no gradient).
    """
    total, contributing = float(sum(signal)), 0.0
    logged: dict[str, torch.Tensor] = {}
    weights: dict[str, float] = {}
    for indices, weight in zip(micro_batches, signal, strict=True):
        terms = terms_of(indices)
        if not terms["loss"].requires_grad:
            continue
        (terms["loss"] * (weight / total)).backward()
        contributing += weight
        for key in ("loss", "trivial_loss", *sorted(k for k in terms if k.startswith("mask_"))):
            value = terms[key].detach().float() * weight
            logged[key] = value if key not in logged else logged[key] + value
            weights[key] = weights.get(key, 0.0) + weight
    if not contributing:
        return None
    if contributing < total:  # renormalise the weights to the contributing micro-batches
        for parameter in parameters:
            if parameter.grad is not None:
                parameter.grad.mul_(total / contributing)
    return {key: value / weights[key] for key, value in logged.items()}


class NonFiniteGuard:
    """Counts updates skipped for a non-finite gradient norm; stops the run when they pile up."""

    def __init__(self, consecutive: int = 20, total: int = 200) -> None:
        self.limits = (int(consecutive), int(total))
        self.consecutive = 0
        self.total = 0

    def record(self, skipped: bool, step: int) -> None:
        if not skipped:
            self.consecutive = 0
            return
        self.consecutive += 1
        self.total += 1
        if self.consecutive >= self.limits[0] or self.total >= self.limits[1]:
            raise RuntimeError(f"update {step}: {self.consecutive} consecutive and {self.total} total updates with a "
                               f"non-finite gradient norm (limits {self.limits[0]} and {self.limits[1]}); stopping")


def optimizer_update(parameters: Sequence[torch.nn.Parameter], optimizer: torch.optim.Optimizer, scheduler,
                     gradient_clip: float, guard: NonFiniteGuard, step: int) -> tuple[float, bool]:
    """Clip, then step optimizer and schedule; with a non-finite norm zero the gradients and skip both."""
    norm = torch.nn.utils.clip_grad_norm_(parameters, gradient_clip)
    if not bool(torch.isfinite(norm)):
        optimizer.zero_grad(set_to_none=True)
        guard.record(True, step)
        return float(norm), False
    optimizer.step()
    scheduler.step()
    guard.record(False, step)
    return float(norm), True


def _save(path: Path, config: dict, model: torch.nn.Module, target_statistics: dict, step: int) -> None:
    """A release checkpoint (``opview.models.build.load`` reads it with ``weights_only=True``)."""
    torch.save(dict(view=config["view"], resolved_config=config, target_statistics=target_statistics,
                    model=model.state_dict(), global_step=step), path)


def _save_resume(path: Path, state: dict) -> None:
    """Write a resume file under a temporary name and rename it once complete."""
    partial = path.with_name(path.name + ".partial")
    torch.save(state, partial)
    os.replace(partial, path)


def train(config: dict, *, store_root: str | Path, quality_root: str | Path, output: str | Path,
          device: str | torch.device = "cuda", resume: str | Path | None = None, full_checkpoints: bool = False,
          log_every: int = 100) -> torch.nn.Module:
    """Train one view as configured; write ``step_XXXXXXXX.pt`` every ``checkpoint_every`` updates and at the end.

    With ``full_checkpoints`` the optimizer, schedule, RNG and sampler state go to ``resume_XXXXXXXX.pt``
    at every epoch boundary. The files at release checkpoints are kept; any other one replaces the
    previous such file of this run, which is deleted once the new one is complete. ``resume``
    continues from a resume file.
    """
    device = torch.device(device)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    seed = int(config["seed"])
    sampler_config = config["sampler"]
    per_epoch = sampler_config["updates_per_epoch"]
    if full_checkpoints and config["checkpoint_every"] % per_epoch:
        raise ValueError("resumable checkpoints must fall on epoch boundaries")
    mask = config.get("mask", "none")
    steps.check_mask(config["view"], mask)
    steps.check_mask_schedule(config)
    state = None if resume is None else torch.load(resume, map_location="cpu", weights_only=False)
    model, batcher, specs, weights, target_statistics, _ = prepare(
        config, store_root, quality_root, device, None if state is None else state["target_statistics"])
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=config["lr"], weight_decay=config["weight_decay"])
    cooldown = config.get("cooldown")
    cooldown = None if cooldown is None else (int(cooldown["start"]), int(cooldown["end"]))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: learning_rate_factor(step, warmup=config["warmup"], total=config["schedule_steps"],
                                                     cooldown=cooldown))
    mask_generator = torch.Generator(device=device).manual_seed(seed)
    scale_generator = torch.Generator(device="cpu").manual_seed(seed + SCALE_SEED_OFFSET)
    sampler = MixedUpdateSampler(specs, weights, seed=seed, updates_per_epoch=per_epoch,
                                 windows_per_update=sampler_config["windows_per_update"],
                                 cost_budget=sampler_config["cost_budget"], max_batch=sampler_config["max_batch"])
    window_signal = [steps.window_signal(config["view"], spec.samples) for spec in specs]
    guard = NonFiniteGuard()
    step, epoch = 0, 0
    if state is not None:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        _restore_rng(state["rng"], mask_generator, scale_generator)
        step, epoch = state["global_step"], state["epoch"]
        guard.consecutive, guard.total = state["skipped"]
    print(f"[{config['view']}] {sum(p.numel() for p in model.parameters()):,} parameters; "
          f"{len(specs)} training buckets from {len({s.name.split('::')[0] for s in specs})} sources; "
          f"{sum(s.independent_hours for s in specs):.1f} h; {sampler_config['windows_per_update']} windows per "
          f"update; start step {step}", flush=True)
    model.train()
    autocast = torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda")

    def terms_of(indices):
        waveform, xyz, bucket = batcher.batch(indices, device)
        with autocast:
            return steps.training_step(config["view"], model, waveform, xyz, bucket, update=step + 1,
                                       mask_generator=mask_generator, scale_generator=scale_generator, mask=mask,
                                       mask_fraction=steps.scheduled_fraction(config, step + 1))

    started, micro_count, previous_resume = time.perf_counter(), 0, None
    while step < config["steps"]:
        sampler.set_epoch(epoch)
        for micro_batches in sampler:
            optimizer.zero_grad(set_to_none=True)
            signal = [len(indices) * window_signal[sampler.bucket(indices[0])] for indices in micro_batches]
            terms = accumulate(micro_batches, terms_of, parameters, signal)
            step += 1  # the update counts even when skipped: its windows were drawn
            micro_count += len(micro_batches)
            if terms is None:
                print(f"step {step} skipped: no micro-batch had a valid target", flush=True)
                norm = float("nan")
            else:
                norm, applied = optimizer_update(parameters, optimizer, scheduler, config["gradient_clip"], guard,
                                                 step)
                if not applied:
                    print(f"step {step} skipped: non-finite gradient norm ({guard.consecutive} in a row, "
                          f"{guard.total} in total)", flush=True)
            if step % log_every == 0 and terms is not None:
                elapsed = time.perf_counter() - started
                # the update's scheduled fraction, then the realized ones (mask_fraction*) and the other mask_* terms
                masked = "" if mask == "none" else f" mask_scheduled {steps.scheduled_fraction(config, step):.4f}"
                masked += "".join(f" {key} {float(value):.4f}" for key, value in terms.items()
                                  if key.startswith("mask_"))
                print(f"step {step} loss {float(terms['loss']):.5f} trivial {float(terms['trivial_loss']):.5f} "
                      f"grad {norm:.3f} lr {scheduler.get_last_lr()[0]:.3e} skipped {guard.total} "
                      f"micro/update {micro_count / log_every:.1f} s/update {elapsed / log_every:.3f}{masked}",
                      flush=True)
                started, micro_count = time.perf_counter(), 0
            release = step % config["checkpoint_every"] == 0 or step == config["steps"]
            if release:
                _save(output / f"step_{step:08d}.pt", config, model, target_statistics, step)
            if full_checkpoints and step % per_epoch == 0:
                path = output / f"resume_{step:08d}.pt"
                _save_resume(path, dict(model=model.state_dict(), target_statistics=target_statistics,
                                        optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                                        rng=_rng_state(mask_generator, scale_generator), epoch=epoch + 1,
                                        global_step=step, skipped=(guard.consecutive, guard.total)))
                if previous_resume is not None:
                    previous_resume.unlink()
                previous_resume = None if release else path
            if step >= config["steps"]:
                break
        epoch += 1
    return model
