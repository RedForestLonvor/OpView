"""One training loss per view: the crop, mask and support draws around the model's forward and loss.

``update`` is the 1-based optimizer update. Every random draw comes from ``mask_generator``
(crops, the Waveform mask, the masks of Frequency, Relation and Projective) or, for Relation's
support length, ``scale_generator``; drop-path uses the global RNG inside the model.
``frequency_target`` is the operator-as-target control of Frequency (``opview.models.frequency_target``).

``mask`` is the config's ``mask`` field: ``"none"`` (or absent) runs the autoencoder objective unchanged and draws
nothing more; ``MASKS[view]`` hides that view's units (drawn after the step's other draws).
``mask_fraction`` is the fraction of units it asks to hide, ``scheduled_fraction(config, update)``;
the masks draw the same uniforms at every fraction, and a fraction the view's constraints cannot
reach is capped by its sampler, which then reports the realized fraction.

A Projective or Relation micro-batch without any valid target returns ``no_terms``: a constant
zero ``loss`` (no gradient) that ``train.accumulate`` skips. Within a batch, windows without a
target are already left out of the loss. Instead of redrawing a view-missing batch from
the same source (up to 8 retries); with cross-source accumulation the trainer skips it.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import torch

from opview.data.sampler import SupportBatcher

FREQUENCY_SUPPORTS = (256, 512, 1024, 8192)
MASKS = {"frequency": "channel_1hz", "relation": "chart_unit", "projective": "point_span2"}
MASK_FRACTION = 0.25  # without ``mask_fraction``: every masked view's MASK_FRACTION
SCHEDULE_FIELDS = ("mask_fraction", "mask_ramp_updates", "mask_start_fraction")
# A control is trained on the data path of the view it controls; only its model and step are its own.
CONTROL_OF = {"frequency_target": "frequency"}


def data_view(view: str) -> str:
    """The view whose corpus shares, statistics windows, delivery weights and signal time ``view`` is
    trained with: itself, or for a control (``CONTROL_OF``) the view it controls."""
    return CONTROL_OF.get(view, view)


def check_mask(view: str, mask: str) -> None:
    """Refuse a ``mask`` the view does not have (Waveform's own mask is fixed; Dynamics has none)."""
    if mask != "none" and MASKS.get(view) != mask:
        raise ValueError(f"{view} has no mask {mask!r}; expected 'none'"
                         + (f" or {MASKS[view]!r}" if view in MASKS else ""))


def check_mask_schedule(config: Mapping) -> None:
    """Refuse a fraction schedule without a mask, fractions outside (0, 1), a ramp of one update or a
    fractional one, a ramp without a start below its target, and a start without a ramp."""
    present = [field for field in SCHEDULE_FIELDS if field in config]
    if present and config.get("mask", "none") == "none":
        raise ValueError(f"{', '.join(present)} need a mask")
    target, ramp = config.get("mask_fraction", MASK_FRACTION), config.get("mask_ramp_updates", 0)
    if not 0 < target < 1:
        raise ValueError(f"mask_fraction {target} is not in (0, 1)")
    if not isinstance(ramp, int) or ramp < 0 or ramp == 1:
        raise ValueError(f"mask_ramp_updates {ramp!r} is neither 0 (no ramp) nor an integer of at least 2")
    if ramp and not 0 < config.get("mask_start_fraction", 0) < target:
        raise ValueError(f"a ramp needs mask_start_fraction in (0, {target}), got "
                         f"{config.get('mask_start_fraction')!r}")
    if not ramp and "mask_start_fraction" in config:
        raise ValueError("mask_start_fraction needs mask_ramp_updates")


def scheduled_fraction(config: Mapping, update: int) -> float:
    """Hidden fraction a masked view asks for at the 1-based ``update`` (``check_mask_schedule`` first).

    ``mask_fraction`` (absent: ``MASK_FRACTION``) at every update; with ``mask_ramp_updates`` R it
    rises linearly from ``mask_start_fraction`` at update 1 to ``mask_fraction`` at update R and
    stays there. A function of the update alone, so a resumed run asks for the same fractions.
    """
    target, ramp = config.get("mask_fraction", MASK_FRACTION), config.get("mask_ramp_updates", 0)
    if update >= ramp:
        return target
    start = config["mask_start_fraction"]
    return min(target, start + (target - start) * (update - 1) / (ramp - 1))


def frequency_consumed_fraction(samples: int) -> float:
    """Mean fraction of a ``samples``-long carrier that a Frequency update consumes over the support cycle.

    A carrier yields the longest 1/2/4/32 s support that fits each cycle entry, so short
    carriers are consumed whole and 32 s carriers only partly on short-support updates.
    """
    from opview.models.frequency import SUPPORT_CYCLE

    consumed = [max(n for n in FREQUENCY_SUPPORTS if n <= min(samples, requested)) for requested in SUPPORT_CYCLE]
    return sum(consumed) / (len(SUPPORT_CYCLE) * samples)


def frequency_delivery_weights(weights: dict, specs) -> dict:
    """Signal-time targets divided by each bucket's mean consumed fraction over the support cycle, renormalised."""
    fraction = {spec.name: frequency_consumed_fraction(spec.samples) for spec in specs}
    delivery = {name: value / fraction[name] for name, value in weights.items()}
    total = sum(delivery.values())
    return {name: value / total for name, value in delivery.items()}


def window_signal(view: str, samples: int) -> float:
    """Signal time (samples) that one window of a ``samples``-long bucket carries into the objective.

    The whole support; for Frequency (and its control), whose delivery weights buy each bucket's share
    in consumed signal, the support's mean consumed length. ``train.accumulate`` weighs micro-batches by it.
    """
    return samples * frequency_consumed_fraction(samples) if data_view(view) == "frequency" else float(samples)


def waveform_step(model, waveform, xyz, bucket, *, update, mask_generator, **_):
    """Every fourth update a random 1 s crop; then a quarter of the channel × 250 ms atoms hidden."""
    from opview.models.waveform import PATCH_SAMPLES, crop_micro_step, granular_mask

    waveform = crop_micro_step(waveform, update, mask_generator)
    batch, channels, samples = waveform.shape
    micro_mask = granular_mask(batch, channels, samples // PATCH_SAMPLES, mask_generator, waveform.device)
    return model.loss(model(waveform, xyz, micro_mask))


def dynamics_step(model, waveform, xyz, bucket, **_):
    """No mask: future change of every token, scaled by the bucket's training scale."""
    return model.loss(model(waveform, xyz, corpus_index=bucket))


def frequency_step(model, waveform, xyz, bucket, *, update, mask_generator, mask="none",
                   mask_fraction=MASK_FRACTION, **_):
    """Support from the 8-update cycle (random row offsets), then reconstruction of its atoms; with
    ``channel_1hz`` ``mask_fraction`` of the (channel, one-hertz group) units hidden in every atom."""
    from opview.models.frequency import channel_group_mask, crop_native_training_support

    waveform, atom = crop_native_training_support(waveform, update, mask_generator)
    hidden = None
    if mask != "none":
        hidden = channel_group_mask(waveform.shape[0], waveform.shape[1], mask_generator, waveform.device,
                                    fraction=mask_fraction)
    return model.loss(model(waveform, xyz, atom_samples=atom, hidden_units=hidden))


def frequency_target_step(model, waveform, xyz, bucket, *, update, mask_generator, **_):
    """The Frequency step's support (8-update cycle, random row offsets), then the Waveform step's mask: a
    quarter of the channel × 250 ms atoms hidden. The target is the Frequency operator of the whole support."""
    from opview.models.frequency import crop_native_training_support
    from opview.models.waveform import PATCH_SAMPLES, granular_mask

    waveform, atom = crop_native_training_support(waveform, update, mask_generator)
    batch, channels, samples = waveform.shape
    micro_mask = granular_mask(batch, channels, samples // PATCH_SAMPLES, mask_generator, waveform.device)
    return model.loss(model(waveform, xyz, micro_mask, atom_samples=atom))


def no_terms(waveform: torch.Tensor) -> dict[str, torch.Tensor]:
    """The terms of a micro-batch without any valid target: constant zeros, skipped by the trainer."""
    zero = waveform.new_zeros((), dtype=torch.float32)
    return {"loss": zero, "trivial_loss": zero.clone()}


def projective_step(model, waveform, xyz, bucket, *, mask_generator, mask="none", mask_fraction=MASK_FRACTION, **_):
    """Every valid token of rows with at least two valid tokens is scored; with ``point_span2``
    ``mask_fraction`` of them is hidden (single tokens and 125 ms pairs), otherwise all are visible."""
    from opview.models.projective import objective_validity, point_span_mask

    tokens = model.targets(waveform, xyz)
    valid = objective_validity(tokens.valid)
    if not bool(valid.any()):
        return no_terms(waveform)
    hidden = None if mask == "none" else point_span_mask(valid, mask_generator, fraction=mask_fraction)
    return model.loss(model(tokens.projector_vector, tokens.log_chart_rms, valid, waveform_uv=waveform,
                            hidden_tokens=hidden))


def relation_step(model, waveform, xyz, bucket, *, scale_generator, mask_generator, mask="none",
                  mask_fraction=MASK_FRACTION, **_):
    """Support 1/2/4 s drawn from ``scale_generator``; every valid coordinate is reconstructed, with
    ``chart_unit`` ``mask_fraction`` of each band's chart units hidden in every atom (from ``mask_generator``).

    A bucket with a signed measurement (installed with the statistics) is read through it, not ``xyz``.
    """
    from opview.models.relation import draw_support

    support = draw_support(waveform.shape[-1], scale_generator)
    measurement = model.measurements.get(int(bucket))
    output = model(waveform, None if measurement is not None else xyz, support_seconds=support,
                   measurement=measurement, mask_generator=None if mask == "none" else mask_generator,
                   mask_fraction=mask_fraction)
    if output["view_missing"]:
        return no_terms(waveform)
    return model.loss(output)


STEPS = {"waveform": waveform_step, "dynamics": dynamics_step, "frequency": frequency_step,
         "projective": projective_step, "relation": relation_step, "frequency_target": frequency_target_step}


def training_step(view: str, model, waveform: torch.Tensor, xyz: torch.Tensor | None, bucket: int, *, update: int,
                  mask_generator: torch.Generator, scale_generator: torch.Generator,
                  mask: str = "none", mask_fraction: float = MASK_FRACTION) -> dict[str, torch.Tensor]:
    """Loss terms of one batch (``loss`` is what is back-propagated; ``mask_*`` terms are logged)."""
    check_mask(view, mask)
    return STEPS[view](model, waveform, xyz, bucket, update=update, mask_generator=mask_generator,
                       scale_generator=scale_generator, mask=mask, mask_fraction=mask_fraction)


@torch.no_grad()
def admit_projective_rows(model, supports, train_rows: np.ndarray, device, *, limit: int = 8) -> np.ndarray:
    """Drop training supports of small buckets (at most ``limit`` rows) with fewer than two valid tokens.

    A bucket left empty disappears from the training specs, so its source's share goes to its
    other buckets (``sampler.bucket_weights`` refuses a source left without any).
    """
    from opview.models.projective import MINIMUM_VALID_TOKENS

    batcher = SupportBatcher(supports, train_rows)
    removed = set()
    for number, rows in enumerate(batcher.allowed):
        if not 1 <= len(rows) <= limit:
            continue
        waveform, xyz, _ = batcher.batch([batcher.offsets[number] + i for i in range(len(rows))], device)
        counts = model.targets(waveform, xyz).valid.bool().reshape(len(rows), -1).sum(-1).tolist()
        start = supports.bounds[number][0]
        removed |= {start + int(row) for row, count in zip(rows, counts) if count < MINIMUM_VALID_TOKENS}
    return np.asarray([row for row in train_rows if int(row) not in removed], dtype=np.int64)
