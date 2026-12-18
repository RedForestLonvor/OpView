"""Target statistics fitted once on the training split before the first step.

Waveform: the fixed spectral whitening metric of RMS-normalised windows; Dynamics: per-horizon
future-change scale, pooled and per training bucket (a store bucket without training rows
borrows the moments of its store's other buckets); Frequency: per-atom log-power
standardisation; Projective: projector / log-RMS affine and the band-power retention
reference; Relation: per-(support, K) chart tables (``opview.models.relation.fit_statistics``) and
the signed measurements of derivation buckets (hmc-sleep).
Waveform, Frequency, Projective and Relation tables are pooled over all training buckets.
"""
from __future__ import annotations

import bisect

import numpy as np
import torch
from torch.nn import functional as F

from opview.data.sampler import ResourceBatchSampler
from opview.data.supports import RecordLocalSupports
from opview.moments import Moments
from opview.operators.amplitude import amplitude_coordinates
from opview.operators.spectral import channel_mean_log_band_power, rfft_patch_coordinates
from opview.pretrain.steps import data_view

STATISTICS_SEED_OFFSET = 80_003
FREQUENCY_STATISTICS_SEED = 20_260_815
FREQUENCY_ATOMS = (256, 512, 1024)
PROJECTIVE_TOKEN_SAMPLES = 16
PROJECTIVE_RETENTION_WINDOW = 512


class CoveringSampler:
    """Statistics batches in which every bucket contributes at least ``min(rows, minimum_windows)`` distinct windows.

    The hours ** alpha draw gives a small bucket a single batch and draws with replacement, so a
    bucket's tables could rest on one or two windows. Here a bucket whose draw is at least its row
    count contributes each row once; every other bucket contributes ``max(draw, minimum_windows)``
    distinct rows (at most all of them), drawn without replacement. The draw keeps the order of the
    original batches (a bucket's rows are emitted at its first batch).
    """

    def __init__(self, base: ResourceBatchSampler, minimum_windows: int) -> None:
        self.base = base
        self.offsets = np.cumsum([0] + [corpus.supports for corpus in base.corpora]).tolist()
        self.counts = [min(corpus.supports, max(count * size, int(minimum_windows)))
                       for corpus, count, size in zip(base.corpora, base.batch_counts, base.batch_sizes)]

    def windows(self) -> list[int]:
        """Distinct windows each bucket contributes."""
        return list(self.counts)

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.base.seed + 1)
        emitted = set()
        for indices in self.base:
            number = bisect.bisect_right(self.offsets, int(indices[0])) - 1
            if number in emitted:
                continue
            emitted.add(number)
            rows, count = self.base.corpora[number].supports, self.counts[number]
            local = torch.arange(rows) if count == rows else torch.randperm(rows, generator=generator)[:count].sort()[0]
            size = self.base.batch_sizes[number]
            for start in range(0, count, size):
                yield [self.offsets[number] + int(value) for value in local[start:start + size]]


def sampler(view: str, specs, config: dict) -> CoveringSampler:
    """Batch counts by hours ** alpha (epoch 0 of the original statistics sampler), with every bucket covered."""
    batches = max(len(specs), int(config["statistics"]["batches"]))
    minimum = int(config["statistics"]["minimum_windows"])
    seed = int(config["seed"]) + STATISTICS_SEED_OFFSET
    view = data_view(view)
    if view == "frequency":
        base = ResourceBatchSampler(specs, seed=FREQUENCY_STATISTICS_SEED, batches_per_epoch=batches, cost_budget=8192,
                                    max_batch_size=1, alpha=0.5)
    elif view == "projective":
        base = ResourceBatchSampler(specs, seed=seed, batches_per_epoch=batches, cost_budget=specs[0].channels * 8192,
                                    max_batch_size=1, alpha=0.5)
    else:
        s = config["sampler"]
        base = ResourceBatchSampler(specs, seed=seed, batches_per_epoch=batches, cost_budget=s["cost_budget"],
                                    max_batch_size=s["max_batch"], alpha=0.5)
    return CoveringSampler(base, minimum)


def _stream(batcher, statistics_sampler, device):
    for indices in statistics_sampler:
        yield batcher.batch(indices, device)


def _same_store_donors(batcher, observed, number: int) -> list[int]:
    """Training buckets of the same opened store that were seen by the statistics pass."""
    index = batcher.corpus.indices[number]
    if not isinstance(index, RecordLocalSupports):
        raise ValueError(f"{index.name}: a bucket without training rows needs a same-store donor")
    donors = [d for d in observed if len(batcher.allowed[d]) and getattr(batcher.corpus.indices[d], "store", None)
              is index.store]
    if not donors:
        raise ValueError(f"{index.name}: no same-store training statistics")
    return sorted(donors)


def future_change(waveform_uv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Unscaled Dynamics targets at token ends, ``[B, C, N, H]``, and validity."""
    from opview.models.dynamics import PATCH_SAMPLES, future_change as targets
    from opview.operators.lags import causal_difference_coordinates

    _, field_valid = causal_difference_coordinates(waveform_uv)
    return targets(waveform_uv, field_valid, waveform_uv.shape[-1] // PATCH_SAMPLES)


@torch.no_grad()
def fit_dynamics(model, batcher, statistics_sampler, device) -> dict:
    moments: dict[int, list[Moments]] = {}
    for waveform, _, bucket in _stream(batcher, statistics_sampler, device):
        target, valid = future_change(waveform)
        accumulators = moments.setdefault(bucket, [Moments(1) for _ in range(target.shape[-1])])
        for horizon, accumulator in enumerate(accumulators):
            accumulator.update(target[..., horizon][valid[..., horizon]].reshape(-1, 1))
    pooled = [Moments(1) for _ in next(iter(moments.values()))]
    for accumulators in moments.values():
        for destination, source in zip(pooled, accumulators):
            destination.absorb(source)

    def row(accumulators, **extra):
        values = [accumulator.finish() for accumulator in accumulators]
        return dict(mean=torch.stack([v[0][0] for v in values]), scale=torch.stack([v[1][0] for v in values]),
                    count=[v[2] for v in values], **extra)

    per_corpus = [row(moments[number], corpus_number=number) for number in sorted(moments)]
    for number, allowed in enumerate(batcher.allowed):
        if len(allowed):
            continue
        merged = [Moments(1) for _ in pooled]
        for donor in _same_store_donors(batcher, moments, number):
            for destination, source in zip(merged, moments[donor]):
                destination.absorb(source)
        values = [accumulator.finish_with_second() for accumulator in merged]
        per_corpus.append(dict(corpus_number=number, mean=torch.stack([v[0][0] for v in values]),
                               second_moment=torch.stack([v[1][0] for v in values]),
                               scale=torch.stack([v[2][0] for v in values]), count=[v[3] for v in values]))
    statistics = dict(row(pooled), per_corpus=sorted(per_corpus, key=lambda r: r["corpus_number"]))
    model.install_statistics(statistics)
    return statistics


@torch.no_grad()
def fit_waveform(model, batcher, statistics_sampler, device) -> dict:
    """Mean tapered rFFT power ``[129]`` of every complete second of the fully visible, RMS-normalised windows."""
    from opview.models.waveform import spectral_metric_moments

    total, count = torch.zeros(129, dtype=torch.float64), 0
    for waveform, _, _ in _stream(batcher, statistics_sampler, device):
        power, patches = spectral_metric_moments(waveform, model.amplitude_floor_uv)
        total += power.cpu()
        count += patches
    if count < 2:
        raise ValueError("the waveform metric needs training data")
    statistics = dict(spectral_power=total / count, spectral_count=count)
    model.install_statistics(statistics)
    return statistics


@torch.no_grad()
def fit_frequency(model, batcher, statistics_sampler, device) -> dict:
    """Two passes per atom: pair scale ``sqrt(mean power / 2)``, then mean and std of log1p(power / pair^2)."""

    def passes():
        generator = torch.Generator(device=device).manual_seed(FREQUENCY_STATISTICS_SEED)
        for waveform, _, _ in _stream(batcher, statistics_sampler, device):
            for atom in FREQUENCY_ATOMS:
                length = waveform.shape[-1] // atom * atom
                if length == 0:
                    continue
                crop = waveform
                if length != waveform.shape[-1]:
                    offsets = torch.randint(waveform.shape[-1] - length + 1, (waveform.shape[0],), device=device,
                                            generator=generator)
                    indices = offsets[:, None, None] + torch.arange(length, device=device)[None, None]
                    crop = waveform.gather(2, indices.expand(-1, waveform.shape[1], -1))
                spectrum = rfft_patch_coordinates(amplitude_coordinates(crop), patch_size=atom, sample_rate_hz=256.0,
                                                  max_frequency_hz=75.0)
                yield atom, (spectrum.real[..., 1:].square() + spectrum.imag[..., 1:].square()).reshape(
                    -1, 75 * atom // 256)

    power = {a: Moments(75 * a // 256) for a in FREQUENCY_ATOMS}
    for atom, values in passes():
        power[atom].update(values)
    pair = {a: (power[a].total / power[a].count / 2).sqrt().clamp_min(1e-6).float() for a in FREQUENCY_ATOMS}
    logs = {a: Moments(75 * a // 256) for a in FREQUENCY_ATOMS}
    for atom, values in passes():
        logs[atom].update(torch.log1p(values / pair[atom].to(values).square()))
    statistics = {}
    for atom in FREQUENCY_ATOMS:
        mean = logs[atom].total / logs[atom].count
        std = (logs[atom].square / logs[atom].count - mean.square()).clamp_min(0).sqrt()
        statistics[str(atom)] = dict(pair_scale=pair[atom], log_power_mean=mean.float(),
                                     log_power_scale=std.clamp_min(1e-6).float(), count=int(logs[atom].count))
    model.install_statistics(statistics)
    return statistics


@torch.no_grad()
def fit_projective(model, batcher, statistics_sampler, device) -> dict:
    projector, log_rms, retention = Moments(120), Moments(1), []
    for waveform, xyz, _ in _stream(batcher, statistics_sampler, device):
        tokens = model.targets(waveform, xyz)
        valid = tokens.valid.bool()
        power, full = channel_mean_log_band_power(waveform, patch_samples=PROJECTIVE_TOKEN_SAMPLES,
                                                  window_samples=PROJECTIVE_RETENTION_WINDOW)
        retention.append(power[valid & full.view(1, -1)].detach().to("cpu", torch.float64))
        projector.update(tokens.projector_vector[valid])
        log_rms.update(tokens.log_chart_rms[valid].reshape(-1, 1))
    mean, scale, count = projector.finish_global_scale()
    log_mean, log_scale, _ = log_rms.finish()
    values = torch.cat(retention)
    centre = values.mean(dim=0)
    reference = dict(mean=centre.float(), huber_risk=F.smooth_l1_loss(values, centre.expand_as(values)).float(),
                     count=int(values.shape[0]))
    statistics = dict(projector_mean=mean, projector_global_scale=scale, log_rms_mean=float(log_mean[0]),
                      log_rms_scale=float(log_scale[0]), count=int(count), bandpower_reference=reference)
    model.install_statistics(statistics)
    return statistics


def relation_measurements(batcher) -> dict[int, dict]:
    """Signed measurements of the store buckets whose rows are derivations (hmc-sleep), by bucket number."""
    from opview.models.relation import signed_measurement

    measurements = {}
    for number, index in enumerate(batcher.corpus.indices):
        if not isinstance(index, RecordLocalSupports):
            continue
        measurement = signed_measurement(index.source_dataset_id, index.store.channel_names)
        if measurement is None:
            continue
        policy = index.quality.report["policy"]
        if policy["car"] or policy["interpolate"]:
            raise ValueError(f"{index.name}: signed measurements need the original rows (no CAR or interpolation)")
        measurements[number] = measurement
    return measurements


def fit(view: str, model, batcher, statistics_sampler, device) -> dict:
    """Fit and install the statistics of ``view`` from the training batcher; returns the dict.

    A control is fitted as the view it controls (``steps.data_view``): the same windows and tables."""
    view = data_view(view)
    if view == "relation":
        from opview.models.relation import fit_statistics
        return fit_statistics(model, lambda: _stream(batcher, statistics_sampler, device),
                              relation_measurements(batcher))
    return {"waveform": fit_waveform, "dynamics": fit_dynamics, "frequency": fit_frequency,
            "projective": fit_projective}[view](
        model, batcher, statistics_sampler, device)
