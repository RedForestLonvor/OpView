"""Mixed-source training updates, statistics batches, and the batcher that reads them.

A micro-batch never mixes buckets (montage x support length); its size is
``floor(cost_budget / (channels * samples))`` clamped to ``[1, max_batch]`` and, for training,
to the bucket's unique signal time. A training update holds ``windows_per_update`` windows
drawn across buckets so that each bucket's share of signal time equals its weight; they are
split into single-bucket micro-batches whose mean losses the trainer averages, each weighted by
the signal time it holds (``opview.pretrain.train.accumulate``). Statistics batches are counted
by bucket hours to the power ``alpha``.
"""
from __future__ import annotations

import bisect
import math
from collections import defaultdict
from typing import Iterator, Mapping, Sequence

import numpy as np
import torch

from opview.data.geometry import to_head_085
from opview.data.supports import CorpusSpec, RecordLocalSupports

RATE_HZ = 256
EPOCH_SEED_STRIDE = 1009


def allocate_batch_counts(scores: Sequence[float], total_batches: int) -> list[int]:
    """Largest-remainder split of ``total_batches`` by score, at least one batch per bucket."""
    count = len(scores)
    if total_batches < count:
        raise ValueError(f"{total_batches} batches cannot give each of {count} buckets one batch")
    clean = [max(0.0, float(score)) for score in scores]
    total = float(sum(clean))
    if not math.isfinite(total) or total <= 0.0:
        clean, total = [1.0] * count, float(count)
    remaining = total_batches - count
    raw = [remaining * score / total for score in clean]
    extras = [int(math.floor(value)) for value in raw]
    order = sorted(range(count), key=lambda i: (raw[i] - extras[i], -i), reverse=True)
    for i in order[:remaining - sum(extras)]:
        extras[i] += 1
    return [1 + extra for extra in extras]


def resource_batch_size(spec: CorpusSpec, cost_budget: float, max_batch: int, *, unique_cap: bool = False) -> int:
    """``floor(cost_budget / (channels * samples))`` in ``[1, max_batch]``; optionally at most the unique time."""
    size = int(math.floor(float(cost_budget) / max(1.0, float(spec.channels) * float(spec.samples))))
    size = max(1, min(max(1, int(max_batch)), size))
    if unique_cap:
        unique = math.floor(float(spec.independent_hours) * 3600.0 * RATE_HZ / float(spec.samples) + 1e-9)
        size = min(size, max(1, unique))
    return size


def bucket_weights(source_shares: Mapping[str, float], specs: Sequence[CorpusSpec]) -> dict[str, float]:
    """Split each source's share between its buckets in proportion to their hours; renormalised to 1.

    The source of a bucket is the part of its name before ``::`` (a bank is one bucket). A bucket
    without a share and a source with a positive share but no bucket both raise.
    """
    by_source: dict[str, list[CorpusSpec]] = defaultdict(list)
    for spec in specs:
        by_source[spec.name.split("::")[0]].append(spec)
    unweighted = sorted(set(by_source) - set(source_shares))
    if unweighted:
        raise ValueError(f"buckets of sources without a share: {unweighted}")
    empty = sorted(source for source, share in source_shares.items() if share > 0 and source not in by_source)
    if empty:
        raise ValueError(f"sources with a share but no training bucket: {empty}")
    weights = {}
    for source, members in by_source.items():
        hours = sum(spec.independent_hours for spec in members)
        if hours <= 0:
            raise ValueError(f"{source}: no training hours")
        for spec in members:
            weights[spec.name] = float(source_shares[source]) * spec.independent_hours / hours
    total = sum(weights.values())
    return {name: value / total for name, value in weights.items()}


class MixedUpdateSampler:
    """Epochs of updates; each update is a list of single-bucket micro-batches of flat row indices.

    Per epoch, ``updates_per_epoch * windows_per_update`` windows are allocated to buckets by
    ``weight / samples`` (largest remainder, at least one per bucket), shuffled, and cut into
    updates of exactly ``windows_per_update``. Inside an update the windows of one bucket are
    drawn uniformly with replacement and grouped into micro-batches of the bucket's resource
    size. The order is reseeded each epoch from ``seed + 1009 * epoch``.
    """

    def __init__(self, specs: Sequence[CorpusSpec], weights: Mapping[str, float], *, seed: int,
                 updates_per_epoch: int, windows_per_update: int, cost_budget: float, max_batch: int,
                 max_repeat_factor: float = 8.0) -> None:
        self.specs = tuple(specs)
        if set(weights) != {spec.name for spec in self.specs}:
            raise ValueError("weights must name exactly the training buckets")
        self.seed = int(seed)
        self.epoch = 0
        self.updates_per_epoch = int(updates_per_epoch)
        self.windows_per_update = int(windows_per_update)
        self.batch_sizes = [resource_batch_size(spec, cost_budget, max_batch, unique_cap=True) for spec in self.specs]
        total = sum(max(0.0, float(weights[spec.name])) for spec in self.specs)
        self.weights = [max(0.0, float(weights[spec.name])) / total for spec in self.specs]
        scores = [weight / spec.samples for weight, spec in zip(self.weights, self.specs)]
        self.window_counts = allocate_batch_counts(scores, self.updates_per_epoch * self.windows_per_update)
        self.offsets = np.cumsum([0] + [spec.supports for spec in self.specs]).tolist()
        excessive = [f"{spec.name} x{factor:.1f}" for spec, factor in zip(self.specs, self.repeat_factors())
                     if factor > float(max_repeat_factor)]
        if excessive:
            raise ValueError(f"one epoch would repeat {', '.join(excessive)} (limit {max_repeat_factor:g})")

    def repeat_factors(self) -> list[float]:
        """Signal drawn per epoch over each bucket's unique signal."""
        return [count * spec.samples / (spec.independent_hours * 3600.0 * RATE_HZ)
                for count, spec in zip(self.window_counts, self.specs)]

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def bucket(self, row: int) -> int:
        """Position in ``specs`` of the bucket holding a flat row."""
        return bisect.bisect_right(self.offsets, int(row)) - 1

    def __len__(self) -> int:
        return self.updates_per_epoch

    def __iter__(self) -> Iterator[list[list[int]]]:
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch * EPOCH_SEED_STRIDE)
        schedule = torch.cat([torch.full((count,), number, dtype=torch.long)
                              for number, count in enumerate(self.window_counts)])
        order = schedule[torch.randperm(schedule.numel(), generator=generator)]
        width = self.windows_per_update
        for update in range(self.updates_per_epoch):
            buckets, counts = torch.unique(order[update * width:(update + 1) * width], return_counts=True)
            micro_batches = []
            for number, count in zip(buckets.tolist(), counts.tolist()):
                local = torch.randint(0, self.specs[number].supports, (count,), generator=generator).tolist()
                size = self.batch_sizes[number]
                for start in range(0, count, size):
                    micro_batches.append([self.offsets[number] + value for value in local[start:start + size]])
            yield micro_batches

    def summary(self) -> dict:
        signal = [count * spec.samples for count, spec in zip(self.window_counts, self.specs)]
        return {
            "updates_per_epoch": self.updates_per_epoch, "windows_per_update": self.windows_per_update,
            "buckets": [{"name": spec.name, "independent_hours": round(spec.independent_hours, 3),
                         "supports": spec.supports, "channels": spec.channels, "samples": spec.samples,
                         "micro_batch": size, "windows_per_epoch": count, "weight": round(weight, 6),
                         "signal_share": round(value / sum(signal), 6), "repeat_factor": round(factor, 3)}
                        for spec, size, count, weight, value, factor in zip(
                            self.specs, self.batch_sizes, self.window_counts, self.weights, signal,
                            self.repeat_factors())],
        }


class ResourceBatchSampler:
    """Statistics batches: bucket-pure index batches, counts by bucket hours ** ``alpha``; reseeded per epoch."""

    def __init__(self, corpora: Sequence[CorpusSpec], *, seed: int, batches_per_epoch: int, cost_budget: float,
                 max_batch_size: int, alpha: float = 0.5) -> None:
        self.corpora = tuple(corpora)
        self.seed = int(seed)
        self.epoch = 0
        self.batch_sizes = [resource_batch_size(corpus, cost_budget, max_batch_size) for corpus in self.corpora]
        scores = [max(float(corpus.independent_hours), 1e-9) ** float(alpha) for corpus in self.corpora]
        self.batch_counts = allocate_batch_counts(scores, int(batches_per_epoch))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return sum(self.batch_counts)

    def __iter__(self) -> Iterator[list[int]]:
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch * EPOCH_SEED_STRIDE)
        schedule = torch.cat([torch.full((count,), number, dtype=torch.long)
                              for number, count in enumerate(self.batch_counts) if count > 0])
        order = schedule[torch.randperm(schedule.numel(), generator=generator)]
        offsets = np.cumsum([0] + [corpus.supports for corpus in self.corpora]).tolist()
        for raw in order.tolist():
            number = int(raw)
            local = torch.randint(0, max(1, self.corpora[number].supports), (self.batch_sizes[number],),
                                  generator=generator)
            yield [offsets[number] + int(value) for value in local]


class SupportBatcher:
    """Map sampler indices over one split's rows to ``(signal [B, C, T], xyz [C, 3] or None, bucket)``."""

    def __init__(self, corpus, rows: np.ndarray) -> None:
        self.corpus = corpus
        rows = np.asarray(rows, dtype=np.int64)
        self.coordinates = []
        for index in corpus.indices:
            xyz = index.coordinates()
            if xyz is None:
                self.coordinates.append(None)
            elif isinstance(index, RecordLocalSupports):
                self.coordinates.append(torch.from_numpy(to_head_085(xyz, index.store.coordinate_units)))
            else:
                self.coordinates.append(torch.from_numpy(np.array(xyz, dtype=np.float32, order="C")))
        self.allowed = []
        for start, stop in corpus.bounds:
            left, right = np.searchsorted(rows, start), np.searchsorted(rows, stop)
            self.allowed.append(rows[left:right] - int(start))
        self.offsets = np.cumsum([0] + [len(local) for local in self.allowed]).tolist()

    def specs(self) -> list[CorpusSpec]:
        """Buckets with rows in this split; hours are the union of the split's own supports."""
        return [CorpusSpec(index.name, len(local), index.channels, index.samples, index.union_hours(local))
                for index, local in zip(self.corpus.indices, self.allowed) if len(local)]

    def locate(self, flat: int) -> tuple[int, int]:
        number = bisect.bisect_right(self.offsets, int(flat)) - 1
        return number, int(flat) - self.offsets[number]

    def batch(self, indices: Sequence[int], device: torch.device | str = "cpu"):
        located = [self.locate(value) for value in indices]
        number = located[0][0]
        if any(other != number for other, _ in located):
            raise ValueError("a batch spans several buckets")
        source, rows = self.corpus.indices[number], self.allowed[number]
        signal = np.stack([source.signal(int(rows[local])) for _, local in located])
        xyz = self.coordinates[number]
        return (torch.from_numpy(signal).float().to(device), None if xyz is None else xyz.to(device), number)
