"""Training updates (mixed sources, exact window count, signal-time shares), bucket weights, statistics samplers."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from opview.data.sampler import (MixedUpdateSampler, ResourceBatchSampler, allocate_batch_counts, bucket_weights,
                                 resource_batch_size)
from opview.data.supports import CorpusSpec
from opview.pretrain.statistics import CoveringSampler

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "sampler_runs.json").read_text())


def digest(sampler, epoch):
    sampler.set_epoch(epoch)
    return hashlib.sha256(json.dumps(list(sampler)).encode()).hexdigest()


@pytest.mark.parametrize("run", sorted(FIXTURE))
def test_statistics_sampler_matches_original(run):
    """The hours ** alpha draw matches the reference statistics sampler (batch sizes, counts, epoch-0 index digest)."""
    case = FIXTURE[run]
    specs = [CorpusSpec(**spec) for spec in case["specs"]]
    sampler = ResourceBatchSampler(specs, **case["stats_args"])
    assert sampler.batch_sizes == case["stats"]["batch_sizes"]
    assert sampler.batch_counts == case["stats"]["batch_counts"]
    assert digest(sampler, 0) == case["stats"]["epochs"]["0"]


def test_allocation_is_exact_and_floored():
    counts = allocate_batch_counts([0.0, 1.0, 3.0], 10)
    assert sum(counts) == 10 and min(counts) == 1 and counts == [1, 3, 6]


SPECS = [CorpusSpec("a::s8192", 5000, 62, 8192, 40.0), CorpusSpec("a::s1024", 300, 62, 1024, 0.3),
         CorpusSpec("b::s8192", 2000, 8, 8192, 15.0), CorpusSpec("c", 800, 3, 1280, 1.5)]
OFFSETS = [0, 5000, 5300, 7300, 8100]


def bucket_of(value):
    return max(i for i, o in enumerate(OFFSETS[:-1]) if value >= o)


def test_resource_batch_size():
    assert [resource_batch_size(s, 1966080, 16) for s in SPECS] == [3, 16, 16, 16]
    assert resource_batch_size(SPECS[0], 1966080, 1) == 1
    tiny = CorpusSpec("t::s8192", 2, 8, 8192, 2 * 32 / 3600)
    assert resource_batch_size(tiny, 1966080, 16, unique_cap=True) == 2


def test_bucket_weights_keep_source_shares():
    weights = bucket_weights({"a": 0.5, "b": 0.3, "c": 0.2, "unused": 0.0}, SPECS)
    assert sum(weights.values()) == pytest.approx(1.0)
    assert weights["a::s8192"] + weights["a::s1024"] == pytest.approx(0.5)
    assert weights["a::s8192"] / weights["a::s1024"] == pytest.approx(40.0 / 0.3)
    assert weights["c"] == pytest.approx(0.2)
    with pytest.raises(ValueError, match="without a share"):
        bucket_weights({"a": 1.0}, SPECS)
    with pytest.raises(ValueError, match="no training bucket: \\['vanished'\\]"):
        bucket_weights({"a": 0.5, "b": 0.3, "c": 0.2, "vanished": 0.1}, SPECS)


def mixed(**overrides):
    weights = bucket_weights({"a": 0.5, "b": 0.3, "c": 0.2}, SPECS)
    arguments = dict(seed=7, updates_per_epoch=200, windows_per_update=32, cost_budget=1966080, max_batch=16)
    arguments.update(overrides)
    return MixedUpdateSampler(SPECS, weights, **arguments), weights


def test_updates_mix_sources_with_exact_window_count():
    sampler, _ = mixed()
    updates = list(sampler)
    assert len(updates) == 200
    for micro_batches in updates:
        assert sum(len(m) for m in micro_batches) == 32
        for indices in micro_batches:
            buckets = {bucket_of(value) for value in indices}
            assert len(buckets) == 1 and len(indices) <= sampler.batch_sizes[buckets.pop()]
    assert all(len({bucket_of(m[0]) for m in micro_batches}) > 1 for micro_batches in updates)


def test_window_counts_buy_signal_time():
    sampler, weights = mixed()
    signal = [count * spec.samples for count, spec in zip(sampler.window_counts, SPECS)]
    for spec, value in zip(SPECS, signal):
        assert value / sum(signal) == pytest.approx(weights[spec.name], abs=2e-3)
    assert sum(sampler.window_counts) == 200 * 32 and min(sampler.window_counts) >= 1
    drawn = Counter(bucket_of(value) for micro_batches in sampler for m in micro_batches for value in m)
    assert [drawn[number] for number in range(len(SPECS))] == sampler.window_counts
    assert [sampler.bucket(value) for value in (0, 4999, 5000, 5299, 5300, 8099)] == [0, 0, 1, 1, 2, 3]


def test_epochs_are_reproducible_and_reseeded():
    first, _ = mixed()
    second, _ = mixed()
    assert digest(first, 0) == digest(second, 0)
    assert digest(first, 1) == digest(second, 1) != digest(first, 0)


def test_repeat_guard():
    tiny = CorpusSpec("tiny::s1024", supports=1, channels=8, samples=1024, independent_hours=1024 / 256 / 3600)
    big = CorpusSpec("big::s1024", supports=10 ** 6, channels=8, samples=1024, independent_hours=1000.0)
    with pytest.raises(ValueError, match="repeat"):
        MixedUpdateSampler([tiny, big], {"tiny::s1024": 0.5, "big::s1024": 0.5}, seed=0, updates_per_epoch=100,
                           windows_per_update=32, cost_budget=8192 * 16, max_batch=16)


def test_statistics_cover_every_bucket_with_distinct_windows():
    """Each bucket contributes min(rows, max(draw, 32)) distinct windows; all rows once when rows <= draw."""
    names_rows = [("big::s8192", 10 ** 5), ("small::s1024", 3), ("medium::s8192", 500), ("few::s8192", 30),
                  ("fifty::s8192", 50), ("dense::s8192", 20)]
    specs = [CorpusSpec(name, rows, 8, 8192, rows * 32 / 3600) for name, rows in names_rows]
    base = ResourceBatchSampler(specs, seed=3, batches_per_epoch=64, cost_budget=8192 * 8, max_batch_size=1)
    base.batch_counts = [55, 1, 4, 2, 34, 40]  # batch size 1: draws of 55, 1, 4, 2, 34 and 40 windows
    covering = CoveringSampler(base, minimum_windows=32)
    assert covering.windows() == [55, 3, 32, 30, 34, 20]
    batches = list(covering)
    assert batches == list(covering)  # replayable (Relation fits in two passes)
    seen = Counter(value for batch in batches for value in batch)
    assert set(seen.values()) == {1}  # no window twice
    offsets = np.cumsum([0] + [rows for _, rows in names_rows])
    per_bucket = [sum(lo <= v < hi for v in seen) for lo, hi in zip(offsets[:-1], offsets[1:])]
    assert per_bucket == [55, 3, 32, 30, 34, 20]
