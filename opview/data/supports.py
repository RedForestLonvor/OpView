"""Record-local supports over continuous stores, and the multi-corpus row index.

Every run of good grains inside one recording becomes candidate supports of
``min(32 s, run)``, one start per grain (runs of at least 2 s; Waveform: 1 s).
Each run belongs to exactly one bucket ``<dataset>::s<samples>``; nothing is padded
or joined across recordings. Pretrain subjects give training rows, dev subjects held rows.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

RATE_HZ = 256
MINIMUM_RUN_SECONDS = {"default": 2.0, "single_second": 1.0}


@dataclass(frozen=True)
class CorpusSpec:
    """What the batch sampler needs to know about one bucket."""

    name: str
    supports: int
    channels: int
    samples: int
    independent_hours: float


class RecordLocalSupports:
    """One bucket of equal-length supports from one store, read through its QC overlay."""

    def __init__(self, store, support_seconds: float, starts: np.ndarray, independent_hours: float, quality) -> None:
        self.store = store
        self.quality = quality
        self.source_dataset_id = store.dataset_id
        self.support_grains = int(round(support_seconds / store.grain_seconds))
        self.channels = store.channel_count
        self.samples = self.support_grains * store.grain_samples
        self.name = f"{self.source_dataset_id}::s{self.samples}"
        self.starts = np.asarray(starts, dtype=np.int64)
        self.independent_hours = float(independent_hours)

    def __len__(self) -> int:
        return len(self.starts)

    def spec(self) -> CorpusSpec:
        return CorpusSpec(self.name, len(self), self.channels, self.samples, self.independent_hours)

    def signal(self, index: int) -> np.ndarray:
        """``[C, samples]`` µV after bad-channel repair (and CAR where the source policy says so)."""
        return self.quality.signal(int(self.starts[int(index)]), self.support_grains)

    def coordinates(self) -> np.ndarray:
        return self.store.coordinates()

    def subject_code(self, index: int) -> int:
        return int(self.store.subject_codes[int(self.starts[int(index)])])

    def union_hours(self, rows: np.ndarray) -> float:
        """Unique recorded time covered by the selected supports."""
        starts = np.unique(self.starts[np.asarray(rows, dtype=np.int64)])
        if not len(starts):
            return 0.0
        # Supports never cross recordings, so consecutive starts overlap only within one recording.
        covered = self.support_grains + np.minimum(np.diff(starts), self.support_grains).sum()
        return int(covered) * float(self.store.grain_seconds) / 3600.0


class MultiCorpusSupports:
    """Several buckets addressed by one flat row index."""

    def __init__(self, indices: Sequence) -> None:
        self.indices = tuple(indices)
        if len({index.name for index in self.indices}) != len(self.indices):
            raise ValueError("bucket names must be unique")
        bounds, offset = [], 0
        for index in self.indices:
            bounds.append((offset, offset + len(index)))
            offset += len(index)
        self.bounds = tuple(bounds)

    def __len__(self) -> int:
        return self.bounds[-1][1] if self.bounds else 0


def record_local_supports(store, quality, rule: str = "default") -> tuple[list[RecordLocalSupports], dict]:
    """Buckets of one store under ``rule`` (``default`` >= 2 s runs, ``single_second`` >= 1 s)."""
    grain = float(store.grain_seconds)
    good = quality.keep
    codes = np.asarray(store.recording_codes, dtype=np.int64)
    boundary = np.r_[0, np.flatnonzero(codes[1:] != codes[:-1]) + 1, len(codes)]
    summary = dict(source_dataset_id=store.dataset_id, stored_grains=len(codes), kept_grains=int(good.sum()),
                   rejected_grains=int((~good).sum()), good_runs=0, discarded_short_runs=0,
                   discarded_short_seconds=0.0)
    minimum = MINIMUM_RUN_SECONDS[rule]
    buckets: dict[float, dict] = {}
    for begin, end in zip(boundary[:-1], boundary[1:]):
        changes = np.diff(np.r_[False, good[begin:end], False].astype(np.int8))
        for lo, hi in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
            start, stop = int(begin + lo), int(begin + hi)
            seconds = (stop - start) * grain
            summary["good_runs"] += 1
            if seconds < minimum:
                summary["discarded_short_runs"] += 1
                summary["discarded_short_seconds"] += seconds
                continue
            support = min(32.0, seconds)
            bucket = buckets.setdefault(support, dict(starts=[], seconds=0.0))
            bucket["starts"].extend(range(start, stop - int(support / grain) + 1))
            bucket["seconds"] += seconds
    summary["candidate_supports"] = sum(len(item["starts"]) for item in buckets.values())
    summary["candidate_union_hours"] = sum(item["seconds"] for item in buckets.values()) / 3600
    summary["union_rejected_supports"] = 0
    indices = []
    for seconds, item in sorted(buckets.items()):
        width = int(seconds / grain)
        candidates = np.asarray(item["starts"], dtype=np.int64)
        starts = quality.valid_starts(candidates, width)
        summary["union_rejected_supports"] += len(candidates) - len(starts)
        if not len(starts):
            continue
        covered = width + np.minimum(np.diff(starts), width).sum()
        indices.append(RecordLocalSupports(store, seconds, starts, float(covered) * grain / 3600, quality))
    summary["admitted_union_hours"] = sum(index.independent_hours for index in indices)
    summary["buckets"] = [dict(name=index.name, supports=len(index), samples=index.samples,
                               independent_hours=index.independent_hours) for index in indices]
    return indices, summary


def open_corpus(corpus: dict, store_root: str | Path, quality_root: str | Path, *, rule: str = "default",
                split_root: str | Path | None = None) -> tuple[MultiCorpusSupports, np.ndarray, np.ndarray, list[dict]]:
    """Open the stores (then banks) of a corpus JSON; return the corpus, train rows, held rows, store summaries.

    Every store subject must be a pretrain or dev subject of the store's split.
    """
    from opview.data.banks import open_signal_banks
    from opview.data.quality import BankQualityIndex, QualityIndex
    from opview.data.store import Store

    store_root, quality_root = Path(store_root), Path(quality_root)
    split_root = Path(split_root) if split_root else Path(__file__).resolve().parent / "corpora" / "splits"
    indices, pretrain_rows, summaries = [], [], []
    for row in corpus["stores"]:
        store = Store(store_root / row["store"])
        quality = QualityIndex(quality_root / f"{row['dataset_id']}.npz", store)
        buckets, summary = record_local_supports(store, quality, rule)
        split = json.loads((split_root / row["split"]).read_text())
        pretrain = set(split["pretrain"])
        unknown = sorted(set(store.subjects) - pretrain - set(split["dev"]))
        if unknown:
            raise ValueError(f"{row['dataset_id']}: store subjects in neither the pretrain nor the dev split: "
                             f"{unknown[:5]} ({len(unknown)} of {len(store.subjects)})")
        is_pretrain = np.asarray([subject in pretrain for subject in store.subjects])
        for index in buckets:
            pretrain_rows.append(is_pretrain[store.subject_codes[index.starts]])
        indices.extend(buckets)
        summaries.append(summary)
    corpus_supports = MultiCorpusSupports(indices)
    flat = np.arange(len(corpus_supports), dtype=np.int64)
    selected = np.concatenate(pretrain_rows) if pretrain_rows else np.zeros(0, dtype=bool)
    train, held = flat[selected], flat[~selected]
    banks = corpus.get("banks", [])
    if banks:
        paths = [store_root / row["bank"] / "manifest.json" for row in banks]
        overlays = {row["dataset_id"]: BankQualityIndex(quality_root / "banks" / f"{row['dataset_id']}.npz", path)
                    for row, path in zip(banks, paths)}
        bank_corpus, bank_train, bank_held = open_signal_banks(paths, overlays)
        offset = len(corpus_supports)
        corpus_supports = MultiCorpusSupports((*corpus_supports.indices, *bank_corpus.indices))
        train, held = np.r_[train, bank_train + offset], np.r_[held, bank_held + offset]
    return corpus_supports, train, held, summaries
