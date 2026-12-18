"""Generic raw -> store path shared by the per-family builders.

A family module supplies a ``Corpus``: a scan that lists recordings (with their
channel names and lengths) and a loader that returns one recording in µV at its
native rate. ``build_store`` resolves the montage, keeps only the split's
pretrain and dev subjects, filters/resamples each recording once and writes the
complete grain grid.
"""
from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

from .. import geometry, preprocess
from ..store import Recording, write_store

MINIMUM_MATCHED_CHANNELS = 4
GRAIN_SECONDS = 4


@dataclass(frozen=True)
class SourceRecording:
    """One continuous recording (or one trial member of a file), described without loading it."""

    recording_id: str
    subject_id: str
    session_id: str
    run_id: str
    path: Path
    member: str
    source_rate_hz: float
    source_samples: int
    channel_names: tuple[str, ...]
    reference: str = "unknown"
    channel_identity_source: str = "channel_names"


Loader = Callable[[Path, str], np.ndarray]


@dataclass
class Corpus:
    dataset_id: str
    roots: Sequence[Path]
    scan: Callable[[Sequence[Path]], list[SourceRecording]]
    load: Loader
    reference: str = "unknown"
    _scanned: list[SourceRecording] | None = field(default=None, repr=False)

    def recordings(self) -> list[SourceRecording]:
        if self._scanned is None:
            found = sorted(self.scan(self.roots), key=lambda r: r.recording_id)
            ids = [r.recording_id for r in found]
            if not found or len(set(ids)) != len(ids):
                raise ValueError(f"{self.dataset_id}: empty scan or duplicate recording ids")
            self._scanned = found
        return self._scanned


@dataclass(frozen=True)
class Montage:
    """Electrode positions per recording, plus the route that produced them."""

    positions: Mapping[str, Mapping[str, np.ndarray]]
    route: str = "standard_1005"


def template_montage(sources: Sequence[SourceRecording],
                     table: Mapping[str, np.ndarray] | None = None, route: str = "standard_1005") -> Montage:
    table = geometry.standard_1005_positions() if table is None else table
    return Montage({s.recording_id: table for s in sources}, route)


def match_montage(names: Sequence[str], positions: Mapping[str, np.ndarray]
                  ) -> tuple[list[int], list[str], np.ndarray]:
    """Slots, canonical names and unit-sphere float32 coordinates of the named channels with a position."""
    slots, matched, points = [], [], []
    for slot, name in enumerate(names):
        key = geometry.normalize_channel(name)
        if key in positions and key not in matched:
            slots.append(slot)
            matched.append(key)
            points.append(np.asarray(positions[key], dtype=np.float64))
    if len(slots) < MINIMUM_MATCHED_CHANNELS:
        raise ValueError(f"only {len(slots)} of {len(names)} channels have a position")
    unit = geometry.unit_sphere(np.asarray(points))
    if len({tuple(row) for row in np.round(unit.astype(np.float64), 6).tolist()}) != len(unit):
        raise ValueError("two channels share one position")
    return slots, matched, unit


def split_subjects(sources: Sequence[SourceRecording], split: Mapping) -> list[SourceRecording]:
    """Keep pretrain and dev subjects; the scanned cohort must be the split's cohort."""
    observed = {str(s.subject_id) for s in sources}
    if observed != set(split["subjects"]):
        raise ValueError(f"{split['dataset_id']}: scanned subjects {sorted(observed ^ set(split['subjects']))[:8]} "
                         "differ from the split cohort")
    keep = set(split["train"])
    return [s for s in sources if str(s.subject_id) in keep]


class RecordingRenderer:
    """Loads, filters, gates and resamples one recording at a time, in store order."""

    def __init__(self, corpus: Corpus, sources: Mapping[str, SourceRecording], slots: Mapping[str, list[int]],
                 grain_samples: int) -> None:
        self.corpus, self.sources, self.slots = corpus, sources, slots
        self.grain_samples = grain_samples
        self.current: str | None = None
        self.buffer: np.ndarray | None = None
        self.medians: dict[str, float] = {}

    def __call__(self, recording: Recording, source_start: int, source_span: int) -> np.ndarray:
        source = self.sources[recording.recording_id]
        if recording.recording_id != self.current:
            raw = np.asarray(self.corpus.load(source.path, source.member), dtype=np.float64)
            raw = raw[self.slots[recording.recording_id]]
            if raw.shape[1] != source.source_samples:
                raise ValueError(f"{source.recording_id}: loaded {raw.shape[1]} samples, scanned {source.source_samples}")
            raw = preprocess.preprocess_recording(raw, source.source_rate_hz)
            self.medians[source.recording_id] = preprocess.check_amplitude(raw, source.recording_id)
            self.buffer = preprocess.resample_recording(raw, source.source_rate_hz)
            self.current = recording.recording_id
        start = preprocess.target_start(source_start, source.source_rate_hz)
        return self.buffer[:, start:start + self.grain_samples]


def build_store(
    corpus: Corpus,
    destination: str | Path,
    split: Mapping,
    *,
    grain_seconds: int = GRAIN_SECONDS,
    montage: Callable[[Sequence[SourceRecording]], Montage] = template_montage,
    exclude: Sequence[str] = (),
) -> dict:
    """Write one store from a corpus and its three-way split; returns the build report.

    Channels are the sorted intersection of the matched names of every
    recording. Recordings below 150 Hz cannot carry the 75 Hz low-pass and are
    skipped, as are recordings shorter than one grain.
    """
    destination = Path(destination)
    sources = [s for s in split_subjects(corpus.recordings(), split) if s.recording_id not in set(exclude)]
    resolved = montage(sources)
    matched = {s.recording_id: match_montage(s.channel_names, resolved.positions[s.recording_id]) for s in sources}
    channel_names = sorted(set.intersection(*(set(names) for _, names, _ in matched.values())))
    if len(channel_names) < MINIMUM_MATCHED_CHANNELS:
        raise ValueError(f"{corpus.dataset_id}: only {len(channel_names)} channels common to every recording")
    slots, stack = {}, []
    for s in sources:
        slot_list, names, points = matched[s.recording_id]
        lookup = {name: (slot, point) for name, slot, point in zip(names, slot_list, points)}
        slots[s.recording_id] = [lookup[name][0] for name in channel_names]
        stack.append(np.stack([lookup[name][1] for name in channel_names]).astype(np.float32))
    stack = np.stack(stack)
    # A channel identity resting on anything but header names (row order, channels.tsv) names the store's source.
    coordinate_source = min((s.channel_identity_source for s in sources
                             if s.channel_identity_source != "channel_names"), default=resolved.route)
    if coordinate_source == "standard_1005":
        if not all(np.array_equal(stack[0], item) for item in stack[1:]):
            raise ValueError(f"{corpus.dataset_id}: one template gave different coordinates")
        coordinates = stack[0]
    else:
        # One channel table for many heads: the per-electrode median direction (applied to
        # every non-template source, which re-rounds even identical template rows).
        coordinates = geometry.unit_sphere(np.median(stack.astype(np.float64), axis=0))

    grain_samples = preprocess.TARGET_SAMPLE_RATE_HZ * grain_seconds
    recordings, kept, skipped_short, low_rate = [], {}, 0, []
    for s in sources:
        if s.source_rate_hz < 2.0 * preprocess.LOW_PASS_HZ:
            low_rate.append(s.recording_id)
            continue
        span = int(round(s.source_rate_hz * grain_seconds))
        up, down = preprocess.resample_ratio(s.source_rate_hz)
        count = min(s.source_samples // span, ((s.source_samples * up + down - 1) // down) // grain_samples)
        if count < 1:
            skipped_short += 1
            continue
        recordings.append(Recording(
            recording_id=s.recording_id, subject_id=s.subject_id, session_id=s.session_id, run_id=s.run_id,
            source_sample_rate_hz=float(s.source_rate_hz), source_sample_count=count * span,
            reference=s.reference if s.reference not in ("", "unknown") else corpus.reference,
            source_path=_relative(s.path, corpus.roots)))
        kept[s.recording_id] = s
    if not recordings or len(low_rate) > 0.2 * (len(recordings) + len(low_rate)):
        raise ValueError(f"{corpus.dataset_id}: {len(recordings)} usable recordings, {len(low_rate)} below 150 Hz")

    renderer = RecordingRenderer(corpus, kept, slots, grain_samples)
    partial = destination.with_name(destination.name + ".partial")
    if destination.exists() or partial.exists():
        raise FileExistsError(destination)
    try:
        write_store(partial, dataset_id=corpus.dataset_id, recordings=recordings, channel_names=channel_names,
                    channel_coordinates=coordinates, coordinate_frame="head", coordinate_units="unit_sphere",
                    coordinate_source=coordinate_source, grain_seconds=grain_seconds,
                    preprocessing_contract_id=preprocess.PREPROCESSING_CONTRACT_ID, render=renderer)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    os.replace(partial, destination)
    windows = sum(r.source_sample_count // int(round(r.source_sample_rate_hz * grain_seconds)) for r in recordings)
    medians = sorted(renderer.medians.values())
    return dict(
        dataset_id=corpus.dataset_id, recordings=len(recordings), windows=windows,
        channels=len(channel_names), channel_names=channel_names, grain_seconds=grain_seconds,
        independent_hours=round(windows * grain_seconds / 3600, 3), coordinate_source=coordinate_source,
        coordinate_route=resolved.route, skipped_short=skipped_short, excluded_low_sample_rate=low_rate,
        median_abs_uv=round(float(np.median(medians)), 4), median_abs_uv_range=[round(medians[0], 4), round(medians[-1], 4)],
        **build_fields(split))


def build_fields(split: Mapping) -> dict:
    """Split and preprocessing fields every store report carries."""
    from ..splits import split_sha256

    return dict(
        preprocessing_contract_id=preprocess.PREPROCESSING_CONTRACT_ID, sample_rate_hz=preprocess.TARGET_SAMPLE_RATE_HZ,
        high_pass_hz=preprocess.HIGH_PASS_HZ, low_pass_hz=preprocess.LOW_PASS_HZ, notch_hz=list(preprocess.NOTCH_HZ),
        subject_split_manifest_sha256=split_sha256(split), subject_split_study_id=split["study_id"],
        pretrain_subject_count=len(split["pretrain"]), dev_subject_count=len(split["dev"]),
        test_subject_count=len(split["test"]), library_versions=library_versions())


def library_versions() -> dict:
    import mne
    import scipy

    return dict(numpy=np.__version__, scipy=scipy.__version__, mne=mne.__version__)


def write_report(report: Mapping, destination: str | Path) -> Path:
    """``<parent>/<dataset_id>.report.json`` next to the store directory."""
    destination = Path(destination)
    path = destination.parent / f"{destination.name}.report.json"
    path.write_text(json.dumps(dict(report), indent=2, sort_keys=True, default=str) + "\n")
    return path


def _relative(path: Path, roots: Sequence[Path]) -> str:
    path = Path(path)
    root = next((Path(r) for r in roots if path.is_relative_to(Path(r))), path.parent.parent)
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return f"{path.parent.name}/{path.name}"


class ScanCache:
    """Per-file scan results keyed by size and mtime (MAT files must be parsed to be scanned)."""

    def __init__(self, path: Path | None) -> None:
        self.path = Path(path) if path else None
        self.entries = json.loads(self.path.read_text()) if self.path and self.path.exists() else {}

    @staticmethod
    def _key(path: Path) -> dict:
        stat = path.stat()
        return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}

    def get(self, path: Path):
        entry = self.entries.get(str(path))
        return entry["members"] if entry and entry.get("key") == self._key(path) else None

    def put(self, path: Path, members) -> None:
        self.entries[str(path)] = {"key": self._key(path), "members": members}

    def flush(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.entries, sort_keys=True))


def identifier(text: str) -> str:
    """A filesystem name reduced to the characters store identifiers allow."""
    cleaned = "".join(c if c.isalnum() or c in "._-" else "-" for c in str(text))
    return cleaned.strip("-") or "x"


__all__ = ["SourceRecording", "Corpus", "ScanCache", "Montage", "template_montage", "match_montage", "split_subjects",
           "RecordingRenderer", "build_store", "build_fields", "library_versions", "write_report",
           "identifier", "GRAIN_SECONDS", "MINIMUM_MATCHED_CHANNELS"]
