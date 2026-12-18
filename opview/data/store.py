"""Continuous label-free store: one directory per source, µV at 256 Hz.

``x.npy`` holds a complete non-overlapping grid of grains (``[N, C, grain·256]``)
cut from sample 0 of each recording; consecutive grains of one recording join
seamlessly because each recording was filtered and resampled once, then sliced.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from opview.data.geometry import gsn_hydrocel_256_unit

ARRAY_FILES = {
    "waveform": "x.npy",
    "subject_codes": "subject_codes.npy",
    "recording_codes": "recording_codes.npy",
    "source_start_sample": "source_start_sample.npy",
    "valid_samples": "valid_samples.npy",
    "channel_validity": "channel_valid.npy",
    "channel_coordinates": "channel_coordinates.npy",
}
JSON_FILES = {
    "subject_namespace": "subjects.json",
    "recording_namespace": "recordings.json",
    "channel_table": "channels.json",
}
# Stores whose recorded GSN-HydroCel-256 directions were taken in the fiducial head frame.
GSN_HEAD_FRAME_STORES = ("mamem1", "mamem2")


class Store:
    """Read-only, memory-mapped view of one continuous store."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        m = self.manifest
        name = lambda role, default: m.get("files", {}).get(role, {}).get("name", default)  # noqa: E731
        self.dataset_id: str = m["dataset_id"]
        self.sample_rate_hz = float(m["sample_rate_hz"])
        self.grain_seconds = float(m["window_seconds"])
        self.grain_samples = int(m["sample_count"])
        self.channel_count = int(m["channel_count"])
        self.signal_unit: str = m["signal_unit"]
        self.preprocessing_contract_id: str = m["preprocessing_contract_id"]
        self.coordinate_frame: str = m["coordinate_frame"]
        self.coordinate_units: str = m["coordinate_units"]
        self.coordinate_source: str = m["coordinate_source"]
        self.x = np.load(self.root / name("waveform", "x.npy"), mmap_mode="r", allow_pickle=False)
        load = lambda role: np.load(self.root / name(role, ARRAY_FILES[role]), allow_pickle=False)  # noqa: E731
        self.subject_codes = load("subject_codes")
        self.recording_codes = load("recording_codes")
        self.source_start_sample = load("source_start_sample")
        self._coordinates = load("channel_coordinates")
        read = lambda role: json.loads((self.root / name(role, JSON_FILES[role])).read_text())  # noqa: E731
        self.subjects: list[str] = [row["local_id"] for row in read("subject_namespace")["subjects"]]
        self.recordings: list[dict] = read("recording_namespace")["recordings"]
        self.channel_names: tuple[str, ...] = tuple(
            str(n).strip().upper() for n in read("channel_table")["channel_names"])
        self.recording_ids: tuple[str, ...] = tuple(r["recording_id"] for r in self.recordings)
        self.recording_source_rates_hz: tuple[float, ...] = tuple(
            float(r["source_sample_rate_hz"]) for r in self.recordings)
        # Source-rate samples per grain, per recording code.
        self.source_spans = np.asarray(
            [round(rate * self.grain_seconds) for rate in self.recording_source_rates_hz], dtype=np.int64)
        if self.x.shape != (len(self.subject_codes), self.channel_count, self.grain_samples):
            raise ValueError(f"{self.root}: x.npy shape {self.x.shape} disagrees with the manifest")

    @property
    def grains(self) -> int:
        return int(self.x.shape[0])

    def __len__(self) -> int:
        return self.grains

    @property
    def subject_namespaces(self) -> tuple[str, ...]:
        """``'["<dataset_id>","<local_id>"]'`` per subject code, as written in subjects.json."""
        return tuple(json.dumps([self.dataset_id, s], separators=(",", ":"), ensure_ascii=True)
                     for s in self.subjects)

    def subject(self, grain: int) -> str:
        return self.subjects[int(self.subject_codes[grain])]

    def recording_id(self, grain: int) -> str:
        return self.recording_ids[int(self.recording_codes[grain])]

    def coordinates(self) -> np.ndarray:
        """Channel coordinates (float32 copy): unit vectors, or metres for ERP CORE.

        The stored array, except for MAMEM I/II, which read the template's own-frame directions
        (``geometry.gsn_hydrocel_256_unit``) instead of the head-frame ones they recorded.
        """
        if self.dataset_id in GSN_HEAD_FRAME_STORES:
            return gsn_hydrocel_256_unit(self.channel_names)
        return np.array(self._coordinates, dtype=np.float32, order="C", copy=True)

    def contiguous(self, start: int, n: int) -> np.ndarray:
        """Join grains ``[start, start+n)`` of one recording into one ``[C, n·grain_samples]`` signal."""
        if n < 1 or start < 0 or start + n > self.grains:
            raise IndexError((start, n))
        codes = self.recording_codes[start:start + n]
        starts = self.source_start_sample[start:start + n].astype(np.int64)
        span = self.source_spans[int(codes[0])]
        if codes.min() != codes.max() or not np.array_equal(starts, starts[0] + span * np.arange(n)):
            raise ValueError(f"{self.dataset_id}: grains [{start}, {start + n}) are not one contiguous run")
        signal = np.empty((self.channel_count, n * self.grain_samples), dtype=np.float32)
        signal.reshape(self.channel_count, n, self.grain_samples)[...] = self.x[start:start + n].transpose(1, 0, 2)
        if not np.isfinite(signal).all():
            raise ValueError(f"{self.dataset_id}: non-finite samples in grains [{start}, {start + n})")
        return signal


@dataclass(frozen=True)
class Recording:
    """One source recording entering a store."""

    recording_id: str
    subject_id: str
    session_id: str
    run_id: str
    source_sample_rate_hz: float
    source_sample_count: int
    reference: str
    source_path: str
    signal_unit: str = "uV"


# render(recording, source_start_sample, source_span) -> float32 [C, grain_samples]
Renderer = Callable[[Recording, int, int], np.ndarray]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 23):
            digest.update(block)
    return digest.hexdigest()


def write_store(
    destination: str | Path,
    *,
    dataset_id: str,
    recordings: Sequence[Recording],
    channel_names: Sequence[str],
    channel_coordinates: np.ndarray,
    coordinate_frame: str,
    coordinate_units: str,
    coordinate_source: str,
    grain_seconds: int,
    preprocessing_contract_id: str,
    render: Renderer,
    sample_rate_hz: int = 256,
) -> Path:
    """Render every complete grain of every recording and write the store files.

    Recordings are written in sorted ``recording_id`` order; subject codes
    follow sorted subject ids. The manifest lists each file's sha256.
    """
    root = Path(destination)
    if root.exists():
        raise FileExistsError(root)
    recordings = sorted(recordings, key=lambda r: r.recording_id)
    subjects = sorted({r.subject_id for r in recordings})
    names = [str(n).strip().upper() for n in channel_names]
    coordinates = np.asarray(channel_coordinates, dtype=np.float32)
    grain_samples = int(round(sample_rate_hz * grain_seconds))
    subject_code = {subject: code for code, subject in enumerate(subjects)}
    grid = []
    for code, recording in enumerate(recordings):
        span = int(round(recording.source_sample_rate_hz * grain_seconds))
        grid.extend((code, start, span) for start in range(0, recording.source_sample_count - span + 1, span))
    root.mkdir(parents=True)
    x = np.lib.format.open_memmap(root / "x.npy", mode="w+", dtype=np.float32,
                                  shape=(len(grid), len(names), grain_samples))
    subject_codes = np.empty(len(grid), dtype=np.int32)
    recording_codes = np.empty(len(grid), dtype=np.int32)
    starts = np.empty(len(grid), dtype=np.int64)
    for index, (code, start, span) in enumerate(grid):
        rendered = np.asarray(render(recordings[code], start, span), dtype=np.float32)
        if rendered.shape != (len(names), grain_samples) or not np.isfinite(rendered).all():
            raise ValueError(f"{recordings[code].recording_id}@{start}: bad rendered grain {rendered.shape}")
        x[index] = rendered
        subject_codes[index] = subject_code[recordings[code].subject_id]
        recording_codes[index] = code
        starts[index] = start
    x.flush()
    del x
    arrays = {
        "subject_codes": subject_codes,
        "recording_codes": recording_codes,
        "source_start_sample": starts,
        "valid_samples": np.full(len(grid), grain_samples, dtype=np.int32),
        "channel_validity": np.ones(len(names), dtype=np.uint8),
        "channel_coordinates": coordinates,
    }
    for role, value in arrays.items():
        np.save(root / ARRAY_FILES[role], value, allow_pickle=False)
    tables = {
        "subject_namespace": {"dataset_id": dataset_id, "subjects": [
            {"code": code, "local_id": subject,
             "namespaced_id": json.dumps([dataset_id, subject], separators=(",", ":"))}
            for code, subject in enumerate(subjects)]},
        "recording_namespace": {"dataset_id": dataset_id, "recordings": [
            {"code": code, "recording_id": r.recording_id, "subject_code": subject_code[r.subject_id],
             "subject_id": r.subject_id, "session_id": r.session_id, "run_id": r.run_id,
             "source_sample_rate_hz": r.source_sample_rate_hz, "source_sample_count": r.source_sample_count,
             "signal_unit": r.signal_unit, "reference": r.reference, "source_path": r.source_path}
            for code, r in enumerate(recordings)]},
        "channel_table": {"coordinate_frame": coordinate_frame, "coordinate_units": coordinate_units,
                          "coordinate_source": coordinate_source, "channel_names": names},
    }
    for role, value in tables.items():
        (root / JSON_FILES[role]).write_text(json.dumps(value, indent=1, sort_keys=True) + "\n")
    files = {role: {"name": name, "sha256": _sha256(root / name), "size_bytes": (root / name).stat().st_size}
             for role, name in sorted({**ARRAY_FILES, **JSON_FILES}.items())}
    manifest = {
        "dataset_id": dataset_id, "window_count": len(grid), "recording_count": len(recordings),
        "subject_count": len(subjects), "channel_count": len(names), "sample_count": grain_samples,
        "sample_rate_hz": sample_rate_hz, "window_seconds": grain_seconds, "signal_unit": "uV",
        "preprocessing_contract_id": preprocessing_contract_id, "coordinate_frame": coordinate_frame,
        "coordinate_units": coordinate_units, "coordinate_source": coordinate_source, "files": files,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return root


__all__ = ["Store", "Recording", "Renderer", "write_store", "ARRAY_FILES", "JSON_FILES"]
