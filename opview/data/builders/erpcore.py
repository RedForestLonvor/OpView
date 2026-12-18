"""ERP CORE stores (P3, N170, MMN, N2pc, N400, Flanker): 30 EEG channels at 1024 Hz.

The flanker acquisition serves both ERN and LRP and is stored once. Coordinates
are the dataset's electrodes.tsv (EEGLAB ALS, mm) turned into MNE head RAS
metres; channel order is the file's own. Same preprocessing as every store.
"""
from __future__ import annotations

import csv
import json
import os
import shutil
from pathlib import Path
from typing import Mapping

import numpy as np

from .. import geometry, preprocess
from ..store import Recording, write_store
from .common import build_fields

TASKS = {"p3": "P3", "n170": "N170", "mmn": "MMN", "n2pc": "N2pc", "n400": "N400", "flanker": "ERN"}
SUBJECTS = tuple(f"{i:03d}" for i in range(1, 41))
CHANNELS = ("FP1", "F3", "F7", "FC3", "C3", "C5", "P3", "P7", "P9", "PO7", "PO3", "O1", "OZ", "PZ", "CPZ",
            "FP2", "FZ", "F4", "F8", "FC4", "FCZ", "CZ", "C4", "C6", "P4", "P8", "P10", "PO8", "PO4", "O2")
SOURCE_RATE_HZ = 1024
UNIT_TO_UV = {"uv": 1.0, "microv": 1.0, "mv": 1e3, "v": 1e6}
COORDINATE_SOURCE = "erpcore-eeglab-als-to-mne-head-ras-v1"


def source_paths(raw_root: Path, task: str) -> dict[str, Path]:
    """``<raw>/moabb/MNE-erpcore<task>2021-data/sub-XXX/eeg/sub-XXX_task-<TASK>_eeg.fdt`` for all 40 people."""
    native = TASKS[task]
    root = Path(raw_root) / "moabb" / f"MNE-erpcore{native.lower()}2021-data"
    found = {p.parent.parent.name.removeprefix("sub-"): p for p in root.glob(f"sub-*/eeg/sub-*_task-{native}_eeg.fdt")}
    if set(found) != set(SUBJECTS):
        raise FileNotFoundError(f"{root}: expected 40 ERP CORE participants")
    return {s: found[s] for s in SUBJECTS}


def _tsv(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return [{k: (v or "").strip() for k, v in row.items()} for row in csv.DictReader(handle, delimiter="\t")]


class FdtRecording:
    """One ERP CORE acquisition: EEG rows of the sample-major float32 FDT, in µV, plus coordinates."""

    def __init__(self, fdt: Path) -> None:
        prefix = str(fdt)[: -len("_eeg.fdt")]
        meta = json.loads(Path(prefix + "_eeg.json").read_text())
        channels = _tsv(Path(prefix + "_channels.tsv"))
        electrodes = {row["name"]: row for row in _tsv(Path(prefix + "_electrodes.tsv"))}
        if float(meta["SamplingFrequency"]) != SOURCE_RATE_HZ or meta["EEGReference"] != "CMS":
            raise ValueError(f"{fdt}: unexpected ERP CORE acquisition")
        self.path = fdt
        self.n_source_channels = len(channels)
        self.eeg_rows = [i for i, row in enumerate(channels) if row["type"].upper() == "EEG"]
        names = [channels[i]["name"] for i in self.eeg_rows]
        self.channel_names = tuple(n.strip().upper() for n in names)
        if self.channel_names != CHANNELS:
            raise ValueError(f"{fdt}: ERP CORE channel order changed")
        self.scale = [UNIT_TO_UV[channels[i]["units"].replace("µ", "u").replace("μ", "u").casefold()]
                      for i in self.eeg_rows]
        self.n_samples = fdt.stat().st_size // (4 * self.n_source_channels)
        if self.n_samples != float(meta["RecordingDuration"]) * SOURCE_RATE_HZ:
            raise ValueError(f"{fdt}: FDT length disagrees with RecordingDuration")
        als = np.asarray([[float(electrodes[n][axis]) for axis in "xyz"] for n in names], dtype=np.float64)
        self.coordinates = geometry.erpcore_als_mm_to_ras_m(als)

    def read(self) -> np.ndarray:
        frames = np.fromfile(self.path, dtype="<f4").reshape(self.n_samples, self.n_source_channels)
        values = frames[:, self.eeg_rows].T.astype(np.float32, copy=True)
        for row, factor in enumerate(self.scale):
            if factor != 1.0:
                values[row] *= np.float32(factor)
        return values


def build_task(raw_root: Path, destination: str | Path, split: Mapping, task: str) -> dict:
    """Write ``erpcore_<task>`` with the split's pretrain and dev people; 4 s grains."""
    dataset_id = f"erpcore_{task}"
    if split["dataset_id"] != dataset_id or list(split["subjects"]) != list(SUBJECTS):
        raise ValueError(f"{dataset_id}: split must cover the 40-person ERP CORE cohort")
    paths = source_paths(raw_root, task)
    opened = {s: FdtRecording(paths[s]) for s in split["train"]}
    coordinates = next(iter(opened.values())).coordinates
    if any(not np.array_equal(r.coordinates, coordinates) for r in opened.values()):
        raise ValueError(f"{dataset_id}: coordinate tables differ between participants")
    recordings, by_id = [], {}
    for subject, recording in opened.items():
        rid = f"{dataset_id}:{subject}:task-{TASKS[task]}"
        recordings.append(Recording(rid, subject, "1", TASKS[task], float(SOURCE_RATE_HZ), recording.n_samples,
                                    "CMS", Path(paths[subject]).relative_to(Path(raw_root) / "moabb").as_posix()))
        by_id[rid] = recording
    medians: dict[str, float] = {}
    state: dict = {}

    def render(recording: Recording, source_start: int, source_span: int) -> np.ndarray:
        if state.get("id") != recording.recording_id:
            filtered = preprocess.preprocess_recording(by_id[recording.recording_id].read(), SOURCE_RATE_HZ)
            medians[recording.recording_id] = preprocess.check_amplitude(filtered, recording.recording_id)
            state.update(id=recording.recording_id, buffer=preprocess.resample_recording(filtered, SOURCE_RATE_HZ))
        start = source_start // 4
        return state["buffer"][:, start:start + 1024]

    destination = Path(destination)
    partial = destination.with_name(destination.name + ".partial")
    if destination.exists() or partial.exists():
        raise FileExistsError(destination)
    try:
        write_store(partial, dataset_id=dataset_id, recordings=recordings, channel_names=CHANNELS,
                    channel_coordinates=coordinates, coordinate_frame="mne-head-ras", coordinate_units="m",
                    coordinate_source=COORDINATE_SOURCE, grain_seconds=4,
                    preprocessing_contract_id=preprocess.PREPROCESSING_CONTRACT_ID, render=render)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    os.replace(partial, destination)
    windows = sum(r.source_sample_count // 4096 for r in recordings)
    return dict(dataset_id=dataset_id, recordings=len(recordings), windows=windows, channels=len(CHANNELS),
                channel_names=list(CHANNELS), grain_seconds=4, independent_hours=round(windows * 4 / 3600, 3),
                coordinate_source=COORDINATE_SOURCE, reference="CMS; no offline re-reference",
                filtered_recording_median_abs_uv=medians, **build_fields(split))


DATASETS = tuple(f"erpcore_{task}" for task in TASKS)


def build(dataset_id: str, raw_root: str | Path, split: Mapping, destination: str | Path,
          cache_root: str | Path | None = None) -> dict:
    """Write ``destination/<dataset_id>`` and return its report."""
    return build_task(Path(raw_root), Path(destination) / dataset_id, split, dataset_id.removeprefix("erpcore_"))


__all__ = ["TASKS", "SUBJECTS", "CHANNELS", "DATASETS", "build", "build_task", "source_paths", "FdtRecording"]
