"""Signal banks: whole accepted records (µV, 256 Hz) read as fixed-length crops.

A row is one (record, offset) pair. The sampler chooses rows; QC drops crops that touch
a rejected 1 s grain. Electrode positions come from the channel names (``bank_coordinates``).
CHB-MIT records are grouped by their ordered source channel rows (one bucket per montage).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from opview.data.geometry import standard_1005_085
from opview.data.supports import CorpusSpec, MultiCorpusSupports

RATE_HZ = 256
SUPPORT_SECONDS = {"mi_bmpi": 3.0, "dong2023": 5.0, "milimb_eeg": 4.0, "dicis_eegfmmi": 3.0, "mamem3": 32.0,
                   "ds003810": 32.0, "bnci2014_004": 7.0, "sleep_edfx_cassette": 32.0,
                   "sleep_edfx_telemetry": 32.0, "chbmit": 32.0}


def chbmit_montage_key(record: dict) -> str:
    """Identity of a CHB-MIT record's ordered source channel rows."""
    rows = record["channels"]
    return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]


def bank_coordinates(manifest: dict) -> np.ndarray | None:
    """``standard_1005_085`` of the bank's channel names, or None for a coordinate-free bank.

    The positions the manifests record (fiducial head frame or unscaled template metres) are not read.
    """
    if manifest["format"].startswith("coordinate_free"):
        return None
    return standard_1005_085(manifest["channel_names"])


class SignalBankIndex:
    """Crops of one bank (or one CHB-MIT montage group); MI-BMPI advances by 1 sample, others by 1 s."""

    def __init__(self, manifest_path: str | Path, *, chbmit_montage: str | None = None, quality=None) -> None:
        path = Path(manifest_path)
        manifest = json.loads(path.read_text())
        self.manifest_path = path
        self.source_dataset_id = self.name = str(manifest["dataset_id"])
        self.quality = quality
        self.samples = int(round(SUPPORT_SECONDS[self.name] * RATE_HZ))
        records = [row for row in manifest["records"] if row.get("status") == "accepted"]
        if self.name == "chbmit":
            records = [row for row in records if chbmit_montage_key(row) == chbmit_montage]
            self.channels = len(records[0]["channels"])
            self.name = f"chbmit::montage-{chbmit_montage}"
        else:
            self.channels = len(manifest["channel_names"])
        self._coordinates = bank_coordinates(manifest)
        self.stride = 1 if self.name == "mi_bmpi" else RATE_HZ
        self.records = records
        self.paths = [path.parent / row["signal_path"] for row in records]
        short = [row["recording_id"] for row in records if int(row["samples"]) < self.samples]
        if short:
            raise ValueError(f"{self.name}: records shorter than one {self.samples}-sample crop: {short[:5]}")
        counts = [1 + (int(row["samples"]) - self.samples) // self.stride for row in records]
        self._ends = np.cumsum(counts, dtype=np.int64)
        self._begins = np.r_[np.int64(0), self._ends[:-1]]

    def __len__(self) -> int:
        return int(self._ends[-1])

    def locate(self, row: int) -> tuple[int, int]:
        """(record number, sample offset) of a row."""
        record = int(np.searchsorted(self._ends, int(row), side="right"))
        return record, (int(row) - int(self._begins[record])) * self.stride

    def partition_rows(self, partition: str) -> np.ndarray:
        """Rows of ``pretrain`` or ``dev`` records that pass QC."""
        ranges = []
        for record, begin, end in zip(self.records, self._begins, self._ends):
            if record["partition"] != partition:
                continue
            rows = np.arange(begin, end, dtype=np.int64)
            if self.quality is not None:
                offsets = self.quality.valid_starts(record["recording_id"], (rows - begin) * self.stride, self.samples)
                rows = begin + offsets // self.stride
            ranges.append(rows)
        return np.concatenate(ranges) if ranges else np.empty(0, dtype=np.int64)

    def coordinates(self) -> np.ndarray | None:
        return self._coordinates

    def signal(self, row: int) -> np.ndarray:
        number, start = self.locate(row)
        if self.quality is not None:
            return self.quality.signal(str(self.records[number]["recording_id"]), start, self.samples)
        data = np.load(self.paths[number], mmap_mode="r", allow_pickle=False)
        return np.array(data[:, start:start + self.samples], dtype=np.float32, order="C")

    def union_hours(self, rows: np.ndarray) -> float:
        """Exact union of the selected crops, so overlapping crops are not counted twice."""
        rows = np.unique(np.asarray(rows, dtype=np.int64))
        total = 0
        for begin, end in zip(self._begins, self._ends):
            selected = rows[np.searchsorted(rows, begin):np.searchsorted(rows, end)]
            if len(selected):
                offsets = (selected - begin) * self.stride
                total += self.samples + int(np.minimum(np.diff(offsets), self.samples).sum())
        return total / (RATE_HZ * 3600.0)

    def spec(self) -> CorpusSpec:
        hours = sum(self.samples + (count - 1) * self.stride
                    for count in np.diff(np.r_[0, self._ends])) / (RATE_HZ * 3600.0)
        return CorpusSpec(self.name, len(self), self.channels, self.samples, hours)


def open_signal_banks(paths: Sequence[str | Path], quality: dict | None = None
                      ) -> tuple[MultiCorpusSupports, np.ndarray, np.ndarray]:
    """Open bank manifests (CHB-MIT split into montage groups); return corpus, train rows, held rows."""
    indices = []
    for supplied in paths:
        path = Path(supplied)
        path = path / "manifest.json" if path.is_dir() else path
        manifest = json.loads(path.read_text())
        source = str(manifest["dataset_id"])
        overlay = None if quality is None else quality[source]
        if source == "chbmit":
            keys = sorted({chbmit_montage_key(row) for row in manifest["records"] if row.get("status") == "accepted"})
            indices.extend(SignalBankIndex(path, chbmit_montage=key, quality=overlay) for key in keys)
        else:
            indices.append(SignalBankIndex(path, quality=overlay))
    corpus = MultiCorpusSupports(indices)
    train = np.concatenate([index.partition_rows("pretrain") + start for index, (start, _) in zip(indices, corpus.bounds)])
    held = np.concatenate([index.partition_rows("dev") + start for index, (start, _) in zip(indices, corpus.bounds)])
    return corpus, train, held
