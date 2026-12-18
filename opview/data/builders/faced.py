"""FACED: one whole data.bdf per person (emotion videos, pauses and other periods), 30 scalp channels; 4 s grains.

Recording_info.csv states each file's rate and the numeric unit MNE returns for it,
which fixes the conversion to µV; mastoids (A1/A2 or HEOL/HEOR) are not stored.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .common import Corpus, SourceRecording, build_store

ROOT = "affective/FACED"
DATA = "Data"
SCALP = ("Fp1", "Fp2", "Fz", "F3", "F4", "F7", "F8", "FC1", "FC2", "FC5", "FC6", "Cz", "C3", "C4", "T7", "T8",
         "CP1", "CP2", "CP5", "CP6", "Pz", "P3", "P4", "P7", "P8", "PO3", "PO4", "Oz", "O1", "O2")
ALIASES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
REFERENCE = "original acquisition reference; no rereferencing applied"


def recording_info(path: Path) -> dict[str, tuple[float, str]]:
    """``sub -> (sample rate, numeric unit of MNE's reading)`` for all 123 people."""
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        rows = [{k.strip(): v.strip() for k, v in row.items()} for row in csv.DictReader(handle)]
    return {row["sub"]: (float(row["Sample_rate"]), row["Unit"]) for row in rows}


def bdf_header(path: Path, rate: float, mne_unit: str) -> dict:
    """Labels, sample count, µV multiplier and the rows of the 30 scalp channels, from the BDF header."""
    with Path(path).open("rb") as handle:
        fixed = handle.read(256)
        count = int(fixed[252:256])
        variable = handle.read(256 * count)
    if fixed[:8] != b"\xffBIOSEMI" or fixed[192:236].decode("ascii", "replace").strip().startswith(("BDF+D", "EDF+D")):
        raise ValueError(f"{path}: not a continuous BDF")

    def field(width: int, offset: int) -> list[str]:
        return [variable[offset + i * width:offset + (i + 1) * width].decode("latin-1").strip() for i in range(count)]

    labels, units = field(16, 0), set(field(8, 96 * count))
    # MNE scales a "uV" header to volts but leaves the broken "?V" header unscaled;
    # the CSV names which of the two numeric units each file yields.
    if units == {"uV"} and mne_unit == "V":
        multiplier = 1e6
    elif units == {"?V"} and mne_unit == "uV":
        multiplier = 1.0
    else:
        raise ValueError(f"{path}: BDF units {units} disagree with Recording_info unit {mne_unit}")
    per_record = {int(v) for v in field(8, 216 * count)}
    if per_record != {int(rate * float(fixed[244:252]))}:
        raise ValueError(f"{path}: BDF sampling grid disagrees with Recording_info.csv")
    samples = int(fixed[236:244]) * per_record.pop()
    if path.stat().st_size != 256 * (count + 1) + 3 * count * samples:
        raise ValueError(f"{path}: data.bdf is truncated")
    canonical = [ALIASES.get(label, label) for label in labels]
    return {"labels": tuple(labels), "slots": [canonical.index(name) for name in SCALP], "samples": samples,
            "multiplier": multiplier}


def faced_corpus(raw_root: Path) -> Corpus:
    root = Path(raw_root) / ROOT
    table = recording_info(root / "Recording_info.csv")

    def scan(roots: Sequence[Path]) -> list[SourceRecording]:
        paths = sorted(Path(roots[0]).glob("sub*/data.bdf"))
        if {p.parent.name for p in paths} != set(table):
            raise FileNotFoundError(f"{roots[0]}: expected the data.bdf of every Recording_info person")
        found = []
        for path in paths:
            subject = path.parent.name
            header = bdf_header(path, *table[subject])
            found.append(SourceRecording(
                recording_id=f"{subject}-data", subject_id=subject, session_id="recording", run_id="whole-record",
                path=path, member="", source_rate_hz=table[subject][0], source_samples=header["samples"],
                channel_names=SCALP, reference=REFERENCE))
        return found

    def load(path: Path, member: str) -> np.ndarray:
        import mne

        header = bdf_header(path, *table[Path(path).parent.name])
        raw = mne.io.read_raw_bdf(path, preload=False, stim_channel=None, verbose=False)
        try:
            if tuple(raw.ch_names) != header["labels"] or raw.n_times != header["samples"]:
                raise ValueError(f"{path}: MNE decodes a different grid than the BDF header")
            return np.asarray(raw.get_data(picks=header["slots"]), dtype=np.float64) * header["multiplier"]
        finally:
            raw.close()

    return Corpus("faced", (root / DATA,), scan, load, REFERENCE)


DATASETS = ("faced",)


def build(dataset_id: str, raw_root: str | Path, split: Mapping, destination: str | Path,
          cache_root: str | Path | None = None) -> dict:
    """Write ``destination/faced`` and return its report."""
    if dataset_id != "faced":
        raise KeyError(dataset_id)
    report = build_store(faced_corpus(Path(raw_root)), Path(destination) / dataset_id, split, grain_seconds=4)
    return {**report, "reference": REFERENCE, "unit_policy": "BDF uV + CSV V: MNE x 1e6; BDF ?V + CSV uV: MNE x 1"}


__all__ = ["DATASETS", "build", "faced_corpus", "bdf_header", "recording_info"]
