"""ds003810 bank: each native 125 Hz EDF run (15 EEG rows, left-ear reference) as one record.

Empty EDF units are read as µV (channels.tsv says Microv). Filter: zero-phase Butterworth-4 0.1-45 Hz, no notch.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np

from ... import geometry
from .writer import Bank, BankRecord, bandpass, relative

DATASETS = ("ds003810",)
ROOT = "ds003810"
PEOPLE = tuple(f"{i:02d}" for i in range(2, 11)) + ("12",)
CHANNELS = ("Pz", "Cz", "T6", "T4", "F8", "P4", "C4", "F4", "Fz", "T5", "T3", "F7", "P3", "C3", "F3")
RATE = 125.0
PASSBAND_HZ = (0.1, 45.0)


def edf_header(path: Path) -> tuple[list[str], int]:
    """EEG rows with an empty physical dimension, and samples per EEG row."""
    with Path(path).open("rb") as handle:
        fixed = handle.read(256)
        if len(fixed) != 256 or b"EDF+D" in fixed[192:236]:
            raise ValueError(f"{path}: truncated or discontinuous EDF")
        count, duration, n_records = int(fixed[252:256]), float(fixed[244:252]), int(fixed[236:244])
        fields = handle.read(256 * count)
    column = lambda offset, width: [fields[count * offset + i * width:count * offset + (i + 1) * width]
                                    .decode("latin1").strip() for i in range(count)]
    labels, units, per_record = column(0, 16), column(96, 8), [int(v) for v in column(216, 8)]
    eeg = [i for i, name in enumerate(labels) if name != "EDF Annotations"]
    if tuple(labels[i] for i in eeg) != CHANNELS or any(per_record[i] / duration != RATE for i in eeg) \
            or any(units[i] not in ("", "uV", "µV", "μV") for i in eeg):
        raise ValueError(f"{path}: EEG rows are not the 15 declared 125 Hz µV channels")
    return [labels[i] for i in eeg if not units[i]], n_records * per_record[eeg[0]]


def load(path: Path, missing_units: list[str], samples: int) -> np.ndarray:
    import mne

    units = {"units": {name: "uV" for name in missing_units}} if missing_units else {}
    raw = mne.io.read_raw_edf(path, include=list(CHANNELS), preload=True, verbose="ERROR", **units)
    try:
        if tuple(raw.ch_names) != CHANNELS or float(raw.info["sfreq"]) != RATE or raw.n_times != samples:
            raise ValueError(f"{path}: MNE channels or timing differ from the EDF header")
        return raw.get_data(units="uV")
    finally:
        raw.close()


def bank(dataset_id: str, raw_root: Path) -> Bank:
    root = Path(raw_root) / ROOT
    with (root / "task-MIvsRest_channels.tsv").open(newline="") as handle:
        if any(row["Units"] != "Microv" for row in csv.DictReader(handle, delimiter="\t")):
            raise ValueError("ds003810 channels.tsv no longer declares every channel in µV")
    files = sorted(root.glob("sub-*/eeg/*_eeg.edf"))
    if len(files) != 50:
        raise FileNotFoundError(f"{root}: expected 50 runs of 10 people")

    def records(keep: set[str]):
        for path in files:
            person, run = re.fullmatch(r"sub-(\d{2})_task-MIvsRest_run-([0-4])_eeg\.edf", path.name).groups()
            if person not in keep:
                continue
            missing, samples = edf_header(path)
            yield BankRecord(path.stem, person, RATE, samples, lambda p=path, m=missing, n=samples: load(p, m, n),
                             dict(run_id=run, session_id="single_session", source_path=relative(path, raw_root),
                                  source_start_sample=0, source_stop_sample=samples))

    header = dict(format="named_montage_record_signal_bank_v1", channel_names=list(CHANNELS),
                  channel_positions_xyz=geometry.template_head_frame(CHANNELS, "standard_1005").tolist(),
                  coordinate_frame="head", coordinate_units="m",
                  source_reference="left ear lobe; no offline rereference", source_rate_hz=RATE,
                  preprocessing_contract="native125hz_zero_phase_butter4_0p1_45hz_no_added_notch_polyphase256_v1",
                  source_to_microvolts_factor=1.0)
    return Bank(list(PEOPLE), records, bandpass(*PASSBAND_HZ), header, PASSBAND_HZ, ())
