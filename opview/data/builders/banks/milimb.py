"""MILimbEEG bank: every native 4 s CSV record (125 Hz, 16 rows, publisher 5-50 Hz + 60 Hz notch), resampled only.

Read straight from the release ZIP. Column 5 is FC6 (the README repeats FC5; the electrode figure is right).
"""
from __future__ import annotations

import io
import re
import zipfile
from functools import lru_cache
from pathlib import Path, PurePosixPath

import numpy as np

from ... import geometry
from .writer import Bank, BankRecord, no_filter, relative

DATASETS = ("milimb_eeg",)
ARCHIVE = "milimb_eeg/x8psbz3f6x-2.zip"
CHANNELS = ("FC5", "F3", "FZ", "F4", "FC6", "FC1", "FC2", "CZ", "T7", "CP5", "C3", "CP1", "CP2", "C4", "CP6", "T8")
RECORD_PATTERN = re.compile(r"[^/]+/S(\d{1,2})/S\1R(\d+)[MI][1-8]_[0-9_]+\.csv")
CSV_HEADER = "," + ",".join(str(i) for i in range(16))
CSV_HEADERS = (CSV_HEADER, "NaN" + CSV_HEADER)  # the unnamed counter column is exported blank or as NaN
RATE = 125.0
SAMPLES = 500


@lru_cache(maxsize=1)
def archive(path: Path) -> zipfile.ZipFile:
    return zipfile.ZipFile(path)


def inventory(path: Path) -> list[tuple[str, str, str, str]]:
    """(member, person, session, recording id) of the 7440 records, sorted by member."""
    rows = []
    for item in archive(path).infolist():
        name = item.filename
        if not name.endswith(".csv") or PurePosixPath(name).name == "Test_Subject_Annotations.csv":
            continue
        match = RECORD_PATTERN.fullmatch(name)
        if match is None:
            raise ValueError(f"unknown MILimbEEG CSV {name}")
        rows.append((name, "S" + match[1], "R" + match[2], PurePosixPath(name).stem))
    if len(rows) != 7440 or len({row[3] for row in rows}) != 7440:
        raise ValueError("expected 7440 distinct MILimbEEG records")
    return sorted(rows)


def load(path: Path, member: str) -> np.ndarray:
    with archive(path).open(member) as stream:
        text = io.TextIOWrapper(stream, encoding="utf-8-sig")
        if text.readline().strip() not in CSV_HEADERS:
            raise ValueError(f"{member}: expected a counter and 16 numbered EEG columns")
        array = np.loadtxt(text, delimiter=",", dtype=np.float64)
    if array.shape != (SAMPLES, 17) or not np.array_equal(array[:, 0], np.arange(SAMPLES)):
        raise ValueError(f"{member}: expected one complete 500-sample record")
    return np.ascontiguousarray(array[:, 1:].T)  # already µV


def bank(dataset_id: str, raw_root: Path) -> Bank:
    path = Path(raw_root) / ARCHIVE
    rows = inventory(path)

    def records(keep: set[str]):
        for member, person, session, rid in rows:
            if person in keep:
                yield BankRecord(rid, person, RATE, SAMPLES, lambda m=member: load(path, m),
                                 dict(session_id=session, source_path=relative(path, raw_root), member=member,
                                      source_start_sample=0, source_stop_sample=SAMPLES))

    header = dict(format="named_montage_epoch_signal_bank_v1", channel_names=list(CHANNELS),
                  channel_positions_xyz=geometry.standard_1005_raw(CHANNELS).tolist(),
                  source_reference="publisher monopolar setup referenced at both earlobes; no offline CAR",
                  source_rate_hz=RATE, preprocessing_contract="publisher_5_50hz_notch60_no_added_filter_polyphase256",
                  source_to_microvolts_factor=1.0)
    return Bank(sorted({row[1] for row in rows}), records, no_filter, header)
