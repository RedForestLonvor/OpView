"""DICIS EEG-FMMI bank: the 200 independent 3 s trials (128 Hz, 14 EPOC+ rows) of each condition CSV.

CSV numbers taken as µV (gain one, an approved assumption); per-trial channel demean, then the MAMEM III filter.
"""
from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

import numpy as np

from ... import geometry
from .mamem3 import NOTCH_HZ, PASSBAND_HZ
from .writer import Bank, BankRecord, bandpass, relative

DATASETS = ("dicis_eegfmmi",)
ROOT = "dicis_eegfmmi/2sdzh8dgvt-1/Data"
SUBJECTS = ("AB", "CD", "EF", "GH")
CONDITIONS = ("left", "right", "neutral")
CHANNELS = ("F3", "FC5", "AF3", "F7", "T7", "P7", "O1", "O2", "P8", "T8", "F8", "AF4", "FC6", "F4")
RATE = 128.0
TRIALS, TRIAL_SAMPLES = 200, 384
_mamem_filter = bandpass(*PASSBAND_HZ, notch=NOTCH_HZ)


def source(raw_root: Path, person: str, condition: str) -> Path:
    name = "nuetral.csv" if person == "CD" and condition == "neutral" else f"{condition}.csv"  # publisher spelling
    return Path(raw_root) / ROOT / f"subject {person}" / name


@lru_cache(maxsize=1)
def trials(path: Path) -> np.ndarray:
    """[200, 14, 384] from one CSV: 14 named EEG columns, then X, Y, Z (not electrode positions)."""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        if tuple(next(reader, ())) != CHANNELS + ("X", "Y", "Z"):
            raise ValueError(f"{path}: unexpected DICIS CSV header")
        values = np.fromiter((float(cell) for row in reader for cell in row[:len(CHANNELS)]), dtype=np.float64)
    if values.size != TRIALS * TRIAL_SAMPLES * len(CHANNELS):
        raise ValueError(f"{path}: expected 200 x 384 samples")
    return values.reshape(TRIALS, TRIAL_SAMPLES, len(CHANNELS)).transpose(0, 2, 1)


def demean_filter(values: np.ndarray, rate: float) -> np.ndarray:
    return _mamem_filter(values - values.mean(axis=-1, keepdims=True), rate)


def bank(dataset_id: str, raw_root: Path) -> Bank:
    def records(keep: set[str]):
        for person in SUBJECTS:
            if person not in keep:
                continue
            for condition in CONDITIONS:
                path = source(raw_root, person, condition)
                for index in range(TRIALS):
                    yield BankRecord(f"{person}_{condition}_trial{index:03d}", person, RATE, TRIAL_SAMPLES,
                                     lambda p=path, i=index: trials(p)[i],
                                     dict(session_id=condition, source_path=relative(path, raw_root),
                                          trial_index=index, source_start_sample=0, source_stop_sample=TRIAL_SAMPLES))

    header = dict(format="named_montage_epoch_signal_bank_v1", channel_names=list(CHANNELS),
                  channel_positions_xyz=geometry.template_head_frame(CHANNELS, "standard_1020").tolist(),
                  coordinate_frame="head", coordinate_units="m",
                  source_reference="native EPOC+ two-reference acquisition; no offline rereference",
                  source_rate_hz=RATE,
                  preprocessing_contract="trial_channel_demean_gain1_assumed_uv_native128_butter4_0p1_60_notch50_60_Q30_polyphase256_v1",
                  source_to_microvolts_factor=1.0)
    return Bank(list(SUBJECTS), records, demean_filter, header, PASSBAND_HZ, NOTCH_HZ)
