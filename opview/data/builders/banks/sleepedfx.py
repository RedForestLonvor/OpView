"""Sleep-EDF Expanded banks (cassette, telemetry): whole PSG records, two bipolar EEG rows at native 100 Hz.

Filter: zero-phase Butterworth-4 0.1-45 Hz at 100 Hz, no notch (50 Hz is the native Nyquist).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .writer import Bank, BankRecord, bandpass, relative

DATASETS = ("sleep_edfx_cassette", "sleep_edfx_telemetry")
ROOT = "physionet/sleep-edfx/1.0.0"
CONFIG = {"sleep_edfx_cassette": ("sleep-cassette", "SC4", 153), "sleep_edfx_telemetry": ("sleep-telemetry", "ST7", 44)}
CHANNELS = ("EEG Fpz-Cz", "EEG Pz-Oz")
RATE = 100.0
PASSBAND_HZ = (0.1, 45.0)


def identity(path: Path, dataset_id: str) -> tuple[str, str]:
    """(person, night) from ``SC4ssN?0-PSG.edf``; person ids are ``SC01``/``ST01``."""
    prefix = CONFIG[dataset_id][1]
    match = re.fullmatch(prefix + r"(\d{2})([12])[A-Z]0-PSG.edf", Path(path).name)
    if match is None:
        raise ValueError(f"unexpected Sleep-EDF file {path}")
    return prefix[:2] + match[1], "night" + match[2]


def samples(path: Path) -> int:
    """Samples of the EEG rows from the EDF header (both at 100 Hz)."""
    with Path(path).open("rb") as handle:
        fixed = handle.read(256)
        if len(fixed) != 256 or b"EDF+D" in fixed[192:236]:
            raise ValueError(f"{path}: truncated or discontinuous EDF")
        count, duration, n_records = int(fixed[252:256]), float(fixed[244:252]), int(fixed[236:244])
        fields = handle.read(256 * count)
    labels = [fields[16 * i:16 * (i + 1)].decode("ascii").strip() for i in range(count)]
    rows = [int(fields[216 * count + 8 * labels.index(name):216 * count + 8 * labels.index(name) + 8])
            for name in CHANNELS]
    if any(row / duration != RATE for row in rows):
        raise ValueError(f"{path}: EEG rows are not 100 Hz")
    return n_records * rows[0]


def load(path: Path) -> np.ndarray:
    import mne

    # Only the two same-rate EEG rows are read, so mixed-rate auxiliaries never get interpolated.
    raw = mne.io.read_raw_edf(path, include=list(CHANNELS), preload=True, verbose="ERROR")
    try:
        if raw.ch_names != list(CHANNELS) or float(raw.info["sfreq"]) != RATE:
            raise ValueError(f"{path}: expected the two bipolar EEG rows at 100 Hz")
        if any(raw._orig_units.get(name) not in ("µV", "uV", "μV") for name in CHANNELS):
            raise ValueError(f"{path}: EEG rows are not calibrated in µV")
        return raw.get_data(units="uV")
    finally:
        raw.close()


def bank(dataset_id: str, raw_root: Path) -> Bank:
    folder, _, count = CONFIG[dataset_id]
    files = sorted((Path(raw_root) / ROOT / folder).glob("*-PSG.edf"))
    if len(files) != count:
        raise FileNotFoundError(f"{dataset_id}: expected {count} PSG records, found {len(files)}")

    def records(keep: set[str]):
        for path in files:
            person, night = identity(path, dataset_id)
            if person in keep:
                n = samples(path)
                yield BankRecord(path.name.removesuffix("-PSG.edf"), person, RATE, n, lambda p=path: load(p),
                                 dict(session_id=night, source_path=relative(path, raw_root),
                                      source_start_sample=0, source_stop_sample=n))

    header = dict(format="coordinate_free_record_signal_bank_v1", channel_names=list(CHANNELS),
                  bipolar_pairs=[["Fpz", "Cz"], ["Pz", "Oz"]], geometry=None,
                  source_reference="native bipolar Fpz-Cz and Pz-Oz; no offline rereference", source_rate_hz=RATE,
                  preprocessing_contract="native100hz_zero_phase_butter4_bandpass_0p1_45hz_no_notch_v1",
                  source_to_microvolts_factor=1.0)
    return Bank(sorted({identity(p, dataset_id)[0] for p in files}), records, bandpass(*PASSBAND_HZ), header,
                PASSBAND_HZ, ())
