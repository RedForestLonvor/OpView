"""BCI IV-2b (BNCI 2014-004) bank: seven seconds from every trial onset, three bipolar rows, standard filter.

Each 1750-sample support (250 Hz) is filtered on its own; nothing crosses a trial boundary.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from ... import preprocess
from .writer import STANDARD_PASSBAND_HZ, Bank, BankRecord, relative, standard_filter

DATASETS = ("bnci2014_004",)
ROOT = "moabb/MNE-bnci-data/~bci/database/004-2014"
CHANNELS = ("bipolar_C3", "bipolar_Cz", "bipolar_C4")
RATE = 250.0
TRIAL_SAMPLES = 1750


@lru_cache(maxsize=1)
def members(path: Path) -> tuple:
    from scipy.io import loadmat

    return tuple(np.atleast_1d(loadmat(path, struct_as_record=False, squeeze_me=True)["data"]))


def trial_starts(member) -> np.ndarray:
    """Zero-based trial onsets; supports must not overlap the next trial or run past the run."""
    x, starts = np.asarray(member.X), np.atleast_1d(np.asarray(member.trial)).astype(np.int64) - 1
    if x.shape[1] != 6 or float(member.fs) != RATE or starts[0] < 0 or np.any(np.diff(starts) < TRIAL_SAMPLES) \
            or starts[-1] + TRIAL_SAMPLES > len(x):
        raise ValueError("unexpected BNCI 2014-004 run layout")
    return starts


def bank(dataset_id: str, raw_root: Path) -> Bank:
    files = sorted((Path(raw_root) / ROOT).glob("B*.mat"))
    if [p.name for p in files] != [f"B{s:02d}{session}.mat" for s in range(1, 10) for session in "ET"]:
        raise FileNotFoundError(f"{ROOT}: expected B01E.mat..B09T.mat")

    def records(keep: set[str]):
        for path in files:
            number, session = re.fullmatch(r"B(\d\d)([TE])\.mat", path.name).groups()
            if str(int(number)) not in keep:
                continue
            for member_index, member in enumerate(members(path)):
                for trial_index, start in enumerate(trial_starts(member)):
                    start = int(start)
                    yield BankRecord(
                        f"{path.stem}_member{member_index}_trial{trial_index:03d}", str(int(number)), RATE,
                        TRIAL_SAMPLES, lambda m=member, s=start: m.X[s:s + TRIAL_SAMPLES, :3].T,
                        dict(source_path=relative(path, raw_root), source_session=session, member_index=member_index,
                             trial_index=trial_index, source_start_sample=start,
                             source_stop_sample=start + TRIAL_SAMPLES))

    header = dict(format="coordinate_free_trial_signal_bank_v1", channel_names=list(CHANNELS), geometry=None,
                  source_reference="three bipolar EEG derivations; no shared EEG reference", source_rate_hz=RATE,
                  preprocessing_contract=preprocess.PREPROCESSING_CONTRACT_ID, source_to_microvolts_factor=1.0)
    return Bank([str(i) for i in range(1, 10)], records, standard_filter, header, STANDARD_PASSBAND_HZ,
                preprocess.NOTCH_HZ)
