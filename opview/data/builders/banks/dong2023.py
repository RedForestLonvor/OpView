"""Dong2023 SSVEP bank: every complete 5 s publisher trial (250 Hz, eight rows), standard filter per trial.

Rows 4/5 are PO5/PO6 in the companion file but PO7/PO8 in the article, so the bank has no coordinates.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from ... import preprocess
from .writer import STANDARD_PASSBAND_HZ, Bank, BankRecord, relative, standard_filter

DATASETS = ("dong2023",)
ROOT = "dong2023_zenodo_18847318"
CHANNELS = ("POz", "PO3", "PO4", "PO5", "PO6", "Oz", "O1", "O2")
SHAPE = (8, 1250, 40, 4)  # channel, sample, target, block; µV
RATE = 250.0


@lru_cache(maxsize=1)
def native(path: Path) -> np.ndarray:
    import scipy.io as sio

    values = np.asarray(sio.loadmat(path, variable_names=["eegdata"])["eegdata"])
    if values.shape != SHAPE:
        raise ValueError(f"{path}: eegdata has shape {values.shape}")
    return values


def bank(dataset_id: str, raw_root: Path) -> Bank:
    files = [Path(raw_root) / ROOT / f"S{i}.mat" for i in range(1, 60)]
    if not all(p.exists() for p in files):
        raise FileNotFoundError(f"{ROOT}: expected S1.mat..S59.mat")

    def records(keep: set[str]):
        for path in files:
            person = path.stem[1:]
            if person not in keep:
                continue
            for target in range(SHAPE[2]):
                for block in range(SHAPE[3]):
                    yield BankRecord(f"S{int(person):02d}_target{target:02d}_block{block}", person, RATE, SHAPE[1],
                                     lambda p=path, t=target, b=block: native(p)[:, :, t, b],
                                     dict(source_path=relative(path, raw_root), member=f"target{target:02d}:block{block}",
                                          source_start_sample=0, source_stop_sample=SHAPE[1]))

    header = dict(format="coordinate_free_trial_signal_bank_v1", channel_names=list(CHANNELS), geometry=None,
                  source_reference="Fp1 reference, Fp2 ground per source documentation; no new rereference",
                  source_rate_hz=RATE, preprocessing_contract=preprocess.PREPROCESSING_CONTRACT_ID,
                  source_to_microvolts_factor=1.0)
    return Bank([str(i) for i in range(1, 60)], records, standard_filter, header, STANDARD_PASSBAND_HZ,
                preprocess.NOTCH_HZ)
