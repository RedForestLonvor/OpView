"""MI-BMPI bank: the publisher's 3.5 s EEGLAB epochs (128 Hz, already 1-45 Hz FIR + CAR), resampled only.

No filter is added before the amplitude gate. The released D03_s1.set is truncated; ``recovered/`` holds a good copy.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from ... import geometry
from .writer import Bank, BankRecord, no_filter, relative

DATASETS = ("mi_bmpi",)
ROOT = "mi_bmpi"
RECOVERED = {"D03_s1.set": "mi_bmpi/recovered/D03_s1.set"}
SUBJECTS = tuple(f"D{i:02d}" for i in range(1, 9))
CHANNELS = ("C5", "C3", "FC3", "CP3", "C1", "CZ", "FCZ", "CPZ", "C2", "C4", "FC4", "CP4", "C6")
RATE = 128.0
EPOCH_SAMPLES = 448  # [-1, 2.5) s around MI onset


def _text(value) -> str:
    return "".join(chr(int(x)) for x in np.asarray(value).reshape(-1) if int(x))


@lru_cache(maxsize=1)
def epochs(path: Path) -> np.ndarray:
    """The native v7.3 tensor, N x 448 x 13."""
    import h5py

    with h5py.File(path, "r") as handle:
        names = tuple(_text(handle[ref][()]) for ref in handle["chanlocs/labels"][()].reshape(-1))
        data = np.asarray(handle["data"][()])
        if names != CHANNELS or float(np.asarray(handle["srate"]).reshape(-1)[0]) != RATE \
                or data.shape[1:] != (EPOCH_SAMPLES, len(CHANNELS)):
            raise ValueError(f"{path}: unexpected MI-BMPI epoch layout")
    return data


def bank(dataset_id: str, raw_root: Path) -> Bank:
    raw_root = Path(raw_root)
    files = sorted((raw_root / ROOT).glob("*.set"))
    if [p.name for p in files] != [f"{s}_s{n}.set" for s in SUBJECTS for n in (1, 2)]:
        raise FileNotFoundError(f"{ROOT}: expected D01_s1.set..D08_s2.set")

    def records(keep: set[str]):
        for original in files:
            person, session = original.stem.split("_")
            if person not in keep:
                continue
            alt = raw_root / RECOVERED[original.name] if original.name in RECOVERED else None
            path = alt if alt is not None and alt.exists() else original
            for index in range(len(epochs(path))):
                yield BankRecord(f"{original.stem}_epoch{index:04d}", person, RATE, EPOCH_SAMPLES,
                                 lambda p=path, i=index: epochs(p)[i].T,
                                 dict(session_id=session, source_path=relative(path, raw_root), epoch_index=index,
                                      source_start_sample=0, source_stop_sample=EPOCH_SAMPLES))

    header = dict(format="named_montage_epoch_signal_bank_v1", channel_names=list(CHANNELS),
                  channel_positions_xyz=geometry.standard_1005_raw(CHANNELS).tolist(),
                  source_reference="publisher CAR", source_rate_hz=RATE,
                  preprocessing_contract="publisher_fir_1_45hz_car_no_added_filter_polyphase256",
                  source_to_microvolts_factor=1.0)
    return Bank(list(SUBJECTS), records, no_filter, header)
