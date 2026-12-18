"""MAMEM III bank: the 121 independent MAT records (128 Hz, 14 EEG rows + Status), session halves never joined.

Filter: zero-phase Butterworth-4 0.1-60 Hz then 50/60 Hz Q30 notches at 128 Hz.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ... import geometry
from .writer import Bank, BankRecord, bandpass, relative

DATASETS = ("mamem3",)
ROOT = "moabb/MNE-mamem3-data"
CHANNELS = ("AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4")
RATE = 128.0
PASSBAND_HZ = (0.1, 60.0)
NOTCH_HZ = (50.0, 60.0)
MEMBERS = ("ai", "aii", "bi", "bii", "ci", "cii", "di", "dii", "ei", "eii", "x")
# Figshare article 3413851 file ids per person, in MEMBERS order.
IDS_BY_PERSON = {
    "1": ("27802707", "27802710", "27802713", "27802716", "27802719", "27802722", "27802725", "27802728", "27802731", "27802734", "27802737"),
    "2": ("27901395", "27901398", "27901401", "27901404", "27901407", "27901410", "27901413", "27901416", "27901419", "27901422", "27901425"),
    "3": ("27901428", "27901431", "27901434", "27901437", "27901440", "27901443", "27901446", "27901449", "27901452", "27901455", "27901458"),
    "4": ("27901461", "27901464", "27901467", "27901470", "27901473", "27901476", "27901479", "27901482", "27901485", "27901488", "27901491"),
    "5": ("27901494", "27901497", "27901500", "27901503", "27901506", "27901509", "27901512", "27901515", "27901518", "27901521", "27901524"),
    "6": ("27901527", "27901530", "27901533", "27901536", "27901539", "27901542", "27901545", "27901548", "27901551", "27901554", "27901557"),
    "7": ("27901560", "27901563", "27901566", "27901569", "27901572", "27901575", "27901578", "27901581", "27901584", "27901587", "27901590"),
    "8": ("27901593", "27901596", "27901599", "27901602", "27901605", "27901608", "27901611", "27901614", "27901617", "27901620", "27901623"),
    "9": ("27901626", "27901629", "27901632", "27901635", "27901638", "27901641", "27901644", "27901647", "27901650", "27901653", "27901656"),
    "10": ("27901659", "27901662", "27901665", "27901668", "27901671", "27901674", "27901677", "27901680", "27901683", "27901686", "27901689"),
    "11": ("27901692", "27901695", "27901698", "27901701", "27901704", "27901707", "27901710", "27901713", "27901716", "27901722", "27901725"),
}
FILE_NAMES = {fid: f"U{int(person):03d}{member}" for person, ids in IDS_BY_PERSON.items()
              for member, fid in zip(MEMBERS, ids, strict=True)}


def load(path: Path, samples: int) -> np.ndarray:
    import scipy.io as sio

    info = sio.loadmat(path, variable_names=["info"], squeeze_me=True, struct_as_record=False)["info"]
    if tuple(str(s).strip() for s in np.asarray(info.label).reshape(-1)) != CHANNELS + ("Status",):
        raise ValueError(f"{path}: rows are not the 14 EEG channels followed by Status")
    values = np.asarray(sio.loadmat(path, variable_names=["eeg"])["eeg"])
    if values.shape != (15, samples):
        raise ValueError(f"{path}: eeg has shape {values.shape}")
    return values[:14]


def bank(dataset_id: str, raw_root: Path) -> Bank:
    import scipy.io as sio

    root = Path(raw_root) / ROOT
    found = {p.name for p in root.iterdir() if p.is_file() and p.name.isdigit()}
    if found != set(FILE_NAMES):
        raise FileNotFoundError(f"{root}: expected the 121 MAMEM III figshare files")
    files = [root / fid for fid in sorted(FILE_NAMES, key=lambda k: FILE_NAMES[k] + ".mat")]

    def records(keep: set[str]):
        for path in files:
            name = FILE_NAMES[path.name]
            person, session, half = re.fullmatch(r"U0(\d\d)(?:([a-e])(i{1,2})|x)", name).groups()
            person = str(int(person))
            if person not in keep:
                continue
            samples = int(next(v[1][1] for v in sio.whosmat(path) if v[0] == "eeg"))
            yield BankRecord(name, person, RATE, samples, lambda p=path, n=samples: load(p, n),
                             dict(session_id=session or "x", member=half or "adaptation",
                                  source_path=relative(path, raw_root), source_start_sample=0,
                                  source_stop_sample=samples))

    header = dict(format="named_montage_record_signal_bank_v1", channel_names=list(CHANNELS),
                  channel_positions_xyz=geometry.template_head_frame(CHANNELS, "standard_1020").tolist(),
                  coordinate_frame="head", coordinate_units="m",
                  source_reference="native Emotiv CMS/DRL behind ears; no offline rereference", source_rate_hz=RATE,
                  preprocessing_contract="native128hz_zero_phase_butter4_0p1_60hz_notch50_60_Q30_polyphase256_v1",
                  source_to_microvolts_factor=1.0)
    return Bank(list(IDS_BY_PERSON), records, bandpass(*PASSBAND_HZ, notch=NOTCH_HZ), header, PASSBAND_HZ, NOTCH_HZ)
