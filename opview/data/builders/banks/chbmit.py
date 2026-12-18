"""CHB-MIT bank: whole native 256 Hz EDF records, standard filter, each record keeping its own channel rows.

No montage intersection, rereferencing or joins. CHB-MIT is a Compass evaluation dataset, so pretraining
pretraining never opens this bank.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ... import preprocess
from .writer import STANDARD_PASSBAND_HZ, Bank, BankRecord, relative, standard_filter

DATASETS = ("chbmit",)
ROOT = "physionet/chbmit/1.0.0"
CASES = tuple(f"chb{i:02d}" for i in range(1, 25))
SCALP_NAMES = frozenset("FP1 FP2 F7 F3 FZ F4 F8 T7 C3 CZ C4 T8 P7 P3 PZ P4 P8 O1 O2 "
                        "OZ FT9 FT10 FC1 FC2 FC5 FC6 CP1 CP2 CP5 CP6 C2 C6 CP4".split())
AUXILIARY = frozenset(("-", ".", "ECG", "VNS", "EKG1-CHIN", "EKG1-EKG2", "LOC-ROC", "LUE-RAE"))


def person(case: str) -> str:
    """chb21 is chb01 recorded 1.5 years later (PhysioNet description)."""
    return "chb01" if case == "chb21" else case


def derivation(label: str) -> dict | None:
    """Meaning of one source row (None for auxiliary rows); '01' stays '01', never O1."""
    if label in AUXILIARY:
        return None
    if label in SCALP_NAMES:
        return {"kind": "scalp_reference_unspecified", "signal": label, "reference": None}
    if label == "01":
        return {"kind": "source_scalp_row_unresolved_label", "signal": "01", "reference": None}
    parts = label.split("-")
    if len(parts) == 2 and parts[0] in SCALP_NAMES:
        if parts[1] in SCALP_NAMES:
            return {"kind": "bipolar", "positive": parts[0], "negative": parts[1]}
        if parts[1] in ("Ref", "CS2"):
            return {"kind": "source_referenced_scalp", "signal": parts[0], "reference": parts[1],
                    "reference_location": None}
    raise ValueError(f"unreviewed CHB-MIT channel label {label!r}")


def read_header(path: Path) -> tuple[list[dict], int, int]:
    """EEG channel rows, source channel count and samples per channel, from the EDF header."""
    with Path(path).open("rb") as handle:
        fixed = handle.read(256)
        if len(fixed) != 256 or b"EDF+D" in fixed[192:236]:
            raise ValueError(f"{path}: truncated or discontinuous EDF")
        count, duration, n_records = int(fixed[252:256]), float(fixed[244:252]), int(fixed[236:244])
        fields = handle.read(256 * count)
    labels = [fields[16 * i:16 * (i + 1)].decode("ascii").strip() for i in range(count)]
    units = [fields[96 * count + 8 * i:96 * count + 8 * (i + 1)].decode("latin1").strip() for i in range(count)]
    per_record = [int(fields[216 * count + 8 * i:216 * count + 8 * (i + 1)]) for i in range(count)]
    channels = []
    for index, label in enumerate(labels):
        meaning = derivation(label)
        if meaning is None:
            continue
        if units[index] not in ("uV", "µV") or per_record[index] / duration != 256.0:
            raise ValueError(f"{path}: EEG row {label} is not 256 Hz µV")
        channels.append({"source_index": index, "source_label": label, "derivation": meaning})
    return channels, count, n_records * per_record[channels[0]["source_index"]]


def load(path: Path, channels: list[dict], count: int, samples: int) -> np.ndarray:
    import mne

    raw = mne.io.read_raw_edf(path, preload=False, verbose="ERROR")
    try:
        if len(raw.ch_names) != count or float(raw.info["sfreq"]) != 256.0 or raw.n_times != samples:
            raise ValueError(f"{path}: MNE dimensions differ from the EDF header")
        # Pick by header row: MNE suffixes duplicate labels, a row must never select another.
        return raw.get_data(picks=[c["source_index"] for c in channels], units="uV")
    finally:
        raw.close()


def bank(dataset_id: str, raw_root: Path) -> Bank:
    root = Path(raw_root) / ROOT
    listed = [line.strip() for line in (root / "RECORDS").read_text().splitlines() if line.strip()]
    files = sorted(root / value for value in listed)
    if len(set(listed)) != 686 or not all(p.exists() for p in files):
        raise FileNotFoundError(f"{root}: expected the 686 RECORDS entries of 24 cases")

    def records(keep: set[str]):
        for path in files:
            case = path.parent.name
            if person(case) not in keep:
                continue
            channels, count, samples = read_header(path)
            yield BankRecord(path.stem, person(case), 256.0, samples,
                             lambda p=path, c=channels, n=count, s=samples: load(p, c, n, s),
                             dict(case_id=case, source_path=relative(path, raw_root), source_start_sample=0,
                                  source_stop_sample=samples, channels=channels, source_channel_count=count))

    header = dict(format="coordinate_free_record_signal_bank_v1", geometry=None,
                  reference="native per-record derivation, no rereference", source_rate_hz=256.0,
                  preprocessing_contract=preprocess.PREPROCESSING_CONTRACT_ID,
                  source_to_microvolts_factor=1.0, case_to_person={case: person(case) for case in CASES})
    return Bank(sorted({person(p.parent.name) for p in files}), records, standard_filter, header,
                STANDARD_PASSBAND_HZ, preprocess.NOTCH_HZ)
