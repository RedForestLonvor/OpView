"""EDF (EEGMMIDB, Schirrmeister2017, Siena, HMC sleep), Neuroscan CNT (SEED, SEED-V),
Lee2019 MAT (MI, SSVEP, ERP) and Stieger2021 MAT stores; 4 s grains.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .common import Corpus, ScanCache, SourceRecording, build_store, identifier


# ----------------------------------------------------------------------------- EDF

def _refuse_edf_plus_d(path: Path) -> None:
    with open(path, "rb") as handle:
        header = handle.read(256)
    if header[192:236].decode("ascii", "replace").strip().startswith("EDF+D"):
        raise ValueError(f"{path}: EDF+D holds discontinuous records")


def scan_edf(roots: Sequence[Path], *, subject_from: str = "parent", records: Path | None = None
             ) -> list[SourceRecording]:
    """One recording per EDF file; ``records`` is a PhysioNet RECORDS index (hmc-sleep)."""
    import mne

    if records is not None:
        listed = [Path(records).parent / line.strip() for line in Path(records).read_text().splitlines() if line.strip()]
        paths = sorted(set(listed))
    else:
        paths = sorted({p for root in roots for p in Path(root).rglob("*.edf")})
    roots = [Path(r) for r in roots]
    found = []
    for path in paths:
        _refuse_edf_plus_d(path)
        raw = mne.io.read_raw_edf(path, preload=False, verbose=False)
        subject = path.parent.name if subject_from == "parent" else path.stem.split("_")[0]
        base = next((root for root in roots if path.is_relative_to(root)), path.parent)
        found.append(SourceRecording(
            recording_id=identifier(str(path.relative_to(base).with_suffix(""))), subject_id=identifier(subject),
            session_id=identifier(path.parent.name), run_id=identifier(path.stem), path=path, member="",
            source_rate_hz=float(raw.info["sfreq"]), source_samples=int(raw.n_times),
            channel_names=tuple(str(n) for n in raw.ch_names), reference=str(raw.info.get("description") or "unknown")))
        raw.close()
    return found


def load_edf(path: Path, member: str) -> np.ndarray:
    import mne

    _refuse_edf_plus_d(path)
    raw = mne.io.read_raw_edf(path, preload=True, verbose=False)
    data = np.asarray(raw.get_data(), dtype=np.float64) * 1e6
    raw.close()
    return data


# ------------------------------------------------------------------------------ CNT

# The 62 scalp channels SEED and SEED-V document (channel-order.xlsx). The header
# also carries M1/M2 (mastoid reference) and VEO/HEO, which are not scalp EEG;
# CB1/CB2 have no 10-05 position, so stores carry 60 channels.
CNT_SCALP_CHANNELS = (
    "FP1", "FPZ", "FP2", "AF3", "AF4", "F7", "F5", "F3", "F1", "FZ", "F2", "F4", "F6", "F8",
    "FT7", "FC5", "FC3", "FC1", "FCZ", "FC2", "FC4", "FC6", "FT8", "T7", "C5", "C3", "C1", "CZ", "C2", "C4", "C6",
    "T8", "TP7", "CP5", "CP3", "CP1", "CPZ", "CP2", "CP4", "CP6", "TP8", "P7", "P5", "P3", "P1", "PZ", "P2", "P4",
    "P6", "P8", "PO7", "PO5", "PO3", "POZ", "PO4", "PO6", "PO8", "CB1", "O1", "OZ", "O2", "CB2",
)


def _cnt_slots(path: Path, names: Sequence[str]) -> list[int]:
    wanted = set(CNT_SCALP_CHANNELS)
    slots = [i for i, name in enumerate(names) if str(name).strip().upper() in wanted]
    if len(slots) != len(CNT_SCALP_CHANNELS):
        raise ValueError(f"{path}: header lacks some of the 62 documented scalp channels")
    return slots


def _cnt_session(stem: str) -> tuple[str, str] | None:
    parts = stem.split("_")
    if len(parts) == 3 and len(parts[2]) == 8 and parts[2].isdigit():
        parts = parts[:2]  # SEED-V <subject>_<session>_<yyyymmdd>
    if len(parts) != 2 or not all(p.isdigit() for p in parts):
        return None  # excludes SEED-V's derived 7_1_20180411_repaired.cnt
    return parts[0], parts[1]


def _open_cnt(path: Path):
    import mne

    # 32-bit samples; length from the event table (the header sample count is unreliable).
    return mne.io.read_raw_cnt(path, data_format="int32", recompute_n_samples=True, preload=False, verbose=False)


def scan_cnt(roots: Sequence[Path]) -> list[SourceRecording]:
    roots = [Path(r) for r in roots]
    paths = sorted(p for root in roots for p in root.rglob("*.cnt") if _cnt_session(p.stem) is not None)
    found = []
    for path in paths:
        subject, session = _cnt_session(path.stem)
        raw = _open_cnt(path)
        slots = _cnt_slots(path, raw.ch_names)
        base = next((root for root in roots if path.is_relative_to(root)), path.parent)
        found.append(SourceRecording(
            recording_id=identifier(str(path.relative_to(base).with_suffix(""))), subject_id=identifier(subject),
            session_id=identifier(session), run_id=identifier(path.stem), path=path, member="",
            source_rate_hz=float(raw.info["sfreq"]), source_samples=int(raw.n_times),
            channel_names=tuple(str(raw.ch_names[s]) for s in slots)))
        raw.close()
    return found


def load_cnt(path: Path, member: str) -> np.ndarray:
    raw = _open_cnt(path)
    slots = _cnt_slots(path, raw.ch_names)
    data = np.asarray(raw.get_data(), dtype=np.float64)
    raw.close()
    data = data[slots]
    data *= 1e6
    return data


# ---------------------------------------------------------------------- Lee2019 MAT

_LAST_MAT: tuple[str, dict] | None = None


def _load_mat(path: Path) -> dict:
    """One-entry cache: a file holds several recordings (train/test blocks, Stieger runs) rendered back to back."""
    global _LAST_MAT
    import scipy.io as sio

    if _LAST_MAT is None or _LAST_MAT[0] != str(path):
        _LAST_MAT = None
        _LAST_MAT = (str(path), sio.loadmat(path, squeeze_me=True, struct_as_record=False))
    return _LAST_MAT[1]


def _mat_blocks(path: Path):
    store = _load_mat(path)
    for key in sorted(k for k in store if not k.startswith("__")):
        values = getattr(store[key], "x", None)
        if values is not None and np.asarray(values).ndim == 2:
            yield key, store[key], np.asarray(values)


def scan_lee2019(roots: Sequence[Path], *, cache: Path | None = None) -> list[SourceRecording]:
    """One recording per EEG struct (``EEG_*_train`` / ``EEG_*_test``) of each session file."""
    scans = ScanCache(cache)
    found = []
    for path in sorted({p for root in roots for p in Path(root).rglob("*.mat")}):
        members = scans.get(path)
        if members is None:
            members = []
            for key, block, array in _mat_blocks(path):
                rate = float(np.atleast_1d(getattr(block, "fs", 1000.0)).ravel()[0])
                names = [str(n) for n in np.atleast_1d(getattr(block, "chan", []))]
                if len(names) == array.shape[1]:
                    samples = int(array.shape[0])
                elif len(names) == array.shape[0]:
                    samples = int(array.shape[1])
                else:
                    continue
                members.append({"member": key, "rate": rate, "samples": samples, "channels": names})
            scans.put(path, members)
        parts = path.stem.split("_")  # sess01_subj14_EEG_MI
        session = next((p for p in parts if p.startswith("sess")), "s1")
        subject = next((p for p in parts if p.startswith("subj")), path.stem)
        for entry in members:
            found.append(SourceRecording(
                recording_id=identifier(f"{session}-{subject}-{path.stem}-{entry['member']}"),
                subject_id=identifier(subject), session_id=identifier(session),
                run_id=identifier(f"{path.stem}-{entry['member']}"), path=path, member=str(entry["member"]),
                source_rate_hz=float(entry["rate"]), source_samples=int(entry["samples"]),
                channel_names=tuple(entry["channels"]), reference="nasion"))
    scans.flush()
    return found


def load_lee2019(path: Path, member: str) -> np.ndarray:
    for key, block, array in _mat_blocks(path):
        if key == member:
            names = [str(n) for n in np.atleast_1d(getattr(block, "chan", []))]
            return np.ascontiguousarray(array.T if len(names) == array.shape[1] else array, dtype=np.float64)
    raise KeyError(f"{path}: no member {member!r}")


# --------------------------------------------------------------------- Stieger2021 MAT

STIEGER_FILE = re.compile(r"^(S\d+)_Session_(\d+)\.mat$")
STIEGER_MINIMUM_TRIAL_SAMPLES = 2001  # the 2 s pre-cue window plus one sample


@dataclass(frozen=True)
class StiegerSegment:
    run: int
    index: int
    trials: tuple[int, ...]
    overlaps: tuple[int, ...]
    samples: int

    @property
    def member(self) -> str:
        return f"run{self.run}:seg{self.index}"


def _exact_overlap(previous: np.ndarray, current: np.ndarray) -> int | None:
    """Largest L with ``previous[:, -L:] == current[:, :L]`` exactly."""
    hits = np.flatnonzero((previous == current[:, :1]).all(axis=0))
    for j in hits:
        length = previous.shape[1] - int(j)
        if length <= current.shape[1] and np.array_equal(previous[:, j:], current[:, :length]):
            return length
    return None


def stieger_segments(store: dict) -> tuple[list[StiegerSegment], float, tuple[str, ...]]:
    """Splice consecutive trials of a run on their exact sample overlap (the repeated pre-cue window).

    A trial that does not overlap its predecessor starts a new segment; nothing is interpolated.
    """
    bci = store["BCI"]
    data = np.asarray(bci.data, dtype=object).ravel()
    trials = np.asarray(bci.TrialData, dtype=object).ravel()
    labels = tuple(str(x) for x in np.asarray(bci.chaninfo.label).ravel())
    order = sorted(range(len(data)), key=lambda i: (int(trials[i].runnumber), int(trials[i].trialnumber)))
    segments: list[StiegerSegment] = []
    state = dict(run=None, members=[], overlaps=[], samples=0, index=0)

    def close() -> None:
        if state["members"]:
            segments.append(StiegerSegment(int(state["run"]), state["index"], tuple(state["members"]),
                                           tuple(state["overlaps"]), state["samples"]))
            state["index"] += 1
        state.update(members=[], overlaps=[], samples=0)

    previous = None
    for i in order:
        array = np.asarray(data[i])
        run = int(trials[i].runnumber)
        if run != state["run"]:
            close()
            state.update(run=run, index=0)
            previous = None
        if array.shape[1] < STIEGER_MINIMUM_TRIAL_SAMPLES:
            close()
            previous = None
            continue
        overlap = None if previous is None else _exact_overlap(previous, array)
        if overlap is None:
            close()
            state.update(members=[i], overlaps=[], samples=int(array.shape[1]))
        else:
            state["members"].append(i)
            state["overlaps"].append(overlap)
            state["samples"] += int(array.shape[1]) - overlap
        previous = array
    close()
    return segments, float(bci.SRATE), labels


def scan_stieger(roots: Sequence[Path], *, cache: Path | None = None) -> list[SourceRecording]:
    table = json.loads(Path(cache).read_text()) if cache and Path(cache).exists() else {}
    found = []
    for path in sorted({p for root in roots for p in Path(root).rglob("S*_Session_*.mat")}):
        match = STIEGER_FILE.match(path.name)
        if not match:
            continue
        entry = table.get(str(path))
        if entry is None:
            segments, rate, labels = stieger_segments(_load_mat(path))
            entry = table[str(path)] = {"rate": rate, "labels": list(labels), "segments": [
                {"run": s.run, "index": s.index, "trials": list(s.trials), "overlaps": list(s.overlaps),
                 "samples": s.samples} for s in segments]}
        for s in entry["segments"]:
            segment = StiegerSegment(s["run"], s["index"], tuple(s["trials"]), tuple(s["overlaps"]), s["samples"])
            found.append(SourceRecording(
                recording_id=identifier(f"{path.stem}_{segment.member}"), subject_id=identifier(match.group(1)),
                session_id=identifier(match.group(2)), run_id=identifier(f"run{segment.run}"), path=path,
                member=segment.member, source_rate_hz=float(entry["rate"]), source_samples=segment.samples,
                channel_names=tuple(entry["labels"])))
    if cache:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        Path(cache).write_text(json.dumps(table, indent=1, sort_keys=True))
    return found


def load_stieger(path: Path, member: str) -> np.ndarray:
    """One stitched segment in µV (the files store µV)."""
    store = _load_mat(path)
    data = np.asarray(store["BCI"].data, dtype=object).ravel()
    for segment in stieger_segments(store)[0]:
        if segment.member == member:
            pieces = [np.asarray(data[i], dtype=np.float64)[:, (0 if k == 0 else segment.overlaps[k - 1]):]
                      for k, i in enumerate(segment.trials)]
            return np.concatenate(pieces, axis=1)
    raise KeyError(f"{path}: no segment {member!r}")


# ------------------------------------------------------------------------- corpora

def corpus(dataset_id: str, raw_root: Path, cache_root: Path | None = None) -> tuple[Corpus, dict]:
    """The corpus for one dataset id under ``raw_root``."""
    raw = Path(raw_root)
    cache = None if cache_root is None else Path(cache_root) / f"{dataset_id}.scan.json"
    lee = {"lee2019-mi": "MNE-lee2019-mi-data", "lee2019-ssvep": "MNE-lee2019-ssvep-data",
           "lee2019-erp": "MNE-lee2019-erp-data"}
    if dataset_id in lee:
        root = raw / "moabb" / lee[dataset_id]
        return Corpus(dataset_id, (root,), lambda roots: scan_lee2019(roots, cache=cache), load_lee2019,
                      "nasion"), {}
    edf = {
        "eegmmidb": (raw / "physionet_eegmmidb", "parent", None, "unknown"),
        "schirrmeister2017": (raw / "moabb" / "MNE-schirrmeister2017-data", "stem", None, "unknown"),
        "siena": (raw / "physionet" / "siena-scalp-eeg" / "1.0.0", "parent", None, "unknown"),
        "hmc-sleep": (raw / "physionet" / "hmc-sleep-staging" / "1.1" / "recordings", "stem",
                      raw / "physionet" / "hmc-sleep-staging" / "1.1" / "RECORDS",
                      "contralateral mastoid (M1/M2), per the channel labels"),
    }
    if dataset_id in edf:
        root, subject_from, records, reference = edf[dataset_id]
        return Corpus(dataset_id, (root,), lambda roots: scan_edf(roots, subject_from=subject_from, records=records),
                      load_edf, reference), {}
    cnt = {"seed": raw / "affective" / "SEED_extracted" / "SEED" / "SEED_EEG" / "SEED_RAW_EEG",
           "seed-v": raw / "affective" / "SEED-V_extracted" / "SEED-V" / "EEG_raw"}
    if dataset_id in cnt:
        return Corpus(dataset_id, (cnt[dataset_id],), scan_cnt, load_cnt), {}
    if dataset_id == "stieger2021":
        return Corpus(dataset_id, (raw / "stieger2021",), lambda roots: scan_stieger(roots, cache=cache),
                      load_stieger), {}
    raise KeyError(dataset_id)


DATASETS = ("eegmmidb", "schirrmeister2017", "seed", "seed-v", "siena", "hmc-sleep",
            "lee2019-ssvep", "lee2019-mi", "lee2019-erp", "stieger2021")


def build(dataset_id: str, raw_root: str | Path, split: Mapping, destination: str | Path,
          cache_root: str | Path | None = None) -> dict:
    """Write ``destination/<dataset_id>`` and return its report."""
    source, extra = corpus(dataset_id, Path(raw_root), cache_root)
    return {**build_store(source, Path(destination) / dataset_id, split, grain_seconds=4), **extra}


__all__ = ["build", "corpus", "DATASETS", "scan_edf", "load_edf", "scan_cnt", "load_cnt", "scan_lee2019",
           "load_lee2019", "scan_stieger", "load_stieger", "stieger_segments"]
