"""MOABB-downloaded publisher runs: BNCI 2014-008/009, 2015-001/013, EPFL P300,
Cattan2019 PHMD, Hinss2021 RSraw and Thielen2021 c-VEP; 4 s grains.

Each publisher run, file or timestamp span is one recording; nothing is joined.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from scipy.io import loadmat

from ..geometry import normalize_channel
from .common import Corpus, SourceRecording, build_store

BNCI = "moabb/MNE-bnci-data/~bci/database"
BNCI_CHANNELS_MI = ("FC3", "FCz", "FC4", "C5", "C3", "C1", "Cz", "C2", "C4", "C6", "CP3", "CPz", "CP4")
# folder, people, members per file, rate, channels, unit factor to µV (009 is published in 0.1 µV), reference
BNCI_EXTRA = {
    "bnci2014_008": ("008-2014", 8, 1, 256.0, 8, 1.0, "right earlobe"),
    "bnci2014_009": ("009-2014", 10, 3, 256.0, 16, 0.1, "linked earlobes"),
    "bnci2015_001": ("001-2015", 12, 1, 512.0, 13, 1.0, "unknown; source reference preserved, no offline CAR"),
}
PUBLISHER_REFERENCE = "unknown native publisher reference; no offline rereference"
EPFL_ROOT = "moabb/MNE-epflp300-data/groups/m/mm/mmspg/www/BCI/p300"
EPFL_CHANNELS = ("Fp1", "AF3", "F7", "F3", "FC1", "FC5", "T7", "C3", "CP1", "CP5", "P7", "P3", "Pz", "PO3", "O1",
                 "Oz", "O2", "PO4", "P4", "P8", "CP6", "CP2", "C4", "T8", "FC6", "FC2", "F4", "F8", "AF4", "Fp2",
                 "Fz", "Cz")
# The one pretrain/dev file whose filtered median |x| (225 µV) failed the amplitude gate.
EPFL_AMPLITUDE_QUARANTINE = ("epflp300:7:3:eeg_200605161701_epochs:file",)
CATTAN_ROOT = "moabb/MNE-headmounted-data/record/2617085/files"
CATTAN_CHANNELS = ("Fp1", "Fp2", "FC5", "Fz", "FC6", "T7", "Cz", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "Oz", "O2")
CATTAN_REFERENCE = "right earlobe (publisher acquisition; no offline rereference)"
HINSS_ROOT = "moabb/MNE-neuroergonomics2021-data/zenodo/5055046"
HINSS_REFERENCE = "publisher RSraw header reference=common; no offline rereference"
THIELEN_ROOT = "moabb/MNE-thielen2021-data/dcc/DSC_2018.00122_448_v3/sourcedata/offline"
# GDF labels are the amplifier's EXG sockets; MOABB's ELECTRODE_MAPPING names the scalp sites.
THIELEN_SOCKETS = (("AF3", "Fpz"), ("F3", "T7"), ("FC5", "O1"), ("P7", "POz"), ("P8", "Oz"), ("FC6", "Iz"),
                   ("F4", "O2"), ("AF4", "T8"))


# ------------------------------------------------------------------ BNCI 008/009/2015-001

@lru_cache(maxsize=1)
def _bnci_runs(path: Path) -> tuple:
    return tuple(np.atleast_1d(loadmat(path, struct_as_record=False, squeeze_me=True)["data"]))


def _bnci_values(run, dataset_id: str) -> tuple[np.ndarray, tuple[str, ...]]:
    _, _, _, rate, channels, factor, _ = BNCI_EXTRA[dataset_id]
    values = np.asarray(run.X)
    # 008 has no fs field; its acquisition is 256 Hz.
    if values.ndim != 2 or values.shape[1] != channels or float(getattr(run, "fs", 256.0)) != rate:
        raise ValueError(f"{dataset_id}: unexpected publisher X shape or rate")
    names = BNCI_CHANNELS_MI if dataset_id == "bnci2015_001" else tuple(str(x) for x in run.channels)
    return np.asarray(values.T, dtype=np.float64) * factor, names


def _bnci_files(root: Path, dataset_id: str) -> list[Path]:
    folder, people = BNCI_EXTRA[dataset_id][:2]
    if dataset_id == "bnci2015_001":
        expected = {f"S{i:02d}{s}.mat" for i in range(1, 13) for s in ("ABC" if i in (8, 9, 10, 11) else "AB")}
    else:
        expected = {f"A{i:02d}{'S' if dataset_id == 'bnci2014_009' else ''}.mat" for i in range(1, people + 1)}
    files = sorted((root / folder).glob("*.mat"))
    if {p.name for p in files} != expected:
        raise FileNotFoundError(f"{root / folder}: incomplete {dataset_id} release")
    return files


def scan_bnci_extra(roots: Sequence[Path], dataset_id: str) -> list[SourceRecording]:
    _, _, members, rate, _, _, reference = BNCI_EXTRA[dataset_id]
    found = []
    for path in _bnci_files(roots[0], dataset_id):
        number, session = re.fullmatch(r"[AS](\d\d)([A-Z]?)\.mat", path.name).groups()
        runs = _bnci_runs(path)
        if len(runs) != members:
            raise ValueError(f"{path}: {len(runs)} publisher runs")
        for i, run in enumerate(runs):
            values, names = _bnci_values(run, dataset_id)
            found.append(SourceRecording(
                recording_id=f"{dataset_id}:{path.stem}:member{i}", subject_id=str(int(number)),
                session_id=session or "1", run_id=f"member{i}", path=path, member=str(i), source_rate_hz=rate,
                source_samples=values.shape[1], channel_names=names, reference=reference))
    return found


# ------------------------------------------------------------------ BNCI 2015-013, EPFL P300

@lru_cache(maxsize=1)
def _payload(path: Path, key: str):
    return loadmat(path, variable_names=[key], squeeze_me=True, struct_as_record=False)[key]


def _bnci013_values(run) -> tuple[np.ndarray, tuple[str, ...]]:
    labels = tuple(str(n).strip() for n in np.atleast_1d(run.header.Label))
    values = np.asarray(run.eeg)
    # header.Label ends in a Status entry that eeg does not hold.
    if values.shape[1:] != (64,) or float(run.header.SampleRate) != 512.0 or labels[-1].lower() != "status":
        raise ValueError("BNCI 2015-013 run layout changed")
    return np.asarray(values.T, dtype=np.float64), tuple(normalize_channel(n) for n in labels[:-1])


def scan_bnci013(roots: Sequence[Path]) -> list[SourceRecording]:
    files = sorted(Path(roots[0]).glob("*.mat"))
    if {p.name for p in files} != {f"Subject{i:02d}_s{s}.mat" for i in range(1, 7) for s in (1, 2)}:
        raise FileNotFoundError(f"{roots[0]}: incomplete BNCI 2015-013 release")
    found = []
    for path in files:
        person, session = re.fullmatch(r"Subject(\d{2})_s([12])\.mat", path.name).groups()
        person = str(int(person))
        for i, run in enumerate(np.atleast_1d(_payload(path, "run"))):
            values, names = _bnci013_values(run)
            found.append(SourceRecording(
                recording_id=f"bnci2015_013:{person}:{session}:{path.stem}:{i}", subject_id=person,
                session_id=session, run_id=str(i), path=path, member=str(i), source_rate_hz=512.0,
                source_samples=values.shape[1], channel_names=names, reference=PUBLISHER_REFERENCE))
    return found


def _epfl_values(native) -> np.ndarray:
    """The 32 scalp rows (34 rows hold two mastoids last) without the all-channel trailing zero padding."""
    values = np.asarray(native)
    nonzero = np.flatnonzero(np.any(values != 0, axis=0))
    if values.shape[0] != 34 or not len(nonzero):
        raise ValueError("EPFL file is not 34 x samples")
    return np.asarray(values[:32, :int(nonzero[-1]) + 1], dtype=np.float64)


def scan_epfl(roots: Sequence[Path]) -> list[SourceRecording]:
    found = []
    for path in sorted(Path(roots[0]).glob("subject*/session*/eeg_*_epochs.mat")):
        person = path.parent.parent.name.removeprefix("subject")
        session = path.parent.name.removeprefix("session")
        found.append(SourceRecording(
            recording_id=f"epflp300:{person}:{session}:{path.stem}:file", subject_id=person, session_id=session,
            run_id=path.stem, path=path, member="", source_rate_hz=2048.0,
            source_samples=_epfl_values(_payload(path, "data")).shape[1], channel_names=EPFL_CHANNELS,
            reference=PUBLISHER_REFERENCE))
    if len(found) != 8 * 4 * 6:
        raise FileNotFoundError(f"{roots[0]}: expected 8 people x 4 sessions x 6 files")
    return found


# ------------------------------------------------------------------ Cattan2019 PHMD

def _cattan_spans(path: Path) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Columns: time (s), 16 EEG (µV), stimulus. Recordings split where the 512 Hz time grid jumps."""
    array = np.asarray(loadmat(path, variable_names=["data"])["data"])
    if array.ndim != 2 or array.shape[1] != 18:
        raise ValueError(f"{path}: expected samples x 18")
    # Timestamps are serialised to 8 decimals; two rounded endpoints may differ by 1e-8 s.
    cuts = 1 + np.flatnonzero(~np.isclose(np.diff(array[:, 0]), 1.0 / 512.0, rtol=0, atol=1.01e-8))
    limits = np.r_[0, cuts, len(array)]
    return array[:, 1:17].T, [(int(a), int(b)) for a, b in zip(limits, limits[1:])]


def scan_cattan(roots: Sequence[Path]) -> list[SourceRecording]:
    found = []
    for directory in sorted(Path(roots[0]).glob("subject_*.mat")):  # each a directory holding one MAT
        (path,) = sorted(directory.glob("*.mat"))
        subject = str(int(directory.name[8:10]))
        for index, (start, stop) in enumerate(_cattan_spans(path)[1]):
            found.append(SourceRecording(
                recording_id=f"subject_{int(subject):02d}_seg{index}", subject_id=subject, session_id="1",
                run_id="1", path=path, member=f"seg{index}", source_rate_hz=512.0, source_samples=stop - start,
                channel_names=CATTAN_CHANNELS, reference=CATTAN_REFERENCE))
    return found


def load_cattan(path: Path, member: str) -> np.ndarray:
    values, spans = _cattan_spans(path)
    start, stop = spans[int(member.removeprefix("seg"))]
    return np.asarray(values[:, start:stop], dtype=np.float64)


# ------------------------------------------------------------------ Hinss2021 RSraw

def _hinss_header(path: Path) -> tuple[int, tuple[str, ...], list[int]]:
    """Samples, kept names and rows: the raw channels minus TP10, the cardiac electrode the
    publisher removed from every processed RS file. Row order is the raw file's own."""
    header = loadmat(path, variable_names=["pnts", "srate", "chanlocs"], simplify_cells=True)
    names = [str(c["labels"]) for c in header["chanlocs"]]
    if header["srate"] != 500 or len(names) != 62 or "TP10" not in names:
        raise ValueError(f"{path}: expected 62-channel 500 Hz RSraw with TP10")
    rows = [i for i, name in enumerate(names) if name != "TP10"]
    return int(header["pnts"]), tuple(names[i] for i in rows), rows


def scan_hinss(roots: Sequence[Path]) -> list[SourceRecording]:
    paths = sorted(Path(roots[0]).glob("P*/S*/eeg/alldata_sbj*_sess*_RSraw.set"))
    if len(paths) != 45:
        raise FileNotFoundError(f"{roots[0]}: expected 15 people x 3 RSraw sessions")
    found = []
    for path in paths:
        samples, names, _ = _hinss_header(path)
        found.append(SourceRecording(
            recording_id=path.stem, subject_id=str(int(path.parents[2].name[1:])),
            session_id=str(int(path.parents[1].name[1:])), run_id="RSraw", path=path, member="",
            source_rate_hz=500.0, source_samples=samples, channel_names=names, reference=HINSS_REFERENCE))
    return found


def load_hinss(path: Path, member: str) -> np.ndarray:
    import mne

    _, _, rows = _hinss_header(path)
    with mne.io.read_raw_eeglab(path, preload=False, verbose=False) as raw:
        return np.asarray(raw.get_data(picks=rows) * 1e6, dtype=np.float64)


# ------------------------------------------------------------------ Thielen2021 GDF

def scan_thielen(roots: Sequence[Path]) -> list[SourceRecording]:
    """One offline block per GDF: ``sub-NN/block_M/sub-NN_<yyyymmdd>_block_M_main_eeg.gdf``."""
    import mne

    paths = sorted(Path(roots[0]).glob("sub-*/block_*/*_main_eeg.gdf"))
    if len(paths) != 30 * 5:
        raise FileNotFoundError(f"{roots[0]}: expected 30 people x 5 offline blocks")
    found = []
    for path in paths:
        subject, block = path.parent.parent.name, path.parent.name
        raw = mne.io.read_raw_gdf(path, stim_channel="status", preload=False, verbose=False)
        found.append(SourceRecording(
            recording_id=f"{subject}-{block}", subject_id=subject, session_id=path.stem.split("_")[1],
            run_id=block, path=path, member="", source_rate_hz=float(raw.info["sfreq"]),
            source_samples=int(raw.n_times), channel_names=tuple(site for _, site in THIELEN_SOCKETS),
            reference="CMS/DRL"))
        raw.close()
    return found


def load_thielen(path: Path, member: str) -> np.ndarray:
    import mne

    raw = mne.io.read_raw_gdf(path, stim_channel="status", preload=True, verbose=False)
    try:
        return np.asarray(raw.get_data(picks=[raw.ch_names.index(s) for s, _ in THIELEN_SOCKETS]) * 1e6,
                          dtype=np.float64)
    finally:
        raw.close()


# ------------------------------------------------------------------ corpora

def corpus(dataset_id: str, raw_root: Path) -> tuple[Corpus, dict, tuple[str, ...]]:
    """Corpus, extra report fields and excluded recording ids of one dataset."""
    raw = Path(raw_root)
    if dataset_id in BNCI_EXTRA:
        factor, reference = BNCI_EXTRA[dataset_id][5:]
        return (Corpus(dataset_id, (raw / BNCI,), lambda roots: scan_bnci_extra(roots, dataset_id),
                       lambda path, member: _bnci_values(_bnci_runs(path)[int(member)], dataset_id)[0], reference),
                dict(source_to_microvolts_factor=factor, reference=reference), ())
    if dataset_id == "bnci2015_013":
        return (Corpus(dataset_id, (raw / BNCI / "013-2015",), scan_bnci013,
                       lambda path, member: _bnci013_values(np.atleast_1d(_payload(path, "run"))[int(member)])[0],
                       PUBLISHER_REFERENCE),
                dict(source_to_microvolts_factor=1.0, reference=PUBLISHER_REFERENCE), ())
    if dataset_id == "epflp300":
        return (Corpus(dataset_id, (raw / EPFL_ROOT,), scan_epfl,
                       lambda path, member: _epfl_values(_payload(path, "data")), PUBLISHER_REFERENCE),
                dict(source_to_microvolts_factor=1.0, reference=PUBLISHER_REFERENCE,
                     excluded_amplitude_quarantine=list(EPFL_AMPLITUDE_QUARANTINE)), EPFL_AMPLITUDE_QUARANTINE)
    if dataset_id == "cattan2019_phmd":
        return (Corpus(dataset_id, (raw / CATTAN_ROOT,), scan_cattan, load_cattan, CATTAN_REFERENCE),
                dict(source_to_microvolts_factor=1.0, reference=CATTAN_REFERENCE), ())
    if dataset_id == "hinss2021_rsraw":
        return (Corpus(dataset_id, (raw / HINSS_ROOT,), scan_hinss, load_hinss, HINSS_REFERENCE),
                dict(source_to_microvolts_factor=1.0, reference=HINSS_REFERENCE, removed_channels=["TP10"]), ())
    if dataset_id == "thielen2021":
        return (Corpus(dataset_id, (raw / THIELEN_ROOT,), scan_thielen, load_thielen, "CMS/DRL"),
                dict(source_to_microvolts_factor=1.0, reference="CMS/DRL"), ())
    raise KeyError(dataset_id)


DATASETS = ("bnci2014_008", "bnci2014_009", "bnci2015_001", "bnci2015_013", "epflp300", "cattan2019_phmd",
            "hinss2021_rsraw", "thielen2021")


def build(dataset_id: str, raw_root: str | Path, split: Mapping, destination: str | Path,
          cache_root: str | Path | None = None) -> dict:
    """Write ``destination/<dataset_id>`` and return its report."""
    source, extra, exclude = corpus(dataset_id, Path(raw_root))
    report = build_store(source, Path(destination) / dataset_id, split, grain_seconds=4, exclude=exclude)
    return {**report, **extra}


__all__ = ["DATASETS", "build", "corpus"]
