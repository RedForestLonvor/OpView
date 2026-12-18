"""Trial stores: corpora released as separate trials, each trial its own recording.

Grains never cross a trial boundary and trials are never joined or padded; the
tail shorter than one grain stays unused.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .common import Corpus, SourceRecording, build_store

NAKANISHI_CHANNELS = ("PO7", "PO3", "POz", "PO4", "PO8", "O1", "Oz", "O2")
NAKANISHI_SHAPE = (12, 8, 1114, 15)  # target, channel, sample, trial; 256 Hz, µV
NAKANISHI_REFERENCE = "CMS electrode nearCz; native BioSemi reference preserved, no offline rereference"


def _nakanishi_files(root: Path) -> list[Path]:
    files = sorted(Path(root).glob("s*.mat"), key=lambda p: int(p.stem[1:]))
    if [p.name for p in files] != [f"s{i}.mat" for i in range(1, 11)]:
        raise FileNotFoundError(f"{root}: expected the author release s1.mat..s10.mat")
    return files


@lru_cache(maxsize=1)
def _nakanishi_array(path: Path) -> np.ndarray:
    import scipy.io as sio

    values = np.asarray(sio.loadmat(path, variable_names=["eeg"])["eeg"])
    if values.shape != NAKANISHI_SHAPE:
        raise ValueError(f"{path}: eeg has shape {values.shape}")
    return values


def scan_nakanishi(roots: Sequence[Path]) -> list[SourceRecording]:
    """180 trials (12 targets x 15 trials) of 1114 samples per author subject s1..s10."""
    found = []
    for path in _nakanishi_files(roots[0]):
        person = str(int(path.stem[1:]))
        for target in range(12):
            for trial in range(15):
                member = f"target{target:02d}:trial{trial:02d}"
                found.append(SourceRecording(
                    recording_id=f"nakanishi2015:S{int(person):02d}:{member}", subject_id=person, session_id="1",
                    run_id=member, path=path, member=member, source_rate_hz=256.0, source_samples=1114,
                    channel_names=NAKANISHI_CHANNELS, reference=NAKANISHI_REFERENCE))
    return found


def load_nakanishi(path: Path, member: str) -> np.ndarray:
    target, trial = (int(v) for v in re.fullmatch(r"target(\d{2}):trial(\d{2})", member).groups())
    return np.asarray(_nakanishi_array(Path(path))[target, :, :, trial], dtype=np.float64)


NAKANISHI_ROOT = "moabb/MNE-nakanishi-data/mnakanishi/12JFPM_SSVEP/raw/master/data"


def nakanishi2015(raw_root: Path) -> tuple[Corpus, dict]:
    """Nakanishi2015 SSVEP, author release of 10 people (MOABB lists 9): 4 x 1 s grains per trial."""
    root = Path(raw_root) / NAKANISHI_ROOT
    return (Corpus("nakanishi2015", (root,), scan_nakanishi, load_nakanishi, NAKANISHI_REFERENCE),
            dict(grain_seconds=1, source_to_microvolts_factor=1.0))


__all__ = ["nakanishi2015", "scan_nakanishi", "load_nakanishi"]


# ----------------------------------------------------------------- Wang2016, BETA (SSVEP)

# Wang2016 and BETA share this 64-row order; CB1/CB2 have no 10-05 position, so 62 channels remain.
SSVEP_64 = (
    "Fp1", "Fpz", "Fp2", "AF3", "AF4", "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8", "FT7", "FC5", "FC3",
    "FC1", "FCz", "FC2", "FC4", "FC6", "FT8", "T7", "C5", "C3", "C1", "Cz", "C2", "C4", "C6", "T8", "M1", "TP7",
    "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6", "TP8", "M2", "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6",
    "P8", "PO7", "PO5", "PO3", "POz", "PO4", "PO6", "PO8", "CB1", "O1", "Oz", "O2", "CB2",
)
WANG_REFERENCE = "Cz vertex; native publisher reference preserved, no offline rereference"
BETA_REFERENCE = "Cz; native publisher reference preserved, no offline rereference"
BETA_ROOT = "moabb/MNE-liu2020beta-data"


def datasets_share(raw_root: Path) -> Path:
    """Base raw directory for standalone benchmark releases under ``raw_root``."""
    return Path(raw_root)


def _numbered_files(root: Path, people: int) -> list[Path]:
    files = sorted(Path(root).glob("S*.mat"), key=lambda p: int(p.stem[1:]))
    if [p.name for p in files] != [f"S{i}.mat" for i in range(1, people + 1)]:
        raise FileNotFoundError(f"{root}: expected S1.mat..S{people}.mat")
    return files


def scan_ssvep_trials(roots: Sequence[Path], dataset_id: str) -> list[SourceRecording]:
    """One recording per published trial: Wang 40 targets x 6 blocks of 6 s, BETA 40 x 4 of 3 s (S1-S15) or 4 s."""
    wang = dataset_id == "wang2016"
    found = []
    for path in _numbered_files(roots[0], 35 if wang else 70):
        person = int(path.stem[1:])
        samples = 1500 if wang else (750 if person <= 15 else 1000)
        for target in range(40):
            for block in range(6 if wang else 4):
                member = f"target{target:02d}:block{block}"
                found.append(SourceRecording(
                    recording_id=f"{dataset_id}:S{person:02d}:{member}", subject_id=str(person), session_id="1",
                    run_id=member, path=path, member=member, source_rate_hz=250.0, source_samples=samples,
                    channel_names=SSVEP_64, reference=WANG_REFERENCE if wang else BETA_REFERENCE))
    return found


@lru_cache(maxsize=1)
def _ssvep_array(path: Path, wang: bool) -> np.ndarray:
    """Wang ``data[channel, time, target, block]``; BETA ``data.EEG[channel, time, block, target]`` (µV)."""
    import scipy.io as sio

    data = sio.loadmat(path, variable_names=["data"])["data"]
    return np.asarray(data if wang else data["EEG"][0, 0])


def load_ssvep_trial(path: Path, member: str, wang: bool) -> np.ndarray:
    target, block = (int(v) for v in re.fullmatch(r"target(\d{2}):block(\d)", member).groups())
    array = _ssvep_array(Path(path), wang)
    if array.shape[0] != 64 or array.shape[2:] != ((40, 6) if wang else (4, 40)):
        raise ValueError(f"{path}: unexpected trial tensor {array.shape}")
    return np.asarray(array[:, :, target, block] if wang else array[:, :, block, target], dtype=np.float64)


def wang2016(raw_root: Path, cache_root: Path | None = None) -> tuple[Corpus, dict]:
    """THU benchmark, author release of 35 people (MOABB's copy lacks S35): 6 x 1 s grains per trial."""
    root = datasets_share(raw_root) / "thu_benchmark" / "raw"
    return (Corpus("wang2016", (root,), lambda roots: scan_ssvep_trials(roots, "wang2016"),
                   lambda path, member: load_ssvep_trial(path, member, True), WANG_REFERENCE),
            dict(grain_seconds=1, source_to_microvolts_factor=1.0, reference=WANG_REFERENCE))


def liu2020_beta(raw_root: Path, cache_root: Path | None = None) -> tuple[Corpus, dict]:
    """BETA, 70 people: 3 or 4 x 1 s grains per trial."""
    root = Path(raw_root) / BETA_ROOT
    return (Corpus("liu2020_beta", (root,), lambda roots: scan_ssvep_trials(roots, "liu2020_beta"),
                   lambda path, member: load_ssvep_trial(path, member, False), BETA_REFERENCE),
            dict(grain_seconds=1, source_to_microvolts_factor=1.0, reference=BETA_REFERENCE))


# ------------------------------------------------------------------------- Cho2017

CHO_ROOT = "moabb/MNE-gigadb-data/gigadb-datasets/live/pub/10.5524/100001_101000/100295/mat_data"
CHO_CHANNELS = (
    "Fp1", "AF7", "AF3", "F1", "F3", "F5", "F7", "FT7", "FC5", "FC3", "FC1", "C1", "C3", "C5", "T7", "TP7", "CP5",
    "CP3", "CP1", "P1", "P3", "P5", "P7", "P9", "PO7", "PO3", "O1", "Iz", "Oz", "POz", "Pz", "CPz", "Fpz", "Fp2",
    "AF8", "AF4", "AFz", "Fz", "F2", "F4", "F6", "F8", "FT8", "FC6", "FC4", "FC2", "FCz", "Cz", "C2", "C4", "C6",
    "T8", "TP8", "CP6", "CP4", "CP2", "P2", "P4", "P6", "P8", "P10", "PO8", "PO4", "O2",
)
# Empirical scale screen (cho_empirical_div32_screen.json): the MAT values are 32x µV.
CHO_TO_MICROVOLTS = 1.0 / 32.0
CHO_REFERENCE = "native publisher reference preserved; no offline rereference"


@lru_cache(maxsize=1)
def _cho_eeg(path: Path):
    import scipy.io as sio

    return sio.loadmat(path, variable_names=["eeg"], squeeze_me=True, struct_as_record=False)["eeg"]


def cho_members(eeg) -> list[tuple[str, str, int, int, int]]:
    """(member, field, noise index, start, stop): each 7 s trial of the four imagery/movement matrices
    (frame -2..5 s), the rest record, and two 5 s segments of each of the five noise matrices."""
    if float(eeg.srate) != 512.0 or list(np.asarray(eeg.frame)) != [-2000, 5000]:
        raise ValueError("Cho2017 rate or trial frame changed")
    members = []
    for kind in ("imagery", "movement"):
        count = int(getattr(eeg, f"n_{kind}_trials"))
        for side in ("left", "right"):
            field = f"{kind}_{side}"
            if np.asarray(getattr(eeg, field)).shape[1] != count * 3584:
                raise ValueError(f"Cho2017 {field} does not tile into {count} trials")
            members.extend((f"{field}:trial{i:03d}", field, -1, i * 3584, (i + 1) * 3584) for i in range(count))
    members.append(("rest", "rest", -1, 0, int(np.asarray(eeg.rest).shape[1])))
    for index in range(5):
        members.extend((f"noise{index}:segment{s:02d}", "noise", index, s * 2560, (s + 1) * 2560) for s in range(2))
    return members


def scan_cho(roots: Sequence[Path], cache: Path | None = None) -> list[SourceRecording]:
    from .common import ScanCache

    files = sorted(Path(roots[0]).glob("s*.mat"))
    if [p.name for p in files] != [f"s{i:02d}.mat" for i in range(1, 53)]:
        raise FileNotFoundError(f"{roots[0]}: expected s01.mat..s52.mat")
    scans, found = ScanCache(cache), []
    for path in files:
        members = scans.get(path)
        if members is None:
            members = [list(m) for m in cho_members(_cho_eeg(path))]
            scans.put(path, members)
        person = str(int(path.stem[1:]))
        found.extend(SourceRecording(
            recording_id=f"cho2017:S{person}:{name}", subject_id=person, session_id="1", run_id=name, path=path,
            member=name, source_rate_hz=512.0, source_samples=stop - start, channel_names=CHO_CHANNELS,
            reference=CHO_REFERENCE) for name, _, _, start, stop in members)
    scans.flush()
    return found


def load_cho(path: Path, member: str) -> np.ndarray:
    eeg = _cho_eeg(Path(path))
    _, field, index, start, stop = next(m for m in cho_members(eeg) if m[0] == member)
    array = np.asarray(eeg.noise[index] if field == "noise" else getattr(eeg, field))
    return np.asarray(array[:64, start:stop], dtype=np.float64) * CHO_TO_MICROVOLTS


def cho2017(raw_root: Path, cache_root: Path | None = None) -> tuple[Corpus, dict]:
    """Cho2017 imagery/movement trials, rest and noise segments of 52 people: 1 s grains."""
    cache = None if cache_root is None else Path(cache_root) / "cho2017.scan.json"
    return (Corpus("cho2017", (Path(raw_root) / CHO_ROOT,), lambda roots: scan_cho(roots, cache), load_cho,
                   CHO_REFERENCE),
            dict(grain_seconds=1, source_to_microvolts_factor=CHO_TO_MICROVOLTS, reference=CHO_REFERENCE))


# ---------------------------------------------------------------- Hinss2021 workload

HINSS_ROOT = "moabb/MNE-neuroergonomics2021-data/zenodo/5055046"
HINSS_REFERENCE = "publisher processed CAR; EEGLAB ref=average; no new rereference"
HINSS_TASKS = ("MATBeasy", "MATBmed", "MATBdiff")


def _hinss_files(root: Path) -> list[tuple[Path, str, str, str]]:
    """(path, person, session, task): S1/S2 MATB easy/med/diff and the unlabeled S3 testset; never RS/RSraw."""
    files = []
    for person in range(1, 16):
        for session in (1, 2):
            files.extend((root / f"P{person:02d}/S{session}/eeg/alldata_sbj{person:02d}_sess{session}_{task}.set",
                          str(person), str(session), task) for task in HINSS_TASKS)
        files.append((root / f"P{person:02d}/S3/eeg/testset_sbj{person:02d}_sess3.set", str(person), "3",
                      "unlabeled_workload_testset"))
    return files


def scan_hinss_workload(roots: Sequence[Path]) -> list[SourceRecording]:
    """One recording per published, non-overlapping 2 s epoch (61 channels, 250 Hz)."""
    import scipy.io as sio

    found = []
    for path, person, session, task in _hinss_files(Path(roots[0])):
        header = sio.loadmat(path, variable_names=["pnts", "srate", "trials", "chanlocs"], simplify_cells=True)
        if header["pnts"] != 500 or header["srate"] != 250:
            raise ValueError(f"{path}: expected 2 s epochs at 250 Hz")
        names = tuple(str(c["labels"]) for c in header["chanlocs"])
        found.extend(SourceRecording(
            recording_id=f"{path.stem}:epoch{epoch:04d}", subject_id=person, session_id=session, run_id=task,
            path=path, member=f"epoch{epoch}", source_rate_hz=250.0, source_samples=500, channel_names=names,
            reference=HINSS_REFERENCE) for epoch in range(int(header["trials"])))
    return found


@lru_cache(maxsize=1)
def _hinss_epochs(path: Path) -> np.ndarray:
    import mne

    return mne.io.read_epochs_eeglab(path, verbose=False).get_data(copy=True) * 1e6


def load_hinss_epoch(path: Path, member: str) -> np.ndarray:
    return np.asarray(_hinss_epochs(Path(path))[int(member.removeprefix("epoch"))], dtype=np.float64)


def hinss2021_workload_epochs(raw_root: Path, cache_root: Path | None = None) -> tuple[Corpus, dict]:
    """Hinss2021 processed MATB/testset epochs (publisher 1-40 Hz, CAR, 250 Hz): one 2 s grain each."""
    return (Corpus("hinss2021_workload_epochs", (Path(raw_root) / HINSS_ROOT,), scan_hinss_workload,
                   load_hinss_epoch, HINSS_REFERENCE),
            dict(grain_seconds=2, source_to_microvolts_factor=1.0, reference=HINSS_REFERENCE))


# ------------------------------------------------------------------------- dispatch

CORPORA = {"nakanishi2015": nakanishi2015, "wang2016": wang2016, "liu2020_beta": liu2020_beta,
           "cho2017": cho2017, "hinss2021_workload_epochs": hinss2021_workload_epochs}
DATASETS = tuple(CORPORA)


def build(dataset_id: str, raw_root: str | Path, split: Mapping, destination: str | Path,
          cache_root: str | Path | None = None) -> dict:
    """Write ``destination/<dataset_id>`` and return its report."""
    make = CORPORA[dataset_id]
    corpus, extra = make(Path(raw_root)) if make is nakanishi2015 else make(Path(raw_root), cache_root)
    report = build_store(corpus, Path(destination) / dataset_id, split, grain_seconds=extra["grain_seconds"])
    return {**report, **extra}


__all__ += ["DATASETS", "CORPORA", "build", "wang2016", "liu2020_beta", "cho2017", "hinss2021_workload_epochs",
            "scan_ssvep_trials", "load_ssvep_trial", "scan_cho", "load_cho", "cho_members",
            "scan_hinss_workload", "load_hinss_epoch", "datasets_share"]
