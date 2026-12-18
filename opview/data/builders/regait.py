"""ReGAIT start/stop gait ErrP+MI runs: each openloop MAT in the publisher ZIPs is one recording, the first
28 rows of ``data_EEG`` (250 Hz, µV); 4 s grains. Subject ids are ``<batch>_Rxx``; the splits group equal
Rxx across batches. ``session_trials_*`` MATs are summaries, not acquisitions.
"""
from __future__ import annotations

import re
import zipfile
from functools import lru_cache
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from scipy.io import loadmat

from .common import Corpus, SourceRecording, build_store

FOLDERS = {"start": "start_gait_zenodo_10828804", "stop": "stop_gait_zenodo_14190392"}
RUNS = {"start": 211, "stop": 401}
EEG_ROWS = 28  # then 4 EOG and 3 inertial rows
REFERENCE = "right ear lobe"


def share_root(raw_root: Path) -> Path:
    """``<raw_root>/regait/ReGAIT_ErrP`` directory holding the publisher ZIPs."""
    return Path(raw_root) / "regait" / "ReGAIT_ErrP"


@lru_cache(maxsize=1)
def _session(path: Path, member: str):
    with zipfile.ZipFile(path) as archive, archive.open(member) as handle:
        return loadmat(handle, squeeze_me=True, struct_as_record=False)["session"]


def _eeg(session) -> tuple[np.ndarray, list[str]]:
    device = session.conf.acquisition.device.devices_EEG
    values = np.asarray(session.data_EEG)
    if float(device.fm) != 250 or values.shape[0] != 35:
        raise ValueError("unexpected ReGAIT data_EEG shape or rate")
    names = [str(s) for s in np.atleast_1d(device.electrodes_names_selected)][:EEG_ROWS]
    return np.asarray(values[:EEG_ROWS], dtype=np.float64), names


def scan_regait(roots: Sequence[Path], batch: str, cache: Path | None = None) -> list[SourceRecording]:
    from .common import ScanCache

    scans, found = ScanCache(cache), []
    for path in sorted((Path(roots[0]) / FOLDERS[batch]).glob("*.zip")):
        subject = path.stem.split("_")[0]
        runs = scans.get(path)
        if runs is None:
            with zipfile.ZipFile(path) as archive:
                members = sorted(n for n in archive.namelist() if n.lower().endswith(".mat")
                                 and not Path(n).stem.startswith("session_trials_"))
            runs = []
            for member in members:
                values, names = _eeg(_session(path, member))
                runs.append({"member": member, "samples": int(values.shape[1]), "channels": names})
            scans.put(path, runs)
        for run in runs:
            stem = Path(run["member"]).stem
            if not re.fullmatch(rf"{subject}_\d{{8}}_openloop_\d+", stem):
                raise ValueError(f"{path}: unexpected acquisition {run['member']}")
            found.append(SourceRecording(
                recording_id=f"{batch}:{path.stem}:{stem}", subject_id=f"{batch}_{subject}", session_id=path.stem,
                run_id=stem, path=path, member=run["member"], source_rate_hz=250.0, source_samples=run["samples"],
                channel_names=tuple(run["channels"]), reference=REFERENCE))
    scans.flush()
    if len(found) != RUNS[batch]:
        raise FileNotFoundError(f"ReGAIT {batch}: {len(found)} runs, the release holds {RUNS[batch]}")
    return found


def load_regait(path: Path, member: str) -> np.ndarray:
    return _eeg(_session(Path(path), member))[0]


def regait_corpus(dataset_id: str, raw_root: Path, cache_root: Path | None = None) -> Corpus:
    batch = dataset_id.removeprefix("regait_")
    cache = None if cache_root is None else Path(cache_root) / f"{dataset_id}.scan.json"
    return Corpus(dataset_id, (share_root(raw_root),), lambda roots: scan_regait(roots, batch, cache),
                  load_regait, REFERENCE)


DATASETS = ("regait_start", "regait_stop")


def build(dataset_id: str, raw_root: str | Path, split: Mapping, destination: str | Path,
          cache_root: str | Path | None = None) -> dict:
    """Write ``destination/<dataset_id>`` and return its report."""
    if dataset_id not in DATASETS:
        raise KeyError(dataset_id)
    corpus = regait_corpus(dataset_id, Path(raw_root), None if cache_root is None else Path(cache_root))
    report = build_store(corpus, Path(destination) / dataset_id, split, grain_seconds=4)
    return {**report, "source_to_microvolts_factor": 1.0, "reference": REFERENCE}


__all__ = ["DATASETS", "build", "regait_corpus", "scan_regait", "load_regait"]
