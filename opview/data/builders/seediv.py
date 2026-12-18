"""SEED-IV: the 24 publisher video segments of each of 45 session MATs (15 people x 3), 200 Hz; 4 s grains.

Segments stay separate recordings; CB1/CB2 have no 10-05 position, so 60 of the
62 documented channels are stored.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import scipy.io as sio

from .common import Corpus, SourceRecording, build_store
from .edf_cnt_lee_stieger import CNT_SCALP_CHANNELS  # SEED-IV's Channel Order.xlsx, identical to SEED's
from .trial_stores import datasets_share

REFERENCE = "unknown; publisher reference preserved, no offline rereference"
VIDEO_MEMBER = re.compile(r"^[a-zA-Z_]+_eeg(\d+)$")


def scan_seediv(roots: Sequence[Path]) -> list[SourceRecording]:
    found = []
    for session in ("1", "2", "3"):
        paths = sorted((Path(roots[0]) / "eeg_raw_data" / session).glob("*.mat"))
        if len(paths) != 15:
            raise FileNotFoundError(f"{roots[0]}: session {session} lacks some of the 15 people")
        for path in paths:
            person = str(int(path.stem.split("_")[0]))
            videos = [(int(VIDEO_MEMBER.fullmatch(name)[1]), name, shape[1])
                      for name, shape, _ in sio.whosmat(path) if VIDEO_MEMBER.fullmatch(name)]
            if sorted(v for v, _, _ in videos) != list(range(1, 25)):
                raise ValueError(f"{path}: expected 24 video members")
            found.extend(SourceRecording(
                recording_id=f"seed_iv:S{person}:session{session}:video{video}", subject_id=person,
                session_id=session, run_id=f"video{video}", path=path, member=name, source_rate_hz=200.0,
                source_samples=int(samples), channel_names=CNT_SCALP_CHANNELS, reference=REFERENCE)
                for video, name, samples in sorted(videos))
    return found


def load_seediv(path: Path, member: str) -> np.ndarray:
    values = np.asarray(sio.loadmat(path, variable_names=[member])[member])
    if values.shape[0] != 62:
        raise ValueError(f"{path}:{member}: expected 62 channels")
    return np.asarray(values, dtype=np.float64)


def seediv_corpus(raw_root: Path) -> Corpus:
    return Corpus("seed_iv", (datasets_share(raw_root) / "affective" / "seed_iv",), scan_seediv, load_seediv, REFERENCE)


DATASETS = ("seed_iv",)


def build(dataset_id: str, raw_root: str | Path, split: Mapping, destination: str | Path,
          cache_root: str | Path | None = None) -> dict:
    """Write ``destination/seed_iv`` and return its report."""
    if dataset_id != "seed_iv":
        raise KeyError(dataset_id)
    report = build_store(seediv_corpus(Path(raw_root)), Path(destination) / dataset_id, split, grain_seconds=4)
    return {**report, "source_to_microvolts_factor": 1.0, "reference": REFERENCE}


__all__ = ["DATASETS", "build", "seediv_corpus", "scan_seediv", "load_seediv"]
