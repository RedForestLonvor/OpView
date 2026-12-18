"""The development cells of the development panel: Lee2019 MI, ERP and SSVEP (OpenBMI) and FACED.

None of the four is in EEG-FM-Compass or EEG-FM-Bench. raw -> cache (one folder per task:
``x.npy`` float32 [N, C, T] µV at 256 Hz, ``rows.npz``, ``cell.json``) -> ``DevCell``. Every
recording goes through the store contract (``preprocess``: 0.1-75 Hz, 50/60 Hz notches,
amplitude gate, polyphase to 256 Hz) at its source rate before it is cut. Rows are sorted by
subject, then recording order (session, offline before online run, onset), so the rows of one
subject are in the order they were recorded.

Rows per subject: MI and SSVEP keep every trial (2 sessions x 200). ERP keeps 400 of the 8,280
flashes, the same in each class proportion, evenly spaced through the recording order. FACED
keeps 8 windows per clip (the shortest clip holds 8), evenly spaced through the clip.
"""
from __future__ import annotations

import json
import re
import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import geometry, preprocess
from .builders.edf_cnt_lee_stieger import _load_mat, load_lee2019
from .builders.faced import ROOT as FACED_ROOT, SCALP, faced_corpus, recording_info
from .compass_datasets import Cell

TASKS = ("lee2019_mi", "lee2019_erp", "lee2019_ssvep", "faced")
LEE = {"lee2019_mi": ("MI", 4.0), "lee2019_erp": ("ERP", 1.0), "lee2019_ssvep": ("SSVEP", 4.0)}
LEE_SUBJECTS = range(1, 55)
ERP_PER_SUBJECT = 400           # the rows one MI or SSVEP subject holds
FACED_WINDOWS_PER_CLIP = 8      # windows in the shortest clip (video 23, 34 s)
FACED_SUBJECTS = range(123)
# Stimuli_info.xlsx: duration in seconds of videos 1-28; Task_event.xlsx and Stimuli_info.xlsx: triggers 1-12
# negative, 13-16 neutral, 17-28 positive. Subjects 36-60 watched an 83 s version of video 22.
FACED_SECONDS = (81, 64, 73, 79, 69, 91, 56, 60, 106, 45, 60, 82, 35, 44, 39, 43, 56, 70, 73, 129, 77, 76, 34,
                 37, 68, 63, 54, 77)
FACED_CLASSES = ("negative", "neutral", "positive")
FACED_TOLERANCE_S = 1.5


def valence(video: int) -> int:
    return 0 if video <= 12 else 1 if video <= 16 else 2


@dataclass
class DevCell(Cell):
    """A development cell: classification, balanced accuracy, subject folds."""

    def __post_init__(self) -> None:
        self.meta = {"name": self.name, "channel_names": list(self.channel_names),
                     "class_names": list(self.class_names), "task": "classification",
                     "metric": "balanced_accuracy", "split_method": "subject folds", **self.meta}


def load(task: str, caches: str | Path) -> DevCell:
    """The cell of one task from ``<caches>/<task>``; ``x`` is a copy-on-write memory map (the file stays as is)."""
    folder = Path(caches) / task
    meta = json.loads((folder / "cell.json").read_text())
    with np.load(folder / "rows.npz") as rows:
        y, subjects = rows["y"].astype(np.int64), rows["subjects"].astype(np.int64)
    names = meta["channel_names"]
    return DevCell(task, np.load(folder / "x.npy", mmap_mode="c"), y, subjects, geometry.standard_1005_085(names),
                   names, meta["class_names"])


def evenly_spaced(n: int, k: int) -> np.ndarray:
    """``k`` of ``range(n)`` at the centres of ``k`` equal parts."""
    if not 0 < k <= n:
        raise ValueError(f"cannot take {k} of {n}")
    return ((np.arange(k) + 0.5) * n / k).astype(np.int64)


def render(raw: np.ndarray, rate: float, recording_id: str) -> np.ndarray:
    """One whole recording through the store contract: float32 [C, T] µV at 256 Hz."""
    values = preprocess.preprocess_recording(np.asarray(raw, dtype=np.float64), rate)
    preprocess.check_amplitude(values, recording_id)
    return preprocess.resample_recording(values, rate)


def cut(signal: np.ndarray, starts: np.ndarray, samples: int) -> np.ndarray:
    if len(starts) and (starts.min() < 0 or starts.max() + samples > signal.shape[1]):
        raise ValueError("a window leaves the recording")
    return np.stack([signal[:, s:s + samples] for s in starts]).astype(np.float32)


# ----------------------------------------------------------------------------- Lee2019

def lee_files(task: str, raw_root: str | Path) -> dict[int, list[tuple[int, Path]]]:
    """``subject -> [(session, file)]`` of one paradigm; both sessions of all 54 subjects are required."""
    paradigm = LEE[task][0]
    root = Path(raw_root) / "moabb" / f"MNE-lee2019-{paradigm.lower()}-data"
    files: dict[int, list[tuple[int, Path]]] = {}
    for path in sorted(root.rglob(f"sess*_subj*_EEG_{paradigm}.mat")):
        match = re.fullmatch(rf"sess(\d+)_subj(\d+)_EEG_{paradigm}\.mat", path.name)
        files.setdefault(int(match.group(2)), []).append((int(match.group(1)), path))
    if sorted(files) != list(LEE_SUBJECTS) or any(sorted(s for s, _ in v) != [1, 2] for v in files.values()):
        raise FileNotFoundError(f"{root}: expected sessions 1 and 2 of subjects 1-54")
    return {subject: sorted(v) for subject, v in files.items()}


def check_publisher_epochs(block, onset: np.ndarray, name: str) -> None:
    """Each publisher epoch ``smt[:, i]`` is ``x[t_i : t_i + L]`` up to a constant per channel (ERP: its baseline)."""
    signal, epochs = np.asarray(block.x), np.asarray(block.smt)
    length = epochs.shape[0]
    for i, t in enumerate(onset):
        difference = signal[t:t + length] - epochs[:, i]
        if difference.shape[0] != length or np.ptp(difference, axis=0).max() > 1e-6:
            raise ValueError(f"{name}: epoch {i} does not start at sample t = {t}")


def lee_subject(task: str, subject: int, files: list[tuple[int, Path]]) -> dict:
    """Every epoch of one subject (both sessions, offline then online run), cut at the publisher's event samples.

    ``t`` is the 0-based sample at 1000 Hz where the publisher's own epochs (``smt``) begin.
    """
    paradigm, seconds = LEE[task]
    samples = int(seconds * preprocess.TARGET_SAMPLE_RATE_HZ)
    out = {k: [] for k in ("x", "y", "session", "run", "onset")}
    names = classes = None
    for session, path in files:
        for run, member in enumerate((f"EEG_{paradigm}_train", f"EEG_{paradigm}_test")):
            block = _load_mat(path)[member]
            rate = float(np.atleast_1d(block.fs)[0])
            chan = [str(n) for n in np.atleast_1d(block.chan)]
            table = np.atleast_2d(np.asarray(getattr(block, "class"), dtype=object))
            labels = [str(name) for _, name in sorted(table.tolist(), key=lambda row: int(row[0]))]
            if names is None:
                names, classes = chan, labels
            if chan != names or labels != classes or rate != 1000.0:
                raise ValueError(f"{path} {member}: channels, classes or rate differ from the subject's first run")
            y = np.asarray(block.y_dec, dtype=np.int64).ravel() - 1
            if [classes[v] for v in y] != [str(c) for c in np.atleast_1d(block.y_class)]:
                raise ValueError(f"{path} {member}: y_dec and y_class disagree")
            onset = np.asarray(block.t, dtype=np.int64).ravel()
            check_publisher_epochs(block, onset, f"{path.name} {member}")
            order = np.argsort(onset, kind="stable")
            signal = render(load_lee2019(path, member), rate, f"{path.stem}-{member}")
            starts = np.asarray([preprocess.target_start(t, rate) for t in onset[order]], dtype=np.int64)
            out["x"].append(cut(signal, starts, samples))
            out["y"].append(y[order])
            out["onset"].append(onset[order] / rate)
            out["session"].append(np.full(len(order), session))
            out["run"].append(np.full(len(order), run))
    piece = {k: np.concatenate(v) for k, v in out.items()}
    available = np.bincount(piece["y"], minlength=len(classes))
    if task == "lee2019_erp":
        keep = np.sort(np.concatenate([np.flatnonzero(piece["y"] == c)[evenly_spaced(
            int(n), int(round(ERP_PER_SUBJECT * n / len(piece["y"]))))] for c, n in enumerate(available)]))
        piece = {k: v[keep] for k, v in piece.items()}
    return dict(piece, subject=subject, channel_names=names, class_names=classes, available=available.tolist())


# ----------------------------------------------------------------------------- FACED

def faced_clips(descriptions, onsets) -> list[tuple[int, float, float]]:
    """``(video, start s, end s)`` of every clip: a video trigger 1-28 directly followed by 101 (start) and 102 (end).

    Task_event.xlsx: 101 starts and 102 ends a clip; five subjects' files also hold another task whose 101 is
    never followed by 102, and some hold practice (201/202) and impedance annotations, none of which match.
    """
    text = [str(d).strip() for d in descriptions]
    return [(int(text[i]), float(onsets[i + 1]), float(onsets[i + 2])) for i in range(len(text) - 2)
            if text[i].isdigit() and 1 <= int(text[i]) <= 28 and text[i + 1] == "101" and text[i + 2] == "102"]


def check_faced_clips(clips: list[tuple[int, float, float]], subject: int) -> None:
    """28 clips, each video once, each as long as Stimuli_info.xlsx says."""
    if sorted(v for v, _, _ in clips) != list(range(1, 29)):
        raise ValueError(f"sub{subject:03d}: clips {[v for v, _, _ in clips]} are not videos 1-28 once each")
    for video, start, end in clips:
        expected = 83 if video == 22 and 36 <= subject <= 60 else FACED_SECONDS[video - 1]
        if abs(end - start - expected) > FACED_TOLERANCE_S:
            raise ValueError(f"sub{subject:03d} video {video}: {end - start:.2f} s, Stimuli_info says {expected} s")


def faced_subject(task: str, subject: int, raw_root: str | Path) -> dict:
    """Each clip of one subject cut into consecutive 4 s windows from its start (the remainder dropped), of which
    ``FACED_WINDOWS_PER_CLIP`` evenly spaced ones are kept. Event onsets count from the start of data.bdf (the
    evt.bdf header start time is offset in the files with an impedance check; every clip ends inside the data)."""
    import mne

    root = Path(raw_root) / FACED_ROOT
    folder = root / "Data" / f"sub{subject:03d}"
    rate = recording_info(root / "Recording_info.csv")[folder.name][0]
    raw = faced_corpus(Path(raw_root)).load(folder / "data.bdf", "")
    annotations = mne.read_annotations(folder / "evt.bdf")
    clips = sorted(faced_clips(annotations.description, annotations.onset), key=lambda c: c[1])
    check_faced_clips(clips, subject)
    signal = render(raw, rate, f"{folder.name}-data")
    samples = 4 * preprocess.TARGET_SAMPLE_RATE_HZ
    out = {k: [] for k in ("x", "y", "onset", "video")}
    available = []
    for video, start, end in clips:
        first = preprocess.target_start(int(round(start * rate)), rate)
        count = (preprocess.target_start(int(round(end * rate)), rate) - first) // samples
        available.append(int(count))
        starts = first + samples * evenly_spaced(count, FACED_WINDOWS_PER_CLIP)
        out["x"].append(cut(signal, starts, samples))
        out["y"].append(np.full(len(starts), valence(video)))
        out["onset"].append(starts / preprocess.TARGET_SAMPLE_RATE_HZ)
        out["video"].append(np.full(len(starts), video))
    piece = {k: np.concatenate(v) for k, v in out.items()}
    piece.update(session=np.zeros(len(piece["y"]), np.int64), run=np.zeros(len(piece["y"]), np.int64))
    return dict(piece, subject=subject, channel_names=list(SCALP), class_names=list(FACED_CLASSES),
                available=available)


# ----------------------------------------------------------------------------- raw -> cache

def subject_piece(task: str, subject: int, source, folder: Path) -> Path:
    """``<folder>/<subject>.npz``: one subject's rows (kept when a rerun finds it)."""
    path = folder / f"{subject:03d}.npz"
    if not path.exists():
        piece = lee_subject(task, subject, source) if task in LEE else faced_subject(task, subject, source)
        partial = folder / f"{subject:03d}.partial.npz"
        np.savez(partial, **{k: np.asarray(v) for k, v in piece.items()})
        partial.rename(path)
    return path


def _piece_job(job: tuple) -> Path:
    return subject_piece(*job)


def build(task: str, raw_root: str | Path, caches: str | Path, workers: int = 1) -> Path:
    """Write ``<caches>/<task>``: subjects in parallel into ``<task>.pieces``, then one folder in row order."""
    destination = Path(caches) / task
    if destination.exists():
        raise FileExistsError(destination)
    pieces = Path(caches) / f"{task}.pieces"
    pieces.mkdir(parents=True, exist_ok=True)
    if task in LEE:
        files = lee_files(task, raw_root)
        jobs = [(task, s, files[s], pieces) for s in LEE_SUBJECTS]
    elif task == "faced":
        jobs = [(task, s, str(raw_root), pieces) for s in FACED_SUBJECTS]
    else:
        raise KeyError(task)
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            paths = list(pool.map(_piece_job, jobs))
    else:
        paths = [_piece_job(job) for job in jobs]
    staging = Path(caches) / f"{task}.partial"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir()
    rows = {k: [] for k in ("y", "subjects", "session", "run", "onset", "video")}
    per_subject, available, names, classes, shape = {}, {}, None, None, None
    for path in paths:
        with np.load(path) as piece:
            if names is None:
                names, classes = piece["channel_names"].tolist(), piece["class_names"].tolist()
                shape = piece["x"].shape[1:]
            if piece["channel_names"].tolist() != names or piece["class_names"].tolist() != classes:
                raise ValueError(f"{path}: channels or classes differ from the first subject")
            subject, y = int(piece["subject"]), piece["y"]
            for k in rows:
                rows[k].append(piece[k] if k in piece else np.full(len(y), subject if k == "subjects" else -1))
            per_subject[subject] = np.bincount(y, minlength=len(classes)).tolist()
            available[subject] = piece["available"].tolist()
    rows = {k: np.concatenate(v) for k, v in rows.items()}
    x = np.lib.format.open_memmap(staging / "x.npy", mode="w+", dtype=np.float32, shape=(len(rows["y"]), *shape))
    start = 0
    for path in paths:
        with np.load(path) as piece:
            x[start:start + len(piece["y"])] = piece["x"]
            start += len(piece["y"])
    x.flush()
    del x
    np.savez(staging / "rows.npz", **rows)
    seconds = shape[1] / preprocess.TARGET_SAMPLE_RATE_HZ
    meta = dict(task=task, channel_names=names, class_names=classes, sample_rate=preprocess.TARGET_SAMPLE_RATE_HZ,
                window_seconds=seconds, preprocessing=preprocess.PREPROCESSING_CONTRACT_ID,
                rows=int(len(rows["y"])), subjects=len(per_subject),
                class_counts=np.bincount(rows["y"], minlength=len(classes)).tolist(),
                per_subject=per_subject, available=available, selection=SELECTION[task])
    (staging / "cell.json").write_text(json.dumps(meta, indent=1))
    staging.rename(destination)
    shutil.rmtree(pieces)
    return destination


SELECTION = {
    "lee2019_mi": "every trial; [0, 4) s from the cue",
    "lee2019_ssvep": "every trial; [0, 4) s from the cue",
    "lee2019_erp": f"{ERP_PER_SUBJECT} flashes per subject, each class in proportion, evenly spaced in recording "
                   "order; [0, 1) s from the flash; 'available' = flashes per class before selection",
    "faced": f"{FACED_WINDOWS_PER_CLIP} of the consecutive 4 s windows of each clip, evenly spaced; 'available' = "
             "windows per clip in presentation order",
}
