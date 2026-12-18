"""The evaluation datasets: raw -> cache -> cell (µV, 256 Hz, electrode chart).

A cache is what was stored once per dataset: the Compass generator's pickle (2a,
2015001, 008, 009, SEED; and, rebuilt here, SEED-VIG, Sleep-EDF, Things-EEG2,
TUAB), the Compass generator's output re-saved in µV (EEGMat, CHB-MIT), or a
MOABB epoch file (Nakanishi, 2b). ``load(name, cache)`` turns a cache into the
arrays every evaluation reads; ``Cell.meta`` names the Compass task and metric.
``referenced(cell, rule)`` is the evaluation reference every model reads the cell
under (the eval config's ``reference`` table picks the rule).
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import pickle
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Sequence
from unittest.mock import patch

import numpy as np
from scipy.signal import resample_poly

from . import geometry

if TYPE_CHECKING:                       # Compass's container class, from the vendored utils
    from utils.EEGDataLoader import EEGData

COMPASS = Path(__file__).resolve().parents[2] / "third_party" / "compass"
DATASETS = ("bnci2014001", "bnci2014004", "bnci2015001", "bnci2014008", "bnci2014009", "nakanishi2015",
            "eegmat", "seed", "chbmit", "seed_vig", "sleepedf", "tuab", "things_eeg2")
CACHE_FILES = {
    "bnci2014001": "BNCI2014001.pkl", "bnci2014004": "moabb_BNCI2014004.npz", "bnci2015001": "BNCI2015001.pkl",
    "bnci2014008": "BNCI2014008.pkl", "bnci2014009": "BNCI2014009_paper_context1s.pkl",
    "nakanishi2015": "moabb_Nakanishi2015.npz", "eegmat": "EEGMAT_official_uV.npz", "seed": "SEED.pkl",
    "chbmit": "CHB_MIT_official_uV.npz", "seed_vig": "SEED_VIG.pkl", "sleepedf": "SleepEDF.pkl",
    "things_eeg2": "ThingsEEG2.pkl", "tuab": "TUAB.pkl",
}
CLASS_NAMES = {
    "bnci2014001": ["left_hand", "right_hand", "feet", "tongue"], "bnci2014004": ["left_hand", "right_hand"],
    "bnci2015001": ["right_hand", "feet"], "bnci2014008": ["Target", "NonTarget"],
    "bnci2014009": ["Target", "NonTarget"], "eegmat": ["rest", "mental_arithmetic"],
    "seed": ["negative", "neutral", "positive"], "chbmit": ["interictal", "ictal"],
    "sleepedf": ["W", "N1", "N2", "N3", "REM"], "tuab": ["normal", "abnormal"],
    "seed_vig": [], "things_eeg2": [],          # PERCLOS regression; image identity (one class per image)
}
# Compass task, primary metric (its metric key) and cross-subject split for each dataset. Classification
# reports balanced accuracy; SEED-VIG regresses PERCLOS (RMSE); Things-EEG2 matches EEG to CLIP image
# features and the paper reports 2-way accuracy (``v2_top1``). Sleep-EDF and TUAB use ten subject folds.
PROTOCOLS = {name: ("classification", "balanced_accuracy", "LOSO") for name in DATASETS}
PROTOCOLS.update(sleepedf=("classification", "balanced_accuracy", "10-fold"),
                 tuab=("classification", "balanced_accuracy", "10-fold"),
                 seed_vig=("regression", "RMSE", "LOSO"), things_eeg2=("matching", "v2_top1", "LOSO"))
# CHB-MIT builds: cache file and row count. "paper" is the unmodified Compass generator; "aligned" is the
# same generator with its seizure-time parsing fixed (29,841 windows; Compass publishes 29,840); "corrected"
# is opview/data/chbmit_corrected.py.
CHBMIT_BUILDS = {"paper": ("CHB_MIT_official_uV.npz", 27436), "aligned": ("chbmit_aligned.npz", 29841),
                 "corrected": ("chbmit_corrected.npz", 29410)}
CHBMIT_CHANNELS = ("FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP1-F3", "F3-C3", "C3-P3", "P3-O1", "FP2-F4", "F4-C4",
                   "C4-P4", "P4-O2", "FP2-F8", "F8-T8", "T8-P8", "P8-O2", "FZ-CZ", "CZ-PZ")
SLEEPEDF_STAGES = {"Sleep stage W": 0, "Sleep stage 1": 1, "Sleep stage 2": 2, "Sleep stage 3": 3,
                   "Sleep stage 4": 3, "Sleep stage R": 4}
TUAB_CHANNELS = ("EEG FP1-REF", "EEG FP2-REF", "EEG F3-REF", "EEG F4-REF", "EEG C3-REF", "EEG C4-REF", "EEG P3-REF",
                 "EEG P4-REF", "EEG O1-REF", "EEG O2-REF", "EEG F7-REF", "EEG F8-REF", "EEG T3-REF", "EEG T4-REF",
                 "EEG T5-REF", "EEG T6-REF", "EEG A1-REF", "EEG A2-REF", "EEG FZ-REF", "EEG CZ-REF", "EEG PZ-REF")
THINGS_CHANNELS = ("Fp1", "Fp2", "AF7", "AF3", "AFz", "AF4", "AF8", "F7", "F5", "F3", "F1", "F2", "F4", "F6", "F8",
                   "FT9", "FT7", "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "FT8", "FT10", "T7", "C5", "C3",
                   "C1", "Cz", "C2", "C4", "C6", "T8", "TP9", "TP7", "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6",
                   "TP8", "TP10", "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8", "PO7", "PO3", "POz", "PO4",
                   "PO8", "O1", "Oz", "O2")
# Raw locations relative to ``raw_root``.
RAW_PATHS = {
    "seed_vig": "affective/SEED-VIG",
    "sleepedf": "physionet/sleep-edfx/1.0.0/sleep-cassette",
    "things_eeg2": "things_eeg2",
    "tuab": "tuh/tuab/v3.0.1/edf",
}


@dataclass
class Cell:
    """One evaluation dataset as model input."""

    name: str
    x: np.ndarray              # float32 [N, C, T], µV, 256 Hz
    y: np.ndarray              # int64 [N] class (Things-EEG2: image index); float64 PERCLOS for SEED-VIG
    subjects: np.ndarray       # int64 [N]
    xyz: np.ndarray            # float32 [C, 3], metres
    channel_names: list[str]
    class_names: list[str]
    usage: np.ndarray | None = None  # 'train'/'test' per row (SEED, CHB-MIT)
    meta: dict = field(default_factory=dict)
    image_features: np.ndarray | None = None  # float32 [N, D] CLIP features matched per row (Things-EEG2)

    def __post_init__(self) -> None:
        task, metric, split = PROTOCOLS[self.name]
        self.meta = {"name": self.name, "channel_names": list(self.channel_names),
                     "class_names": list(self.class_names), "task": task, "metric": metric,
                     "split_method": split, **self.meta}

    def __iter__(self):
        """Unpacks as ``x, y, subjects, xyz, usage, meta``."""
        return iter((self.x, self.y, self.subjects, self.xyz, self.usage, self.meta))


# ----------------------------------------------------------------------------- cache -> cell

def _compass_imports() -> None:
    """Make the vendored Compass ``utils`` importable (its pickles reference ``utils.EEGDataLoader``)."""
    if str(COMPASS) not in sys.path:
        sys.path.insert(0, str(COMPASS))


def _load_pkl(path: Path):
    _compass_imports()
    from utils.EEGDataLoader import load_eeg_data_from_pkl

    return load_eeg_data_from_pkl(str(path))


def compass_resample(x: np.ndarray, source_rate: float, seconds: float) -> np.ndarray:
    """Compass ``Preprocessor(target_fs=256, time_length=seconds)``: MNE FFT resampling, keep the first seconds."""
    import mne

    out = mne.filter.resample(np.asarray(x, dtype=np.float64), down=source_rate / 256)
    return np.ascontiguousarray(out[..., :int(seconds * 256)], dtype=np.float32)


def polyphase_256(x: np.ndarray, source_rate: int, scale: float = 1.0) -> np.ndarray:
    """``resample_poly(x, 256, source_rate)`` in float32, 128 trials at a time.

    ``scale`` (e.g. 1e6 for volts) multiplies each chunk in its own precision before the float32 cast.
    """
    def chunk(start: int, stop: int) -> np.ndarray:
        part = x[start:stop] if scale == 1.0 else np.asarray(x[start:stop]) * scale
        return resample_poly(np.asarray(part, dtype=np.float32), 256, source_rate, axis=-1)

    first = chunk(0, 1)
    out = np.empty((len(x), x.shape[1], first.shape[-1]), dtype=np.float32)
    for start in range(0, len(x), 128):
        out[start:start + 128] = chunk(start, start + 128)
    return out


def _subjects(values, pattern=r"S(\d+)") -> np.ndarray:
    return np.asarray([int(re.fullmatch(pattern, str(v)).group(1)) for v in values], dtype=np.int64)


def load(name: str, cache: str | Path | None = None, *, chbmit_build: str = "paper") -> Cell:
    """Cell arrays for one dataset from its cache file (default ``$OPVIEW_CACHE_ROOT/<CACHE_FILES[name]>``).

    ``chbmit_build="paper"`` is the 27,436-window build behind the submission's numbers; ``"aligned"`` reads
    the 29,841-window ``chbmit_aligned.npz`` (the generator with its seizure-time parsing fixed), the build of
    the reported evaluation and the default of ``scripts/extract_features.py`` and ``scripts/build_cells.py``;
    ``"corrected"`` reads the 29,410-window ``chbmit_corrected.npz`` (see ``CHBMIT_BUILDS``).
    """
    if name == "chbmit" and chbmit_build not in CHBMIT_BUILDS:
        raise ValueError(chbmit_build)
    if cache is None:
        filename = CHBMIT_BUILDS[chbmit_build][0] if name == "chbmit" else CACHE_FILES[name]
        cache = Path(os.environ.get("OPVIEW_CACHE_ROOT", "data/caches")) / filename
    cache = Path(cache)
    if name in ("bnci2014001", "bnci2015001", "bnci2014008", "bnci2014009"):
        data = _load_pkl(cache)
        names = list(data.channel_names)
        x = np.asarray(data.eeg_data)
        if name == "bnci2014001":
            x = compass_resample(x, 250, 4.0)                      # event+[2,6) s, 1000 -> 1024
        elif name == "bnci2015001":
            x = polyphase_256(x[..., :2560], 512)                  # [0,5] s inclusive 2561 -> 2560 -> 1280
        elif name == "bnci2014008":
            x = np.ascontiguousarray(np.asarray(x, dtype=np.float32)[..., :256])   # [0,1] s inclusive 257 -> 256
        else:
            x = np.ascontiguousarray(x, dtype=np.float32)          # [-0.2, 0.8) s, 51 + 205 samples
        return Cell(name, x, np.asarray(data.labels, dtype=np.int64), np.asarray(data.subject_ids, dtype=np.int64),
                    geometry.standard_1005_085(names), names, CLASS_NAMES[name])
    if name == "bnci2014004":
        with np.load(cache, allow_pickle=True) as z:
            keep = np.asarray([str(v) for v in z["session_ids"]]) == "3test"
            x = np.asarray(z["x"], dtype=np.float32)[keep]
            y = np.asarray(z["y"], dtype=np.int64)[keep]
            subjects = _subjects(np.asarray(z["subject_ids"])[keep])
        names = ["C3", "CZ", "C4"]                                  # registered interval [3, 7.504) s -> first 4 s
        return Cell(name, compass_resample(x, 250, 4.0), y, subjects, geometry.standard_1005_085(names), names,
                    CLASS_NAMES[name])
    if name == "nakanishi2015":
        with np.load(cache, allow_pickle=False) as z:
            names = [str(n) for n in z["channel_names"]]
            return Cell(name, np.asarray(z["x"], dtype=np.float32), np.asarray(z["y"], dtype=np.int64),
                        _subjects(z["subject_ids"]), geometry.standard_1005_085(names), names,
                        [str(c) for c in z["class_names"]])
    if name == "eegmat":
        with np.load(cache, allow_pickle=False) as z:
            names = [str(n) for n in z["channel_names"]]
            x = np.ascontiguousarray(resample_poly(np.asarray(z["x"], dtype=np.float32), 64, 125, axis=-1),
                                     dtype=np.float32)              # 4 s at 500 Hz -> 1024
            # The cache carries its chart (standard_1005 at 0.085 m; the paper cache rounded it in float32).
            return Cell(name, x, np.asarray(z["y"], dtype=np.int64), np.asarray(z["subject_ids"], dtype=np.int64),
                        np.asarray(z["channel_positions_xyz"], dtype=np.float32), names, CLASS_NAMES[name])
    if name == "seed":
        data = _load_pkl(cache)
        with np.load(cache.with_name("SEED_coordinates.npz"), allow_pickle=False) as z:
            if list(z["channel_names"]) != list(data.channel_names):
                raise ValueError("SEED chart and data disagree on channel order")
            xyz = np.asarray(z["channel_positions_xyz"], dtype=np.float32)   # publisher chart
        return Cell(name, polyphase_256(data.eeg_data, 200), np.asarray(data.labels, dtype=np.int64),
                    np.asarray(data.subject_ids, dtype=np.int64), xyz, list(data.channel_names), CLASS_NAMES[name],
                    usage=np.asarray(data.usage))
    if name == "chbmit":
        with np.load(cache, allow_pickle=False) as z:
            names = [str(n) for n in z["channel_names"]]
            subjects = np.asarray([int(s) for s in z["subject_ids"]], dtype=np.int64)
            cell = Cell(name, np.ascontiguousarray(np.asarray(z["x"], dtype=np.float32)),
                        np.asarray(z["y"], dtype=np.int64), subjects, geometry.bipolar_midpoint_085(names), names,
                        CLASS_NAMES[name], usage=np.asarray(z["usage"]), meta={"build": chbmit_build})
        expected = CHBMIT_BUILDS[chbmit_build][1]
        if len(cell.y) != expected:
            raise ValueError(f"CHB-MIT {chbmit_build} build should hold {expected} windows, found {len(cell.y)}")
        return cell
    if name in ("seed_vig", "sleepedf", "things_eeg2", "tuab"):
        data = _load_pkl(cache)
        names = list(data.channel_names)
        x = np.asarray(data.eeg_data)
        subjects = np.asarray(data.subject_ids, dtype=np.int64)
        if name == "seed_vig":                                     # 8 s at 200 Hz -> 2048, µV as published
            return Cell(name, polyphase_256(x, 200), np.asarray(data.regression_values, dtype=np.float64).reshape(-1),
                        subjects, geometry.standard_1005_085(names), names, CLASS_NAMES[name])
        if name == "sleepedf":                                     # 30 s at 100 Hz in volts -> µV, 7680
            return Cell(name, polyphase_256(x, 100, 1e6), np.asarray(data.labels, dtype=np.int64), subjects,
                        geometry.bipolar_midpoint_085(names), names, CLASS_NAMES[name])
        if name == "tuab":                                         # 10 s at 250 Hz in µV -> 2560
            return Cell(name, polyphase_256(x, 250), np.asarray(data.labels, dtype=np.int64), subjects,
                        geometry.standard_1005_085(names), names, CLASS_NAMES[name])
        rate = int(data.sampling_rate)                             # whole seconds (drops MNE's inclusive endpoint)
        x = x[..., :(x.shape[-1] // rate) * rate]
        return Cell(name, polyphase_256(x, rate), np.asarray(data.labels, dtype=np.int64), subjects,
                    geometry.standard_1005_085(names), names, CLASS_NAMES[name],
                    image_features=np.asarray(data.img_feature, dtype=np.float32))
    raise KeyError(name)


# ----------------------------------------------------------------------------- evaluation reference

# ``recorded``: as loaded. ``car``: common average reference. ``car_rescaled``: CAR times one constant per cell that
# restores the recorded amplitude. The eval config's ``reference`` table names the rule per dataset (and view).
REFERENCES = ("recorded", "car", "car_rescaled")


def cell_sha256(cell) -> str:
    """Hash of everything a feature file and its probe depend on: signals, labels, subjects, usage, images, channels."""
    digest = hashlib.sha256(json.dumps([cell.name, list(cell.channel_names), list(cell.x.shape)]).encode())
    for array in (cell.x, cell.y, cell.subjects, cell.xyz, cell.usage, getattr(cell, "image_features", None)):
        if array is not None:
            array = np.asarray(array)
            array = np.ascontiguousarray(array.astype("U") if array.dtype == object else array)
            digest.update(f"{array.dtype.str}{array.shape}".encode())
            digest.update(array.reshape(-1).view(np.uint8))
    return digest.hexdigest()


def reference_rule(table: dict, dataset: str, view: str) -> str:
    """The rule of the eval config's ``reference`` table for ``dataset`` read by ``view``: a dataset names one rule
    for every view or one per view; a dataset or view the table does not name reads ``recorded``."""
    rule = table.get(dataset, "recorded")
    return rule.get(view, "recorded") if isinstance(rule, dict) else rule


def referenced(cell, rule: str):
    """``cell`` under the evaluation reference ``rule`` and its record ``dict(rule, k, cell_sha256)``.

    ``recorded`` returns the cell itself (k None). ``car`` subtracts every window's channel mean at every sample, in
    float32 as Compass's ``Preprocessor.common_average_reference`` does (k None). ``car_rescaled`` multiplies that by
    one constant per cell, k = the median over windows of the window RMS (over channels and samples, in float64) as
    loaded over the same median after CAR, so the cell keeps its recorded amplitude; every window enters, labels do
    not, and the product is taken in float32. A referenced cell is a shallow copy with only ``x`` replaced.
    ``cell_sha256`` is ``cell_sha256`` of the cell returned (the loaded cell's under ``recorded``)."""
    if rule not in REFERENCES:
        raise ValueError(f"reference rule {rule!r}: not one of {REFERENCES}")
    k = None
    if rule != "recorded":
        x = (cell.x - cell.x.mean(axis=1, keepdims=True)).astype(np.float32, copy=False)
        if rule == "car_rescaled":
            def median_rms(values):
                return np.median(np.sqrt((np.asarray(values, np.float64) ** 2).mean(axis=(1, 2))))
            k = float(median_rms(cell.x) / median_rms(x))
            x = (x * k).astype(np.float32, copy=False)
        cell = copy.copy(cell)
        cell.x = x
    return cell, dict(rule=rule, k=k, cell_sha256=cell_sha256(cell))


# ----------------------------------------------------------------------------- raw -> cache

def _generator(relative: str, *, quiet_filesystem: bool = True):
    """Load one vendored Compass generator module from its file.

    With ``quiet_filesystem`` its default output directory inside ``third_party`` is never created.
    """
    from types import SimpleNamespace

    _compass_imports()
    path = COMPASS / "datasets" / relative
    spec = importlib.util.spec_from_file_location(f"compass_{path.parent.name.lower()}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if quiet_filesystem:
        module.os = SimpleNamespace(path=os.path, environ=os.environ, makedirs=lambda *a, **k: None)
    return module


def _first_session_alias(metadata, first: Sequence[str] = ("0", "0train")):
    """Spell each subject's first MOABB session ``0train`` (the Compass generators keep that session)."""
    result = metadata.copy()
    for subject in result["subject"].unique():
        rows = result["subject"] == subject
        present = set(result.loc[rows, "session"].astype(str)) & set(first)
        if len(present) != 1:
            raise ValueError(f"subject {subject}: no unique first session")
        result.loc[rows & (result["session"].astype(str) == present.pop()), "session"] = "0train"
    return result


def _bnci_offline(module, raw_dir: Path, pattern: str):
    """MOABB's BNCI downloader replaced by a lookup in an existing raw directory."""
    def resolve(url, *args, **kwargs):
        match = re.search(pattern, url)
        if match is None or not (raw_dir / match.group(1)).is_file():
            raise FileNotFoundError(url)
        return [str(raw_dir / match.group(1))]
    return patch.object(module, "data_path", resolve)


def build_cache(name: str, raw_root: str | Path, output_dir: str | Path, *, chbmit_build: str = "paper") -> Path:
    """Write the cache for one dataset from raw data (``raw_root`` = the ``datasets/raw`` tree).

    ``chbmit_build`` (CHB-MIT only) picks one of ``CHBMIT_BUILDS``."""
    if chbmit_build not in CHBMIT_BUILDS or (chbmit_build != "paper" and name != "chbmit"):
        raise ValueError(f"chbmit_build={chbmit_build!r} for {name}")
    raw, output = Path(raw_root), Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MNE_DATA", str(raw / "moabb"))
    _compass_imports()
    from utils.EEGDataLoader import save_eeg_data_to_pkl

    bnci = raw / "moabb" / "MNE-bnci-data" / "~bci" / "database"
    if name == "bnci2014001":
        author = _generator("BNCI2014001/Preprocess_Dataset.py")
        with patch.object(author, "save_eeg_data_to_pkl", lambda data, output_dir=None: save_eeg_data_to_pkl(data, str(output))):
            author.download_data_BNCI2014001()
    elif name in ("bnci2014008", "bnci2014009", "bnci2015001"):
        from moabb.datasets.bnci import bnci_2014, bnci_2015

        number = {"bnci2014008": "008-2014", "bnci2014009": "009-2014", "bnci2015001": "001-2015"}[name]
        files = {"bnci2014008": r"(A0[1-8]\.mat)$", "bnci2014009": r"(A\d{2}S\.mat)$",
                 "bnci2015001": r"(S\d{2}[ABC]\.mat)$"}[name]
        author = _generator(f"{name.upper()}/Preprocess_Dataset.py")
        paradigm_name = "MotorImagery" if name == "bnci2015001" else "P300"
        base = getattr(author, paradigm_name)

        class FirstSession(base):
            def __init__(self, *args, **kwargs):
                if name == "bnci2014009":
                    kwargs.update(tmin=-0.2, tmax=0.8)   # paper context: 0.2 s before the stimulus
                super().__init__(*args, **kwargs)

            def get_data(self, *args, **kwargs):
                x, labels, metadata = super().get_data(*args, **kwargs)
                if name == "bnci2014009":
                    x = x[..., :256]                      # MNE's inclusive 257 samples -> [-51, 205)
                return x, labels, _first_session_alias(metadata, ("0A",) if name == "bnci2015001" else ("0", "0train"))

        saved = output / ({"bnci2014009": "BNCI2014009_paper_context1s"}.get(name, name.upper()) + ".pkl")

        def save(data, output_dir=None):
            data.dataset_name = saved.stem
            save_eeg_data_to_pkl(data, str(output))

        module = bnci_2015 if name == "bnci2015001" else bnci_2014
        with _bnci_offline(module, bnci / number, rf"/{number}/{files}"), \
                patch.object(author, paradigm_name, FirstSession), patch.object(author, "save_eeg_data_to_pkl", save):
            getattr(author, f"download_data_{name.upper()}")()
    elif name == "nakanishi2015":
        _moabb_epochs("Nakanishi2015", "ssvep", (0.15, 4.15), output / CACHE_FILES[name])
    elif name == "bnci2014004":
        _moabb_epochs("BNCI2014_004", "imagery", None, output / CACHE_FILES[name])
    elif name == "eegmat":
        _eegmat_cache(raw / "physionet" / "eegmat" / "1.0.0", output / CACHE_FILES[name])
    elif name == "seed":
        seed_root = raw / "affective" / "SEED_extracted" / "SEED"
        names, xyz = geometry.seed_publisher_chart(seed_root / "channel_62_pos.locs")
        np.savez(output / "SEED_coordinates.npz", channel_names=np.asarray(names), channel_positions_xyz=xyz)
        author = _generator("SEED/Preprocess_Dataset.py", quiet_filesystem=False)
        author.download_data_SEED(sessions=[1], data_dir=str(seed_root / "SEED_EEG" / "Preprocessed_EEG"),
                                  output_dir=str(output))
    elif name == "chbmit":
        source = raw / "physionet" / "chbmit" / "1.0.0"
        if chbmit_build == "corrected":
            from .chbmit_corrected import build
            return build(source, output)
        return _chbmit_cache(source, output, chbmit_build)
    elif name == "seed_vig":
        save_eeg_data_to_pkl(seed_vig_data(raw / RAW_PATHS[name]), str(output))
    elif name == "sleepedf":
        save_eeg_data_to_pkl(sleepedf_data(raw / RAW_PATHS[name]), str(output))
    elif name == "tuab":
        save_eeg_data_to_pkl(tuab_data(raw / RAW_PATHS[name]), str(output))
    elif name == "things_eeg2":
        root = raw / RAW_PATHS[name]
        data = things_eeg2_data(root / "Preprocessed_data_1000Hz", root / "features" / "nice_release")
        with open(output / CACHE_FILES[name], "wb") as handle:   # Compass pickles this one directly
            pickle.dump(data, handle)
    else:
        raise KeyError(name)
    return output / CACHE_FILES[name]


def _eeg_data(**fields) -> "EEGData":
    _compass_imports()
    from utils.EEGDataLoader import EEGData

    return EEGData(**fields)


def seed_vig_data(root: Path) -> "EEGData":
    """Compass SEED-VIG generator: 885 non-overlapping 8 s windows per recording at 200 Hz, PERCLOS targets.

    ``root`` holds ``Raw_Data/`` and ``perclos_labels/``; all 23 recordings of the 21 people
    (subject = the number before the first underscore). Rows follow the sorted file names.
    """
    from scipy.io import loadmat

    root = Path(root)
    eeg, targets, subjects, names = [], [], [], None
    for filename in sorted(f for f in os.listdir(root / "perclos_labels") if f.endswith(".mat")):
        perclos = loadmat(root / "perclos_labels" / filename)["perclos"]
        record = loadmat(root / "Raw_Data" / filename)["EEG"][0, 0]
        eeg.append(record["data"].reshape(len(perclos), 1600, 17).transpose(0, 2, 1))
        names = [str(ch).strip().strip('"') for item in record["chn"].flatten() for part in item.flatten()
                 for ch in part.flatten()]
        targets.append(perclos)
        subjects.extend([int(filename.split("_")[0])] * len(perclos))
    return _eeg_data(dataset_name="SEED_VIG", eeg_data=np.concatenate(eeg, axis=0), subject_ids=np.array(subjects),
                     channel_names=names, sampling_rate=200, dataset_type="regression",
                     regression_values=np.concatenate(targets, axis=0))


def sleepedf_data(root: Path) -> "EEGData":
    """Compass Sleep-EDF generator on the 153 cassette nights: Fpz-Cz and Pz-Oz in volts at 100 Hz.

    Consecutive 30 s epochs from the recording start, labelled from the hypnogram (W, N1, N2,
    N3+N4, REM); unscored and movement epochs are dropped. Subjects are the cassette person
    numbers renumbered 0..77 in sorted order; rows follow the sorted PSG file names.
    """
    import mne

    root = Path(root)
    listing = sorted(os.listdir(root))
    nights: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
    for psg in (f for f in listing if f.endswith("-PSG.edf")):
        prefix = psg.split("-")[0]
        hypnograms = [f for f in listing if f.startswith(prefix[:6]) and "Hypnogram" in f]
        if len(hypnograms) != 1:
            raise FileNotFoundError(f"{psg}: expected one hypnogram, found {hypnograms}")
        recording = mne.io.read_raw_edf(root / psg, preload=True, verbose="error")
        recording.pick(["EEG Fpz-Cz", "EEG Pz-Oz"])
        signal, rate = recording.get_data(), recording.info["sfreq"]
        epoch = int(30.0 * rate)
        count = signal.shape[1] // epoch
        labels = np.full(count, -1, dtype=int)
        for annotation in mne.read_annotations(root / hypnograms[0]):
            if annotation["description"] in SLEEPEDF_STAGES:
                start = int(annotation["onset"] * rate) // epoch
                stop = min(int((annotation["onset"] + annotation["duration"]) * rate) // epoch, count)
                labels[start:stop] = SLEEPEDF_STAGES[annotation["description"]]
        windows = signal[:, :count * epoch].reshape(signal.shape[0], count, epoch).transpose(1, 0, 2)
        nights.setdefault(int(prefix[3:5]), []).append((windows[labels != -1], labels[labels != -1]))
    number = {person: index for index, person in enumerate(sorted(nights))}
    rows = [(x, y, np.full(len(y), number[person])) for person, records in nights.items() for x, y in records]
    return _eeg_data(dataset_name="SleepEDF", eeg_data=np.vstack([r[0] for r in rows]),
                     subject_ids=np.concatenate([r[2] for r in rows]), channel_names=["Fpz-Cz", "Pz-Oz"],
                     sampling_rate=100, labels=np.concatenate([r[1] for r in rows]),
                     dataset_type="classification", split_method="10-fold")


def tuab_data(root: Path) -> "EEGData":
    """Compass TUAB generator: the first 3 min of every ``01_tcp_ar`` recording as 10 s windows, µV at 250 Hz.

    21 referential channels (``TUAB_CHANNELS``), MNE FFT resampling of the whole recording to
    250 Hz when needed; abnormal 1 / normal 0; train and eval partitions pooled (Compass splits
    subjects into ten folds). Subject numbers count patient codes in visiting order: train
    abnormal, train normal, eval abnormal, eval normal, files sorted by name.
    """
    import mne

    root = Path(root)
    windows, labels, subjects, number = [], [], [], {}
    for partition in ("train", "eval"):
        for label, folder in ((1, "abnormal"), (0, "normal")):
            directory = root / partition / folder / "01_tcp_ar"
            files = sorted(f for f in os.listdir(directory) if f.endswith(".edf"))
            for filename in files:
                number.setdefault(filename.split("_")[0], len(number))
            for filename in files:
                recording = mne.io.read_raw_edf(directory / filename, preload=True, verbose="error")
                missing = [c for c in TUAB_CHANNELS if c not in recording.ch_names]
                if missing:
                    raise ValueError(f"{filename}: missing {missing}")
                recording.reorder_channels(list(TUAB_CHANNELS))
                recording.resample(250, verbose="error")
                signal = recording.get_data(units="uV")[:, :3 * 60 * 250]
                count = signal.shape[1] // 2500
                split = signal[:, :count * 2500].reshape(len(TUAB_CHANNELS), count, 2500).transpose(1, 0, 2)
                windows.append(split.copy())      # a view would keep the whole recording in memory
                labels.extend([label] * count)
                subjects.extend([number[filename.split("_")[0]]] * count)
    return _eeg_data(dataset_name="TUAB", eeg_data=np.concatenate(windows, axis=0), subject_ids=np.array(subjects),
                     channel_names=[c.replace("EEG ", "").replace("-REF", "") for c in TUAB_CHANNELS],
                     sampling_rate=250, labels=np.array(labels), dataset_type="classification",
                     split_method="10-fold", is_binary=True)


def things_eeg2_data(eeg_dir: Path, feature_dir: Path, subjects: Sequence[int] = range(1, 11)) -> "EEGData":
    """Compass Things-EEG2 generator (training images only, as its ``split='test'`` call raises).

    Reads ``<eeg_dir>/sub-XX/preprocessed_eeg_training.npy`` (``preprocessed_eeg_data`` of shape
    images x repetitions x 63 x time, 1000 Hz), averages the repetitions, labels each image by
    its index and pairs it with ``clip_feature_maps_training.npy``. Compass's own 1000 Hz
    63-channel tree is not published; any tree in this format can be used.
    """
    eeg_dir, feature_dir = Path(eeg_dir), Path(feature_dir)
    features = np.squeeze(np.load(feature_dir / "clip_feature_maps_training.npy", allow_pickle=True))
    eeg, labels, ids, images = [], [], [], []
    for subject in subjects:
        stored = np.load(eeg_dir / f"sub-{subject:02d}" / "preprocessed_eeg_training.npy", allow_pickle=True)
        stored = stored.item() if isinstance(stored, np.ndarray) else stored   # np.save'd dict or pickle
        mean = np.mean(stored["preprocessed_eeg_data"], axis=1)[:len(features)]
        eeg.append(mean)
        labels.append(np.arange(len(mean)))
        ids.append(np.full(len(mean), subject))
        images.append(features[:len(mean)])
    subjects = list(subjects)
    tag = f"_sub{subjects[0]:02d}" if len(subjects) == 1 else f"_{len(subjects)}subjects"
    return _eeg_data(dataset_name=f"Things2_training{tag}_clip", eeg_data=np.vstack(eeg),
                     subject_ids=np.concatenate(ids), channel_names=list(THINGS_CHANNELS), sampling_rate=1000,
                     labels=np.concatenate(labels), dataset_type="classification", img_feature=np.vstack(images),
                     is_binary=True)


def _moabb_epochs(moabb_class: str, paradigm: str, window: tuple[float, float] | None, path: Path) -> None:
    """MOABB epochs band-passed 0.5-45 Hz by MOABB, in µV, labels by sorted class name.

    ``window`` is MOABB's tmin/tmax, an offset from the dataset's registered interval
    (Nakanishi: absolute [0.30, 4.30) s); ``None`` keeps the registered interval itself
    (2b: absolute [3, 7.504) s). The original builder notched mains only below the 45 Hz
    low-pass, so neither dataset was notched.
    """
    import mne
    import moabb.datasets as datasets
    import moabb.paradigms as paradigms

    dataset = getattr(datasets, moabb_class)()
    kwargs = dict(fmin=0.5, fmax=45.0)
    if window is not None:
        kwargs.update(tmin=window[0], tmax=window[1])
    make = {"imagery": paradigms.MotorImagery, "ssvep": lambda **k: paradigms.SSVEP(n_classes=None, **k)}[paradigm]
    epochs, labels, meta = make(**kwargs).get_data(dataset, subjects=dataset.subject_list, return_epochs=True)
    rate = float(epochs.info["sfreq"])
    picks = mne.pick_types(epochs.info, eeg=True, eog=False, stim=False, misc=False)
    names = [epochs.ch_names[i] for i in picks]
    x = epochs.get_data(picks=picks) * 1e6
    if window is not None:
        x = x[..., :int(round((window[1] - window[0]) * rate))]   # drop MNE's inclusive end sample
    classes = sorted({str(v) for v in labels})
    np.savez(path, x=np.ascontiguousarray(x, dtype=np.float32),
             y=np.asarray([classes.index(str(v)) for v in labels], dtype=np.int64),
             subject_ids=np.asarray([f"S{int(s):02d}" for s in meta["subject"]]),
             session_ids=np.asarray([str(s) for s in meta["session"]]), channel_names=np.asarray(names),
             channel_positions_xyz=geometry.standard_1005_raw(names), sample_rate=np.float64(rate),
             class_names=np.asarray(classes))


def _eegmat_cache(raw: Path, path: Path) -> None:
    """Compass EEGMat reader (last 60 s rest, first 60 s arithmetic, 4 s windows at 500 Hz), volts -> µV once."""
    author = _generator("EEGMAT/Preprocess_EEGMAT.py")
    author.save_eeg_data_to_pkl = lambda data, output_dir=None: None
    data = author.preprocess_eegmat_data(str(raw))
    names = list(data.channel_names)
    np.savez_compressed(path, x=(np.asarray(data.eeg_data) * 1e6).astype(np.float32),
                        y=np.asarray(data.labels, dtype=np.int64),
                        subject_ids=np.asarray(data.subject_ids, dtype=np.int64), sample_rate=np.asarray(500),
                        channel_names=np.asarray(names), channel_positions_xyz=geometry.standard_1005_085(names))


_SEIZURE_TIME = re.compile(r"(?m)^(Seizure(?: \d+)? (?:Start|End) Time:) +")


def _single_spaced_summary(path, *args, **kwargs):
    """``open`` for the generator's summary read: one space after "Time:" on every seizure-time line.

    The generator reads seconds with ``line.split(': ')[1].split(' ')[0]``. On the 20 PhysioNet 1.0.0
    lines with two or three spaces there (19 in chb12, 1 in chb20) that is ``int('')``; the generator
    swallows the error and pairs the following lines out of order, losing 23 seizures and labelling
    three inter-seizure intervals ictal."""
    import io

    with open(path, *args, **kwargs) as handle:
        return io.StringIO(_SEIZURE_TIME.sub(r"\1 ", handle.read()))


def _chbmit_cache(raw: Path, output: Path, build: str = "paper") -> Path:
    """Compass CHB-MIT generator (18 bipolar rows, native 256 Hz, 4 s ictal + 10 min control windows), µV.

    ``build="aligned"`` runs the same generator on single-spaced seizure-time lines
    (``_single_spaced_summary``) and changes nothing else: 29,841 windows (Compass publishes 29,840).
    It does not write the generator's ``CHB_MIT.pkl``."""
    os.environ["CHB_MIT_RAW_DIR"] = str(raw)
    os.environ["CHB_MIT_OUTPUT_DIR"] = str(output)
    author = _generator("CHB_MIT/Preprocess_Dataset.py", quiet_filesystem=False)
    if build == "aligned":
        author.open = _single_spaced_summary                      # the generator's only open() is the summary
        author.save_eeg_data_to_pkl = lambda data, output_dir=None: None
    elif build != "paper":
        raise ValueError(build)
    data = author.main(output_dir=str(output))
    if list(data.channel_names) != list(CHBMIT_CHANNELS):
        raise ValueError("CHB-MIT generator channel order changed")
    path = output / CHBMIT_BUILDS[build][0]
    np.savez(path, x=np.asarray(data.eeg_data, dtype=np.float32),
             y=np.asarray(data.labels, dtype=np.int64),
             subject_ids=np.asarray([int(s) for s in data.subject_ids], dtype=np.int64),
             usage=np.asarray(data.usage), channel_names=np.asarray(CHBMIT_CHANNELS))
    return path


__all__ = ["DATASETS", "CACHE_FILES", "CHBMIT_BUILDS", "PROTOCOLS", "Cell", "load", "build_cache", "compass_resample",
           "polyphase_256", "seed_vig_data", "sleepedf_data", "tuab_data", "things_eeg2_data"]
