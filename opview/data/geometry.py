"""Electrode coordinates: the single coordinate source of the release.

Every coordinate a model reads is an electrode direction times 0.085 m. The direction
is the MNE ``standard_1005`` template position of the channel name, except for sources
with their own chart: measured positions (stores ds003004 and ds005095; the ERP CORE
stores keep head-frame metres at radius 0.085 m) and the GSN-HydroCel-256 template in
its own frame (MAMEM I/II, ``gsn_hydrocel_256_unit``). Training reads stores through
``Store.coordinates`` and ``to_head_085``, and signal banks through
``banks.bank_coordinates`` (``standard_1005_085`` of the names), which supersede the
head-frame and unscaled charts recorded by MAMEM I/II and five banks. The dataset-specific evaluation
exceptions (SEED publisher chart, CHB-MIT and Sleep-EDF bipolar midpoints) are separate,
explicitly named functions; ``standard_1005_085`` refuses their names.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np

HEAD_RADIUS_M = 0.085
REFERENTIAL_SUFFIXES = ("-M1", "-M2", "-A1", "-A2", "-REF", "-AVG")


def normalize_channel(name: str) -> str:
    """Canonical electrode name: ``EEG Fc5.`` -> ``FC5``, ``F4-M1`` -> ``F4``.

    A bipolar pair such as ``FP1-F7`` keeps its full name and so resolves to no
    single position.
    """
    text = str(name).strip()
    for prefix in ("EEG ", "EEG-", "EEG_"):
        if text.upper().startswith(prefix):
            text = text[len(prefix):]
            break
    text = text.strip().strip(".").replace(" ", "").upper()
    for suffix in REFERENTIAL_SUFFIXES:
        if text.endswith(suffix) and len(text) > len(suffix):
            return text[: -len(suffix)]
    return text


@lru_cache(maxsize=1)
def _standard_1005_table() -> dict[str, tuple[float, float, float]]:
    import mne

    positions = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
    return {normalize_channel(key): tuple(float(v) for v in value) for key, value in positions.items()}


def standard_1005_positions() -> dict[str, np.ndarray]:
    """MNE ``standard_1005`` positions in the montage's own frame (float64, metres), keyed canonically."""
    return {key: np.asarray(value, dtype=np.float64) for key, value in _standard_1005_table().items()}


def standard_1005_raw(names: Sequence[str]) -> np.ndarray:
    """Unscaled float64 template positions for ``names``; raises ``KeyError`` on any unknown name."""
    table = _standard_1005_table()
    missing = [str(name) for name in names if normalize_channel(name) not in table]
    if missing:
        raise KeyError(f"no standard_1005 position for {missing}")
    return np.asarray([table[normalize_channel(name)] for name in names], dtype=np.float64).reshape(-1, 3)


def unit_sphere(points: np.ndarray) -> np.ndarray:
    """Directions on the unit sphere, float32: the coordinates a training store records."""
    array = np.asarray(points, dtype=np.float64)
    array = array / np.linalg.norm(array, axis=-1, keepdims=True).clip(1e-12)
    return array.astype(np.float32)


def sphere_085(points: np.ndarray) -> np.ndarray:
    """Scale physical positions to the 0.085 m sphere (float64 arithmetic, one float32 cast)."""
    xyz = np.asarray(points, dtype=np.float64)
    radius = np.linalg.norm(xyz, axis=-1, keepdims=True)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all() or not (radius > 0).all():
        raise ValueError("coordinates must be finite non-zero [C, 3] positions")
    return np.ascontiguousarray(xyz / radius * HEAD_RADIUS_M, dtype=np.float32)


def standard_1005_085(names: Sequence[str]) -> np.ndarray:
    """Standard electrode chart: ``standard_1005`` direction at radius 0.085 m, float32 [C, 3].

    Bipolar derivations (CHB-MIT) and channels without a 10-05 position (SEED
    CB1/CB2) raise ``KeyError``; use the named exception functions for those.
    """
    return sphere_085(standard_1005_raw(names))


def standard_1005_unit(names: Sequence[str]) -> np.ndarray:
    """Unit-sphere ``standard_1005`` directions, float32 [C, 3], as written into training stores."""
    return unit_sphere(standard_1005_raw(names))


def template_head_frame(names: Sequence[str], montage: str) -> np.ndarray:
    """MNE template positions after ``info.set_montage`` (fiducial head frame), float64 metres [C, 3].

    The origin lies about 4 cm below the template centre, so directions move: a median 26 and up
    to 33 degrees for the 10-20 channels of the MAMEM III and DICIS banks (``standard_1020``) and the
    ds003810 bank (``standard_1005``), which record these metres; 19.7 and 31.2 degrees for the
    GSN-HydroCel-256 directions the MAMEM I/II stores record. Training reads none of them.
    """
    import mne

    info = mne.create_info(list(names), 256.0, ch_types="eeg")
    info.set_montage(mne.channels.make_standard_montage(montage))
    return np.stack([channel["loc"][:3] for channel in info["chs"]]).astype(np.float64)


def to_head_085(xyz: np.ndarray, units: str) -> np.ndarray:
    """Store coordinates (``Store.coordinates``) to model input at batch time.

    ``unit_sphere`` stores are multiplied by 0.085 in float32; ``m`` stores (ERP CORE,
    radius 0.085 m) pass through unchanged. Agrees with ``standard_1005_085`` within 7.5e-9 m.
    """
    points = np.array(xyz, dtype=np.float32, order="C", copy=True)
    if units == "unit_sphere":
        points *= HEAD_RADIUS_M
    elif units != "m":
        raise ValueError(f"unsupported coordinate units {units!r}")
    return points


def erpcore_als_mm_to_ras_m(xyz_als_mm: np.ndarray) -> np.ndarray:
    """ERP CORE electrodes.tsv (EEGLAB ALS, mm) to MNE head RAS metres, float32.

    The ERP CORE stores carry these head-frame metres (radius about 0.085 m)
    instead of template directions.
    """
    als = np.asarray(xyz_als_mm, dtype=np.float64)
    if als.ndim != 2 or als.shape[1] != 3 or not np.isfinite(als).all():
        raise ValueError("ALS coordinates must be one finite [C, 3] table")
    ras = np.empty(als.shape, dtype=np.float64)
    ras[:, 0] = -als[:, 1]
    ras[:, 1] = als[:, 0]
    ras[:, 2] = als[:, 2]
    ras /= 1000.0
    return np.ascontiguousarray(ras.astype(np.float32))


def bipolar_midpoint_085(names: Sequence[str]) -> np.ndarray:
    """Bipolar chart for CHB-MIT and Sleep-EDF: midpoint of each ``A-B`` derivation's two electrodes.

    Each end is first placed by ``standard_1005_085``; the midpoint is then
    rescaled to 0.085 m. CHB-MIT was coordinate-free in pretraining.
    """
    ends = []
    for name in names:
        parts = str(name).split("-")
        if len(parts) != 2 or not all(parts):
            raise ValueError(f"{name}: not an A-B bipolar derivation")
        ends.extend(parts)
    positions = standard_1005_085(ends)
    midpoints = positions.reshape(len(names), 2, 3).mean(axis=1).astype(np.float64)
    radius = np.linalg.norm(midpoints, axis=-1, keepdims=True)
    if not (radius > 0).all():
        raise ValueError("a bipolar pair has antipodal electrodes")
    return np.ascontiguousarray(midpoints / radius * HEAD_RADIUS_M, dtype=np.float32)


def seed_publisher_chart(locs_path: str | Path) -> tuple[list[str], np.ndarray]:
    """Publisher chart for SEED: the publisher's ``channel_62_pos.locs``, 62 channels.

    Parsed by MNE at head size 0.085 m and returned float32 in file order,
    including CB1/CB2. Differs from the training rule by a median 5.9 degrees.
    """
    import mne

    montage = mne.channels.read_custom_montage(Path(locs_path), head_size=HEAD_RADIUS_M)
    positions = montage.get_positions()["ch_pos"]
    names = [str(name) for name in positions]
    xyz = np.array([positions[name] for name in names])
    if xyz.shape != (62, 3) or not np.isfinite(xyz).all():
        raise ValueError("SEED publisher chart must hold 62 finite positions")
    return [name.upper() for name in names], np.ascontiguousarray(xyz, dtype=np.float32)


def gsn_hydrocel_256_positions() -> dict[str, np.ndarray]:
    """EGI GSN-HydroCel-256 template E1..E256 in the fiducial head frame, float64 metres.

    The MAMEM I/II store builder records these directions; training reads ``gsn_hydrocel_256_unit``.
    """
    names = [f"E{i}" for i in range(1, 257)]
    return dict(zip(names, template_head_frame(names, "GSN-HydroCel-256")))


@lru_cache(maxsize=1)
def _gsn_hydrocel_256_table() -> dict[str, tuple[float, float, float]]:
    import mne

    positions = mne.channels.make_standard_montage("GSN-HydroCel-256").get_positions()["ch_pos"]
    return {normalize_channel(key): tuple(float(v) for v in value) for key, value in positions.items()}


def gsn_hydrocel_256_unit(names: Sequence[str]) -> np.ndarray:
    """GSN-HydroCel-256 directions in the template's own frame, float32 unit vectors [C, 3].

    The MAMEM I/II chart at training time (``Store.coordinates``); their stores recorded
    head-frame directions, a median 19.7 degrees (at most 31.2) away from these.
    """
    table = _gsn_hydrocel_256_table()
    missing = [str(name) for name in names if normalize_channel(name) not in table]
    if missing:
        raise KeyError(f"no GSN-HydroCel-256 position for {missing}")
    return unit_sphere(np.asarray([table[normalize_channel(name)] for name in names], dtype=np.float64))


__all__ = [
    "HEAD_RADIUS_M", "normalize_channel", "standard_1005_positions", "standard_1005_raw",
    "unit_sphere", "sphere_085", "standard_1005_085", "standard_1005_unit", "template_head_frame", "to_head_085",
    "erpcore_als_mm_to_ras_m", "bipolar_midpoint_085", "seed_publisher_chart", "gsn_hydrocel_256_positions",
    "gsn_hydrocel_256_unit",
]
