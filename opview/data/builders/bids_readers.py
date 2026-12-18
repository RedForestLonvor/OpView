"""BIDS EEG readers (EDF, BDF, EEGLAB .set, BrainVision .vhdr) for the OpenNeuro stores.

Scalp channels come from ``channels.tsv`` (type EEG, not status bad), else from
the file header's own typing; recordings are cut at declared internal splices.
"""
from __future__ import annotations

import csv
import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np

from .. import geometry
from .common import SourceRecording, identifier

EXTENSIONS = (".edf", ".bdf", ".set", ".vhdr")
SIDECAR_ONLY_ENTITIES = ("task", "space")
EEGLAB_BOUNDARY_DESCRIPTIONS = frozenset({"boundary", "bad boundary", "edge boundary"})
SEGMENT_MEMBER = re.compile(r"^seg([0-9]+)$")
# Caps whose MNE montage lists electrodes in amplifier-input order (A1.., B1..),
# so they can confirm a channels.tsv that names a Biosemi header by row order.
TRANSLATING_MONTAGES = ("biosemi16", "biosemi32", "biosemi64")
BY_NAME, BY_HEADER = "channels_tsv_names", "file_header_types"
BY_POSITION_VERIFIED = "channels_tsv_positional_mapping_manufacturer_verified"


def entities(path: Path) -> dict[str, str]:
    """BIDS key-value entities of a file name, e.g. ``sub-01_ses-1_task-rest``."""
    found = {}
    for part in Path(path).stem.split("_"):
        key, separator, value = part.partition("-")
        if separator and value:
            found[key] = value
    return found


def sidecar(path: Path, suffix: str) -> Path | None:
    """The BIDS inheritance walk: the nearest ``suffix`` file at or above the recording."""
    stem = path.name
    for extension in EXTENSIONS:
        if stem.endswith(extension):
            stem = stem[: -len(extension)]
            break
    candidate = path.with_name(stem + suffix)
    if candidate.is_file():
        return candidate
    own = entities(path)
    for parent in list(path.parents)[:4]:
        for name in sorted(parent.glob(f"*{suffix}")):
            if all(own.get(k) == v for k, v in entities(name).items()
                   if k not in SIDECAR_ONLY_ENTITIES or k in own):
                return name
    return None


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def eeg_files(root: Path) -> list[Path]:
    """Raw recordings ``sub-*/**/eeg/*_eeg.<ext>``, never under ``derivatives``."""
    root = Path(root)
    return sorted({p for ext in EXTENSIONS for p in root.rglob(f"sub-*/**/eeg/*_eeg{ext}")
                   if "derivatives" not in p.relative_to(root).parts})


def sidecar_json(path: Path) -> dict:
    found = sidecar(path, "_eeg.json")
    try:
        return json.loads(found.read_text(encoding="utf-8-sig")) if found else {}
    except (json.JSONDecodeError, OSError):
        return {}


# ---------------------------------------------------------------- channel identity

def _channels_rows(path: Path) -> list[dict[str, str]] | None:
    found = sidecar(path, "_channels.tsv")
    rows = read_tsv(found) if found else []
    return rows if rows and "name" in rows[0] and "type" in rows[0] else None


def _is_scalp(row: dict) -> bool:
    return str(row.get("type", "")).strip().upper() == "EEG"


def _is_bad(row: dict) -> bool:
    return str(row.get("status", "good")).strip().lower() == "bad"


def ds003690_bad_channels(path: Path) -> frozenset[str]:
    """ds003690 lists author-rejected channels as ``Bad channels = T7 ...`` in its eeg.json."""
    if "ds003690" not in Path(path).parts:
        return frozenset()
    text = sidecar_json(path).get("SubjectArtefactDescription", "")
    match = re.fullmatch(r"Bad channels =\s*([A-Za-z0-9]+(?:\s+[A-Za-z0-9]+)*)\s*", text) \
        if isinstance(text, str) else None
    return frozenset(geometry.normalize_channel(n) for n in match.group(1).split()) if match else frozenset()


def _tsv_scalp_names(path: Path) -> tuple[str, ...] | None:
    rows = _channels_rows(path)
    if rows is None:
        return None
    bad = ds003690_bad_channels(path)
    if bad - {geometry.normalize_channel(str(r["name"]).strip()) for r in rows}:
        raise ValueError(f"{path}: author bad-channel names absent from channels.tsv")
    kept = tuple(str(r["name"]).strip() for r in rows if _is_scalp(r) and not _is_bad(r)
                 and geometry.normalize_channel(str(r["name"]).strip()) not in bad)
    if bad and not kept:
        return ()
    return kept or None


@lru_cache(maxsize=None)
def _cap_layout(montage_name: str) -> dict[str, str]:
    """Biosemi input label (A1..A32, B1..) -> electrode name, for one MNE cap."""
    import mne

    names = mne.channels.make_standard_montage(montage_name).ch_names
    labels = [f"{'ABCDEFGH'[i // 32]}{i % 32 + 1}" for i in range(len(names))]
    return {geometry.normalize_channel(a): geometry.normalize_channel(b) for a, b in zip(labels, names)}


def _positional_channels(path: Path, raw) -> tuple[tuple[str, ...], list[str], str] | None:
    """channels.tsv rows tied to header rows by order, admitted only when a Biosemi cap layout confirms it."""
    rows = _channels_rows(path)
    if rows is None or not any(_is_scalp(r) for r in rows):
        return None
    signal = [n for n, kind in zip(raw.ch_names, raw.get_channel_types(), strict=True)
              if kind not in {"stim", "syst"}]
    if len(signal) != len(rows):
        return None
    pairs = [(str(r["name"]).strip(), channel, r) for r, channel in zip(rows, signal) if _is_scalp(r)]
    labels = [geometry.normalize_channel(channel) for _, channel, _ in pairs]
    claimed = [geometry.normalize_channel(name) for name, _, _ in pairs]
    if not any(all(l in layout for l in labels) and [layout[l] for l in labels] == claimed
               for layout in map(_cap_layout, TRANSLATING_MONTAGES)):
        return None
    bad = ds003690_bad_channels(path)
    kept = [(name, channel) for name, channel, row in pairs
            if not _is_bad(row) and geometry.normalize_channel(name) not in bad]
    return (tuple(n for n, _ in kept), [c for _, c in kept], BY_POSITION_VERIFIED) if kept else None


def scalp_channels(path: Path, raw) -> tuple[tuple[str, ...], list[str], str] | None:
    """(montage names, header channels carrying them, identity route), decided the same way at scan and load."""
    names = _tsv_scalp_names(path)
    if names == ():
        return None
    identity = BY_NAME
    if names is None:
        identity = BY_HEADER
        names = tuple(n for n, kind in zip(raw.ch_names, raw.get_channel_types()) if kind == "eeg") or None
    available = [n for n in (names or ()) if n in raw.ch_names]
    if identity == BY_NAME and available and len(available) < len(names):
        positional = _positional_channels(path, raw)
        if positional is not None:
            return positional
    if available:
        return tuple(available), available, identity
    return _positional_channels(path, raw)


# ------------------------------------------------------------------- continuity

def _refuse_edf_plus_d(path: Path) -> None:
    with open(path, "rb") as handle:
        reserved = handle.read(256)[192:236].decode("ascii", "replace").strip()
    if reserved.startswith(("EDF+D", "BDF+D")):
        raise ValueError(f"{path}: EDF+D/BDF+D holds discontinuous records")


def _eeglab_cuts(raw) -> list[int]:
    """Internal boundary samples; a boundary at the first or last sample is the file edge."""
    count, rate, cuts = int(raw.n_times), float(raw.info["sfreq"]), set()
    for onset, description in zip(raw.annotations.onset, raw.annotations.description):
        if str(description).strip().lower() in EEGLAB_BOUNDARY_DESCRIPTIONS:
            sample = int(round(float(onset) * rate))
            if 0 < sample < count - 1:
                cuts.add(sample)
    return sorted(cuts)


def _brainvision_cuts(path: Path, raw) -> list[int]:
    """Zero-based starts of every ``New Segment`` after the first sample (positions are one-based)."""
    header = path.read_text(encoding="utf-8-sig", errors="replace")
    named = re.search(r"^\s*MarkerFile\s*=\s*(.+?)\s*$", header, flags=re.IGNORECASE | re.MULTILINE)
    marker = path.parent / named[1] if named else path.with_suffix(".vmrk")
    starts, in_markers = [], False
    for line in marker.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        line = line.strip()
        if line.startswith("["):
            in_markers = line.lower() == "[marker infos]"
            continue
        if in_markers and re.match(r"^Mk\d+=", line, flags=re.IGNORECASE):
            fields = line.partition("=")[2].split(",")
            if fields[0].strip().lower() == "new segment":
                starts.append(int(fields[2]) - 1)
    if any(b <= a for a, b in zip(starts, starts[1:])) or any(not 0 <= s < raw.n_times for s in starts):
        raise ValueError(f"{path}: BrainVision New Segment positions out of order or outside the data")
    return [s for s in starts if s > 0]


def _check_fdt(path: Path, raw) -> None:
    data = Path(raw.filenames[0])
    if data.resolve() != path.resolve() and data.stat().st_size != int(raw.info["nchan"]) * int(raw.n_times) * 4:
        raise ValueError(f"{path}: {data.name} does not hold the samples its .set declares (truncated)")


def segments(path: Path, raw) -> list[tuple[int, int]]:
    """Uninterrupted ``(start, stop)`` stretches of one recording, in source samples."""
    extension = path.suffix.lower()
    if extension in (".edf", ".bdf"):
        _refuse_edf_plus_d(path)
        cuts = []
    elif extension == ".set":
        _check_fdt(path, raw)
        cuts = _eeglab_cuts(raw)
    else:
        cuts = _brainvision_cuts(path, raw)
    edges = [0, *cuts, int(raw.n_times)]
    return [(a, b) for a, b in zip(edges, edges[1:]) if b > a]


# ----------------------------------------------------------------- scan and load

def open_raw(path: Path, *, preload: bool):
    import mne

    mne.set_log_level("ERROR")
    extension = path.suffix.lower()
    if extension == ".edf":
        return mne.io.read_raw_edf(path, preload=preload, verbose=False)
    if extension == ".bdf":
        return mne.io.read_raw_bdf(path, preload=preload, verbose=False)
    if extension == ".set":
        return mne.io.read_raw_eeglab(path, preload=preload, verbose=False)
    return mne.io.read_raw_brainvision(path, preload=preload, verbose=False)


def _nominal_rate(declared: dict, header_rate: float, tolerance_ppm: float) -> float | None:
    """The sidecar's SamplingFrequency where the header clock sits within ``tolerance_ppm`` of it."""
    value = declared.get("SamplingFrequency")
    if tolerance_ppm <= 0 or not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    nominal = float(value)
    if nominal <= 0 or nominal == header_rate or abs(header_rate - nominal) / nominal * 1e6 > tolerance_ppm:
        return None
    return nominal


def scan_bids(roots: Sequence[Path], *, exclude: Sequence[str] = (),
              nominal_rate_tolerance_ppm: float = 0.0) -> list[SourceRecording]:
    """One recording per uninterrupted stretch of every scalp-EEG file; ``exclude`` ids are never opened."""
    roots, exclude = [Path(r) for r in roots], set(exclude)
    found = []
    for path in sorted({p for root in roots for p in eeg_files(root)}):
        tags = entities(path)
        base = next(r for r in roots if path.is_relative_to(r))
        rid = identifier(str(path.relative_to(base).with_suffix("")))
        if rid in exclude:
            continue
        raw = open_raw(path, preload=False)
        resolved = scalp_channels(path, raw)
        if resolved is None:
            raise ValueError(f"{path}: no scalp channel can be tied to the recording header")
        names, _, route = resolved
        stretches = segments(path, raw)
        declared = sidecar_json(path)
        rate = float(raw.info["sfreq"])
        nominal = _nominal_rate(declared, rate, nominal_rate_tolerance_ppm)
        if nominal is not None:
            if path.suffix.lower() != ".vhdr" or len(stretches) > 1:
                raise ValueError(f"{path}: header rate {rate} Hz differs from the declared {nominal} Hz")
            rate = nominal
        for index, (start, stop) in enumerate(stretches):
            member = f"seg{index}" if len(stretches) > 1 else ""
            found.append(SourceRecording(
                recording_id=identifier(f"{rid}_{member}") if member else rid,
                subject_id=identifier(tags["sub"]), session_id=identifier(tags.get("ses", "1")),
                run_id=identifier(tags.get("run", tags.get("task", "1"))), path=path, member=member,
                source_rate_hz=rate, source_samples=stop - start, channel_names=tuple(names),
                reference=str(declared.get("EEGReference") or "unknown"), channel_identity_source=route))
        raw.close()
    return found


def load_bids(path: Path, member: str) -> np.ndarray:
    """Scalp channels in µV (channels x samples), in scan order; a ``segN`` member is one stretch."""
    path = Path(path)
    raw = open_raw(path, preload=True)
    stretches = segments(path, raw)
    if member:
        start, stop = stretches[int(SEGMENT_MEMBER.match(member).group(1))]
    elif len(stretches) > 1:
        raise ValueError(f"{path}: a segmented recording must be loaded by member")
    resolved = scalp_channels(path, raw)
    if resolved is None:
        raise ValueError(f"{path}: channel typing disappeared between scan and load")
    picks = resolved[1]
    raw.pick(picks)
    if list(raw.ch_names) != list(picks):
        raise ValueError(f"{path}: MNE reordered the picked channels")
    data = np.asarray(raw.get_data(), dtype=np.float64) * 1e6
    raw.close()
    return data[:, start:stop] if member else data


# ---------------------------------------------------------------- coordinates

def electrodes_tsv(recording: Path, roots: Sequence[Path]) -> dict[str, np.ndarray] | None:
    """The nearest ``*_electrodes.tsv`` above a recording that fits it, keyed canonically.

    A table fits unless one of its entities contradicts the recording's (whole key-value entities:
    ``sub-1`` never fits ``sub-10``); among fitting tables the most shared entities win. Rows that do
    not parse as three finite non-zero numbers are skipped; the declared unit is ignored because only
    directions are used.
    """
    stops = {Path(os.path.abspath(r)) for r in roots}
    directory = Path(os.path.abspath(recording)).parent
    own = entities(recording)
    while True:
        candidates = [c for c in sorted(directory.glob("*_electrodes.tsv"))
                      if all(own.get(key, value) == value for key, value in entities(c).items())]
        if candidates:
            best = max(candidates, key=lambda c: (sum(own.get(k) == v for k, v in entities(c).items()), len(c.name)))
            break
        if directory in stops or directory.parent == directory:
            return None
        directory = directory.parent
    rows = read_tsv(best)
    if rows and not {"name", "x", "y", "z"} <= set(rows[0]):
        raise ValueError(f"{best}: an electrodes table needs name, x, y and z columns")
    table: dict[str, np.ndarray] = {}
    for row in rows:
        key = geometry.normalize_channel(str(row.get("name") or ""))
        if not key or key in table:
            continue
        try:
            point = np.array([float(row["x"]), float(row["y"]), float(row["z"])], dtype=np.float64)
        except (TypeError, ValueError):
            continue
        if np.all(np.isfinite(point)) and float(np.linalg.norm(point)) > 0.0:
            table[key] = point
    return table


def eeglab_chanlocs(path: Path) -> dict[str, np.ndarray]:
    """Electrode X/Y/Z of an EEGLAB ``.set`` header (``EEG.chanlocs``), keyed canonically, as stored."""
    import scipy.io as sio

    eeg = sio.loadmat(path, squeeze_me=True, struct_as_record=False, variable_names=["EEG"])["EEG"]
    table: dict[str, np.ndarray] = {}
    for entry in np.atleast_1d(getattr(eeg, "chanlocs", [])):
        label = geometry.normalize_channel(str(getattr(entry, "labels", "")))
        try:
            point = np.array([float(getattr(entry, axis)) for axis in "XYZ"], dtype=np.float64)
        except (AttributeError, TypeError, ValueError):
            continue
        if label and label not in table and np.all(np.isfinite(point)) and point.any():
            table[label] = point
    return table


__all__ = ["scan_bids", "load_bids", "scalp_channels", "segments", "sidecar", "entities", "eeg_files",
           "electrodes_tsv", "eeglab_chanlocs", "ds003690_bad_channels"]
