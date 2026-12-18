"""OpenNeuro / NEMAR / MOABB BIDS stores: one table row per dataset, the generic store path, 4 s grains.

Coordinates are the 10-05 template except for the three stores whose own
measured positions were used (ds004148, ds005095 electrodes.tsv; ds003004 EEGLAB header).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

from .. import geometry
from .bids_readers import eeg_files, eeglab_chanlocs, electrodes_tsv, entities, load_bids, scan_bids
from .common import Corpus, Montage, SourceRecording, build_store, identifier, template_montage

MEASURED_FRAME_MAX_RESIDUAL = 0.20  # median unit-sphere chord to the 10-05 namesakes
MEASURED_FRAME_MIN_OVERLAP = 16
# ds003004's own nasion/preauricular landmarks put every header in ALS (its coordsystem.json says ARS).
ALS_TO_RAS = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


@dataclass(frozen=True)
class Source:
    folder: str  # relative to datasets/raw
    exclude: tuple[str, ...] = ()  # recordings never opened: publisher-truncated files and documented quarantines
    curator: tuple[str, ...] = ()  # subjects the curator excludes, dropped after the split is applied
    rate_tolerance_ppm: float = 0.0  # header clock may sit this close to the sidecar rate and be built at it
    coordinates: str = "standard_1005"  # or "electrodes_tsv", "eeglab_chanlocs_als"


SOURCES: dict[str, Source] = {
    "ds001787": Source("openneuro_reve_exact/ds001787"),
    "ds002680": Source("openneuro_reve_exact/ds002680"),
    "ds002721": Source("openneuro/ds002721"),
    "ds002778": Source("openneuro/ds002778"),
    "ds003004": Source("openneuro/ds003004", exclude=("sub-24-eeg-sub-24_task-ImaginedEmotion_eeg",),
                       coordinates="eeglab_chanlocs_als"),
    "ds003690": Source("openneuro/ds003690", curator=("AB60",)),  # eeg.json: "Participant excluded from EEG analysis"
    "ds003775": Source("openneuro/ds003775"),
    "ds003825": Source("openneuro/ds003825", curator=("01", "06", "18", "23"),  # participants.tsv "exclude"
                       exclude=("sub-17-eeg-sub-17_task-rsvp_eeg",  # median |x| 882 µV
                                "sub-36-eeg-sub-36_task-rsvp_eeg")),
    "ds003846": Source("openneuro_reve_exact/ds003846", rate_tolerance_ppm=100.0),  # headers 499.99 Hz, sidecars 500
    "ds003969": Source("openneuro/ds003969"),
    "ds004148": Source("openneuro/ds004148", coordinates="electrodes_tsv"),
    "ds004262": Source("openneuro_reve_exact/ds004262"),
    "ds004279": Source("openneuro/ds004279"),
    "ds004315": Source("openneuro/ds004315"),
    "ds004572": Source("openneuro/ds004572"),
    "ds004902": Source("openneuro/ds004902", exclude=(
        "sub-01-ses-2-eeg-sub-01_ses-2_task-eyesopen_eeg", "sub-03-ses-2-eeg-sub-03_ses-2_task-eyesclosed_eeg",
        "sub-28-ses-1-eeg-sub-28_ses-1_task-eyesclosed_eeg", "sub-28-ses-2-eeg-sub-28_ses-2_task-eyesopen_eeg",
        "sub-44-ses-2-eeg-sub-44_ses-2_task-eyesopen_eeg")),  # truncated .fdt in the published dataset
    "ds005095": Source("openneuro/ds005095", coordinates="electrodes_tsv"),
    "ds005342": Source("ds005342"),
    # acq-tms sessions (stimulator transients, README) plus one flat recording (median |x| 9e-12 µV);
    # participants.tsv excludes sub-SD_1037 (directory sub-1037).
    "ds005620": Source("openneuro/ds005620", exclude=("acq-tms", "sub-1061-eeg-sub-1061_task-sed_acq-rest_run-2_eeg"),
                       curator=("1037",)),
    "lee2021mobile": Source("moabb/MNE-lee2021mobile-data"),  # sub-07's 100 Hz recordings are skipped as low-rate
    "nm000136": Source("nemar/nm000136"),
    "nm000227": Source("nemar/nm000227"),
    "nm000265": Source("nemar/nm000265"),
    "nm000310": Source("nemar/nm000310"),
    "physiomotion_artifact_ds006386": Source("physiomotion_artifact_ds006386"),
}
DATASETS = tuple(SOURCES)


def source_root(dataset_id: str, raw_root: str | Path) -> Path:
    return Path(os.path.normpath(Path(raw_root) / SOURCES[dataset_id].folder))


def excluded_recordings(dataset_id: str, root: Path) -> set[str]:
    """Recording ids left out before any file is opened; ``acq-<label>`` names every recording of that acquisition."""
    found = set()
    for item in SOURCES[dataset_id].exclude:
        if item.startswith("acq-"):
            found |= {identifier(str(p.relative_to(root).with_suffix(""))) for p in eeg_files(root)
                      if entities(p).get("acq") == item[4:]}
        else:
            found.add(item)
    return found


def _frame_residual(table: Mapping[str, np.ndarray], template: Mapping[str, np.ndarray]) -> float | None:
    shared = sorted(set(table) & set(template))
    if len(shared) < MEASURED_FRAME_MIN_OVERLAP or len(shared) < 0.5 * max(len(table), 1):
        return None
    unit = lambda t: np.stack([t[n] / max(float(np.linalg.norm(t[n])), 1e-12) for n in shared])  # noqa: E731
    return float(np.median(np.linalg.norm(unit(table) - unit(template), axis=-1)))


def montage(dataset_id: str, roots: Sequence[Path]) -> Callable[[Sequence[SourceRecording]], Montage]:
    """Per-recording positions: template, the recording's electrodes.tsv, or its EEGLAB header turned onto RAS."""
    kind = SOURCES[dataset_id].coordinates
    if kind == "standard_1005":
        return template_montage

    def resolve(sources: Sequence[SourceRecording]) -> Montage:
        if kind == "eeglab_chanlocs_als":
            tables = {s.recording_id: {k: ALS_TO_RAS @ p for k, p in eeglab_chanlocs(s.path).items()}
                      for s in sources}
            if not all(tables.values()):
                raise ValueError(f"{dataset_id}: a recording header carries no electrode coordinates")
            return Montage(tables, "measured_electrodes_landmark_frame")
        tables = {s.recording_id: electrodes_tsv(s.path, roots) for s in sources}
        if not all(tables.values()):
            raise ValueError(f"{dataset_id}: a recording has no electrodes.tsv")
        template = geometry.standard_1005_positions()
        residuals = [r for r in (_frame_residual(t, template) for t in tables.values()) if r is not None]
        if not residuals or float(np.median(residuals)) > MEASURED_FRAME_MAX_RESIDUAL:
            raise ValueError(f"{dataset_id}: measured electrodes are not in the template's frame")
        return Montage(tables, "measured_electrodes_tsv")

    return resolve


def corpus(dataset_id: str, raw_root: str | Path) -> tuple[Corpus, set[str]]:
    """The dataset's corpus and the recording ids its scan leaves out."""
    source, root = SOURCES[dataset_id], source_root(dataset_id, raw_root)
    exclude = excluded_recordings(dataset_id, root)
    return Corpus(dataset_id, (root,), lambda roots: scan_bids(
        roots, exclude=exclude, nominal_rate_tolerance_ppm=source.rate_tolerance_ppm), load_bids), exclude


def build(dataset_id: str, raw_root: str | Path, split: Mapping, destination: str | Path,
          cache_root: str | Path | None = None) -> dict:
    """Write ``destination/<dataset_id>`` and return its report (``cache_root`` is unused: scans read headers)."""
    source = SOURCES[dataset_id]
    data, exclude = corpus(dataset_id, raw_root)
    curated = [s.recording_id for s in data.recordings() if s.subject_id in source.curator]
    report = build_store(data, Path(destination) / dataset_id, split, grain_seconds=4,
                         montage=montage(dataset_id, data.roots), exclude=curated)
    report.update(
        excluded_recordings=sorted(exclude),
        curator_excluded_subjects=sorted({s.subject_id for s in data.recordings()
                                          if s.subject_id in source.curator and s.subject_id in split["train"]}),
        nominal_rate_tolerance_ppm=source.rate_tolerance_ppm)
    return report


__all__ = ["DATASETS", "SOURCES", "build", "corpus", "montage", "excluded_recordings", "source_root"]
