"""MAMEM I and II (SSVEP, EGI 256 channels, 250 Hz): each native session MAT is one recording; 1 s grains.

Rows 1-256 of ``eeg`` are E1..E256 (row 257 is the zero VREF reference). Positions
come from the GSN-HydroCel-256 template; files are named by Figshare id.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import scipy.io as sio

from .. import geometry
from .common import Corpus, Montage, SourceRecording, build_store, template_montage

CHANNELS = tuple(f"E{i}" for i in range(1, 257))
COORDINATE_SOURCE = "official_E1_E256_order_GSN_HydroCel_256_template"
REFERENCE = "VREF at vertex, author zero reference row257; original reference retained"
# Figshare file id -> author session name (articles 2068677 and 3153409); T0NNx is MAMEM II's adaptation record.
FILES = {
    "mamem1": """
27901941:S001a 27901944:S001b 27901947:S001c 27901950:S002a 27901953:S002b 27901956:S002c 27901959:S002d
27901962:S002e 27901965:S003a 27901968:S003b 27901971:S003c 27901977:S004a 27901989:S004b 27901992:S004c
27901995:S004d 27901998:S005a 27902001:S005b 27902004:S005c 27902007:S005d 27902013:S005e 27922029:S006a
27922032:S006b 27922035:S006c 27922038:S006d 27922041:S007a 27922044:S007b 27922047:S007c 27922050:S007d
27922053:S007e 27922056:S008a 27922059:S008b 27922062:S008c 27922065:S009a 27922068:S009b 27922083:S009c
27922086:S009d 27922089:S009e 27922092:S010a 27922095:S010b 27922101:S010c 27922104:S010d 27922110:S010e
27922116:S011a 27922122:S011b 27922125:S011c 27922128:S011d 27922134:S011e""",
    "mamem2": """
27901818:T001a 27901839:T001b 27901845:T001c 27901848:T001d 27901851:T001e 27901854:T001x 27901857:T002a
27901866:T002b 27901869:T002c 27901872:T002d 27901875:T002e 27901878:T002x 27901881:T003a 27901884:T003b
27901887:T003c 27901890:T003d 27901893:T003e 27901896:T003x 27901899:T004a 27901902:T004b 27901905:T004c
27901908:T004d 27901911:T004e 27901914:T004x 27901917:T005a 27901920:T005b 27901923:T005c 27901926:T005d
27901929:T005e 27901932:T005x 27921846:T006a 27921849:T006b 27921852:T006c 27921858:T006d 27921861:T006e
27921864:T006x 27921867:T007a 27921870:T007b 27921873:T007c 27921876:T007d 27921879:T007e 27921882:T007x
27921888:T008a 27921891:T008b 27921894:T008c 27921897:T008d 27921900:T008e 27921903:T008x 27921906:T009a
27921909:T009b 27921912:T009c 27921915:T009d 27921918:T009e 27921921:T009x 27921924:T010a 27921927:T010b
27921930:T010c 27921933:T010d 27921936:T010e 27921939:T010x 27921942:T011a 27921978:T011b 27921981:T011c
27921984:T011d 27921990:T011e 27921993:T011x""",
}


def file_names(dataset_id: str) -> dict[str, str]:
    return dict(pair.split(":") for pair in FILES[dataset_id].split())


def scan_mamem(roots: Sequence[Path], dataset_id: str) -> list[SourceRecording]:
    names = file_names(dataset_id)
    paths = {p.name: p for p in Path(roots[0]).iterdir() if p.name in names}
    if set(paths) != set(names):
        raise FileNotFoundError(f"{roots[0]}: missing {sorted(set(names) - set(paths))[:4]}")
    found = []
    for file_id, name in names.items():
        person, session = re.fullmatch(r"[ST]0(\d\d)([a-ex])", name).groups()
        ((_, (rows, samples), _),) = [v for v in sio.whosmat(paths[file_id]) if v[0] == "eeg"]
        if rows != 257:
            raise ValueError(f"{paths[file_id]}: eeg has {rows} rows")
        found.append(SourceRecording(
            recording_id=f"{dataset_id}:{name}", subject_id=str(int(person)), session_id=session,
            run_id="adaptation" if session == "x" else "whole_session", path=paths[file_id], member="eeg",
            source_rate_hz=250.0, source_samples=int(samples), channel_names=CHANNELS, reference=REFERENCE,
            channel_identity_source=COORDINATE_SOURCE))
    return found


@lru_cache(maxsize=1)
def _eeg(path: Path) -> np.ndarray:
    return np.asarray(sio.loadmat(path, variable_names=["eeg"])["eeg"])


def load_mamem(path: Path, member: str) -> np.ndarray:
    return np.asarray(_eeg(Path(path))[:256], dtype=np.float64)


def gsn_montage(sources: Sequence[SourceRecording]) -> Montage:
    return template_montage(sources, geometry.gsn_hydrocel_256_positions(), route="GSN_HydroCel_256_template")


DATASETS = ("mamem1", "mamem2")


def build(dataset_id: str, raw_root: str | Path, split: Mapping, destination: str | Path,
          cache_root: str | Path | None = None) -> dict:
    """Write ``destination/<dataset_id>`` and return its report."""
    root = Path(raw_root) / "moabb" / f"MNE-{dataset_id}-data"
    corpus = Corpus(dataset_id, (root,), lambda roots: scan_mamem(roots, dataset_id), load_mamem, REFERENCE)
    report = build_store(corpus, Path(destination) / dataset_id, split, grain_seconds=1, montage=gsn_montage)
    return {**report, "source_to_microvolts_factor": 1.0, "reference": REFERENCE}


__all__ = ["DATASETS", "build", "scan_mamem", "load_mamem", "gsn_montage", "file_names"]
