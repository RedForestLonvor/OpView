"""Signal banks (ten sources): raw files -> ``manifest.json`` + one .npy per record.

Six feed pretraining (``mi_bmpi``, ``dong2023``, ``milimb_eeg``, ``dicis_eegfmmi``, ``mamem3``,
``ds003810``); ``chbmit``, the two Sleep-EDFx banks and ``bnci2014_004`` belong to Compass evaluation
datasets, and training never opens them.

``build(dataset_id, raw_root, split, destination)`` writes ``destination/<dataset_id>`` and returns the report.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

from . import bnci2014004, chbmit, dicis, dong2023, ds003810, mamem3, mi_bmpi, milimb, sleepedfx
from .writer import write_bank

FAMILIES = {dataset: module for module in (chbmit, sleepedfx, bnci2014004, mi_bmpi, dong2023, milimb, mamem3,
                                          ds003810, dicis) for dataset in module.DATASETS}
DATASETS = tuple(sorted(FAMILIES))


def build(dataset_id: str, raw_root: str | Path, split: Mapping, destination: str | Path,
          cache_root: str | Path | None = None) -> dict:
    bank = FAMILIES[dataset_id].bank(dataset_id, Path(raw_root))
    return write_bank(dataset_id, bank, split, Path(destination) / dataset_id)


__all__ = ["DATASETS", "build"]
