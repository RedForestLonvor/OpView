"""Raw corpora -> continuous stores (and the ten signal banks), one module per source family.

``build(dataset_id, raw_root, split, destination)`` writes ``destination/<dataset_id>``
and ``destination/<dataset_id>.report.json``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

from . import (banks, edf_cnt_lee_stieger, erpcore, faced, mamem, moabb_bnci, openneuro_bids, regait, seediv,
               trial_stores)
from .common import write_report

FAMILIES = {dataset: module
            for module in (edf_cnt_lee_stieger, openneuro_bids, erpcore, moabb_bnci, trial_stores, faced, seediv,
                           regait, mamem, banks)
            for dataset in module.DATASETS}


def build(dataset_id: str, raw_root: str | Path, split: Mapping, destination: str | Path,
          cache_root: str | Path | None = None) -> dict:
    if dataset_id not in FAMILIES:
        raise KeyError(f"no builder for {dataset_id!r}")
    report = FAMILIES[dataset_id].build(dataset_id, raw_root, split, destination, cache_root)
    write_report(report, Path(destination) / dataset_id)
    return report


__all__ = ["FAMILIES", "build"]
