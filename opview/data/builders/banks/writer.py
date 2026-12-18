"""Shared bank path: native-rate filter, amplitude gate, one 256 Hz float32 ``<record>.npy`` per accepted record.

Only the split's pretrain and dev people are decoded; ``manifest.json`` embeds the split.
"""
from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
from scipy import signal

from ... import preprocess
from ..common import build_fields

Filter = Callable[[np.ndarray, float], np.ndarray]
STANDARD_PASSBAND_HZ = (preprocess.HIGH_PASS_HZ, preprocess.LOW_PASS_HZ)


@dataclass(frozen=True)
class BankRecord:
    """One record (a whole file or one trial of it), described without loading it."""

    recording_id: str
    subject_id: str
    source_rate_hz: float
    source_samples: int
    load: Callable[[], np.ndarray]  # float64 µV [channels, source_samples] at the native rate
    fields: Mapping = field(default_factory=dict)  # further manifest row fields


@dataclass(frozen=True)
class Bank:
    subjects: Sequence[str]  # the released cohort, test people included
    records: Callable[[set[str]], Iterable[BankRecord]]  # records of these people, in manifest order
    filter: Filter
    header: Mapping  # manifest fields: format, channels, geometry, reference, preprocessing_contract
    passband_hz: tuple[float, float] | None = None
    notch_hz: tuple[float, ...] = ()


def standard_filter(values: np.ndarray, rate: float) -> np.ndarray:
    return preprocess.preprocess_recording(values, rate)


def no_filter(values: np.ndarray, rate: float) -> np.ndarray:
    """Publisher-processed epochs: nothing is added before the gate and the resampler."""
    return values


def bandpass(low: float, high: float, notch: Sequence[float] = ()) -> Filter:
    """Zero-phase Butterworth-4 band-pass then Q30 notches at the native rate (banks below 150 Hz)."""

    def apply(values: np.ndarray, rate: float) -> np.ndarray:
        sections = signal.butter(4, [low, high], btype="bandpass", fs=rate, output="sos")
        filtered = signal.sosfiltfilt(sections, values, axis=-1)
        for frequency in notch:
            b, a = signal.iirnotch(frequency, preprocess.NOTCH_QUALITY, fs=rate)
            filtered = signal.filtfilt(b, a, filtered, axis=-1)
        return filtered

    return apply


def resample(values: np.ndarray, rate: float) -> np.ndarray:
    """``preprocess.resample_recording``; 125 Hz needs up=256, past its guard, so it runs here with the same FIR."""
    if float(rate) != 125.0:
        return preprocess.resample_recording(values, rate)
    output = signal.resample_poly(np.asarray(values, dtype=np.float64), 256, 125, axis=-1,
                                  window=preprocess.design_locked_fir(256, 125), padtype="line")
    return np.ascontiguousarray(output, dtype=np.float32)


def _render(record: BankRecord, partition: str, directory: Path, filter_: Filter) -> dict:
    values = np.asarray(record.load(), dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != record.source_samples or not np.isfinite(values).all():
        raise ValueError(f"{record.recording_id}: loaded {values.shape}, scanned {record.source_samples} finite samples")
    filtered = filter_(values, record.source_rate_hz)
    row = dict(recording_id=record.recording_id, subject_id=record.subject_id, partition=partition,
               **record.fields, source_samples=record.source_samples, source_rate_hz=record.source_rate_hz)
    try:
        row["median_abs_uv"] = preprocess.check_amplitude(filtered, record.recording_id)
    except preprocess.ImplausibleAmplitude as error:
        row.update(status="amplitude_quarantine", reason=str(error), median_abs_uv=float(np.median(np.abs(filtered))))
        return row
    output = resample(filtered, record.source_rate_hz)
    np.save(directory / f"{record.recording_id}.npy", output, allow_pickle=False)
    row.update(status="accepted", signal_path=f"{record.recording_id}.npy", samples=int(output.shape[1]),
               sample_rate_hz=float(preprocess.TARGET_SAMPLE_RATE_HZ), signal_unit="uV")
    return row


def write_bank(dataset_id: str, bank: Bank, split: Mapping, destination: str | Path) -> dict:
    """Write ``destination`` (the bank directory) and return the build report."""
    target = Path(destination)
    if set(bank.subjects) != set(split["subjects"]):
        raise ValueError(f"{dataset_id}: scanned people {sorted(set(bank.subjects) ^ set(split['subjects']))[:8]} "
                         "differ from the split cohort")
    partial = target.with_name(target.name + ".partial")
    if target.exists() or partial.exists():
        raise FileExistsError(target)
    partial.mkdir(parents=True)
    pretrain = set(split["pretrain"])
    try:
        rows = [_render(record, "pretrain" if record.subject_id in pretrain else "dev", partial, bank.filter)
                for record in bank.records(set(split["train"]))]
        accepted = [row for row in rows if row["status"] == "accepted"]
        if not accepted:
            raise ValueError(f"{dataset_id}: no accepted record")
        hours = sum(row["source_samples"] / row["source_rate_hz"] for row in accepted) / 3600
        manifest = dict(dataset_id=dataset_id, **bank.header, split=dict(split), records=rows,
                        accepted_records=len(accepted), quarantined_records=len(rows) - len(accepted),
                        stored_subjects=sorted({row["subject_id"] for row in accepted}), independent_hours=hours)
        (partial / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    os.replace(partial, target)
    low, high = bank.passband_hz if bank.passband_hz is not None else (None, None)
    return {
        **build_fields(split), "dataset_id": dataset_id, "format": bank.header["format"],
        "preprocessing_contract_id": bank.header["preprocessing_contract"], "high_pass_hz": low, "low_pass_hz": high,
        "notch_hz": list(bank.notch_hz), "source_rate_hz": sorted({row["source_rate_hz"] for row in rows}),
        "channels": len(bank.header["channel_names"]) if "channel_names" in bank.header else None,
        "source_to_microvolts_factor": bank.header.get("source_to_microvolts_factor", 1.0),
        "records": len(rows), "accepted_records": len(accepted),
        "quarantined": [row["recording_id"] for row in rows if row["status"] != "accepted"],
        "stored_subjects": manifest["stored_subjects"], "independent_hours": round(hours, 4),
    }


def relative(path: Path, raw_root: Path) -> str:
    return Path(path).relative_to(raw_root).as_posix()


__all__ = ["BankRecord", "Bank", "standard_filter", "no_filter", "bandpass", "resample", "write_bank",
           "relative", "STANDARD_PASSBAND_HZ"]
