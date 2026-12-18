"""Store preprocessing: zero-phase 0.1-75 Hz band-pass, 50/60 Hz notches, 256 Hz.

Each complete recording is filtered at its source rate in float64, checked for a
physiological amplitude, resampled once with a fixed Kaiser FIR, cast to
float32, and only then cut into grains.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy import signal as scipy_signal

TARGET_SAMPLE_RATE_HZ = 256
PREPROCESSING_CONTRACT_ID = "bandpass_0p1_75hz_notch_50_60hz_v1"
HIGH_PASS_HZ = 0.1
LOW_PASS_HZ = 75.0
NOTCH_HZ = (50.0, 60.0)
NOTCH_QUALITY = 30.0
FIR_HALF_LENGTH_PER_TAP = 10
PLAUSIBLE_MEDIAN_ABS_UV = (0.5, 200.0)


class ImplausibleAmplitude(ValueError):
    """A recording whose median |x| is not that of scalp EEG in µV."""

    def __init__(self, message: str, recording_id: str) -> None:
        super().__init__(message)
        self.recording_id = recording_id


def preprocess_recording(values: np.ndarray, source_rate: float) -> np.ndarray:
    """Butterworth-4 band-pass (``sosfiltfilt``) then ``iirnotch`` Q30 (``filtfilt``), float64."""
    array = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
    nyquist = float(source_rate) / 2.0
    if array.ndim != 2 or nyquist <= LOW_PASS_HZ or array.shape[1] < 64:
        raise ValueError(f"cannot filter a {array.shape} recording at {source_rate} Hz")
    sections = scipy_signal.butter(4, [HIGH_PASS_HZ / nyquist, LOW_PASS_HZ / nyquist],
                                   btype="bandpass", output="sos")
    filtered = scipy_signal.sosfiltfilt(sections, array, axis=-1)
    for frequency in NOTCH_HZ:
        if frequency >= nyquist:
            continue
        b, a = scipy_signal.iirnotch(frequency, NOTCH_QUALITY, fs=float(source_rate))
        filtered = scipy_signal.filtfilt(b, a, filtered, axis=-1)
    return np.ascontiguousarray(filtered)


def check_amplitude(values: np.ndarray, recording_id: str) -> float:
    """Median |x| in µV; raises ``ImplausibleAmplitude`` outside [0.5, 200]."""
    median = float(np.median(np.abs(values)))
    low, high = PLAUSIBLE_MEDIAN_ABS_UV
    if not low <= median <= high:
        raise ImplausibleAmplitude(f"{recording_id}: median|x| {median:.3g} uV outside [{low}, {high}]",
                                   recording_id)
    return median


def resample_ratio(source_rate: float, target_rate: int = TARGET_SAMPLE_RATE_HZ) -> tuple[int, int]:
    """Exact ``(up, down)`` with ``up <= 128``."""
    fraction = Fraction(float(source_rate)).limit_denominator(100000) / Fraction(int(target_rate))
    up, down = fraction.denominator, fraction.numerator
    if up * float(source_rate) != down * float(target_rate) or up > 128:
        raise ValueError(f"{source_rate} Hz has no small exact ratio to {target_rate} Hz")
    return up, down


def design_locked_fir(up: int, down: int) -> np.ndarray:
    """Kaiser(5) anti-aliasing taps of length ``2*10*max(up, down)+1``, unity DC gain."""
    half = FIR_HALF_LENGTH_PER_TAP * max(int(up), int(down))
    return np.asarray(scipy_signal.firwin(2 * half + 1, 1.0 / max(int(up), int(down)),
                                          window=("kaiser", 5.0)), dtype=np.float64)


def resample_recording(values: np.ndarray, source_rate: float) -> np.ndarray:
    """Resample one whole recording to 256 Hz in float64; returns float32."""
    up, down = resample_ratio(source_rate)
    working = np.ascontiguousarray(values, dtype=np.float64)
    if up != down:
        working = scipy_signal.resample_poly(working, up, down, axis=-1,
                                             window=design_locked_fir(up, down), padtype="line")
    return np.ascontiguousarray(working.astype(np.float32))


def target_start(source_start: int, source_rate: float) -> int:
    """Target-rate index of a source-rate sample on the exact resampling grid."""
    up, down = resample_ratio(source_rate)
    return int(source_start) * up // down


__all__ = ["TARGET_SAMPLE_RATE_HZ", "PREPROCESSING_CONTRACT_ID", "ImplausibleAmplitude",
           "preprocess_recording", "check_amplitude", "resample_ratio", "design_locked_fir",
           "resample_recording", "target_start"]
