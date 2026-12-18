"""Amplitude regime of every view: calibrated microvolts divided by ten."""
from __future__ import annotations

import torch

MICROVOLT_DIVISOR = 10.0


def amplitude_coordinates(signal_uv: torch.Tensor) -> torch.Tensor:
    """Map a real ``[B, C, T]`` microvolt tensor to model coordinates (µV / 10)."""
    if not isinstance(signal_uv, torch.Tensor) or signal_uv.ndim != 3 or 0 in signal_uv.shape:
        raise ValueError("signal must be a non-empty [B, C, T] tensor")
    if not torch.is_floating_point(signal_uv):
        raise TypeError("signal must be real floating point")
    return signal_uv / MICROVOLT_DIVISOR
