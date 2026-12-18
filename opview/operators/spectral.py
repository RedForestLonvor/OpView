"""Patch rFFT coordinates, the causal log band power of the retention heads, and the frequency operator."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from .amplitude import amplitude_coordinates

RATE_HZ = 256.0
RETENTION_BANDS_HZ: tuple[tuple[float, float], ...] = (
    (1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 75.0),
)
POWER_FLOOR = 1e-12
OPERATOR_MAX_FREQUENCY_HZ = 75.0
OPERATOR_ATOMS = (256, 512, 1024)
# Frames per rFFT chunk are bounded by this element count; the chunking is kept
# because it fixes the matmul shapes and therefore the float32 rounding.
CHUNK_ELEMENTS = 1 << 22


@dataclass(frozen=True)
class PatchSpectrum:
    """Orthonormal one-sided spectra of non-overlapping patches, ``[B, C, N, F]``."""

    real: torch.Tensor
    imag: torch.Tensor
    frequencies_hz: torch.Tensor
    patch_starts_samples: torch.Tensor


def rfft_patch_coordinates(waveform: torch.Tensor, *, patch_size: int,
                           sample_rate_hz: float = RATE_HZ,
                           max_frequency_hz: float | None = None) -> PatchSpectrum:
    """rFFT (``norm="ortho"``) of each ``patch_size`` patch, bins up to ``max_frequency_hz``."""
    if waveform.ndim != 3 or waveform.shape[-1] % patch_size:
        raise ValueError("waveform must be [B, C, T] with T a multiple of patch_size")
    batch, channels, length = waveform.shape
    count = length // patch_size
    spectrum = torch.fft.rfft(waveform.reshape(batch, channels, count, patch_size), dim=-1, norm="ortho")
    frequencies = torch.fft.rfftfreq(patch_size, d=1.0 / sample_rate_hz, device=waveform.device,
                                     dtype=waveform.dtype)
    kept = patch_size // 2 + 1
    if max_frequency_hz is not None:
        tolerance = 8.0 * torch.finfo(waveform.dtype).eps * max(sample_rate_hz, patch_size, 1.0)
        kept = min(kept, max(1, int(math.floor((max_frequency_hz + tolerance) * patch_size
                                               / sample_rate_hz)) + 1))
    spectrum = spectrum[..., :kept]
    starts = torch.arange(count, device=waveform.device, dtype=torch.long) * patch_size
    return PatchSpectrum(spectrum.real, spectrum.imag, frequencies[:kept], starts)


def retention_band_matrix(*, rate_hz: float, window_samples: int,
                          bands_hz: Sequence[tuple[float, float]], device=None,
                          dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """``[window // 2 + 1, K]`` matrix averaging each half-open band's rFFT bins."""
    frequencies = torch.fft.rfftfreq(int(window_samples), d=1.0 / float(rate_hz), device=device)
    columns = []
    for low, high in bands_hz:
        keep = (frequencies >= low) & (frequencies < high)
        count = int(keep.sum())
        if count < 1:
            raise ValueError(f"band [{low}, {high}) Hz has no bin at this window length")
        columns.append(keep.to(dtype) / float(count))
    return torch.stack(columns, dim=-1)


def causal_log_band_power(waveform_uv: torch.Tensor, *, patch_samples: int, window_samples: int,
                          rate_hz: float = RATE_HZ,
                          bands_hz: Sequence[tuple[float, float]] = RETENTION_BANDS_HZ
                          ) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token log band power of the window ending on each token's last sample.

    Returns ``log_power [B, C, N, K]`` and ``valid [N]`` (tokens without a complete
    trailing window are invalid). Hann one-sided periodogram in (µV/10)²/Hz, float32,
    no gradient.
    """
    patch, window = int(patch_samples), int(window_samples)
    if patch < 1 or window < patch or window % patch:
        raise ValueError("the window must be a whole positive number of patches")
    scaled = amplitude_coordinates(waveform_uv)
    batch, channels, time = scaled.shape
    nodes = time // patch
    lead = window // patch - 1
    if nodes <= lead:
        raise ValueError("input is shorter than one retention window plus a token")
    with torch.no_grad(), torch.autocast(device_type=scaled.device.type, enabled=False):
        work = scaled.float()
        band_matrix = retention_band_matrix(rate_hz=rate_hz, window_samples=window, bands_hz=bands_hz,
                                            device=work.device, dtype=work.dtype)
        taper = torch.hann_window(window, periodic=True, device=work.device, dtype=work.dtype)
        normalizer = float(rate_hz) * float(taper.square().sum())
        # Frame j spans samples [j*P, j*P + W), i.e. it ends on token j + W/P - 1.
        frames = work.unfold(-1, window, patch)[..., : nodes - lead, :]
        power = work.new_zeros(batch, channels, nodes, band_matrix.shape[-1])
        step = max(1, CHUNK_ELEMENTS // max(1, batch * channels * window))
        for start in range(0, frames.shape[2], step):
            block = frames[..., start:start + step, :] * taper
            spectrum = torch.fft.rfft(block, dim=-1)
            block_power = 2.0 * (spectrum.real.square() + spectrum.imag.square()) / normalizer
            power[..., lead + start: lead + start + block.shape[2], :] = block_power @ band_matrix
        log_power = power.clamp_min(POWER_FLOOR).log()
    valid = torch.zeros(nodes, dtype=torch.bool, device=work.device)
    valid[lead:] = True
    return log_power, valid


def channel_mean_log_band_power(waveform_uv: torch.Tensor, *, patch_samples: int, window_samples: int,
                                rate_hz: float = RATE_HZ,
                                bands_hz: Sequence[tuple[float, float]] = RETENTION_BANDS_HZ
                                ) -> tuple[torch.Tensor, torch.Tensor]:
    """``[B, N, K]`` per-channel log band power averaged over channels, and ``valid [N]``."""
    log_power, valid = causal_log_band_power(waveform_uv, patch_samples=patch_samples,
                                             window_samples=window_samples, rate_hz=rate_hz,
                                             bands_hz=bands_hz)
    return log_power.mean(dim=1), valid


def relative_phase(spectrum: PatchSpectrum) -> torch.Tensor:
    """Non-DC unit phasors rotated by the conjugate of their channel-mean phasor, ``[B, C, N, F - 1, 2]``.

    The rotation removes the common (absolute) phase of each bin; per bin the channel mean of
    the real part is then the resultant length ``|mean_c unit phasor|`` and of the imaginary part 0.
    """
    real, imag = spectrum.real[..., 1:], spectrum.imag[..., 1:]
    amplitude = (real.square() + imag.square()).sqrt().clamp_min(1e-20)
    unit_real, unit_imag = real / amplitude, imag / amplitude
    mean_real, mean_imag = unit_real.mean(1, keepdim=True), unit_imag.mean(1, keepdim=True)
    norm = (mean_real.square() + mean_imag.square()).sqrt().clamp_min(1e-3)
    rotate_real, rotate_imag = mean_real / norm, mean_imag / norm
    return torch.stack((unit_real * rotate_real + unit_imag * rotate_imag,
                        unit_imag * rotate_real - unit_real * rotate_imag), -1)


def frequency_operator(signal_uv: torch.Tensor) -> torch.Tensor:
    """Frequency operator of whole 1, 2 or 4 s windows, ``[B, C, F, 3]``.

    The window is one orthonormal rFFT atom of µV/10; per channel and non-DC bin up to 75 Hz
    (F = 75, 150 or 300) it holds ``log1p(|X|^2)`` and the relative phasor's real and imaginary part.
    """
    samples = int(signal_uv.shape[-1])
    if samples not in OPERATOR_ATOMS:
        raise ValueError("the frequency operator takes whole 256, 512 or 1024 sample windows")
    spectrum = rfft_patch_coordinates(amplitude_coordinates(signal_uv), patch_size=samples,
                                      sample_rate_hz=RATE_HZ, max_frequency_hz=OPERATOR_MAX_FREQUENCY_HZ)
    power = torch.log1p(spectrum.real[..., 1:].square() + spectrum.imag[..., 1:].square())
    return torch.cat((power[..., None], relative_phase(spectrum)), -1)[:, :, 0]


def phase_coherence(operator) -> np.ndarray:
    """Per-bin phase coherence ``[B, F]`` (float32) of a ``[B, C, F, 3]`` frequency operator.

    The channel mean, in float64, of the rotated real part: the resultant length of the
    channels' unit phasors, a cross-channel statistic no per-electrode readout can form.
    """
    value = operator.detach().cpu().numpy() if isinstance(operator, torch.Tensor) else np.asarray(operator)
    if value.ndim != 4 or value.shape[-1] != 3:
        raise ValueError("expected a [B, C, F, 3] frequency operator")
    return value.astype(np.float32)[..., 1].astype(np.float64).mean(axis=1).astype(np.float32)
