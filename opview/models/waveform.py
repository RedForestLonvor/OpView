"""Waveform view: 32-sample micro tokens, one-second macro tokens, granular masked reconstruction.

Objective (250-ms granular uniform 25% masked whitened spectral reconstruction with retention):
each window is divided by its visible common RMS (floor 0.1 µV); a quarter of the
channel × 250 ms atoms are hidden; the loss is the whitened spectral error of the
hidden raw samples under a fixed training-fitted metric, plus band-power retention
(weight 0.2) on macros without a hidden sample, plus the slot auxiliary (``slots.py``).
"""
from __future__ import annotations

import math
from typing import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from ..operators.spectral import causal_log_band_power
from .blocks import LayerScale, RMSNorm, RotaryTime, SwiGLU
from .retention import RETENTION_WEIGHT, bandpower_retention_terms
from .slots import ContinuousNativeSlots, add_slot_loss, flatten_states, slot_loss, state_coordinates
from .trunk import CoordinateTimeTrunk

RATE_HZ = 256.0
PATCH_SAMPLES = 256
MICRO_SAMPLES = 32
MICRO_DIM = 64
MICROS_PER_MACRO = 8
MICROS_PER_ATOM = 2
LOCAL_HEADS = 4
RETENTION_WINDOW_SAMPLES = 256
STOPBAND_FLOOR_RATIO = 1e-5
TAPER_FLOOR = 0.02
MINIMUM_ADMITTED_BINS = 8
MICRO_CROP_EVERY = 4
BINS = PATCH_SAMPLES // 2 + 1


def crop_micro_step(waveform: torch.Tensor, update: int, generator: torch.Generator,
                    every: int = MICRO_CROP_EVERY) -> torch.Tensor:
    """On every ``every``-th one-based update crop each row to one random second; else unchanged."""
    if update % every:
        return waveform
    offsets = torch.randint(waveform.shape[-1] - PATCH_SAMPLES + 1, (waveform.shape[0],), generator=generator,
                            device=waveform.device)
    indices = offsets[:, None, None] + torch.arange(PATCH_SAMPLES, device=waveform.device)[None, None, :]
    return waveform.gather(-1, indices.expand(-1, waveform.shape[1], -1))


def granular_mask(batch: int, channels: int, macros: int, generator: torch.Generator,
                  device: torch.device) -> torch.Tensor:
    """Hide exactly a quarter of the channel × 250 ms atoms of each row, uniformly: ``[B, C, N, 8]``."""
    atoms = channels * macros * (MICROS_PER_MACRO // MICROS_PER_ATOM)
    scores = torch.rand(batch, atoms, generator=generator, device=device)
    selected = scores.argsort(-1)[:, : channels * macros]
    hidden = torch.zeros(batch, atoms, dtype=torch.bool, device=device).scatter_(-1, selected, True)
    return hidden.reshape(batch, channels, macros, -1).repeat_interleave(MICROS_PER_ATOM, -1)


def spectral_taper() -> torch.Tensor:
    """Hann window floored at 0.02, applied before every patch rFFT."""
    return (1.0 - TAPER_FLOOR) * torch.hann_window(PATCH_SAMPLES, periodic=False) + TAPER_FLOOR


def visible_common_rms(waveform_uv: torch.Tensor, micro_mask: torch.Tensor | None, floor_uv: float) -> torch.Tensor:
    """One RMS per row over the visible samples of its complete seconds, floored: ``[B]`` µV, no gradient."""
    batch, channels, samples = waveform_uv.shape
    macros = samples // PATCH_SAMPLES
    raw = waveform_uv[..., : macros * PATCH_SAMPLES].float().reshape(batch, channels, macros, PATCH_SAMPLES)
    if not bool(torch.isfinite(raw).all()):
        raise ValueError("non-finite waveform")
    visible = torch.ones_like(raw, dtype=torch.bool)
    if micro_mask is not None:
        visible = ~micro_mask.repeat_interleave(MICRO_SAMPLES, dim=-1)
    count = visible.sum((1, 2, 3))
    if not bool((count > 0).all()):
        raise ValueError("a waveform row has no visible sample")
    with torch.no_grad():
        rms = (torch.where(visible, raw, torch.zeros_like(raw)).square().sum((1, 2, 3)) / count).sqrt()
        return rms.clamp_min(floor_uv)


@torch.no_grad()
def spectral_metric_moments(waveform_uv: torch.Tensor, floor_uv: float) -> tuple[torch.Tensor, int]:
    """Summed tapered patch power ``[129]`` (float64) of fully visible RMS-normalised windows, and the patch count."""
    samples = waveform_uv.shape[-1] // PATCH_SAMPLES * PATCH_SAMPLES
    scale = visible_common_rms(waveform_uv, None, floor_uv)
    relative = (waveform_uv[..., :samples].float() / scale[:, None, None]).double().reshape(-1, PATCH_SAMPLES)
    power = torch.fft.rfft(relative * spectral_taper().to(relative), dim=-1).abs().square()
    if not bool(torch.isfinite(power).all()):
        raise ValueError("non-finite waveform metric input")
    return power.sum(0), int(relative.shape[0])


class LocalMicroBlock(nn.Module):
    """One self-attention / SwiGLU update over the eight micro tokens of a macro patch."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.norm_attention = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.rotary = RotaryTime(self.head_dim)
        self.projection = nn.Linear(dim, dim, bias=False)
        self.scale_attention = LayerScale(dim)
        self.norm_mlp = RMSNorm(dim)
        self.mlp = SwiGLU(dim)
        self.scale_mlp = LayerScale(dim)

    def forward(self, tokens: torch.Tensor, seconds: torch.Tensor) -> torch.Tensor:
        groups, count, dim = tokens.shape
        qkv = self.qkv(self.norm_attention(tokens)).reshape(groups, count, 3, self.heads, self.head_dim)
        query, key, value = (part.transpose(1, 2) for part in qkv.unbind(2))
        query = self.rotary(self.q_norm(query), seconds).to(value.dtype)
        key = self.rotary(self.k_norm(key), seconds).to(value.dtype)
        attended = F.scaled_dot_product_attention(query, key, value).transpose(1, 2).reshape(groups, count, dim)
        tokens = tokens + self.scale_attention(self.projection(attended))
        return tokens + self.scale_mlp(self.mlp(self.norm_mlp(tokens)))


class WaveformModel(nn.Module):
    """Waveform encoder and its granular masked objective.

    Config: ``dim``, ``heads``, ``depth``, ``max_drop_path``, ``amplitude_floor_uv``, ``whitening_exponent`` (1: the
    default metric weights every bin equally; g < 1 weights bin b by power_b^(-g/2), rescaled to the same total).
    """

    view = "waveform"

    def __init__(self, dim: int = 192, heads: int = 8, depth: int = 8, max_drop_path: float = 0.1,
                 amplitude_floor_uv: float = 0.1, whitening_exponent: float = 1.0) -> None:
        super().__init__()
        if not 0.0 <= whitening_exponent <= 1.0:
            raise ValueError("whitening_exponent must lie in [0, 1]")
        self.whitening_exponent = float(whitening_exponent)
        if dim >= PATCH_SAMPLES:
            raise ValueError("the latent must be narrower than the 256-sample patch")
        self.amplitude_floor_uv = float(amplitude_floor_uv)
        self.amplitude_projection = nn.Sequential(nn.Linear(1, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.mask_token = nn.Parameter(torch.zeros(dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.trunk = CoordinateTimeTrunk(dim, heads, depth, max_drop_path)
        self.head = nn.Linear(dim, 2 * BINS)
        realness = torch.ones(BINS, 2)
        realness[0, 1] = 0.0
        realness[-1, 1] = 0.0
        self.register_buffer("coefficient_realness", realness)
        self.register_buffer("spectral_taper", spectral_taper())
        self.bandpower_head = nn.Linear(dim, 5)
        self.register_buffer("fixed_train_spectral_power", torch.zeros(BINS, dtype=torch.float64))
        self.register_buffer("fixed_train_spectral_count", torch.zeros((), dtype=torch.long))
        self.micro_projection = nn.Linear(MICRO_SAMPLES, MICRO_DIM)
        self.micro_position = nn.Parameter(torch.empty(MICROS_PER_MACRO, MICRO_DIM))
        nn.init.trunc_normal_(self.micro_position, std=0.02)
        self.local_conv = nn.Conv1d(MICRO_DIM, MICRO_DIM, kernel_size=3, padding=1, groups=MICRO_DIM)
        self.local_block = LocalMicroBlock(MICRO_DIM, LOCAL_HEADS)
        self.local_norm = RMSNorm(MICRO_DIM)
        self.macro_projection = nn.Linear(MICROS_PER_MACRO * MICRO_DIM, dim)
        self.register_buffer("local_micro_seconds",
                             (torch.arange(MICROS_PER_MACRO, dtype=torch.float32) + .5) * (MICRO_SAMPLES / RATE_HZ),
                             persistent=False)
        self.latent_interface = ContinuousNativeSlots(dim, micro_dim=MICRO_DIM)

    def install_statistics(self, statistics: Mapping) -> None:
        """Install the fixed training spectral metric: ``spectral_power [129]`` and ``spectral_count``."""
        power = torch.as_tensor(statistics["spectral_power"], dtype=torch.float64)
        count = int(statistics["spectral_count"])
        if power.shape != (BINS,) or count < 2 or not bool(torch.isfinite(power).all()) \
                or bool((power < 0).any()) or not bool(power.max() > 0):
            raise ValueError("invalid training spectral metric")
        self.fixed_train_spectral_power.copy_(power)
        self.fixed_train_spectral_count.fill_(count)

    def whitening(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-bin weight (fixed metric power^-1/2, floored) and the effective bin count."""
        if int(self.fixed_train_spectral_count) < 2:
            raise RuntimeError("install the training spectral metric first")
        power = self.fixed_train_spectral_power
        floor = STOPBAND_FLOOR_RATIO * power.max()
        weight = power.clamp_min(floor).clamp_min(1e-30).rsqrt()
        if self.whitening_exponent != 1.0:      # same total weighted power as the full whitening, so the same scale
            partial = power.clamp_min(floor).clamp_min(1e-30).pow(-self.whitening_exponent / 2)
            weight = partial * ((power * weight.square()).sum() / (power * partial.square()).sum()).sqrt()
        effective_bins = (power * weight.square()).sum()
        if float(effective_bins) < MINIMUM_ADMITTED_BINS:
            raise ValueError("the training metric has too few effective bins")
        return weight.float(), effective_bins.float()

    def whitened_coefficients(self, patches: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Raw patches ``[..., 256]`` to whitened coefficients ``[..., 129, 2]``."""
        scaled = torch.fft.rfft(patches.float() * self.spectral_taper, dim=-1) * weight
        return torch.stack((scaled.real, scaled.imag), dim=-1)

    def relative_patches(self, waveform_uv: torch.Tensor, micro_mask: torch.Tensor | None) -> torch.Tensor:
        """Complete one-second patches ``[B, C, N, 256]`` divided by the row's visible common RMS."""
        batch, channels, samples = waveform_uv.shape
        macros = samples // PATCH_SAMPLES
        if macros < 1:
            raise ValueError("waveform is shorter than one 256-sample patch")
        scale = visible_common_rms(waveform_uv, micro_mask, self.amplitude_floor_uv)
        raw = waveform_uv[..., : macros * PATCH_SAMPLES].float().reshape(batch, channels, macros, PATCH_SAMPLES)
        return raw / scale[:, None, None, None]

    def _tokens(self, target: torch.Tensor, micro_mask: torch.Tensor | None):
        """Macro tokens and the micro states feeding them; hidden samples are zeroed first."""
        batch, channels, macros, _ = target.shape
        if micro_mask is None:
            safe_target = target
        else:
            raw_mask = micro_mask.repeat_interleave(MICRO_SAMPLES, dim=-1)
            safe_target = torch.where(raw_mask, torch.zeros_like(target), target)
        micros = safe_target.reshape(-1, MICROS_PER_MACRO, MICRO_SAMPLES)
        local = self.micro_projection(micros)
        local = local + self.micro_position.to(local.dtype)
        local = local + self.local_conv(local.transpose(1, 2)).transpose(1, 2)
        local = self.local_block(local, self.local_micro_seconds)
        local = self.local_norm(local).reshape(batch, channels, macros, MICROS_PER_MACRO, MICRO_DIM)
        if micro_mask is None:
            micro_valid = torch.ones(local.shape[:-1], dtype=torch.bool, device=local.device)
        else:
            micro_valid = ~micro_mask
        micro_hidden = torch.where(micro_valid[..., None], local, torch.zeros_like(local))
        tokens = self.macro_projection(micro_hidden.flatten(-2))
        if micro_mask is None:
            log_rms = safe_target.float().square().mean(-1, keepdim=True).add(1e-8).sqrt().log()
        else:
            visible_count = (~raw_mask).sum(-1, keepdim=True).clamp_min(1)
            log_rms = (safe_target.float().square().sum(-1, keepdim=True) / visible_count).add(1e-8).sqrt().log()
        tokens = tokens + self.amplitude_projection(log_rms.to(tokens.dtype))
        if micro_mask is not None:
            tokens = torch.where(micro_mask.all(-1)[..., None], self.mask_token.to(tokens.dtype), tokens)
        return tokens, micro_hidden, micro_valid

    def _encode(self, target: torch.Tensor, xyz: torch.Tensor | None, micro_mask: torch.Tensor | None):
        tokens, micro_hidden, micro_valid = self._tokens(target, micro_mask)
        seconds = (torch.arange(target.shape[2], device=target.device, dtype=torch.float32) + .5) \
            * (PATCH_SAMPLES / RATE_HZ)
        return self.trunk(tokens, xyz, seconds), micro_hidden, micro_valid

    def forward(self, waveform_uv: torch.Tensor, xyz: torch.Tensor | None, micro_mask: torch.Tensor) -> dict:
        """Training forward on complete seconds; ``micro_mask [B, C, N, 8]`` marks hidden 32-sample blocks."""
        batch, channels, samples = waveform_uv.shape
        macros = samples // PATCH_SAMPLES
        if micro_mask.dtype != torch.bool or micro_mask.shape != (batch, channels, macros, MICROS_PER_MACRO):
            raise ValueError("micro_mask must be boolean [B, C, N, 8]")
        target = self.relative_patches(waveform_uv, micro_mask)
        weight, effective_bins = self.whitening()
        hidden, micro_hidden, micro_valid = self._encode(target, xyz, micro_mask)
        prediction = self.head(hidden).reshape(*hidden.shape[:-1], -1, 2) * self.coefficient_realness
        # The estimator divides by ten (µV/10), so 10·z yields the power of the relative signal.
        power, window_valid = causal_log_band_power(target.flatten(-2) * 10.0, patch_samples=PATCH_SAMPLES,
                                                    window_samples=RETENTION_WINDOW_SAMPLES)
        return dict(prediction=prediction, target=target, hidden=hidden, micro_mask=micro_mask,
                    micro_hidden=micro_hidden, micro_valid=micro_valid, xyz=xyz,
                    whitening_weight=weight.detach().clone(), effective_bins=effective_bins.detach().clone(),
                    bandpower_prediction=self.bandpower_head(hidden), bandpower_target=power,
                    bandpower_valid=window_valid.view(1, 1, macros) & ~micro_mask.any(-1))

    @staticmethod
    def _hidden_spectral_error(difference, raw_mask, weight, effective_bins):
        """Whitened error restricted to raw samples: un-whiten, irFFT, select, rFFT, re-whiten."""
        with torch.autocast(device_type=difference.device.type, enabled=False):
            complex_error = torch.complex(difference[..., 0].float(), difference[..., 1].float())
            tapered_error = torch.fft.irfft(complex_error / weight, n=PATCH_SAMPLES, dim=-1)
            selected = torch.where(raw_mask, tapered_error, torch.zeros_like(tapered_error))
            transformed = torch.fft.rfft(selected, n=PATCH_SAMPLES, dim=-1) * weight
            fraction = raw_mask.float().mean(-1)
            error = transformed.abs().square().sum(-1) / effective_bins
            return error / fraction.clamp_min(1e-12)

    def loss(self, output: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Whitened spectral error of the hidden samples, over macros with a hidden block, and retention."""
        weight, effective_bins = output["whitening_weight"], output["effective_bins"]
        coefficients = self.whitened_coefficients(output["target"].detach(), weight)
        raw_mask = output["micro_mask"].repeat_interleave(MICRO_SAMPLES, dim=-1)
        cells = raw_mask.any(-1)
        if not bool(cells.any()):
            raise ValueError("no hidden waveform sample")
        loss = self._hidden_spectral_error(output["prediction"] - coefficients, raw_mask, weight,
                                           effective_bins)[cells].mean()
        with torch.no_grad():
            trivial = self._hidden_spectral_error(-coefficients, raw_mask, weight, effective_bins)[cells].mean()
        terms = dict(loss=loss, trivial_loss=trivial, masked_loss=loss.detach())
        retention_weight = output["hidden"].new_tensor(RETENTION_WEIGHT, dtype=torch.float32)
        terms.update(bandpower_retention_terms(terms, prediction=output["bandpower_prediction"],
                                               target=output["bandpower_target"], valid=output["bandpower_valid"],
                                               weight=retention_weight))
        return add_slot_loss(terms, self._slot_loss(output) if self.training else None)

    def _slot_loss(self, output: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Slot auxiliary over the macro states and the projected visible micro states."""
        hidden, xyz = output["hidden"], output["xyz"]
        batch, channels, macros, _ = hidden.shape
        seconds = (torch.arange(macros, device=hidden.device) + .5) * PATCH_SAMPLES / RATE_HZ
        coords = state_coordinates((channels, macros), hidden.device, seconds=seconds,
                                   support_seconds=PATCH_SAMPLES / RATE_HZ, xyz=xyz)
        macro = flatten_states(hidden, coords)
        micro_valid = output["micro_valid"]
        micro = torch.where(micro_valid[..., None], output["micro_hidden"], torch.zeros_like(output["micro_hidden"]))
        micro_states = self.latent_interface.micro_projection(micro).reshape(batch, -1, hidden.shape[-1])
        micro_coords = macro[1].reshape(batch, channels, macros, 1, 8).expand(-1, -1, -1, MICROS_PER_MACRO, -1).clone()
        micro_seconds = torch.arange(macros, device=hidden.device, dtype=torch.float32)[:, None] \
            + self.local_micro_seconds[None, :]
        micro_coords[..., 3] = torch.log1p(micro_seconds)[None, None] / 4
        micro_coords[..., 5] = math.log1p(MICRO_SAMPLES / RATE_HZ)
        micro_coords[..., 7] = 2
        return slot_loss(self.latent_interface,
                         [macro, (micro_states, micro_coords.reshape(batch, -1, 8), micro_valid.reshape(batch, -1))])

    def encode(self, waveform_uv: torch.Tensor, xyz: torch.Tensor | None) -> dict[str, torch.Tensor]:
        """Fully visible export: macro ``dense [B, C, N, 192]`` and micro ``dense_micro [B, C, N, 8, 64]``."""
        if waveform_uv.shape[-1] < PATCH_SAMPLES or waveform_uv.shape[-1] % PATCH_SAMPLES:
            raise ValueError("waveform export needs complete 256-sample patches")
        target = self.relative_patches(waveform_uv, None)
        hidden, micro_hidden, micro_valid = self._encode(target, xyz, None)
        valid = torch.ones(hidden.shape[:-1], dtype=torch.bool, device=hidden.device)
        return dict(dense=hidden, dense_valid=valid, dense_micro=micro_hidden, dense_micro_valid=micro_valid,
                    availability=valid.flatten(1).any(-1))
