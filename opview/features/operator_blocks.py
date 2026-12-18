"""The operator arm: each view's fixed operator output as token blocks for the sketch.

Definitions of each operator block, all in µV/10, no fitted values:

* waveform: 256-sample patches; per channel the mean and sample std over patches (``[C, 512]``);
* dynamics: current level and causal lag differences in 16-sample tokens; per channel the
  valid-sample mean and sample std over tokens (``[C, 288]``);
* frequency: the whole window as one orthonormal rFFT atom; per channel and non-DC bin up to
  75 Hz ``log1p(|X|^2)``, then the per-bin phase coherence across channels;
* relation: the log-shape and log-scale of the anchor cross-spectra at one support; every atom's
  state (``local``: ``[atoms, 6, K²]`` and ``[atoms, 6]``) or per band the mean and population
  std over atoms (``pooled``: ``[6, K²]`` twice, then ``[6]`` twice);
* projective: the 120 projector coordinates and the log chart RMS of 16-sample tokens; the
  valid-token mean and sample std (``[242]``).

The token layout keeps the reference flatten order: ``operator_flat`` of the blocks (pooled Relation states) is the reference
operator array.
"""
from __future__ import annotations

import torch

from ..models.relation import shape_and_scale
from ..operators.amplitude import amplitude_coordinates
from ..operators.cross_spectral import relation_operator, support_config
from ..operators.lags import causal_difference_coordinates
from ..operators.scalp_harmonics import resolve_chart, scalp_state_tokens
from ..operators.spectral import (OPERATOR_MAX_FREQUENCY_HZ, RATE_HZ, phase_coherence, relative_phase,
                                  rfft_patch_coordinates)
from .export import TokenBlock, _grid_index

PATCH_SAMPLES = 256
TOKEN_SAMPLES = 16


def moments(values: torch.Tensor, valid: torch.Tensor, axis: int, sample_std: bool = True):
    """Mean and (sample or population) std of the valid entries along ``axis``; a singleton's sample std is 0."""
    valid = torch.broadcast_to(valid, values.shape)
    count = valid.sum(axis)
    safe = torch.where(valid, values, 0.)
    mean = safe.sum(axis) / count.clamp_min(1)
    residual = torch.where(valid, values - mean.unsqueeze(axis), 0.)
    std = (residual.square().sum(axis) / (count - int(sample_std)).clamp_min(1)).sqrt()
    return mean, std


def frequency_operator(signal_uv: torch.Tensor) -> torch.Tensor:
    """``[B, C, F, 3]`` power and relative phasor of the whole window as one atom (F = 75 per second)."""
    samples = int(signal_uv.shape[-1])
    spectrum = rfft_patch_coordinates(amplitude_coordinates(signal_uv), patch_size=samples, sample_rate_hz=RATE_HZ,
                                      max_frequency_hz=OPERATOR_MAX_FREQUENCY_HZ)
    power = torch.log1p(spectrum.real[..., 1:].square() + spectrum.imag[..., 1:].square())
    return torch.cat((power[..., None], relative_phase(spectrum)), -1)[:, :, 0]


def _channel_tokens(values: torch.Tensor, xyz: torch.Tensor | None) -> TokenBlock:
    """One token per channel, ``values [B, C, d]``, keyed by its electrode position only."""
    batch, channels, _ = values.shape
    index = torch.zeros(channels, 0, dtype=torch.long, device=values.device)
    valid = torch.ones(batch, channels, dtype=torch.bool, device=values.device)
    return TokenBlock(values, valid, xyz, index)


def _scalar_tokens(values: torch.Tensor, valid: torch.Tensor, index: torch.Tensor,
                   xyz: torch.Tensor | None = None) -> TokenBlock:
    """One token per entry of ``values [B, N]`` (d = 1)."""
    return TokenBlock(values[..., None], valid, xyz, index)


def operator_tokens(view: str, x_uv: torch.Tensor, xyz: torch.Tensor | None, *, support_seconds: int | None = None,
                    max_anchors: int = 12, measurement: dict | None = None,
                    states: str = "local") -> dict[str, TokenBlock]:
    """The operator token blocks of microvolt windows ``[B, C, T]`` (whole 256-sample seconds).

    Relation reads signed derivations through their ``measurement`` (then ``xyz`` is None), as in pretraining,
    and gives every atom's state (``states="local"``) or their per-band moments (``"pooled"``)."""
    x = x_uv.float()
    batch, channels, samples = x.shape
    device = x.device
    if view == "waveform":
        patches = amplitude_coordinates(x).reshape(batch, channels, samples // PATCH_SAMPLES, PATCH_SAMPLES)
        mean, std = moments(patches, torch.ones_like(patches, dtype=torch.bool), 2)
        return {"moments": _channel_tokens(torch.cat((mean, std), -1), xyz)}
    if view == "dynamics":
        fields, mask = causal_difference_coordinates(x)
        lags = fields.shape[2]
        tokens = samples // TOKEN_SAMPLES
        values = fields.reshape(batch, channels, lags, tokens, TOKEN_SAMPLES).permute(0, 1, 3, 2, 4).flatten(-2)
        valid = mask.reshape(lags, tokens, TOKEN_SAMPLES).permute(1, 0, 2).flatten(-2)[None, None]
        mean, std = moments(values, valid, 2)
        return {"moments": _channel_tokens(torch.cat((mean, std), -1), xyz)}
    if view in ("frequency", "frequency_target"):   # the control's operator is the Frequency operator
        operator = frequency_operator(x)
        bins = operator.shape[2]
        power = operator[..., 0].reshape(batch, channels * bins)
        coherence = torch.from_numpy(phase_coherence(operator)).to(device)
        ones = torch.ones(batch, channels * bins, dtype=torch.bool, device=device)
        bin_index = torch.arange(bins, device=device)
        channel_xyz = None if xyz is None else xyz.repeat_interleave(bins, dim=0)
        return {"power": _scalar_tokens(power, ones, bin_index.repeat(channels)[:, None], channel_xyz),
                "coherence": _scalar_tokens(coherence, ones[:, :bins], bin_index[:, None])}
    if view == "relation":
        fixed = relation_operator(x, xyz, support_config(int(support_seconds), max_anchors), measurement=measurement)
        valid = fixed["valid"]
        shape, scale = shape_and_scale(fixed["csd"], valid)
        if states == "local":
            atoms, bands, width = shape.shape[1:]
            return {"shape": _scalar_tokens(shape.reshape(batch, -1), valid[..., None].expand(-1, -1, -1, width)
                                            .reshape(batch, -1), _grid_index(atoms, bands, width, device=device)),
                    "scale": _scalar_tokens(scale.reshape(batch, -1), valid.reshape(batch, -1),
                                            _grid_index(atoms, bands, device=device))}
        if states != "pooled":
            raise ValueError(f"unknown relation operator states {states!r}")
        shape_mean, shape_std = moments(shape, valid[..., None], 1, sample_std=False)
        scale_mean, scale_std = moments(scale[..., None], valid[..., None], 1, sample_std=False)
        band_valid = valid.any(1)
        bands, width = shape_mean.shape[1:]
        grid = torch.stack(torch.meshgrid(torch.arange(bands, device=device), torch.arange(width, device=device),
                                          indexing="ij"), -1).reshape(-1, 2)
        shape_valid = band_valid[..., None].expand(-1, -1, width).reshape(batch, -1)
        band_index = torch.arange(bands, device=device)[:, None]
        return {"shape_mean": _scalar_tokens(shape_mean.reshape(batch, -1), shape_valid, grid),
                "shape_std": _scalar_tokens(shape_std.reshape(batch, -1), shape_valid, grid),
                "scale_mean": _scalar_tokens(scale_mean[..., 0], band_valid, band_index),
                "scale_std": _scalar_tokens(scale_std[..., 0], band_valid, band_index)}
    if view == "projective":
        if xyz is None:
            raise ValueError("the projective operator needs point electrode coordinates")
        tokens = scalp_state_tokens(x, xyz, resolve_chart(xyz))
        target = torch.cat((tokens.projector_vector, tokens.log_chart_rms[..., None]), -1)
        mean, std = moments(target, tokens.valid[..., None].bool(), 1)
        valid = tokens.valid.bool().any(1, keepdim=True)
        return {"moments": TokenBlock(torch.cat((mean, std), -1)[:, None].float(), valid, None,
                                      torch.zeros(1, 1, dtype=torch.long, device=device))}
    raise ValueError(f"unknown view {view!r}")


def operator_flat(tokens: dict[str, TokenBlock]) -> torch.Tensor:
    """The blocks flattened in order, ``[B, D]`` float32: the flattened operator array (Relation: pooled states)."""
    return torch.cat([block.states.flatten(1).float() for block in tokens.values()], 1)
