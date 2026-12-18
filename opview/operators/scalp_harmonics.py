"""Projective operator: average-referenced scalp maps in the degree-1..3 real spherical-harmonic chart.

Each sample's map is projected onto the 15 centred harmonics of the montage and
normalised to a unit direction; each 16-sample token is the RMS²-weighted mean of
the projectors θθᵀ (as a Frobenius-isometric 120-vector) plus the log chart RMS.
Montages of at least 16 sensors that pass the rank and condition checks use the exact
pseudo-inverse; all others with at least 4 sensors use a relative ridge chart rescaled by
its resolution diagonal.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

HARMONIC_DIMENSION = 15
TOKEN_SAMPLES = 16
VECTOR_DIMENSION = HARMONIC_DIMENSION * (HARMONIC_DIMENSION + 1) // 2
EXACT_MINIMUM_CHANNELS = 16
RIDGE_MINIMUM_CHANNELS = 4
HARMONIC_RIDGE = 0.1
MAXIMUM_CHART_CONDITION = 1024.0
GFP_FLOOR_UV = 2.0
MINIMUM_EXPLAINED_FRACTION = 0.8
NUMERICAL_PROJECTION_MULTIPLIER = 64.0
RANK_TOLERANCE_MULTIPLIER = 64.0
RESOLUTION_FLOOR = 0.05


def real_scalp_harmonics(xyz: torch.Tensor) -> torch.Tensor:
    """``[C, 15]`` float64 real spherical harmonics of degrees 1-3 at the electrode directions."""
    xyz = xyz.to(dtype=torch.float64)
    radius = torch.linalg.vector_norm(xyz, dim=1)
    if bool((radius <= torch.finfo(torch.float64).tiny).any()):
        raise ValueError("every coordinate row must have non-zero radius")
    x, y, z = (xyz / radius[:, None]).unbind(dim=1)
    pi = math.pi
    return torch.stack((
        math.sqrt(3.0 / (4.0 * pi)) * x,
        math.sqrt(3.0 / (4.0 * pi)) * y,
        math.sqrt(3.0 / (4.0 * pi)) * z,
        math.sqrt(15.0 / (4.0 * pi)) * x * y,
        math.sqrt(15.0 / (4.0 * pi)) * y * z,
        math.sqrt(5.0 / (16.0 * pi)) * (3.0 * z.square() - 1.0),
        math.sqrt(15.0 / (4.0 * pi)) * x * z,
        math.sqrt(15.0 / (16.0 * pi)) * (x.square() - y.square()),
        math.sqrt(35.0 / (32.0 * pi)) * y * (3.0 * x.square() - y.square()),
        math.sqrt(105.0 / (4.0 * pi)) * x * y * z,
        math.sqrt(21.0 / (32.0 * pi)) * y * (5.0 * z.square() - 1.0),
        math.sqrt(7.0 / (16.0 * pi)) * z * (5.0 * z.square() - 3.0),
        math.sqrt(21.0 / (32.0 * pi)) * x * (5.0 * z.square() - 1.0),
        math.sqrt(105.0 / (16.0 * pi)) * z * (x.square() - y.square()),
        math.sqrt(35.0 / (32.0 * pi)) * x * (x.square() - 3.0 * y.square()),
    ), dim=1)


@dataclass(frozen=True)
class ScalpChart:
    """One montage's evaluation of the harmonic chart."""

    orthonormal_sensor_basis: torch.Tensor  # thin-SVD U of the centred sampled basis, [C, min(C, 15)]
    analysis_operator: torch.Tensor         # coefficients = A @ centred signal, [15, C]
    resolution_diagonal: torch.Tensor       # ones on the exact chart
    regularised: bool


def build_chart(xyz: torch.Tensor, *, harmonic_ridge: float = 0.0) -> ScalpChart:
    """Exact chart (``harmonic_ridge=0``: rank 15, condition ≤ 1024) or relative-ridge chart."""
    channels = xyz.shape[0]
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not bool(torch.isfinite(xyz).all()):
        raise ValueError("coordinates must be finite [C, 3]")
    minimum = EXACT_MINIMUM_CHANNELS if harmonic_ridge == 0.0 else RIDGE_MINIMUM_CHANNELS
    if channels < minimum:
        raise ValueError(f"the projective chart needs at least {minimum} channels, got {channels}")
    raw_basis = real_scalp_harmonics(xyz)
    normalized = xyz.to(torch.float64) / torch.linalg.vector_norm(xyz.to(torch.float64), dim=1)[:, None]
    if float(torch.pdist(normalized).min()) <= 64.0 * float(torch.finfo(xyz.dtype).eps):
        raise ValueError("electrode coordinates contain a duplicate direction")
    centred_basis = raw_basis - raw_basis.mean(dim=0, keepdim=True)
    u, singular_values, vh = torch.linalg.svd(centred_basis, full_matrices=False)
    largest = singular_values[0]
    tolerance = RANK_TOLERANCE_MULTIPLIER * torch.finfo(torch.float64).eps * max(centred_basis.shape) * largest
    rank = int((singular_values > tolerance).sum().item())
    if harmonic_ridge == 0.0:
        condition = float((largest / singular_values[-1]).item())
        if rank != HARMONIC_DIMENSION or not math.isfinite(condition) or condition > MAXIMUM_CHART_CONDITION:
            raise ValueError(f"montage does not support the exact chart (rank {rank}, condition {condition:.4g})")
        analysis = (vh.transpose(0, 1) * singular_values.reciprocal()[None, :]) @ u.transpose(0, 1)
        resolution = torch.ones(HARMONIC_DIMENSION, dtype=centred_basis.dtype, device=centred_basis.device)
        return ScalpChart(u, analysis, resolution, False)
    if rank < 2:
        raise ValueError("montage spans fewer than two harmonic modes")
    gram = centred_basis.transpose(0, 1) @ centred_basis
    diagonal = torch.diagonal(gram).clamp_min(1e-12)
    degrees = torch.tensor([1] * 3 + [2] * 5 + [3] * 7, dtype=centred_basis.dtype, device=centred_basis.device)
    degrees = degrees * (degrees + 1.0)
    regularised = gram + harmonic_ridge * torch.diag(diagonal * degrees / degrees.mean())
    inverse = torch.linalg.inv(regularised)
    if not math.isfinite(float(torch.linalg.cond(regularised).item())):
        raise ValueError("regularised harmonic chart is not invertible")
    analysis = inverse @ centred_basis.transpose(0, 1)
    resolution = torch.diagonal(inverse @ gram).clamp(0.0, 1.0)
    return ScalpChart(u, analysis, resolution, True)


def resolve_chart(xyz: torch.Tensor) -> ScalpChart:
    """Exact chart where the montage supports one, otherwise the ridge chart (4-15 sensors, or 16 or more
    that fail the exact chart's rank or condition check)."""
    if xyz.shape[0] >= EXACT_MINIMUM_CHANNELS:
        try:
            return build_chart(xyz)
        except ValueError:
            pass
    return build_chart(xyz, harmonic_ridge=HARMONIC_RIDGE)


@dataclass(frozen=True)
class ScalpStateTokens:
    """Per-token targets: ``projector_vector [B, N, 120]`` and ``log_chart_rms [B, N]`` (float64)."""

    projector_vector: torch.Tensor
    log_chart_rms: torch.Tensor
    valid: torch.Tensor


def isometric_projector_vector(projector: torch.Tensor) -> torch.Tensor:
    """Upper triangle of symmetric ``[..., 15, 15]`` with off-diagonals ×√2 (Frobenius isometry)."""
    row, column = torch.triu_indices(HARMONIC_DIMENSION, HARMONIC_DIMENSION, device=projector.device)
    vector = projector[..., row, column].clone()
    vector[..., row != column] *= math.sqrt(2.0)
    return vector


def harmonic_directions(waveform_uv: torch.Tensor, xyz: torch.Tensor, chart: ScalpChart
                        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unit harmonic directions ``[B, 15, T]``, chart RMS ``[B, T]`` and sample validity ``[B, T]``.

    A sample is valid when its GFP exceeds 2 µV, the chart explains at least 80 % of its
    average-referenced energy, and both the projection and the exported coefficients are
    numerically resolvable at the input precision.
    """
    channels = waveform_uv.shape[1]
    centred = waveform_uv.to(torch.float64)
    centred = centred - centred.mean(dim=1, keepdim=True)
    spatial_norm = torch.linalg.vector_norm(centred, dim=1)
    sensor_valid = spatial_norm / math.sqrt(channels) > GFP_FLOOR_UV
    basis = chart.orthonormal_sensor_basis
    projected = torch.einsum("cd,bdt->bct", basis, torch.einsum("cd,bct->bdt", basis, centred))
    projected_norm = torch.linalg.vector_norm(projected, dim=1)
    total_energy = spatial_norm.square()
    explained = projected_norm.square() / total_energy.clamp_min(torch.finfo(torch.float64).tiny)
    explained = torch.where(total_energy > 0.0, explained.clamp(min=0.0, max=1.0), torch.zeros_like(explained))
    epsilon = max(float(torch.finfo(waveform_uv.dtype).eps), float(torch.finfo(xyz.dtype).eps))
    amplitude_floor = NUMERICAL_PROJECTION_MULTIPLIER * epsilon * max(channels, HARMONIC_DIMENSION)
    projection_estimable = projected_norm > amplitude_floor * spatial_norm
    raw = torch.einsum("dc,bct->bdt", chart.analysis_operator, centred)
    analysis = chart.analysis_operator
    if chart.regularised:
        # Undo the ridge's per-mode shrinkage so sparse montages share the exact chart's scale.
        resolution = chart.resolution_diagonal.clamp_min(RESOLUTION_FLOOR)
        raw = raw / resolution[None, :, None]
        analysis = analysis / resolution[:, None]
    coefficient_norm = torch.linalg.vector_norm(raw, dim=1)
    map_norm = torch.linalg.matrix_norm(analysis, ord=2)
    coefficient_estimable = coefficient_norm > amplitude_floor * map_norm * spatial_norm
    coordinate_valid = sensor_valid & projection_estimable & coefficient_estimable
    chart_rms = torch.where(coordinate_valid, coefficient_norm / math.sqrt(4.0 * math.pi),
                            torch.zeros_like(coefficient_norm))
    directions = raw / coefficient_norm.clamp_min(torch.finfo(raw.dtype).tiny)[:, None, :]
    directions = torch.where(coordinate_valid[:, None, :], directions, torch.zeros_like(directions))
    return directions, chart_rms, coordinate_valid & (explained >= MINIMUM_EXPLAINED_FRACTION)


def aggregate_tokens(directions: torch.Tensor, chart_rms: torch.Tensor, valid: torch.Tensor,
                     token_samples: int = TOKEN_SAMPLES) -> ScalpStateTokens:
    """RMS²-weighted projector mean and log RMS per non-overlapping token; empty tokens are invalid."""
    batch, _, samples = directions.shape
    tokens = samples // token_samples
    if tokens < 1:
        raise ValueError("the signal is shorter than one token")
    stop = tokens * token_samples
    theta = directions[..., :stop].transpose(1, 2).reshape(batch, tokens, token_samples, HARMONIC_DIMENSION)
    sample_valid = valid[..., :stop].reshape(batch, tokens, token_samples)
    rms = chart_rms[..., :stop].reshape(batch, tokens, token_samples)
    weight = rms.square() * sample_valid.to(rms.dtype)
    denominator = weight.sum(dim=-1)
    token_valid = denominator > 0.0
    tiny = torch.finfo(weight.dtype).tiny
    projector = torch.einsum("bns,bnsi,bnsj->bnij", weight, theta, theta) / denominator.clamp_min(tiny)[..., None, None]
    projector = torch.where(token_valid[..., None, None], projector, torch.zeros_like(projector))
    mean_squared_rms = denominator / sample_valid.sum(dim=-1).clamp_min(1)
    log_chart_rms = 0.5 * torch.log(mean_squared_rms.clamp_min(tiny))
    log_chart_rms = torch.where(token_valid, log_chart_rms, torch.zeros_like(log_chart_rms))
    return ScalpStateTokens(isometric_projector_vector(projector), log_chart_rms, token_valid)


def scalp_state_tokens(waveform_uv: torch.Tensor, xyz: torch.Tensor,
                       chart: ScalpChart | None = None) -> ScalpStateTokens:
    """Projective tokens of a ``[B, C, T]`` µV window on a ``[C, 3]`` point montage."""
    if waveform_uv.ndim != 3 or xyz.shape != (waveform_uv.shape[1], 3):
        raise ValueError("expected waveform [B, C, T] and coordinates [C, 3]")
    if chart is None:
        chart = resolve_chart(xyz.to(device=waveform_uv.device))
    directions, chart_rms, valid = harmonic_directions(waveform_uv, xyz, chart)
    return aggregate_tokens(directions, chart_rms, valid)
