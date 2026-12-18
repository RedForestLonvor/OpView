"""Coordinate-conditioned criss-cross trunk and small shared helpers."""
from __future__ import annotations

import torch
from torch import nn

from .blocks import CoordinateRelativeBias, ElectrodeCoordinateEmbedding, ModernBlock, RMSNorm


def check_coordinates(coordinates: torch.Tensor, channels: int) -> torch.Tensor:
    """Require finite ``[C, 3]`` electrode coordinates."""
    if coordinates.shape != (channels, 3) or not bool(torch.isfinite(coordinates).all()):
        raise ValueError(f"coordinates must be finite with shape ({channels}, 3)")
    return coordinates


def masked_average(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean of ``value`` over the positions selected by ``mask``."""
    count = mask.sum()
    if not bool(count):
        raise ValueError("the mask selects no target")
    return (value * mask.to(value.dtype)).sum() / count


def selected_mean(value: torch.Tensor, selected: torch.Tensor) -> torch.Tensor:
    """Mean of ``value`` over ``selected`` entries, 0 without any (the hidden or visible part of a masked loss)."""
    return torch.where(selected, value, 0.).sum() / selected.sum().clamp_min(1)


class CoordinateTimeTrunk(nn.Module):
    """Electrode-coordinate embedding plus ``depth`` criss-cross blocks; geometry may be absent."""

    def __init__(self, dim: int, heads: int, depth: int, max_drop_path: float, *,
                 causal: bool = False) -> None:
        super().__init__()
        self.coordinate = ElectrodeCoordinateEmbedding(dim)
        self.spatial_bias = CoordinateRelativeBias(heads // 2, output_bias=False)
        rates = torch.linspace(0.0, max_drop_path, depth).tolist()
        self.blocks = nn.ModuleList([ModernBlock(dim, heads, causal=causal, drop_path_rate=rates[index])
                                     for index in range(depth)])
        self.norm = RMSNorm(dim)

    def forward(self, tokens: torch.Tensor, coordinates: torch.Tensor | None,
                seconds: torch.Tensor) -> torch.Tensor:
        """``tokens`` ``[B, C, N, D]``; ``coordinates`` ``[C, 3]`` metres or None; ``seconds`` ``[N]``."""
        if tokens.ndim != 4 or seconds.shape != (tokens.shape[2],):
            raise ValueError("tokens must be [B, C, N, D] with one time per token")
        bias = None
        if coordinates is not None:
            channels = tokens.shape[1]
            coordinates = check_coordinates(coordinates, channels).to(tokens.device).float()
            # float32 with autocast off: bf16 would round the coordinates (up to 0.2 mm) before the embedding.
            with torch.autocast(device_type=tokens.device.type, enabled=False):
                embedding = self.coordinate(coordinates)
                bias = self.spatial_bias(coordinates)
            tokens = tokens + embedding.to(tokens.dtype).view(1, channels, 1, -1)
            bias = bias.to(tokens.dtype)
        for block in self.blocks:
            tokens = block(tokens, seconds, bias)
        return self.norm(tokens)
