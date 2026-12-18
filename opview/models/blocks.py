"""Transformer building blocks shared by the five view encoders."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

# Largest CUDA grid dimension; tri-axial attention slices its folded batch above it.
CUDA_MAX_GRID_DIM = 65535


class RMSNorm(nn.Module):
    """Root-mean-square normalisation (computed in float32)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * scale).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    """Gated feed-forward block with hidden width 8/3·dim rounded up to a multiple of 64."""

    def __init__(self, dim: int, multiple_of: int = 64) -> None:
        super().__init__()
        hidden = int(2 * (4 * dim) / 3)
        hidden = multiple_of * ((hidden + multiple_of - 1) // multiple_of)
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class LayerScale(nn.Module):
    """Per-channel learnable residual gain."""

    def __init__(self, dim: int, init: float = 1e-4) -> None:
        super().__init__()
        self.gamma = nn.Parameter(init * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.gamma * x


def drop_path(x: torch.Tensor, probability: float, training: bool) -> torch.Tensor:
    """Stochastic depth per batch row; draws from the global RNG of ``x``'s device."""
    if probability <= 0.0 or not training:
        return x
    keep = 1.0 - probability
    mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
    return x * mask / keep


class RotaryTime(nn.Module):
    """Rotary position embedding indexed by physical time in seconds."""

    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        inverse = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inverse_frequency", inverse, persistent=False)

    def forward(self, x: torch.Tensor, seconds: torch.Tensor) -> torch.Tensor:
        """``x`` is ``(..., time, head_dim)``; ``seconds`` is ``(time,)``."""
        angle = seconds.unsqueeze(-1) * self.inverse_frequency
        cos = torch.cos(angle).to(x.dtype)
        sin = torch.sin(angle).to(x.dtype)
        while cos.ndim < x.ndim:
            cos = cos.unsqueeze(0)
            sin = sin.unsqueeze(0)
        even, odd = x[..., 0::2], x[..., 1::2]
        return torch.stack([even * cos - odd * sin, even * sin + odd * cos], dim=-1).flatten(-2)


class CrissCrossAttention(nn.Module):
    """Half the heads attend across channels, half across time (with rotary time)."""

    causal = False

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        if dim % heads or heads % 2:
            raise ValueError("dim must be divisible by an even head count")
        self.heads = heads
        self.head_dim = dim // heads
        self.spatial_heads = heads // 2
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.rotary = RotaryTime(self.head_dim)

    def forward(self, x: torch.Tensor, seconds: torch.Tensor,
                spatial_bias: torch.Tensor | None = None) -> torch.Tensor:
        """``x`` is ``(batch, channels, time, dim)``; ``spatial_bias`` is ``(heads/2, C, C)``."""
        batch, channels, time, dim = x.shape
        qkv = self.qkv(x).reshape(batch, channels, time, 3, self.heads, self.head_dim)
        query, key, value = qkv.unbind(dim=3)
        query = self.q_norm(query)
        key = self.k_norm(key)
        split = self.spatial_heads

        def spatial_fold(t):
            return t[..., :split, :].permute(0, 2, 3, 1, 4).reshape(batch * time, split, channels,
                                                                     self.head_dim)

        mask = None if spatial_bias is None else spatial_bias.unsqueeze(0)
        spatial = F.scaled_dot_product_attention(spatial_fold(query), spatial_fold(key),
                                                 spatial_fold(value), attn_mask=mask)
        spatial = spatial.reshape(batch, time, split, channels, self.head_dim).permute(0, 3, 1, 2, 4)

        temporal_heads = self.heads - split
        qt = self.rotary(query[..., split:, :].permute(0, 1, 3, 2, 4), seconds)
        kt = self.rotary(key[..., split:, :].permute(0, 1, 3, 2, 4), seconds)
        vt = value[..., split:, :].permute(0, 1, 3, 2, 4)
        shape = (batch * channels, temporal_heads, time, self.head_dim)
        temporal = F.scaled_dot_product_attention(qt.reshape(shape), kt.reshape(shape), vt.reshape(shape),
                                                  is_causal=self.causal)
        temporal = temporal.reshape(batch, channels, temporal_heads, time, self.head_dim).permute(0, 1, 3, 2, 4)
        merged = torch.cat([spatial, temporal], dim=3)
        return self.proj(merged.reshape(batch, channels, time, dim))


class CausalCrissCrossAttention(CrissCrossAttention):
    """Criss-cross attention whose temporal heads cannot read later tokens."""

    causal = True


class ModernBlock(nn.Module):
    """Pre-norm RMSNorm / criss-cross attention / SwiGLU block with LayerScale and drop-path."""

    def __init__(self, dim: int, heads: int, *, causal: bool = False, drop_path_rate: float = 0.0,
                 layer_scale_init: float = 1e-4) -> None:
        super().__init__()
        self.norm_attention = RMSNorm(dim)
        self.attention = (CausalCrissCrossAttention if causal else CrissCrossAttention)(dim, heads)
        self.scale_attention = LayerScale(dim, layer_scale_init)
        self.norm_mlp = RMSNorm(dim)
        self.mlp = SwiGLU(dim)
        self.scale_mlp = LayerScale(dim, layer_scale_init)
        self.drop_path_rate = drop_path_rate

    def forward(self, x: torch.Tensor, seconds: torch.Tensor,
                spatial_bias: torch.Tensor | None = None) -> torch.Tensor:
        attended = self.attention(self.norm_attention(x), seconds, spatial_bias)
        x = x + drop_path(self.scale_attention(attended), self.drop_path_rate, self.training)
        projected = self.mlp(self.norm_mlp(x))
        return x + drop_path(self.scale_mlp(projected), self.drop_path_rate, self.training)


class CoordinateRelativeBias(nn.Module):
    """Attention bias computed from electrode coordinate differences and distances."""

    def __init__(self, heads: int, hidden: int = 64, *, output_bias: bool = True) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(4, hidden), nn.SiLU(),
                                 nn.Linear(hidden, heads, bias=bool(output_bias)))

    def forward(self, coordinates: torch.Tensor) -> torch.Tensor:
        """``coordinates`` is ``(C, 3)``; returns ``(heads, C, C)``."""
        difference = coordinates.unsqueeze(1) - coordinates.unsqueeze(0)
        distance = difference.norm(dim=-1, keepdim=True)
        return self.mlp(torch.cat([difference, distance], dim=-1)).permute(2, 0, 1)


class ElectrodeCoordinateEmbedding(nn.Module):
    """Sinusoidal features of electrode coordinates in metres (2^k·π, k < 8), then an MLP."""

    def __init__(self, dim: int, hidden: int = 128, frequencies: int = 8) -> None:
        super().__init__()
        self.register_buffer("bands", 2.0 ** torch.arange(frequencies, dtype=torch.float32),
                             persistent=False)
        self.mlp = nn.Sequential(nn.Linear(3 * 2 * frequencies, hidden), nn.SiLU(), nn.Linear(hidden, dim))

    def forward(self, coordinates: torch.Tensor) -> torch.Tensor:
        scaled = coordinates.unsqueeze(-1) * self.bands * math.pi
        return self.mlp(torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=-1).flatten(1))


class TriAxialAttention(nn.Module):
    """Heads split over channels (1/4), frequencies (1/4) and time (1/2, rotary)."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        if dim % heads or heads % 4:
            raise ValueError("tri-axial attention needs dim divisible by heads and heads by four")
        self.heads = heads
        self.head_dim = dim // heads
        self.spatial_heads = heads // 4
        self.spectral_heads = heads // 4
        self.temporal_heads = heads - self.spatial_heads - self.spectral_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.rotary = RotaryTime(self.head_dim)

    @staticmethod
    def _attend(q, k, v, mask=None):
        folded = q.shape[0]
        if folded <= CUDA_MAX_GRID_DIM:
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        # Attention is independent across the folded batch, so slicing is exact.
        outputs = []
        for start in range(0, folded, CUDA_MAX_GRID_DIM):
            stop = min(start + CUDA_MAX_GRID_DIM, folded)
            chunk_mask = mask[start:stop] if mask is not None and mask.shape[0] == folded else mask
            outputs.append(F.scaled_dot_product_attention(q[start:stop], k[start:stop], v[start:stop],
                                                          attn_mask=chunk_mask))
        return torch.cat(outputs, dim=0)

    def forward(self, x: torch.Tensor, seconds: torch.Tensor, spatial_bias: torch.Tensor | None = None,
                spectral_bias: torch.Tensor | None = None) -> torch.Tensor:
        """``x`` is ``(batch, channels, frequencies, time, dim)``."""
        batch, channels, bands, time, dim = x.shape
        qkv = self.qkv(x).reshape(batch, channels, bands, time, 3, self.heads, self.head_dim)
        query, key, value = qkv.unbind(dim=4)
        query = self.q_norm(query)
        key = self.k_norm(key)
        first = self.spatial_heads
        second = first + self.spectral_heads

        def to_channel(t):
            return t[..., :first, :].permute(0, 2, 3, 4, 1, 5).reshape(batch * bands * time, first, channels,
                                                                        self.head_dim)

        mask = None if spatial_bias is None else spatial_bias.unsqueeze(0)
        spatial = self._attend(to_channel(query), to_channel(key), to_channel(value), mask)
        spatial = spatial.reshape(batch, bands, time, first, channels, self.head_dim).permute(0, 4, 1, 2, 3, 5)

        def to_band(t):
            return t[..., first:second, :].permute(0, 1, 3, 4, 2, 5).reshape(
                batch * channels * time, self.spectral_heads, bands, self.head_dim)

        spectral_mask = None if spectral_bias is None else spectral_bias.unsqueeze(0)
        spectral = self._attend(to_band(query), to_band(key), to_band(value), spectral_mask)
        spectral = spectral.reshape(batch, channels, time, self.spectral_heads, bands,
                                    self.head_dim).permute(0, 1, 4, 2, 3, 5)

        def to_time(t):
            return t[..., second:, :].permute(0, 1, 2, 4, 3, 5)

        shape = (batch * channels * bands, self.temporal_heads, time, self.head_dim)
        qt = self.rotary(to_time(query), seconds).reshape(shape)
        kt = self.rotary(to_time(key), seconds).reshape(shape)
        vt = to_time(value).reshape(shape)
        temporal = self._attend(qt, kt, vt).reshape(batch, channels, bands, self.temporal_heads, time,
                                                    self.head_dim).permute(0, 1, 2, 4, 3, 5)
        merged = torch.cat([spatial, spectral, temporal], dim=4)
        return self.proj(merged.reshape(batch, channels, bands, time, dim))


class TriAxialBlock(nn.Module):
    """Pre-norm RMSNorm / tri-axial attention / SwiGLU block."""

    def __init__(self, dim: int, heads: int, *, drop_path_rate: float = 0.0,
                 layer_scale_init: float = 1e-4) -> None:
        super().__init__()
        self.norm_attention = RMSNorm(dim)
        self.attention = TriAxialAttention(dim, heads)
        self.scale_attention = LayerScale(dim, layer_scale_init)
        self.norm_mlp = RMSNorm(dim)
        self.mlp = SwiGLU(dim)
        self.scale_mlp = LayerScale(dim, layer_scale_init)
        self.drop_path_rate = drop_path_rate

    def forward(self, x: torch.Tensor, seconds: torch.Tensor, spatial_bias: torch.Tensor | None = None,
                spectral_bias: torch.Tensor | None = None) -> torch.Tensor:
        attended = self.attention(self.norm_attention(x), seconds, spatial_bias, spectral_bias)
        x = x + drop_path(self.scale_attention(attended), self.drop_path_rate, self.training)
        projected = self.mlp(self.norm_mlp(x))
        return x + drop_path(self.scale_mlp(projected), self.drop_path_rate, self.training)
