"""Sixteen learned slots over a view's native states: a training auxiliary (W, D, R, P; not exported).

The slots attend over every native state with an 8-d physical coordinate (xyz, log time,
log frequency, log support, geometry flag, state kind). A coordinate-only decoder
reconstructs the RMS-normalised, stop-gradient states; ``0.05 · trivial_loss`` times that
error is added to the view's loss.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .blocks import RMSNorm, SwiGLU

SLOT_COUNT = 16
SLOT_LOSS_WEIGHT = 0.05


class ContinuousNativeSlots(nn.Module):
    """Slot encoder (cross-attention of learned queries) and coordinate-only decoder."""

    def __init__(self, dim: int = 192, count: int = SLOT_COUNT, heads: int = 8, micro_dim: int | None = None) -> None:
        super().__init__()
        self.dim, self.count, self.heads = dim, count, heads
        self.queries = nn.Parameter(torch.randn(count, dim) / math.sqrt(dim))
        self.coordinate = nn.Sequential(nn.Linear(8, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.input_norm = RMSNorm(dim)
        self.encoder_kv = nn.Linear(dim, 2 * dim, bias=False)
        self.encoder_out = nn.Linear(dim, dim, bias=False)
        self.slot_norm = RMSNorm(dim)
        self.slot_mlp = SwiGLU(dim)
        self.decoder_q = nn.Linear(dim, dim, bias=False)
        self.decoder_kv = nn.Linear(dim, 2 * dim, bias=False)
        self.decoder_out = nn.Linear(dim, dim)
        # Waveform only: its 64-d micro states enter the slots through this projection.
        self.micro_projection = nn.Linear(micro_dim, dim) if micro_dim is not None else None

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(x.shape[0], x.shape[1], self.heads, self.dim // self.heads).transpose(1, 2)

    def encode(self, hidden: torch.Tensor, coordinates: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """``hidden [B, S, D]``, ``coordinates [B, S, 8]``, ``valid [B, S]`` -> slots ``[B, 16, D]``."""
        safe = torch.where(valid[..., None], hidden, torch.zeros_like(hidden))
        safe_coords = torch.where(valid[..., None], coordinates, torch.zeros_like(coordinates))
        position = self.coordinate(safe_coords.to(hidden.dtype))
        key, value = self.encoder_kv(self.input_norm(safe) + position).chunk(2, -1)
        query = self.queries.to(hidden.dtype)[None].expand(hidden.shape[0], -1, -1)
        attended = F.scaled_dot_product_attention(self._heads(query), self._heads(key), self._heads(value),
                                                  attn_mask=valid[:, None, None, :])
        slots = query + self.encoder_out(attended.transpose(1, 2).reshape_as(query))
        slots = self.slot_norm(slots + .1 * self.slot_mlp(self.slot_norm(slots)))
        return torch.where(valid.any(-1)[:, None, None], slots, torch.zeros_like(slots))

    def decode(self, slots: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
        query = self.decoder_q(self.coordinate(coordinates.to(slots.dtype)))
        key, value = self.decoder_kv(slots).chunk(2, -1)
        decoded = F.scaled_dot_product_attention(self._heads(query), self._heads(key), self._heads(value))
        return self.decoder_out(decoded.transpose(1, 2).reshape(query.shape))

    def forward(self, hidden: torch.Tensor, coordinates: torch.Tensor, valid: torch.Tensor, *,
                reconstruct: bool = True) -> tuple[torch.Tensor, torch.Tensor | None]:
        slots = self.encode(hidden, coordinates, valid)
        if not reconstruct:
            return slots, None
        target = torch.where(valid[..., None], hidden.detach().float(),
                             torch.zeros_like(hidden, dtype=torch.float32))
        target = target / target.square().mean(-1, keepdim=True).add(1e-6).sqrt()
        total = slots.sum() * 0.
        # Decode in chunks of 1024 states to bound activation memory.
        for start in range(0, hidden.shape[1], 1024):
            stop = start + 1024
            select = valid[:, start:stop]
            safe_coords = torch.where(select[..., None], coordinates[:, start:stop],
                                      torch.zeros_like(coordinates[:, start:stop]))
            prediction = self.decode(slots, safe_coords).float()
            safe_target = torch.where(select[..., None], target[:, start:stop], torch.zeros_like(prediction))
            error = (prediction - safe_target).square().mean(-1)
            total = total + torch.where(select, error, torch.zeros_like(error)).sum()
        return slots, total / valid.sum().clamp_min(1)


def state_coordinates(shape: tuple[int, ...], device, *, seconds: torch.Tensor, support_seconds: float,
                      xyz: torch.Tensor | None = None, frequency: torch.Tensor | None = None) -> torch.Tensor:
    """Physical coordinates ``[*shape, 8]`` of a state grid (channels first when ``xyz`` is given).

    ``seconds`` and ``frequency`` broadcast against ``shape``; stored as log1p(t)/4,
    log1p(f)/log 76, log1p(support), and a geometry flag when ``xyz`` is known.
    """
    coords = torch.zeros((*shape, 8), dtype=torch.float32, device=device)
    if xyz is not None:
        channels = shape[0]
        if xyz.shape != (channels, 3):
            raise ValueError("slot electrode coordinates must match the channel axis")
        coords[..., :3] = xyz.float().reshape(channels, *([1] * (len(shape) - 1)), 3)
        coords[..., 6] = 1
    coords[..., 3] = seconds
    coords[..., 5] = support_seconds
    if frequency is not None:
        coords[..., 4] = frequency
    coords[..., 3] = torch.log1p(coords[..., 3]) / 4
    coords[..., 4] = torch.log1p(coords[..., 4]) / math.log(76.)
    coords[..., 5] = torch.log1p(coords[..., 5])
    return coords


def flatten_states(hidden: torch.Tensor, coords: torch.Tensor, valid: torch.Tensor | None = None
                   ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """States ``[B, *grid, D]`` and coordinates ``[*grid, 8]`` to slot inputs ``[B, S, ·]``."""
    batch, dim = hidden.shape[0], hidden.shape[-1]
    if valid is None:
        valid = torch.ones(hidden.shape[:-1], dtype=torch.bool, device=hidden.device)
    return hidden.reshape(batch, -1, dim), coords.reshape(1, -1, 8).expand(batch, -1, -1), valid.reshape(batch, -1)


def slot_loss(module: ContinuousNativeSlots, parts: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
              ) -> torch.Tensor:
    """Reconstruction error of the slots over the concatenated ``(states, coords, valid)`` parts."""
    if len(parts) == 1:
        hidden, coords, valid = parts[0]
    else:
        hidden, coords, valid = (torch.cat(column, 1) for column in zip(*parts))
    return module(hidden, coords, valid)[1]


def add_slot_loss(terms: dict, slot_loss: torch.Tensor | None) -> dict:
    """Add ``0.05 · trivial_loss · slot_loss`` to ``terms['loss']`` (no-op without a slot loss)."""
    if slot_loss is not None:
        reference = terms["trivial_loss"].detach().float().clamp_min(1e-8)
        terms["slot_loss"] = slot_loss.detach()
        terms["loss"] = terms["loss"] + SLOT_LOSS_WEIGHT * reference * slot_loss
    return terms
