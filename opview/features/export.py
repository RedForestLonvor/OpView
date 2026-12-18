"""Frozen encoder outputs of the five views as named token blocks for a fixed-width readout.

``encode`` returns the view's native outputs plus ``tokens``: one ``TokenBlock`` per state
family, each with ``states [B, N, d]``, ``valid [B, N]`` and the per-token coordinates a
montage-aware count sketch hashes: ``xyz [N, 3]`` (metres) where tokens belong to a channel
or an anchor, else None, and an integer ``index [N, m]`` (time, frequency or band position).

* waveform: ``macro`` (C × seconds, d 192; index second) and ``micro`` (C × seconds × 8, d 64;
  index second, block); the control ``frequency_target`` exports the same blocks of its Waveform encoder;
* dynamics: ``dense`` (C × 16-sample tokens; index token);
* frequency: ``dense`` (C × 75 groups × atoms; index group, atom);
* relation: ``anchor`` (atoms × 6 bands × K anchors: node + ordered-pair states, d 192; xyz of the
  anchor on the 0.085 m sphere; index atom, band), ``summary`` and ``scale`` (atoms × bands);
* projective: ``dense`` (16-sample tokens; index token).

Electrode coordinates come only from the caller (``opview.data.geometry``); anchor positions
are placed with ``opview.data.geometry.sphere_085``. Gradients flow unless the caller disables them.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from ..data.geometry import sphere_085
from ..operators.cross_spectral import fibonacci_anchors


@dataclass
class TokenBlock:
    """One family of token states with its hashing coordinates."""

    states: torch.Tensor
    valid: torch.Tensor
    xyz: torch.Tensor | None
    index: torch.Tensor


def _grid_index(*sizes: int, device) -> torch.Tensor:
    """``int64 [prod(sizes), len(sizes)]`` positions of a row-major grid."""
    axes = torch.meshgrid(*[torch.arange(n, device=device) for n in sizes], indexing="ij")
    return torch.stack([axis.reshape(-1) for axis in axes], dim=1)


def _channel_block(states: torch.Tensor, valid: torch.Tensor, xyz: torch.Tensor | None) -> TokenBlock:
    """States ``[B, C, *grid, d]`` with channel-major token order."""
    batch, channels, *grid, dim = states.shape
    tokens = channels * int(np.prod(grid))
    index = _grid_index(*grid, device=states.device).repeat(channels, 1)
    points = None if xyz is None else xyz.repeat_interleave(tokens // channels, dim=0)
    return TokenBlock(states.reshape(batch, tokens, dim), valid.reshape(batch, tokens), points, index)


def token_blocks(view: str, out: dict, xyz: torch.Tensor | None) -> dict[str, TokenBlock]:
    """Split one view's native export into named token blocks."""
    if view in ("waveform", "frequency_target"):
        return {"macro": _channel_block(out["dense"], out["dense_valid"], xyz),
                "micro": _channel_block(out["dense_micro"], out["dense_micro_valid"], xyz)}
    if view in ("dynamics", "frequency"):
        return {"dense": _channel_block(out["dense"], out["dense_valid"], xyz)}
    if view == "projective":
        states, valid = out["dense"], out["dense_valid"]
        return {"dense": TokenBlock(states, valid, None, _grid_index(states.shape[1], device=states.device))}
    if view == "relation":
        batch, atoms, bands, width = out["representation"].shape
        dim = out["dense"].shape[-1]
        anchors = width // dim - 2
        parts = out["representation"].reshape(batch, atoms, bands, anchors + 2, dim)
        valid = out["valid"]
        index = _grid_index(atoms, bands, device=valid.device)
        anchor_xyz = torch.as_tensor(sphere_085(fibonacci_anchors(anchors, dtype=torch.float64).numpy()),
                                     device=valid.device)
        return {
            "anchor": TokenBlock(parts[..., :anchors, :].reshape(batch, -1, dim),
                                 valid[..., None].expand(-1, -1, -1, anchors).reshape(batch, -1),
                                 anchor_xyz.repeat(atoms * bands, 1), index.repeat_interleave(anchors, dim=0)),
            "summary": TokenBlock(parts[..., anchors, :].reshape(batch, -1, dim), valid.reshape(batch, -1), None,
                                  index),
            "scale": TokenBlock(parts[..., anchors + 1, :].reshape(batch, -1, dim), valid.reshape(batch, -1), None,
                                index),
        }
    raise ValueError(f"unknown view {view!r}")


def encode(view: str, model: nn.Module, x_uv, xyz, **options) -> dict:
    """Encode microvolt windows ``x_uv [B, C, T]`` with electrode coordinates ``xyz [C, 3]`` (metres) or None.

    ``options``: ``atom_samples`` (frequency), ``support_seconds`` (relation, 1/2/4) and, for signed
    derivations read with ``xyz=None``, ``measurement`` (relation).
    """
    if getattr(model, "view", None) != view:
        raise ValueError(f"model is not a {view} model")
    device = next(model.parameters()).device
    x = torch.as_tensor(np.asarray(x_uv) if not isinstance(x_uv, torch.Tensor) else x_uv,
                        dtype=torch.float32, device=device)
    if x.ndim != 3 or 0 in x.shape or not bool(torch.isfinite(x).all()):
        raise ValueError("input must be finite non-empty [B, C, T] microvolts")
    positions = None
    if xyz is not None:
        positions = torch.as_tensor(np.asarray(xyz) if not isinstance(xyz, torch.Tensor) else xyz,
                                    dtype=torch.float32, device=device)
        if positions.shape != (x.shape[1], 3) or not bool(torch.isfinite(positions).all()):
            raise ValueError("geometry must be finite [C, 3] coordinates")
    out = model.encode(x, positions, **options)
    out["tokens"] = token_blocks(view, out, positions)
    return out


def native_flat(out: dict) -> torch.Tensor:
    """Every token block flattened in order, invalid states zeroed: ``[B, D]`` float32."""
    parts = [torch.where(block.valid[..., None], block.states, torch.zeros_like(block.states)).flatten(1).float()
             for block in out["tokens"].values()]
    return torch.cat(parts, 1)
