"""Coordinate-hashed count sketch: a fixed, untrained, montage-aware compression of token blocks to k columns.

Every token carries a key: its electrode or anchor position in whole millimetres (when it has
one) followed by its integer index (time, frequency, band, ...). Each (token, dimension) pair
goes to one of ``width`` buckets with a ±1 sign by a SplitMix64 hash of (seed, namespace, key,
dimension):

    z_ij = (Z_ij - mu_j) / s_j          frozen per block, fitted on pretraining training windows
    h    = sum_i sum_j sign(i, j) z_ij e_bucket(i, j) / sqrt(N_valid)

With ``standardize="none"`` (``standardization``) a block is read with mu_j = 0 and one scalar s,
the RMS of its per-dimension scales: its dimensions keep their own relative scales.

Invalid tokens neither contribute nor count. A view's blocks each have their own namespace
and their own columns; ``sketch`` concatenates them in the order of ``widths``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import torch

_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_MIX1 = np.uint64(0xBF58476D1CE4E5B9)
_MIX2 = np.uint64(0x94D049BB133111EB)
_SH1, _SH2, _SH3 = np.uint64(30), np.uint64(27), np.uint64(31)
_FNV_OFFSET = np.uint64(0xCBF29CE484222325)
_FNV_PRIME = np.uint64(0x100000001B3)
_TOP_BIT = np.uint64(63)
# Values per bincount call: small chunks keep the scatter target in cache (2 MiB buffers).
CHUNK_VALUES = 1 << 18
# A dimension's scale is floored at this fraction of the block's RMS scale.
RELATIVE_SCALE_FLOOR = 1e-3
# How a block's calibration is applied: per-dimension centre and scale, or no centre and one RMS scale.
STANDARDIZE = ("dimension", "none")

_AXES = {"frequency": ("n_frequency_groups",), "dynamics": ("n_patches",),
         "waveform_macro": ("n_seconds",), "waveform_micro": ("n_seconds", "n_microblocks")}


def _finalise(state: np.ndarray) -> np.ndarray:
    """SplitMix64 finaliser (arithmetic modulo 2**64)."""
    with np.errstate(over="ignore"):
        x = np.asarray(state, dtype=np.uint64).copy()
        x ^= x >> _SH1
        x *= _MIX1
        x ^= x >> _SH2
        x *= _MIX2
        x ^= x >> _SH3
    return x


def _name_hash(name: str) -> np.uint64:
    """FNV-1a over the UTF-8 bytes, finalised (independent of Python's salted ``hash``)."""
    with np.errstate(over="ignore"):
        value = _FNV_OFFSET
        for byte in name.encode("utf-8"):
            value = (value ^ np.uint64(byte)) * _FNV_PRIME
    return _finalise(np.array([value], dtype=np.uint64))[0]


def hash_table(block: str, coords: np.ndarray, width: int, k: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Bucket ``int64 [N, width]`` in ``[0, k)`` and sign ``float32 [N, width]`` per (token, dimension)."""
    coords = np.ascontiguousarray(coords, dtype=np.int64)
    with np.errstate(over="ignore"):
        state = np.full(coords.shape[0], np.uint64(seed), dtype=np.uint64)
        state = _finalise(state + _GOLDEN + _name_hash(block))
        columns = coords.view(np.uint64)
        for column in range(columns.shape[1]):
            state = _finalise(state + _GOLDEN + columns[:, column])
        steps = _GOLDEN * np.arange(1, int(width) + 1, dtype=np.uint64)
        mixed = _finalise(state[:, None] + steps[None, :])
    bucket = (mixed % np.uint64(int(k))).astype(np.int64)
    sign = np.where((mixed >> _TOP_BIT).astype(np.int64) == 0, np.float32(1.0), np.float32(-1.0)).astype(np.float32)
    return bucket, sign


def quantise_xyz(xyz: np.ndarray) -> np.ndarray:
    """Electrode positions in metres to whole millimetres, ``int64 [C, 3]``."""
    values = np.asarray(xyz, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all():
        raise ValueError("xyz must be finite [C, 3] metres")
    return np.rint(values * 1000.0).astype(np.int64)


def token_coordinates(block: str, xyz_q: np.ndarray, **axes: int) -> np.ndarray:
    """Reference per-view key layout, ``int64 [N, m]`` in dense flatten order (channel slowest)."""
    sizes = [int(axes[name]) for name in _AXES[block]]
    channels = xyz_q.shape[0]
    grids = np.meshgrid(np.arange(channels), *[np.arange(n) for n in sizes], indexing="ij")
    channel_index = grids[0].reshape(-1)
    columns = [xyz_q[channel_index, axis] for axis in range(3)]
    columns.extend(grid.reshape(-1).astype(np.int64) for grid in grids[1:])
    return np.ascontiguousarray(np.stack(columns, axis=1).astype(np.int64))


@dataclass
class Calibration:
    """Frozen block statistics: centre ``mu [d]`` and scale (a scalar, or ``[d]``)."""

    mu: np.ndarray
    scale: float | np.ndarray
    count: int = 0

    @property
    def width(self) -> int:
        return int(np.asarray(self.mu).shape[0])


def standardization(calibration: Calibration, standardize: str = "dimension") -> Calibration:
    """The calibration a block is read with: ``dimension`` = as fitted (the same object); ``none`` = centre 0 and
    one scalar scale sqrt(mean_j s_j**2), the RMS of the fitted per-dimension scales (floor included)."""
    if standardize == "dimension":
        return calibration
    if standardize != "none":
        raise ValueError(f"standardize must be one of {STANDARDIZE}, not {standardize!r}")
    scale = np.asarray(calibration.scale, dtype=np.float64)
    return Calibration(mu=np.zeros(calibration.width), scale=float(np.sqrt(np.mean(np.square(scale)))),
                       count=calibration.count)


def project_tokens(states: np.ndarray, coords: np.ndarray, available, *, seed: int, block: str, k: int,
                   calibration: Calibration) -> np.ndarray:
    """Count sketch of token states ``[S, N, d]`` (float64 arithmetic) -> ``float32 [S, k]``.

    ``available`` is None (all tokens), ``[N]`` or ``[S, N]`` bool. A row without an available
    token gives zeros. Equal to the per-row sketch bitwise: one bincount over a chunk of rows
    adds each bucket's terms in the same order as one bincount per row.
    """
    states = np.asarray(states)
    samples, tokens, width = states.shape
    if tokens == 0:
        return np.zeros((samples, k), dtype=np.float32)
    bucket, sign = hash_table(block, coords, width, k, seed)
    mask = np.ones((1, tokens), dtype=bool) if available is None else np.asarray(available, dtype=bool)
    mask = mask.reshape(1, tokens) if mask.shape == (tokens,) else mask
    if mask.shape not in ((1, tokens), (samples, tokens)):
        raise ValueError("available must be [N] or [S, N]")
    counts = mask.sum(1).astype(np.int64)
    shared = mask.shape[0] == 1
    mu = np.asarray(calibration.mu, dtype=np.float64)
    scale = calibration.scale if np.ndim(calibration.scale) == 0 else np.asarray(calibration.scale, dtype=np.float64)
    out = np.zeros((samples, k), dtype=np.float64)
    chunk = max(1, min(samples, CHUNK_VALUES // max(1, tokens * width)))
    index = (np.arange(chunk, dtype=np.int64)[:, None] * k + bucket.reshape(1, -1)).reshape(-1)
    for start in range(0, samples, chunk):
        stop = min(start + chunk, samples)
        rows = stop - start
        values = np.array(states[start:stop], dtype=np.float64)
        values -= mu
        values /= scale
        row_mask = mask if shared else mask[start:stop]
        if not row_mask.all():
            values[~np.broadcast_to(row_mask, (rows, tokens))] = 0.0
        values *= sign
        total = np.bincount(index[:values.size], weights=values.reshape(-1), minlength=rows * k).reshape(rows, k)
        if shared:
            if counts[0] > 0:
                out[start:stop] = total / np.sqrt(float(counts[0]))
        else:
            count = counts[start:stop]
            keep = count > 0
            out[start:stop][keep] = total[keep] / np.sqrt(count[keep].astype(np.float64))[:, None]
    return out.astype(np.float32)


def project_tokens_torch(states: torch.Tensor, coords: np.ndarray, available: torch.Tensor | None, *, seed: int,
                         block: str, k: int, calibration: Calibration, tables: dict | None = None) -> torch.Tensor:
    """``project_tokens`` as a float32 ``[S, k]`` tensor on the device of ``states [S, N, d]``, differentiable in them.

    The same float64 steps: centre, scale, zero unavailable tokens, sign, sum per bucket, divide by
    sqrt(available tokens). A CPU scatter adds each bucket's terms in the order ``project_tokens`` does; a CUDA
    scatter adds them in no fixed order, which the float64 sum hides up to the last float64 place. ``tables``
    caches the hash table of each (block, keys, d, k, seed, device).
    """
    samples, tokens, width = states.shape
    if tokens == 0:
        return states.new_zeros((samples, k), dtype=torch.float32)
    key = (block, int(k), int(width), int(seed), str(states.device), coords.shape, coords.tobytes())
    if tables is not None and key in tables:
        bucket, sign = tables[key]
    else:
        bucket, sign = hash_table(block, coords, width, k, seed)
        bucket = torch.from_numpy(bucket).to(states.device).reshape(1, -1)
        sign = torch.from_numpy(sign).to(states.device, torch.float64)
        if tables is not None:
            tables[key] = bucket, sign
    mask = (torch.ones(1, tokens, dtype=torch.bool, device=states.device) if available is None
            else available.to(states.device, torch.bool).reshape(-1, tokens))
    if mask.shape[0] not in (1, samples):
        raise ValueError("available must be [N] or [S, N]")
    mu = torch.as_tensor(np.asarray(calibration.mu, dtype=np.float64), device=states.device)
    scale = (float(calibration.scale) if np.ndim(calibration.scale) == 0
             else torch.as_tensor(np.asarray(calibration.scale, dtype=np.float64), device=states.device))
    values = ((states.double() - mu) / scale).masked_fill(~mask[..., None], 0.0) * sign
    total = torch.zeros((samples, k), dtype=torch.float64, device=states.device).scatter_add(
        1, bucket.expand(samples, -1), values.reshape(samples, -1))
    counts = mask.sum(1, dtype=torch.float64)[:, None]
    return torch.where(counts > 0, total / counts.clamp_min(1.0).sqrt(), torch.zeros_like(total)).float()


# ----------------------------------------------------------------------------- token blocks of a view

def namespace(view: str, block: str, arm: str = "encoder") -> str:
    """Hash namespace of one block: ``waveform_macro``, ``dynamics`` (a view's only block ``dense``), ``operator_*``."""
    name = view if block == "dense" else f"{view}_{block}"
    return name if arm == "encoder" else f"operator_{name}"


def _numpy(value) -> np.ndarray:
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)


def token_keys(view: str, block) -> np.ndarray:
    """``int64 [N, m]`` keys: quantised ``xyz`` (if any) then ``index``.

    A Frequency window of one atom drops the constant atom column, the single-atom layout.
    """
    index = _numpy(block.index).astype(np.int64)
    if view == "frequency" and index.shape[1] == 2 and not index[:, 1].any():
        index = index[:, :1]
    if block.xyz is None:
        return np.ascontiguousarray(index)
    return np.ascontiguousarray(np.concatenate((quantise_xyz(_numpy(block.xyz)), index), axis=1))


def sketch(view: str, tokens: Mapping, widths: Mapping[str, int], calibration: Mapping[str, Calibration], *,
           seed: int, arm: str = "encoder") -> tuple[np.ndarray, dict[str, int]]:
    """``float32 [B, sum(widths)]`` from the token blocks of one export, and the rows without a valid token per block.

    ``widths`` maps block name -> columns (its keys must be the export's blocks);
    ``calibration`` maps block name -> its ``Calibration``.
    """
    if set(widths) != set(tokens):
        raise ValueError(f"{view}: sketch widths {sorted(widths)} do not name the blocks {sorted(tokens)}")
    parts, empty = [], {}
    for name, width in widths.items():
        block = tokens[name]
        valid = _numpy(block.valid).astype(bool)
        parts.append(project_tokens(_numpy(block.states), token_keys(view, block), valid, seed=seed,
                                    block=namespace(view, name, arm), k=int(width), calibration=calibration[name]))
        empty[name] = int((~valid.any(1)).sum())
    return np.concatenate(parts, axis=1), empty


# ----------------------------------------------------------------------------- calibration

class CalibrationFit:
    """Per-block running float64 moments of the valid token states."""

    def __init__(self) -> None:
        self.total: dict[str, np.ndarray] = {}
        self.square: dict[str, np.ndarray] = {}
        self.count: dict[str, int] = {}

    def update(self, name: str, states, valid) -> None:
        states, valid = _numpy(states), _numpy(valid).astype(bool)
        selected = states[valid].astype(np.float64)
        if not np.isfinite(selected).all():
            raise ValueError(f"{name}: non-finite token states")
        if name not in self.total:
            self.total[name] = np.zeros(states.shape[-1])
            self.square[name] = np.zeros(states.shape[-1])
            self.count[name] = 0
        self.total[name] += selected.sum(0)
        self.square[name] += np.square(selected).sum(0)
        self.count[name] += int(selected.shape[0])

    def finish(self) -> dict[str, Calibration]:
        """Mean and per-dimension standard deviation, floored at ``RELATIVE_SCALE_FLOOR`` x the block RMS scale."""
        out = {}
        for name, total in self.total.items():
            count = self.count[name]
            if count < 2:
                raise ValueError(f"{name}: calibration needs at least two valid tokens")
            mu = total / count
            variance = np.maximum(self.square[name] / count - np.square(mu), 0.0)
            floor = RELATIVE_SCALE_FLOOR * max(float(np.sqrt(variance.mean())), 1e-12)
            out[name] = Calibration(mu=mu, scale=np.maximum(np.sqrt(variance), floor), count=count)
        return out


def save_calibration(path: str | Path, calibrations: Mapping[str, Mapping[str, Calibration]], meta: dict) -> Path:
    """``{arm: {key: Calibration}}`` -> one npz (``<arm>/<key>/{mu,scale,count}`` and a JSON ``meta``)."""
    arrays = {"meta": np.asarray(json.dumps(meta))}
    for arm, blocks in calibrations.items():
        for key, value in blocks.items():
            arrays[f"{arm}/{key}/mu"] = np.asarray(value.mu, dtype=np.float64)
            arrays[f"{arm}/{key}/scale"] = np.asarray(value.scale, dtype=np.float64)
            arrays[f"{arm}/{key}/count"] = np.asarray(value.count, dtype=np.int64)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    return path


def load_calibration(path: str | Path) -> tuple[dict[str, dict[str, Calibration]], dict]:
    """Inverse of ``save_calibration``: ``({arm: {key: Calibration}}, meta)``."""
    out: dict[str, dict[str, Calibration]] = {}
    with np.load(Path(path), allow_pickle=False) as source:
        meta = json.loads(str(source["meta"]))
        for name in source.files:
            if not name.endswith("/mu"):
                continue
            arm, key, _ = name.split("/")
            out.setdefault(arm, {})[key] = Calibration(mu=source[name], scale=source[f"{arm}/{key}/scale"],
                                                       count=int(source[f"{arm}/{key}/count"]))
    return out, meta
