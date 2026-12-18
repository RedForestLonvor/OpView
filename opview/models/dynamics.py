"""Dynamics view: causal lag-scale tokenizer and fine/coarse causal trunk predicting future change.

Objective (future-change prediction with retention): from 16-sample tokens of the current level
and eight past differences, predict ``x[t + h] - x[t]`` (h = 16, 32, 64 samples, µV/10,
divided by a training-fitted per-horizon scale) with smooth-L1, plus causal band-power
retention (2 s trailing window, weight 0.2) and the slot auxiliary.
"""
from __future__ import annotations

from typing import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from ..operators.amplitude import amplitude_coordinates
from ..operators.lags import LAGS, causal_difference_coordinates
from ..operators.spectral import causal_log_band_power
from .blocks import LayerScale, RMSNorm, SwiGLU
from .retention import RETENTION_WEIGHT, bandpower_retention_terms
from .slots import ContinuousNativeSlots, add_slot_loss, flatten_states, state_coordinates
from .trunk import CoordinateTimeTrunk, masked_average

RATE_HZ = 256.0
PATCH_SAMPLES = 16
HORIZONS = (16, 32, 64)
COARSE_TOKENS = 4
RETENTION_WINDOW_SAMPLES = 512
FIELDS = 1 + len(LAGS)


def future_change(waveform_uv: torch.Tensor, field_valid: torch.Tensor, nodes: int
                  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Unscaled targets ``x[t + h] - x[t]`` (µV/10) at token ends, ``[B, C, N, H]``, and where they are scored."""
    scaled = amplitude_coordinates(waveform_uv)
    batch, channels, time = scaled.shape
    endpoints = (torch.arange(nodes, device=scaled.device) + 1) * PATCH_SAMPLES - 1
    future = endpoints[:, None] + torch.tensor(HORIZONS, device=scaled.device, dtype=torch.long)[None, :]
    values = scaled[..., future.clamp_max(time - 1).reshape(-1)].reshape(batch, channels, nodes, len(HORIZONS))
    target = values - scaled[..., endpoints].unsqueeze(-1)
    # A token is scored only if its endpoint has every lag and the future sample exists.
    valid = (future < time) & field_valid[:, endpoints].all(dim=0)[:, None]
    return target, valid.view(1, 1, nodes, len(HORIZONS)).expand(batch, channels, -1, -1)


class LagScaleTokenizer(nn.Module):
    """Nine 16-sample lag fields -> attention over fields -> one token.

    Missing lag samples (sequence prefix) are zeroed and flagged through
    ``availability_projection``.
    """

    def __init__(self, patch: int = PATCH_SAMPLES, dim: int = 192, lag_dim: int = 48) -> None:
        super().__init__()
        self.patch = patch
        self.value = nn.Linear(patch, lag_dim)
        self.lag_embedding = nn.Sequential(nn.Linear(2, lag_dim), nn.SiLU(), nn.Linear(lag_dim, lag_dim))
        seconds = torch.tensor((0, *LAGS), dtype=torch.float32) / 256
        self.register_buffer("lag_coordinates",
                             torch.stack((torch.log1p(seconds * 256) / 8, (seconds == 0).float()), -1))
        self.norm = RMSNorm(lag_dim)
        self.qkv = nn.Linear(lag_dim, 3 * lag_dim, bias=False)
        self.qnorm, self.knorm = RMSNorm(lag_dim // 4), RMSNorm(lag_dim // 4)
        self.mix = nn.Linear(lag_dim, lag_dim)
        self.ffn = SwiGLU(lag_dim)
        self.out = nn.Linear(FIELDS * lag_dim, dim)
        self.availability_projection = nn.Linear(patch, lag_dim, bias=False)

    def forward(self, flattened: torch.Tensor, availability: torch.Tensor) -> torch.Tensor:
        """``flattened [B, C, N, 9·16]``, ``availability`` bool broadcastable to ``[B, C, N, 9, 16]``."""
        shape = flattened.shape[:-1]
        fields = flattened.reshape(*shape, FIELDS, self.patch)
        available = torch.broadcast_to(availability.to(fields.device), fields.shape)
        fields = torch.where(available, fields, torch.zeros_like(fields))
        h = self.value(fields) + self.lag_embedding(self.lag_coordinates).to(flattened)
        h = h + self.availability_projection((~available).to(fields.dtype))
        z = self.norm(h)
        q, k, v = self.qkv(z).reshape(-1, FIELDS, 3, 4, 12).unbind(2)
        q, k, v = self.qnorm(q).transpose(1, 2), self.knorm(k).transpose(1, 2), v.transpose(1, 2)
        # float32 attention with autocast off (head_dim 12 lacks a fused bf16 kernel on some GPUs).
        with torch.autocast(device_type=q.device.type, enabled=False):
            update = F.scaled_dot_product_attention(q.float(), k.float(), v.float()
                                                    ).to(h.dtype).transpose(1, 2).reshape_as(h)
        h = h + self.mix(update)
        h = h + .1 * self.ffn(self.norm(h))
        return self.out(h.flatten(-2))


class CausalHierarchicalTrunk(nn.Module):
    """Causal depthwise conv, a fine causal trunk, and a coarse trunk over completed 4-token blocks."""

    def __init__(self, dim: int, heads: int, depth: int, max_drop_path: float) -> None:
        super().__init__()
        self.fine = CoordinateTimeTrunk(dim, heads, max(1, depth // 2), max_drop_path, causal=True)
        self.coarse = CoordinateTimeTrunk(dim, heads, max(1, depth - depth // 2), max_drop_path, causal=True)
        self.local_norm = RMSNorm(dim)
        self.local = nn.Conv1d(dim, dim, 5, groups=dim)
        self.local_scale = LayerScale(dim, 1e-2)
        self.context = nn.Linear(dim, dim, bias=False)
        self.context_scale = LayerScale(dim, .1)
        self.norm = RMSNorm(dim)

    def forward(self, tokens: torch.Tensor, xyz: torch.Tensor | None, seconds: torch.Tensor) -> torch.Tensor:
        b, c, n, d = tokens.shape
        x = self.local_norm(tokens).reshape(b * c, n, d).transpose(1, 2)
        local = self.local(F.pad(x, (4, 0))).transpose(1, 2).reshape_as(tokens)
        fine = self.fine(tokens + self.local_scale(local), xyz, seconds)
        groups = n // COARSE_TOKENS
        if groups:
            states = fine[:, :, :groups * COARSE_TOKENS].reshape(b, c, groups, COARSE_TOKENS, d).mean(-2)
            ends = seconds[COARSE_TOKENS - 1:groups * COARSE_TOKENS:COARSE_TOKENS]
            states = self.coarse(states, xyz, ends)
            # Token t reads only coarse blocks completed at or before t.
            indices = (torch.arange(n, device=tokens.device) + 1) // COARSE_TOKENS - 1
            context = states[:, :, indices.clamp_min(0)] * (indices >= 0)[None, None, :, None]
            fine = fine + self.context_scale(self.context(context))
        return self.norm(fine)


class DynamicsModel(nn.Module):
    """Dynamics encoder and its objective (with the slot auxiliary in training).

    Config: ``dim``, ``heads``, ``depth``, ``max_drop_path``.
    """

    view = "dynamics"

    def __init__(self, dim: int = 192, heads: int = 8, depth: int = 8, max_drop_path: float = 0.1) -> None:
        super().__init__()
        self.input_projection = LagScaleTokenizer(PATCH_SAMPLES, dim)
        self.trunk = CausalHierarchicalTrunk(dim, heads, depth, max_drop_path)
        self.head = nn.Linear(dim, len(HORIZONS))
        self.register_buffer("target_scale", torch.ones(len(HORIZONS)))
        self.bandpower_head = nn.Linear(dim, 5)
        self.latent_interface = ContinuousNativeSlots(dim)
        self.corpus_target_scales: dict[int, str] = {}

    def install_statistics(self, statistics: Mapping) -> None:
        """Pooled per-horizon future-change scale, plus one non-persistent buffer per training corpus.

        Every buffer is a copy: writing to it leaves the caller's ``statistics`` as they were.
        """
        self.target_scale.copy_(torch.as_tensor(statistics["scale"], dtype=torch.float32))
        for row in statistics.get("per_corpus", []):
            number = int(row["corpus_number"])
            name = f"target_scale_c{number}"
            scale = torch.as_tensor(row["scale"], dtype=torch.float32).to(self.target_scale.device, copy=True)
            self.register_buffer(name, scale, persistent=False)
            self.corpus_target_scales[number] = name

    def _scale(self, corpus_index: int | None) -> torch.Tensor:
        if corpus_index is None:
            return self.target_scale
        return getattr(self, self.corpus_target_scales[int(corpus_index)])

    def _hidden(self, waveform_uv: torch.Tensor, xyz: torch.Tensor | None):
        fields, field_valid = causal_difference_coordinates(waveform_uv, LAGS)
        batch, channels, features, time = fields.shape
        nodes = time // PATCH_SAMPLES
        flattened = fields[..., : nodes * PATCH_SAMPLES].reshape(batch, channels, features, nodes, PATCH_SAMPLES)
        flattened = flattened.permute(0, 1, 3, 2, 4).flatten(-2)
        availability = field_valid[:, : nodes * PATCH_SAMPLES].reshape(FIELDS, nodes, PATCH_SAMPLES).permute(1, 0, 2)
        tokens = self.input_projection(flattened, availability)
        seconds = (torch.arange(nodes, device=waveform_uv.device, dtype=torch.float32) + 1.0) \
            * (PATCH_SAMPLES / RATE_HZ)
        return self.trunk(tokens, xyz, seconds), field_valid, nodes

    def forward(self, waveform_uv: torch.Tensor, xyz: torch.Tensor | None, *,
                corpus_index: int | None = None) -> dict:
        """Training forward on ``[B, C, T]`` µV, T at least 512 (one 2-s retention window).

        Samples after the last complete 16-sample token serve only as future targets.
        """
        hidden, field_valid, nodes = self._hidden(waveform_uv, xyz)
        if nodes < 2:
            raise ValueError("dynamics input is shorter than two tokens")
        batch, channels, _ = waveform_uv.shape
        raw_target, valid = future_change(waveform_uv, field_valid, nodes)
        target = raw_target / self._scale(corpus_index).to(raw_target)
        power, window_valid = causal_log_band_power(waveform_uv, patch_samples=PATCH_SAMPLES,
                                                    window_samples=RETENTION_WINDOW_SAMPLES)
        output = dict(prediction=self.head(hidden), target=target, valid=valid, hidden=hidden,
                      bandpower_prediction=self.bandpower_head(hidden), bandpower_target=power,
                      bandpower_valid=window_valid.view(1, 1, nodes).expand(batch, channels, nodes))
        if self.training:
            seconds = (torch.arange(nodes, device=hidden.device) + 1) * PATCH_SAMPLES / RATE_HZ
            coords = state_coordinates(hidden.shape[1:-1], hidden.device, seconds=seconds,
                                       support_seconds=PATCH_SAMPLES / RATE_HZ, xyz=xyz)
            _, output["slot_loss"] = self.latent_interface(*flatten_states(hidden, coords))
        return output

    def loss(self, output: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Smooth-L1 future change against the zero-change predictor, retention, slot auxiliary."""
        prediction, target, valid = output["prediction"].float(), output["target"].float(), output["valid"]
        if not bool(valid.any()):
            raise ValueError("no valid future target remains")
        trained = masked_average(F.smooth_l1_loss(prediction, target, reduction="none"), valid)
        trivial = masked_average(F.smooth_l1_loss(torch.zeros_like(target), target, reduction="none"), valid)
        terms = dict(loss=trained, trivial_loss=trivial.detach(), future_change_loss=trained.detach())
        if not bool(output["bandpower_valid"].any()):
            raise ValueError("no valid band-power retention target remains")
        weight = torch.tensor(RETENTION_WEIGHT, device=prediction.device, dtype=torch.float32)
        terms.update(bandpower_retention_terms(terms, prediction=output["bandpower_prediction"],
                                               target=output["bandpower_target"], valid=output["bandpower_valid"],
                                               weight=weight))
        return add_slot_loss(terms, output.get("slot_loss"))

    def encode(self, waveform_uv: torch.Tensor, xyz: torch.Tensor | None) -> dict[str, torch.Tensor]:
        """Causal export: ``dense [B, C, T/16, 192]`` and ``lag_complete [T/16]``."""
        time = waveform_uv.shape[-1]
        if time <= max(LAGS) or time % PATCH_SAMPLES:
            raise ValueError("dynamics export needs T > 128 and complete 16-sample tokens")
        hidden, field_valid, nodes = self._hidden(waveform_uv, xyz)
        valid = torch.ones(hidden.shape[:-1], dtype=torch.bool, device=hidden.device)
        endpoints = (torch.arange(nodes, device=hidden.device) + 1) * PATCH_SAMPLES - 1
        return dict(dense=hidden, dense_valid=valid, availability=valid.flatten(1).any(-1),
                    lag_complete=field_valid[:, endpoints].all(0))
