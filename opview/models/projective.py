"""Projective view: autoencoder of 16-sample scalp-state tokens.

Objective (full-input / masked spatial-topographic autoencoder with band-power retention):
inputs are the operator's projector vectors and log chart RMS, standardised with pooled
training statistics; no electrode coordinate enters the encoder. Every valid token of a
row with at least two valid tokens is visible and scored: 0.9·projector + 0.1·log-RMS
error of the residual from the row mean, plus 1.0·topography retention, plus band-power
retention against a fixed training reference, plus the slot auxiliary (``slots.py``).

Masked variant (config ``mask = "point_span2"``, ``point_span_mask``): a quarter (or the config's
``mask_fraction``) of each row's valid tokens is hidden, half as single 62.5 ms tokens and half as
125 ms pairs, each flanked by visible tokens. A hidden token enters as ``mask_token``; the
row-mean context and the residual target use the visible tokens only, and the quadratic
tokenizer reads zeros for hidden tokens. The projector and log-RMS terms become the hidden error
plus 0.25 times the visible error; topography, retention and slots are unchanged. Inferring the
scalp topography of a moment from the states before and after it is meant to teach the temporal
dynamics of microstates: how long a state lasts and how it changes into the next.
"""
from __future__ import annotations

import math
from typing import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from ..operators.scalp_harmonics import (HARMONIC_DIMENSION, TOKEN_SAMPLES, ScalpChart, ScalpStateTokens,
                                         resolve_chart, scalp_state_tokens)
from ..operators.spectral import channel_mean_log_band_power
from .blocks import RMSNorm, RotaryTime, SwiGLU, drop_path
from .retention import RETENTION_WEIGHT, bandpower_retention_terms
from .slots import ContinuousNativeSlots, add_slot_loss, flatten_states, slot_loss, state_coordinates
from .trunk import masked_average, selected_mean

PROJECTOR_LOSS_WEIGHT = 0.9
LOG_RMS_LOSS_WEIGHT = 0.1
TOPOGRAPHY_RETENTION_WEIGHT = 1.0
RETENTION_WINDOW_SAMPLES = 512
COARSE_FACTOR = 4
QUADRATIC_PROBES = 32
MINIMUM_VALID_TOKENS = 2
RATE_HZ = 256.0
MASK_FRACTION = 0.25
VISIBLE_LOSS_WEIGHT = 0.25


def objective_validity(physical_valid: torch.Tensor) -> torch.Tensor:
    """Valid tokens of rows that hold at least two valid tokens."""
    valid = physical_valid.bool()
    return valid & (valid.sum(-1) >= MINIMUM_VALID_TOKENS)[:, None]


def point_span_mask(valid: torch.Tensor, generator: torch.Generator, fraction: float = MASK_FRACTION) -> torch.Tensor:
    """Hidden tokens ``bool [B, N]`` of rows with objective validity ``valid [B, N]``.

    A row with V valid tokens hides ``h = round(fraction · V)`` of them: ``h // 4`` runs of two
    tokens (125 ms) and the other ``h - 2·(h // 4)`` as single tokens. Every run has a valid
    visible token on both sides, so runs never touch and none is longer than two. Runs are placed
    greedily in random order (pairs first, then single tokens, which also take over any pair that
    found no room); a row too fragmented by invalid tokens may end short, which the step reports.
    A row of valid tokens reaches every count up to ``fraction`` 0.4; above, random placement
    jams (at most 4/7 fits, packed) and rows end short, by up to 2 of 16 tokens or 7 of 512 at 0.5.
    Draws: ``2·B·N`` uniforms from ``generator`` on its device, at any fraction; the placement runs on the CPU.
    """
    batch, tokens = valid.shape
    priority = torch.rand(batch, 2, tokens, generator=generator, device=generator.device).argsort(-1).cpu()
    flags = valid.bool().cpu()
    mask = torch.zeros(batch, tokens, dtype=torch.bool)
    for b in range(batch):
        ok = flags[b].tolist()
        count = int(math.floor(fraction * sum(ok) + 0.5))
        hidden, kept = [False] * tokens, [False] * tokens  # kept: a visible flank of a placed run
        placed = 0
        for width, quota in ((2, count // 4), (1, None)):
            quota = count - placed if quota is None else quota
            done = 0
            for start in priority[b, width - 1].tolist():
                if done == quota:
                    break
                left, right = start - 1, start + width
                if left < 0 or right >= tokens or not all(ok[left:right + 1]):
                    continue
                if any(hidden[left:right + 1]) or any(kept[start:right]):
                    continue
                hidden[start:right] = [True] * width
                kept[left] = kept[right] = True
                done += 1
            placed += done * width
        mask[b] = torch.tensor(hidden)
    return mask.to(valid.device)


def symmetric_from_isometric(vector: torch.Tensor) -> torch.Tensor:
    """Invert the isometric 120-vector to symmetric ``[..., 15, 15]`` matrices."""
    row, col = torch.triu_indices(HARMONIC_DIMENSION, HARMONIC_DIMENSION, device=vector.device)
    factors = vector.new_ones(row.numel())
    factors[row != col] = math.sqrt(2.0)
    values = vector / factors
    matrix = vector.new_zeros((*vector.shape[:-1], HARMONIC_DIMENSION, HARMONIC_DIMENSION))
    matrix[..., row, col] = values
    matrix[..., col, row] = values
    return matrix


class ProjectiveQuadraticTokenizer(nn.Module):
    """32 learned unit probes θ read θᵀQθ from each token's projector Q, then an MLP."""

    def __init__(self, dim: int, probes: int = QUADRATIC_PROBES) -> None:
        super().__init__()
        self.directions = nn.Parameter(torch.randn(probes, HARMONIC_DIMENSION))
        self.mixer = nn.Sequential(nn.Linear(probes, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, projector_vector: torch.Tensor) -> torch.Tensor:
        matrix = symmetric_from_isometric(projector_vector)
        unit = F.normalize(self.directions, dim=-1, eps=1e-12).to(matrix)
        responses = torch.einsum("pi,...ij,pj->...p", unit, matrix, unit)
        return self.mixer(responses.to(self.mixer[0].weight.dtype))


class ProjectiveLocalGlobalBlock(nn.Module):
    """Depthwise local convolution, then attention over 4-token summaries, then SwiGLU.

    Invalid tokens contribute to neither local values nor summaries and are zeroed on output.
    """

    def __init__(self, dim: int, heads: int, drop_path_rate: float = 0.0, rate_hz: float = 256.0) -> None:
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.seconds_per_token = TOKEN_SAMPLES / rate_hz
        self.drop_path_rate = drop_path_rate
        self.local_norm = RMSNorm(dim)
        self.local = nn.Conv1d(dim, dim, 5, padding=2, groups=dim)
        self.attention_norm = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm, self.k_norm = RMSNorm(self.head_dim), RMSNorm(self.head_dim)
        self.rotary = RotaryTime(self.head_dim)
        self.projection = nn.Linear(dim, dim, bias=False)
        self.mlp_norm, self.mlp = RMSNorm(dim), SwiGLU(dim)

    def _coarse(self, x: torch.Tensor, valid: torch.Tensor):
        b, n, d = x.shape
        groups = (n + COARSE_FACTOR - 1) // COARSE_FACTOR
        padding = groups * COARSE_FACTOR - n
        clean = torch.where(valid[..., None], x, torch.zeros_like(x))
        clean = F.pad(clean, (0, 0, 0, padding)).reshape(b, groups, COARSE_FACTOR, d)
        count = F.pad(valid, (0, padding)).reshape(b, groups, COARSE_FACTOR).sum(-1)
        coarse = clean.sum(-2) / count.clamp_min(1)[..., None].to(x)
        # A trailing partial group is centred on its actual support.
        start = torch.arange(groups, device=x.device, dtype=torch.float32) * COARSE_FACTOR
        width = (n - start).clamp(max=COARSE_FACTOR)
        return coarse, count > 0, (start + width / 2) * self.seconds_per_token

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        local_input = torch.where(valid[..., None], self.local_norm(x), torch.zeros_like(x))
        local = F.silu(self.local(local_input.transpose(1, 2)).transpose(1, 2))
        x = x + drop_path(local, self.drop_path_rate, self.training)
        coarse, coarse_valid, seconds = self._coarse(self.attention_norm(x), valid)
        b, n, d = coarse.shape
        q, k, v = self.qkv(coarse).reshape(b, n, 3, self.heads, self.head_dim).unbind(2)
        q = self.rotary(self.q_norm(q).transpose(1, 2), seconds)
        k = self.rotary(self.k_norm(k).transpose(1, 2), seconds)
        attended = F.scaled_dot_product_attention(q, k, v.transpose(1, 2), attn_mask=coarse_valid[:, None, None, :])
        attended = attended.transpose(1, 2).reshape(b, n, d)
        attended = torch.where(coarse_valid[..., None], attended, torch.zeros_like(attended))
        context = self.projection(attended).repeat_interleave(COARSE_FACTOR, dim=1)[:, :x.shape[1]]
        x = x + drop_path(context, self.drop_path_rate, self.training)
        x = x + drop_path(self.mlp(self.mlp_norm(x)), self.drop_path_rate, self.training)
        return torch.where(valid[..., None], x, torch.zeros_like(x))


@torch.no_grad()
def _token_mask_terms(prediction, residual, valid, hidden) -> dict[str, torch.Tensor]:
    """Hidden fraction; hidden 0.9 projector + 0.1 log-RMS error over the row-mean predictor (zero
    residual) and over the mean of the two flanking visible tokens."""
    visible = (valid & ~hidden)[..., None].to(residual.dtype)

    def shifted(x, offset):  # x[:, n + offset], zero beyond the row
        return F.pad(x, (0, 0, 2, 2))[:, 2 + offset:2 + offset + x.shape[1]]

    flanks = []
    for near, far in ((-1, -2), (1, 2)):  # the nearest visible token on each side (runs are at most two)
        flanks.append(torch.where(shifted(visible, near) > 0, shifted(residual, near), shifted(residual, far)))
    interpolation = 0.5 * (flanks[0] + flanks[1])

    def hidden_error(estimate):
        return (PROJECTOR_LOSS_WEIGHT * selected_mean((estimate[..., :120] - residual[..., :120]).square().mean(-1),
                                                       hidden)
                + LOG_RMS_LOSS_WEIGHT * selected_mean((estimate[..., 120] - residual[..., 120]).square(), hidden))

    model = hidden_error(prediction)
    return dict(mask_fraction=hidden.sum() / valid.sum().clamp_min(1),
                mask_ratio_trivial=model / hidden_error(torch.zeros_like(residual)).clamp_min(1e-12),
                mask_ratio_interpolation=model / hidden_error(interpolation).clamp_min(1e-12))


class ProjectiveModel(nn.Module):
    """Projective encoder and its autoencoder objective.

    Config: ``dim``, ``heads``, ``depth``, ``max_drop_path``.
    """

    view = "projective"
    target_dimensions = 121

    def __init__(self, dim: int = 192, heads: int = 8, depth: int = 8, max_drop_path: float = 0.1) -> None:
        super().__init__()
        self.input_projection = nn.Linear(self.target_dimensions, dim)
        # State of tokens without a valid operator measurement.
        self.mask_token = nn.Parameter(torch.zeros(dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        rates = torch.linspace(0, max_drop_path, depth).tolist()
        self.blocks = nn.ModuleList(ProjectiveLocalGlobalBlock(dim, heads, rate) for rate in rates)
        self.norm = RMSNorm(dim)
        self.output_projection = nn.Linear(dim, self.target_dimensions)
        self.topography_head = nn.Linear(dim, 120)
        self.context_projection = nn.Linear(self.target_dimensions, dim)
        self.register_buffer("projector_mean", torch.zeros(120))
        self.register_buffer("projector_scale", torch.tensor(1.0))
        self.register_buffer("log_rms_mean", torch.tensor(0.0))
        self.register_buffer("log_rms_scale", torch.tensor(1.0))
        self.matrix_tokenizer = ProjectiveQuadraticTokenizer(dim)
        self.bandpower_head = nn.Linear(dim, 5)
        self.register_buffer("retention_reference_mean", torch.zeros(5))
        self.register_buffer("retention_reference_risk", torch.tensor(1.0))
        self.latent_interface = ContinuousNativeSlots(dim)
        self._charts: dict[bytes, ScalpChart] = {}

    def install_statistics(self, statistics: Mapping) -> None:
        """Install the pooled standardisation and the fixed band-power retention reference."""
        self.projector_mean.copy_(torch.as_tensor(statistics["projector_mean"], dtype=torch.float32))
        self.projector_scale.fill_(float(statistics["projector_global_scale"]))
        self.log_rms_mean.fill_(float(statistics["log_rms_mean"]))
        self.log_rms_scale.fill_(float(statistics["log_rms_scale"]))
        reference = statistics["bandpower_reference"]
        self.retention_reference_mean.copy_(torch.as_tensor(reference["mean"], dtype=torch.float32))
        self.retention_reference_risk.fill_(float(reference["huber_risk"]))

    def targets(self, waveform_uv: torch.Tensor, xyz: torch.Tensor) -> ScalpStateTokens:
        """Operator tokens of a µV window; the chart is cached per montage."""
        key = xyz.detach().to("cpu", torch.float32).numpy().tobytes()
        chart = self._charts.get(key)
        if chart is None:
            chart = self._charts[key] = resolve_chart(xyz)
        return scalp_state_tokens(waveform_uv, xyz, chart)

    def _encode(self, projector_vector, log_chart_rms, valid, hidden_tokens=None):
        target = torch.cat((
            (projector_vector - self.projector_mean.to(projector_vector)) / self.projector_scale.to(projector_vector),
            ((log_chart_rms - self.log_rms_mean.to(log_chart_rms)) / self.log_rms_scale.to(log_chart_rms))[..., None],
        ), dim=-1).to(self.input_projection.weight.dtype)
        # Every input branch reads visible tokens only: hidden ones are zeroed before the linear
        # projection and the quadratic tokenizer, become ``mask_token`` and leave the row mean;
        # the blocks still treat them as valid tokens.
        visible = valid if hidden_tokens is None else valid & ~hidden_tokens
        safe_target = torch.where(visible[..., None], target, torch.zeros_like(target))
        safe_raw = torch.where(visible[..., None], projector_vector, torch.zeros_like(projector_vector))
        tokens = self.input_projection(safe_target) + self.matrix_tokenizer(safe_raw)
        tokens = torch.where(visible[..., None], tokens, self.mask_token.to(tokens))
        row_mean = safe_target.sum(1, keepdim=True) / visible.sum(1, keepdim=True)[..., None].clamp_min(1).to(target)
        hidden = tokens + self.context_projection(row_mean)
        for block in self.blocks:
            hidden = block(hidden, valid)
        return self.norm(hidden), target, row_mean

    def forward(self, projector_vector: torch.Tensor, log_chart_rms: torch.Tensor, valid: torch.Tensor, *,
                waveform_uv: torch.Tensor, hidden_tokens: torch.Tensor | None = None) -> dict:
        """Training forward on operator tokens ``[B, N, 120]`` / ``[B, N]`` with objective validity ``[B, N]``.

        ``hidden_tokens [B, N]`` (``point_span_mask``) hides those tokens from every input branch.
        The caller skips batches without any objective validity.
        """
        valid = valid.bool()
        hidden, target, row_mean = self._encode(projector_vector, log_chart_rms, valid, hidden_tokens)
        tokens = hidden.shape[1]
        power, window_valid = channel_mean_log_band_power(waveform_uv, patch_samples=waveform_uv.shape[-1] // tokens,
                                                          window_samples=RETENTION_WINDOW_SAMPLES)
        return dict(
            prediction=self.output_projection(hidden), target=target, row_mean=row_mean, valid=valid, hidden=hidden,
            topography_prediction=self.topography_head(hidden), topography_target=target[..., :120].detach(),
            bandpower_prediction=self.bandpower_head(hidden), bandpower_target=power,
            bandpower_valid=valid & window_valid.view(1, tokens), hidden_tokens=hidden_tokens)

    def loss(self, output: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """With hidden tokens the projector and log-RMS terms (and their trivial row-mean predictor) are
        the mean over hidden tokens plus 0.25 times the mean over visible ones; ``mask_*`` terms report
        the hidden fraction and the hidden error over the visible row mean and over the mean of the two
        flanking visible tokens."""
        prediction, target, valid = output["prediction"].float(), output["target"].float(), output["valid"]
        residual = target - output["row_mean"].float()
        projector_error = (prediction[..., :120] - residual[..., :120]).square().mean(-1)
        log_rms_error = (prediction[..., 120] - residual[..., 120]).square()
        mask_terms = {}
        if output.get("hidden_tokens") is None:
            projector_loss = masked_average(projector_error, valid)
            log_rms_loss = masked_average(log_rms_error, valid)
            trivial_projector = masked_average(residual[..., :120].square().mean(-1), valid)
            trivial_log_rms = masked_average(residual[..., 120].square(), valid)
        else:
            hidden = valid & output["hidden_tokens"]
            visible = valid & ~hidden

            def split(value):  # hidden mean + 0.25 visible mean
                return selected_mean(value, hidden) + VISIBLE_LOSS_WEIGHT * selected_mean(value, visible)

            projector_loss, log_rms_loss = split(projector_error), split(log_rms_error)
            trivial_projector = split(residual[..., :120].square().mean(-1))
            trivial_log_rms = split(residual[..., 120].square())
            mask_terms = _token_mask_terms(prediction, residual, valid, hidden)
        topography = output["topography_target"].float()
        topography_loss = masked_average((output["topography_prediction"].float() - topography).square().mean(-1),
                                         valid)
        weight = valid.unsqueeze(-1).to(topography.dtype)
        centre = (topography * weight).sum((0, 1), keepdim=True) / weight.sum((0, 1), keepdim=True).clamp_min(1e-12)
        topography_trivial = masked_average((topography - centre).square().mean(-1), valid)
        pretext = (PROJECTOR_LOSS_WEIGHT * projector_loss + LOG_RMS_LOSS_WEIGHT * log_rms_loss
                   + TOPOGRAPHY_RETENTION_WEIGHT * topography_loss)
        trivial = (PROJECTOR_LOSS_WEIGHT * trivial_projector + LOG_RMS_LOSS_WEIGHT * trivial_log_rms
                   + TOPOGRAPHY_RETENTION_WEIGHT * topography_trivial.detach())
        terms = dict(loss=pretext, trivial_loss=trivial.detach(), projector_loss=projector_loss.detach(),
                     log_rms_loss=log_rms_loss.detach(), topography_loss=topography_loss.detach(), **mask_terms)
        retention_weight = torch.tensor(RETENTION_WEIGHT, device=prediction.device, dtype=torch.float32)
        terms.update(bandpower_retention_terms(
            terms, prediction=output["bandpower_prediction"], target=output["bandpower_target"],
            valid=output["bandpower_valid"], weight=retention_weight,
            reference_mean=self.retention_reference_mean, reference_risk=self.retention_reference_risk))
        return add_slot_loss(terms, self._slot_loss(output) if self.training else None)

    def _slot_loss(self, output: Mapping[str, torch.Tensor]) -> torch.Tensor:
        hidden = output["hidden"]
        tokens = hidden.shape[1]
        seconds = (torch.arange(tokens, device=hidden.device) + .5) * TOKEN_SAMPLES / RATE_HZ
        coords = state_coordinates((tokens,), hidden.device, seconds=seconds, support_seconds=TOKEN_SAMPLES / RATE_HZ)
        return slot_loss(self.latent_interface, [flatten_states(hidden, coords, output["valid"])])

    def encode(self, waveform_uv: torch.Tensor, xyz: torch.Tensor) -> dict[str, torch.Tensor]:
        """Export on a point montage: ``dense [B, T/16, 192]`` and ``dense_valid`` (operator validity)."""
        if xyz is None:
            raise ValueError("the projective view needs point electrode coordinates")
        if waveform_uv.shape[-1] < TOKEN_SAMPLES or waveform_uv.shape[-1] % TOKEN_SAMPLES:
            raise ValueError("projective export needs complete 16-sample tokens")
        with torch.no_grad():
            tokens = self.targets(waveform_uv, xyz)
        valid = tokens.valid.bool()
        hidden, _, _ = self._encode(tokens.projector_vector, tokens.log_chart_rms, valid)
        return dict(dense=hidden, dense_valid=valid, availability=valid.flatten(1).any(-1))
