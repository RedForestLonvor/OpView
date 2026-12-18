"""Frequency view: per-channel log power on a channel × 75 one-hertz groups × time grid.

Objective (log-power autoencoder / masked log-power reconstruction, power only):
inputs are standardised ``log1p(|X|²/pair²)`` of the non-DC bins up to 75 Hz of 1, 2 or
4 s atoms; every bin is visible and the decoder reconstructs every bin. No phase
enters the model or the loss.

Masked variant (config ``mask = "channel_1hz"``, ``channel_group_mask``): a quarter (or the
config's ``mask_fraction``) of the (channel, one-hertz group) units of each window is hidden in
every atom; the loss is the hidden error plus 0.25 times the visible error. Hiding a channel's
group while most channels keep it is meant to teach the spatial distribution of each rhythm
(which sources fire at this frequency); keeping its neighbouring groups and harmonics visible is
meant to teach spectral shape and harmonic structure, the structure of SSVEP responses.
"""
from __future__ import annotations

import math
from typing import Mapping

import torch
from torch import nn

from ..operators.amplitude import amplitude_coordinates
from ..operators.spectral import rfft_patch_coordinates
from .blocks import CoordinateRelativeBias, ElectrodeCoordinateEmbedding, LayerScale, RMSNorm, TriAxialBlock

RATE_HZ = 256.0
ATOMS = (256, 512, 1024)
GROUPS = 75
SUPPORT_CYCLE = (8192, 256, 8192, 512, 8192, 1024, 8192, 8192)
MASK_FRACTION = 0.25
VISIBLE_LOSS_WEIGHT = 0.25
BASELINE_NEIGHBOURS = 4


def native_training_support(update: int, cycle=SUPPORT_CYCLE) -> int:
    """Support length (samples) requested at one-based training ``update``."""
    return int(cycle[(int(update) - 1) % len(cycle)])


def crop_native_training_support(waveform: torch.Tensor, update: int, generator: torch.Generator,
                                 cycle=SUPPORT_CYCLE) -> tuple[torch.Tensor, int]:
    """Crop each row to the update's support (the largest legal 1/2/4/32 s length that fits).

    Returns the crop and its atom (``min(support, 1024)``); row offsets come from ``generator``.
    """
    available = min(waveform.shape[-1], native_training_support(update, cycle))
    legal = [n for n in (256, 512, 1024, 8192) if n <= available]
    if not legal:
        raise ValueError("native Frequency requires at least one second")
    samples = max(legal)
    if samples < waveform.shape[-1]:
        offsets = torch.randint(waveform.shape[-1] - samples + 1, (waveform.shape[0],), generator=generator,
                                device=waveform.device)
        indices = offsets[:, None, None] + torch.arange(samples, device=waveform.device)[None, None, :]
        waveform = waveform.gather(2, indices.expand(-1, waveform.shape[1], -1))
    return waveform, min(samples, 1024)


def channel_group_mask(batch: int, channels: int, generator: torch.Generator, device=None,
                       fraction: float = MASK_FRACTION) -> torch.Tensor:
    """Hidden (channel, one-hertz group) units ``bool [B, C, 75]``, shared by every atom and bin of the group.

    Each row hides ``round(fraction · C · 75)`` units under three constraints:

    - every group keeps at least 2/3 of the channels visible (at most ``C // 3`` hidden);
    - every channel keeps at least 3 of any 5 consecutive groups visible (groups beyond 1-75 Hz
      count as visible);
    - a channel's groups g, 2g + 1 and 3g + 2 are never all hidden: they hold the f, 2f and 3f Hz
      bins of f = g + 1 Hz, the bin every atom size has.

    Groups are filled from low to high frequency. Each group's quota is the row total spread
    evenly (the remainder on random groups) plus any shortfall carried from the groups before;
    it goes to the eligible channels of highest random priority. A row may end short (at most
    ``C // 3`` per group: no unit for C < 3, at most 20 % for C = 5, 25 % for C = 4 and 8, 1/3
    at most for any C), which caps a larger ``fraction`` at about ``⌊C/3⌋ / C``; below that the
    greedy falls short by at most 1.5 % of the units (C = 3, measured). The step reports the
    hidden fraction. Draws: ``B·C·75 + B·75`` uniforms from ``generator`` on its device, at any fraction.
    """
    device = generator.device if device is None else device
    priority = torch.rand(batch, channels, GROUPS, generator=generator, device=generator.device).to(device)
    order = torch.rand(batch, GROUPS, generator=generator, device=generator.device).to(device).argsort(-1)
    base, remainder = divmod(int(math.floor(fraction * channels * GROUPS + 0.5)), GROUPS)
    quota = torch.full((batch, GROUPS), base, dtype=torch.long, device=device)
    quota.scatter_(1, order[:, :remainder], base + 1)
    hidden = torch.zeros(batch, channels, GROUPS, dtype=torch.bool, device=device)
    carried = torch.zeros(batch, dtype=torch.long, device=device)
    for group in range(GROUPS):
        eligible = hidden[:, :, max(0, group - 4):group].sum(-1) <= 1
        if group % 3 == 2:
            f = group // 3
            eligible &= ~(hidden[:, :, f] & hidden[:, :, 2 * f + 1])
        wanted = quota[:, group] + carried
        rank = priority[:, :, group].masked_fill(~eligible, -1.).argsort(-1, descending=True).argsort(-1)
        chosen = eligible & (rank < wanted.clamp(max=channels // 3)[:, None])
        hidden[:, :, group] = chosen
        carried = wanted - chosen.sum(-1)
    return hidden


@torch.no_grad()
def interpolation_baselines(power: torch.Tensor, hidden: torch.Tensor, xyz: torch.Tensor | None):
    """Two no-grad predictions of the power ``[B, C, 75, N, k]`` at hidden units ``[B, C, 75]``.

    Channel: mean over the visible ones among the 4 nearest channels (Euclidean xyz) at the same
    group and bin, or over every visible channel of the group when none of them is visible or
    ``xyz`` is None. Frequency: mean of the same channel's visible groups at ±1 Hz (the same bin
    one group up or down), ±2 Hz when neither is visible (only possible at 1 or 75 Hz).
    """
    b, c = hidden.shape[:2]
    visible = (~hidden).to(power.dtype)
    if xyz is None or c <= BASELINE_NEIGHBOURS:
        near = 1. - torch.eye(c, device=power.device, dtype=power.dtype)
    else:
        distance = torch.cdist(xyz.to(power.device).float(), xyz.to(power.device).float())
        distance.fill_diagonal_(float("inf"))
        nearest = distance.topk(BASELINE_NEIGHBOURS, largest=False).indices
        near = torch.zeros(c, c, device=power.device, dtype=power.dtype).scatter_(1, nearest, 1.)
    everyone = 1. - torch.eye(c, device=power.device, dtype=power.dtype)
    seen = power * visible[..., None, None]
    channel = None
    for weights in (everyone, near):  # the nearest channels where any is visible, else every channel
        count = torch.einsum("ij,bjg->big", weights, visible)
        value = torch.einsum("ij,bjgnk->bignk", weights, seen) / count.clamp_min(1)[..., None, None]
        channel = value if channel is None else torch.where((count > 0)[..., None, None], value, channel)

    def shifted(x, offset):  # x[..., g + offset] along the group axis 2, zero beyond the ends
        padded = torch.nn.functional.pad(x.movedim(2, -1), (2, 2)).movedim(-1, 2)
        return padded.narrow(2, 2 + offset, GROUPS)

    frequency = None
    for offsets in ((-2, 2), (-1, 1)):  # ±1 Hz where any is visible, else ±2 Hz
        count = sum(shifted(visible, o) for o in offsets)
        value = sum(shifted(seen, o) for o in offsets) / count.clamp_min(1)[..., None, None]
        frequency = value if frequency is None else torch.where((count > 0)[..., None, None], value, frequency)
    return channel, frequency


def physical_frequency_edges() -> torch.Tensor:
    """``[3, 75, 75]`` neighbour (|Δ| ≤ 4 Hz), harmonic (2×, 3×) and band-hub relations between groups."""
    lo = torch.arange(GROUPS, dtype=torch.float32)
    hi = lo + 1
    neighbour = (lo[:, None] - lo[None, :]).abs() <= 4
    harmonic = torch.zeros_like(neighbour)
    for order in (2, 3):
        edge = (order * hi[:, None] > lo[None, :]) & (order * lo[:, None] < hi[None, :])
        harmonic |= edge | edge.T
    hubs = torch.tensor([2, 6, 10, 21, 37, 59])
    band = torch.zeros_like(neighbour)
    band[:, hubs] = True
    band[hubs, :] = True
    return torch.stack((neighbour, harmonic, band))


def coarse_time(x: torch.Tensor, seconds: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Average adjacent atom pairs (a final singleton stays alone)."""
    count = x.shape[-2]
    pooled = torch.stack([x[..., i:i + 2, :].mean(-2) for i in range(0, count, 2)], -2)
    centres = torch.stack([seconds[i:i + 2].mean() for i in range(0, count, 2)])
    return pooled, centres


class FrequencyEmbedding(nn.Module):
    """MLP over ``log1p(f)/log(76)`` of the bin frequencies of each one-hertz group."""

    def __init__(self, dim: int = 192, bins: int = 4) -> None:
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(bins, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, frequencies_hz: torch.Tensor) -> torch.Tensor:
        return self.projection(torch.log1p(frequencies_hz) / math.log(76.0))


class FrequencyTrunk(nn.Module):
    """Eight tri-axial blocks with a learned physical band graph; blocks 4-7 run on paired atoms."""

    def __init__(self, dim: int, heads: int, depth: int, max_drop_path: float) -> None:
        super().__init__()
        self.sensor_embedding = ElectrodeCoordinateEmbedding(dim)
        self.spatial_bias = CoordinateRelativeBias(heads // 4, output_bias=False)
        rates = torch.linspace(0.0, max_drop_path, depth).tolist()
        self.blocks = nn.ModuleList([TriAxialBlock(dim, heads, drop_path_rate=rates[index]) for index in range(depth)])
        self.norm = RMSNorm(dim)
        self.register_buffer("physical_edges", physical_frequency_edges())
        self.edge_type_logits = nn.Parameter(torch.zeros(heads // 4, 3))
        self.local_norms = nn.ModuleList([RMSNorm(dim) for _ in self.blocks])
        self.local_convs = nn.ModuleList([nn.Conv1d(dim, dim, 3, padding=1, groups=dim) for _ in self.blocks])
        self.local_scales = nn.ModuleList([LayerScale(dim, 1e-2) for _ in self.blocks])

    def graph_bias(self, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        types = self.physical_edges.to(device)
        bias = torch.einsum('he,eij->hij', self.edge_type_logits, types.to(self.edge_type_logits))
        return bias.to(dtype).masked_fill(~types.any(0)[None], float('-inf'))

    def forward(self, tokens: torch.Tensor, xyz: torch.Tensor | None, seconds: torch.Tensor) -> torch.Tensor:
        """``tokens [B, C, 75, N, D]``; ``xyz [C, 3]`` or None; ``seconds [N]``."""
        b, c, g, n, d = tokens.shape
        spatial = None
        if xyz is not None:
            if xyz.shape != (c, 3) or not bool(torch.isfinite(xyz).all()):
                raise ValueError("Frequency geometry must be finite [C, 3]")
            xyz = xyz.to(tokens.device).float()
            # float32 with autocast off: bf16 would round the coordinates (up to 0.2 mm) before the embedding.
            with torch.autocast(device_type=tokens.device.type, enabled=False):
                sensor = self.sensor_embedding(xyz)
                spatial = self.spatial_bias(xyz)
            tokens = tokens + sensor.to(tokens.dtype)[None, :, None, None, :]
            spatial = spatial.to(tokens.dtype)
        spectral = self.graph_bias(tokens.dtype, tokens.device)
        for i, block in enumerate(self.blocks):
            local = self.local_norms[i](tokens).reshape(b * c * g, n, d).transpose(1, 2)
            local = self.local_convs[i](local).transpose(1, 2).reshape_as(tokens)
            tokens = tokens + self.local_scales[i](local)
            if i < len(self.blocks) // 2 or n == 1:
                tokens = block(tokens, seconds, spatial, spectral)
            else:
                state, state_seconds = coarse_time(tokens, seconds)
                update = block(state, state_seconds, spatial, spectral) - state
                tokens = tokens + update.repeat_interleave(2, -2)[..., :n, :]
        return self.norm(tokens)


class FrequencyModel(nn.Module):
    """Frequency encoder and its power autoencoder objective.

    Config: ``dim``, ``heads``, ``depth``, ``max_drop_path``. Each atom (1, 2, 4 s) has its own
    content projection, frequency embedding, decoder and training-fitted power table.
    """

    view = "frequency"

    def __init__(self, dim: int = 192, heads: int = 8, depth: int = 8, max_drop_path: float = 0.1) -> None:
        super().__init__()
        self.content = nn.ModuleDict()
        self.frequency_embedding = nn.ModuleDict()
        self.decoder = nn.ModuleDict()
        for atom in ATOMS:
            k, key = atom // 256, str(atom)
            self.content[key] = nn.Linear(k, dim)
            self.frequency_embedding[key] = FrequencyEmbedding(dim, k)
            self.decoder[key] = nn.Linear(dim, k)
            for name, value in (("pair_scale", torch.ones(GROUPS * k)), ("log_power_mean", torch.zeros(GROUPS * k)),
                                ("log_power_scale", torch.ones(GROUPS * k))):
                self.register_buffer(f"{name}_{atom}", value)
        self.trunk = FrequencyTrunk(dim, heads, depth, max_drop_path)
        # Posterior-mean projection of the original AE, initialised to the identity.
        self.output_projection = nn.Linear(dim, dim)
        with torch.no_grad():
            self.output_projection.weight.copy_(torch.eye(dim))
            self.output_projection.bias.zero_()

    def install_statistics(self, statistics: Mapping) -> None:
        """Pooled training tables per atom: ``statistics[str(atom)] = {pair_scale, log_power_mean, log_power_scale}``."""
        for atom in ATOMS:
            table = statistics[str(atom)]
            for name in ("pair_scale", "log_power_mean", "log_power_scale"):
                buffer = getattr(self, f"{name}_{atom}")
                buffer.copy_(torch.as_tensor(table[name], dtype=torch.float32).to(buffer.device))

    def power(self, waveform_uv: torch.Tensor, atom: int):
        """Standardised log power of the non-DC bins up to 75 Hz, ``[B, C, 75, N, k]``, and the spectrum."""
        if atom not in ATOMS or waveform_uv.shape[-1] < atom or waveform_uv.shape[-1] % atom:
            raise ValueError("Frequency needs complete 256/512/1024-sample atoms")
        spectrum = rfft_patch_coordinates(amplitude_coordinates(waveform_uv), patch_size=atom,
                                          sample_rate_hz=RATE_HZ, max_frequency_hz=75.)
        pair, mean, scale = (getattr(self, f"{name}_{atom}")
                             for name in ("pair_scale", "log_power_mean", "log_power_scale"))
        real, imag = spectrum.real[..., 1:], spectrum.imag[..., 1:]
        power = torch.log1p((real.square() + imag.square()) / pair.to(real).square())
        power = (power - mean.to(power)) / scale.to(power)
        b, c, n = power.shape[:3]
        return power.reshape(b, c, n, GROUPS, atom // 256).permute(0, 1, 3, 2, 4), spectrum

    def _encode(self, waveform_uv: torch.Tensor, xyz: torch.Tensor | None, atom: int,
                hidden: torch.Tensor | None = None):
        power, spectrum = self.power(waveform_uv, atom)
        key = str(atom)
        if hidden is None:
            tokens = self.content[key](power)
        else:
            # A hidden unit's token has no content at all (its power zeroed before the projection,
            # the projection's bias removed after it): it is the bin-frequency and sensor embedding
            # alone, a fixed marker apart from the learned affine image of every visible content, so
            # no new parameter is needed. The unit is hidden in every atom, so the temporal
            # convolution and the atom pairing of the trunk mix a hidden token only with hidden
            # copies of itself.
            where = hidden[:, :, :, None, None]
            tokens = self.content[key](torch.where(where, torch.zeros_like(power), power))
            tokens = torch.where(where, torch.zeros_like(tokens), tokens)
        frequencies = spectrum.frequencies_hz[1:].reshape(GROUPS, atom // 256).to(tokens.device).float()
        # float32 with autocast off: bf16 would round bin frequencies above 64 Hz to 0.5 Hz.
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            embedding = self.frequency_embedding[key](frequencies)
        tokens = tokens + embedding.to(tokens.dtype).view(1, 1, GROUPS, 1, -1)
        seconds = (spectrum.patch_starts_samples.to(tokens) + atom / 2) / RATE_HZ
        return self.output_projection(self.trunk(tokens, xyz, seconds)), power

    def forward(self, waveform_uv: torch.Tensor, xyz: torch.Tensor | None, *, atom_samples: int,
                hidden_units: torch.Tensor | None = None) -> dict:
        """Training forward on a cropped support whose length is a multiple of ``atom_samples``.

        ``hidden_units [B, C, 75]`` (``channel_group_mask``) hides those units in every atom.
        """
        atom = int(atom_samples)
        hidden, power = self._encode(waveform_uv, xyz, atom, hidden_units)
        output = dict(prediction=self.decoder[str(atom)](hidden), target=power.detach(), hidden=hidden)
        if hidden_units is not None:
            # float32 with autocast off: the channel average is a matmul, which bf16 would round.
            with torch.autocast(device_type=power.device.type, enabled=False):
                channel, frequency = interpolation_baselines(power.detach().float(), hidden_units, xyz)
            output.update(hidden_units=hidden_units, channel_baseline=channel, frequency_baseline=frequency)
        return output

    @staticmethod
    def loss(output: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Mean over windows of the per-window mean squared power error; trivial predictor zero.

        Frequency uses no slot auxiliary (slot weight 0). With hidden units,
        each window's error is its mean over hidden entries plus 0.25 times its mean over visible
        ones (trivial: the same of the zero predictor), and ``mask_*`` terms report the hidden
        fraction and the hidden error over the zero predictor and the two interpolation baselines.
        """
        if output.get("hidden_units") is not None:
            return FrequencyModel._masked_loss(output)
        target = output["target"].float()
        error = (output["prediction"].float() - target).square().flatten(1)
        reference = target.square().flatten(1)
        count = error.shape[1]
        loss = (error.sum(1) / count).mean()
        trivial = (reference.sum(1) / count).mean()
        return dict(loss=loss, trivial_loss=trivial.detach())

    @staticmethod
    def _masked_loss(output: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        target = output["target"].float()
        hidden = output["hidden_units"][..., None, None].expand_as(target)

        def window_mean(value, selected):  # per-window mean over the selected entries, 0 without any
            return torch.where(selected, value, 0.).flatten(1).sum(1) / selected.flatten(1).sum(1).clamp_min(1)

        error = (output["prediction"].float() - target).square()
        reference = target.square()
        hidden_loss, hidden_trivial = window_mean(error, hidden).mean(), window_mean(reference, hidden).mean()
        loss = hidden_loss + VISIBLE_LOSS_WEIGHT * window_mean(error, ~hidden).mean()
        trivial = hidden_trivial + VISIBLE_LOSS_WEIGHT * window_mean(reference, ~hidden).mean()
        with torch.no_grad():
            channel = window_mean((output["channel_baseline"] - target).square(), hidden).mean()
            frequency = window_mean((output["frequency_baseline"] - target).square(), hidden).mean()
            terms = dict(mask_fraction=output["hidden_units"].float().mean(),
                         mask_ratio_trivial=hidden_loss / hidden_trivial.clamp_min(1e-12),
                         mask_ratio_channel=hidden_loss / channel.clamp_min(1e-12),
                         mask_ratio_frequency=hidden_loss / frequency.clamp_min(1e-12))
        return dict(loss=loss, trivial_loss=trivial.detach(), **{k: v.detach() for k, v in terms.items()})

    def encode(self, waveform_uv: torch.Tensor, xyz: torch.Tensor | None, *,
               atom_samples: int | None = None) -> dict[str, torch.Tensor]:
        """Export ``dense [B, C, 75, T/atom, 192]``; the default atom is 1024 samples for inputs of at
        least 4 s, else the whole input."""
        samples = waveform_uv.shape[-1]
        atom = int(atom_samples or (1024 if samples >= 1024 else samples))
        hidden, _ = self._encode(waveform_uv, xyz, atom)
        valid = torch.ones(hidden.shape[:-1], dtype=torch.bool, device=hidden.device)
        return dict(dense=hidden, dense_valid=valid, availability=valid.flatten(1).any(-1), atom_samples=atom)
