"""Relation view: autoencoder of anchor-space cross-spectral shape, with scale and retention.

Objective (cross-spectral scale/shape graph autoencoder / masked reconstruction): each band's ``K x K``
CSD is charted as ``log(S/q + 1e-3 I)`` (shape) and ``log q`` (scale, ``q = trace/K``),
standardised with the pooled training table of its (support, K). A within-band node/edge
graph, an across-band mixer and temporal blocks over atoms reconstruct every shape
coordinate; an independent scale branch reconstructs every band's ``log q`` (weight 0.25);
band-power retention (weight 0.2) uses a fixed training reference; the slot auxiliary
(``slots.py``) reads detached states.

Masked variant (config ``mask = "chart_unit"``, ``chart_unit_mask``): per band a quarter (or the
config's ``mask_fraction``) of the log-chart units (one diagonal coordinate, or one unordered pair
with its √2·Re and √2·Im coordinates) is hidden in every atom; the shape loss is the hidden error
plus 0.25 times the visible error, the scale, retention and slot terms are unchanged.
Completing a pair from the others is meant to teach the covariation of connectivity patterns
(which pairs rise and fall together as a network) and the lagged interactions carried by the
imaginary parts, the edge information motor imagery depends on and the readout reads from node
and edge states.

The chart's coordinates are free parameters: any Hermitian matrix L with eigenvalues above
log 1e-3 is the chart of a valid CSD (S/q = exp(L) - 1e-3·I), except that the trace
normalisation adds one scalar coupling, tr exp(L) = K·(1 + 1e-3). Completing hidden
coordinates from visible ones is therefore a statistical task, apart from that one equation,
which fixes a lone hidden coordinate exactly (a K = 2 band hides one diagonal). The scale log q
is a separate coordinate the chart does not depend on, so it stays visible.

Model config: ``dim, heads, max_anchors, max_drop_path, temporal_depth, temporal_kernel,
readout_seed``. Supports are 1/2/4 s with K caps 3/9/14 (``min(cap, C - 1)`` on point
montages). Signed derivations without point positions (hmc-sleep: four mastoid-referenced
rows) are charted through their endpoint geometry (``signed_measurement``).
"""
from __future__ import annotations

import math
from typing import Callable, Iterable, Mapping

import torch
from torch import nn
from torch.nn import functional as F

from ..data.geometry import standard_1005_raw
from ..moments import Moments
from ..operators.cross_spectral import RATE_HZ, fibonacci_anchors, relation_operator, support_config, waveform_atoms
from ..operators.spectral import channel_mean_log_band_power
from .blocks import LayerScale, RMSNorm, RotaryTime, SwiGLU, drop_path
from .retention import RETENTION_WEIGHT, bandpower_retention_terms
from .slots import ContinuousNativeSlots, add_slot_loss, flatten_states, slot_loss, state_coordinates
from .trunk import selected_mean

SUPPORTS = (1, 2, 4)
SUPPORT_PROBABILITIES = (0.25, 0.25, 0.50)
BANDS = 6
BAND_CENTRES_HZ = (2.5, 6., 10.5, 21.5, 37.5, 59.5)
SHAPE_RIDGE = 1e-3
SCALE_LOSS_WEIGHT = 0.25
MASK_FRACTION = 0.25
MAX_HIDDEN_PAIRS = 0.25  # of a band's pairs, at any mask fraction
VISIBLE_LOSS_WEIGHT = 0.25


# ---------------------------------------------------------------- Hermitian charts

def _hermitize(matrix: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    working = matrix.detach().to(torch.complex128)
    identity = torch.eye(matrix.shape[-1], device=matrix.device, dtype=torch.complex128)
    safe = torch.where(valid[..., None, None], working, identity)
    return 0.5 * (safe + safe.conj().transpose(-1, -2))


def _principal_log(matrix: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Matrix logarithm of valid Hermitian positive-definite matrices (zero elsewhere)."""
    eigenvalues, eigenvectors = torch.linalg.eigh(_hermitize(matrix, valid))
    positive = torch.isfinite(eigenvalues).all(dim=-1) & (eigenvalues[..., 0] > 0)
    if bool((valid & ~positive).any()):
        raise ValueError("a valid relation CSD is not positive definite")
    logged = torch.where(valid[..., None], eigenvalues.log(), torch.zeros_like(eigenvalues)).to(torch.complex128)
    result = (eigenvectors * logged.unsqueeze(-2)) @ eigenvectors.conj().transpose(-1, -2)
    result = 0.5 * (result + result.conj().transpose(-1, -2))
    return torch.where(valid[..., None, None], result, torch.zeros_like(result))


def chart_from_hermitian(matrix: torch.Tensor) -> torch.Tensor:
    """``[..., K, K]`` Hermitian -> ``[..., K²]``: diagonal, √2·Re(upper), √2·Im(upper)."""
    size = matrix.shape[-1]
    rows, columns = torch.triu_indices(size, size, offset=1, device=matrix.device)
    upper = matrix[..., rows, columns]
    diagonal = torch.diagonal(matrix, dim1=-2, dim2=-1).real
    root_two = math.sqrt(2.0)
    return torch.cat((diagonal, root_two * upper.real, root_two * upper.imag), dim=-1)


def _matrix_from_chart(chart: torch.Tensor, anchors: int) -> torch.Tensor:
    rows, columns = torch.triu_indices(anchors, anchors, offset=1, device=chart.device)
    pairs = rows.numel()
    diagonal, real, imaginary = chart.split((anchors, pairs, pairs), dim=-1)
    root_two = math.sqrt(2.0)
    real_matrix = chart.new_zeros(*chart.shape[:-1], anchors, anchors)
    imaginary_matrix = chart.new_zeros(*chart.shape[:-1], anchors, anchors)
    real_matrix[..., rows, columns] = real / root_two
    real_matrix[..., columns, rows] = real / root_two
    imaginary_matrix[..., rows, columns] = imaginary / root_two
    imaginary_matrix[..., columns, rows] = -imaginary / root_two
    index = torch.arange(anchors, device=chart.device)
    real_matrix[..., index, index] = diagonal
    return torch.complex(real_matrix, imaginary_matrix)


def _family_scale_vector(family_rms: torch.Tensor, anchors: int) -> torch.Tensor:
    pairs = anchors * (anchors - 1) // 2
    return torch.cat((family_rms[:, 0, None].expand(-1, anchors), family_rms[:, 1, None].expand(-1, pairs),
                      family_rms[:, 2, None].expand(-1, pairs)), dim=-1)


def shape_and_scale(csd: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Unstandardised shape chart ``[..., K²]`` and ``log q`` of each valid band (``log q = 0`` elsewhere)."""
    anchors = int(csd.shape[-1])
    hermitian = _hermitize(csd, valid)
    q = torch.diagonal(hermitian, dim1=-2, dim2=-1).real.sum(dim=-1) / anchors
    if bool((valid & (~torch.isfinite(q) | (q <= 0))).any()):
        raise ValueError("valid relation CSD needs a finite positive trace")
    safe_q = torch.where(valid, q, torch.ones_like(q))
    identity = torch.eye(anchors, device=csd.device, dtype=torch.complex128)
    normalized = hermitian / safe_q[..., None, None].to(torch.complex128) + SHAPE_RIDGE * identity
    chart = chart_from_hermitian(_principal_log(normalized, valid)).to(torch.float32)
    return chart, safe_q.log().to(torch.float32)


# Signed derivations of training sources without point positions: row -> (positive, negative) endpoint,
# and the endpoint order. hmc-sleep: original EDF headers and publisher XML (mixed mastoid references).
SIGNED_DERIVATIONS = {"hmc-sleep": ({"C3": ("C3", "M2"), "C4": ("C4", "M1"), "F4": ("F4", "M1"), "O2": ("O2", "M1")},
                                    ("C3", "C4", "F4", "O2", "M1", "M2"))}


def signed_measurement(dataset_id: str, channel_names) -> dict | None:
    """The signed measurement of a source's rows (``endpoint_xyz`` in metres, ``incidence [C, E]``), or None."""
    if str(dataset_id) not in SIGNED_DERIVATIONS:
        return None
    pairs, endpoints = SIGNED_DERIVATIONS[str(dataset_id)]
    endpoints = list(endpoints)
    names = [str(name).strip().upper() for name in channel_names]
    if sorted(names) != sorted(pairs):
        raise ValueError(f"{dataset_id}: expected rows {sorted(pairs)}, got {names}")
    incidence = torch.zeros(len(names), len(endpoints), dtype=torch.float64)
    for row, name in enumerate(names):
        positive, negative = pairs[name]
        incidence[row, endpoints.index(positive)] = 1.
        incidence[row, endpoints.index(negative)] = -1.
    return dict(dataset_id=str(dataset_id), channel_names=names, endpoint_names=endpoints,
                signed_pairs=[list(pairs[name]) for name in names],
                endpoint_xyz=standard_1005_raw(endpoints).tolist(), incidence=incidence.tolist())


def draw_support(samples: int, generator: torch.Generator,
                 probabilities: tuple[float, ...] = SUPPORT_PROBABILITIES) -> int:
    """Training support: multinomial over 1/2/4 s renormalised to supports that fit ``samples``."""
    weights = torch.tensor(probabilities, device=generator.device)
    available = torch.tensor([s * 256 <= samples for s in SUPPORTS], device=weights.device)
    weights = weights * available
    if not bool(weights.sum() > 0):
        raise ValueError("no complete 1/2/4 s support fits this carrier")
    weights = weights / weights.sum()
    return SUPPORTS[int(torch.multinomial(weights, 1, generator=generator))]


def chart_unit_counts(anchors: int, fraction: float = MASK_FRACTION) -> tuple[int, int]:
    """Hidden (pairs, diagonals) of one band: ``round(fraction · K(K+1)/2)`` units split in proportion,
    with at most ``min(fraction, 1/4)`` of the pairs hidden (75 % visible at any fraction) and at
    least one diagonal visible.

    K = 3: 2 diagonals (1/3 of the units; no pair, ``⌊3/4⌋ = 0``); K = 9: 9 pairs + 2 diagonals
    (11/45); K = 14: 22 pairs + 4 diagonals (26/105). Above a quarter the extra units are diagonals;
    the units are capped at ``⌊K(K-1)/8⌋ + K - 1``, a fraction of 1/3 at K = 2, 3, 14 and at most
    2/5 (K = 4, 5); below a quarter nothing is capped, only rounded (K = 3 hides 0, 1 or 2 units).
    """
    k = int(anchors)
    pairs, units = k * (k - 1) // 2, k * (k + 1) // 2
    total = int(math.floor(fraction * units + 0.5))
    pair_cap = int(math.floor(min(fraction, MAX_HIDDEN_PAIRS) * pairs))
    hidden_pairs = min(int(math.floor(total * pairs / units + 0.5)), pair_cap)
    hidden_diagonals = min(total - hidden_pairs, k - 1)
    return min(total - hidden_diagonals, pair_cap), hidden_diagonals


def chart_unit_mask(batch: int, anchors: int, generator: torch.Generator, device=None,
                    fraction: float = MASK_FRACTION) -> torch.Tensor:
    """Hidden chart coordinates ``bool [B, 6, K²]`` (diagonal | √2·Re | √2·Im layout), shared by every atom.

    Per (row, band): ``chart_unit_counts`` diagonals and unordered pairs, the pair's real and
    imaginary coordinate together. Pairs are taken in random order and kept while both anchors
    still have at least half of their K - 1 pairs visible; this greedy never stops short at these
    counts (a stuck state would need more saturated anchors than the hidden pairs can make).
    Draws: ``B·6·(K(K-1)/2 + K)`` uniforms from ``generator`` on its device; the selection runs
    on the CPU.
    """
    device = generator.device if device is None else device
    k = int(anchors)
    pairs = k * (k - 1) // 2
    hidden_pairs, hidden_diagonals = chart_unit_counts(k, fraction)
    priority = torch.rand(batch, BANDS, pairs + k, generator=generator, device=generator.device).cpu()
    rows, columns = torch.triu_indices(k, k, offset=1)
    rows, columns = rows.tolist(), columns.tolist()
    degree_cap = (k - 1) // 2
    mask = torch.zeros(batch, BANDS, k * k, dtype=torch.bool)
    for b in range(batch):
        for band in range(BANDS):
            order = priority[b, band, :pairs].argsort().tolist()
            degree, chosen = [0] * k, []
            for pair in order:
                if len(chosen) == hidden_pairs:
                    break
                i, j = rows[pair], columns[pair]
                if degree[i] < degree_cap and degree[j] < degree_cap:
                    degree[i] += 1
                    degree[j] += 1
                    chosen.append(pair)
            chosen = torch.tensor(chosen, dtype=torch.long)
            mask[b, band, k + chosen] = True
            mask[b, band, k + pairs + chosen] = True
            mask[b, band, priority[b, band, pairs:].argsort()[:hidden_diagonals]] = True
    return mask.to(device)


# ---------------------------------------------------------------- graph blocks

class _EvidenceEncoder(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = RMSNorm(dim)
        self.mlp = SwiGLU(dim)
        self.scale = LayerScale(dim)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value + self.scale(self.mlp(self.norm(value)))


class _CrossAttentionUpdate(nn.Module):
    """Queries attend to a memory restricted to visible entries; invalid queries are zeroed."""

    def __init__(self, dim: int, heads: int, *, drop_path_rate: float) -> None:
        super().__init__()
        self.heads = int(heads)
        self.head_dim = dim // heads
        self.drop_path_rate = float(drop_path_rate)
        self.query_norm = RMSNorm(dim)
        self.memory_norm = RMSNorm(dim)
        self.query_projection = nn.Linear(dim, dim, bias=False)
        self.key_value_projection = nn.Linear(dim, 2 * dim, bias=False)
        self.query_head_norm = RMSNorm(self.head_dim)
        self.key_head_norm = RMSNorm(self.head_dim)
        self.output_projection = nn.Linear(dim, dim, bias=False)
        self.mlp_norm = RMSNorm(dim)
        self.mlp = SwiGLU(dim)
        self.attention_scale = LayerScale(dim)
        self.mlp_scale = LayerScale(dim)

    def forward(self, query: torch.Tensor, memory: torch.Tensor, memory_visible: torch.Tensor,
                query_valid: torch.Tensor) -> torch.Tensor:
        has_memory = memory_visible.any(dim=-1)
        safe_visibility = memory_visible.clone()
        safe_visibility[:, 0] |= ~has_memory
        safe_memory = torch.where(has_memory[:, None, None], memory, torch.zeros_like(memory))
        batch, query_count, dim = query.shape
        memory_count = memory.shape[1]
        q = self.query_projection(self.query_norm(query)).reshape(
            batch, query_count, self.heads, self.head_dim).transpose(1, 2)
        key, value = self.key_value_projection(self.memory_norm(safe_memory)).reshape(
            batch, memory_count, 2, self.heads, self.head_dim).unbind(dim=2)
        q = self.query_head_norm(q)
        key = self.key_head_norm(key.transpose(1, 2))
        bias = query.new_zeros(batch, 1, 1, memory_count)
        bias.masked_fill_(~safe_visibility[:, None, None, :], -torch.inf)
        attended = F.scaled_dot_product_attention(q, key, value.transpose(1, 2), attn_mask=bias)
        attended = attended.transpose(1, 2).reshape(batch, query_count, dim)
        updated = query + drop_path(self.attention_scale(self.output_projection(attended)),
                                    self.drop_path_rate, self.training)
        updated = updated + drop_path(self.mlp_scale(self.mlp(self.mlp_norm(updated))),
                                      self.drop_path_rate, self.training)
        return torch.where(query_valid.unsqueeze(-1), updated, torch.zeros_like(updated))


class _WithinBandMessagePassing(nn.Module):
    """Node and ordered-edge updates of one graph layer (container; called by the tower)."""

    def __init__(self, dim: int, heads: int, *, drop_path_rate: float) -> None:
        super().__init__()
        self.node_update = _CrossAttentionUpdate(dim, heads, drop_path_rate=drop_path_rate)
        self.edge_update = _CrossAttentionUpdate(dim, heads, drop_path_rate=drop_path_rate)


class _AcrossBandMixer(nn.Module):
    """Mixes the six bands of one anchor or pair; only valid bands are memory (container)."""

    def __init__(self, dim: int, heads: int, *, drop_path_rate: float) -> None:
        super().__init__()
        self.update = _CrossAttentionUpdate(dim, heads, drop_path_rate=drop_path_rate)


class VisibleScaleContext(nn.Module):
    """Scale states attend over the valid scale states of all atoms and bands (zero-initialised output)."""

    def __init__(self, dim: int, inner_dim: int = 64, heads: int = 4) -> None:
        super().__init__()
        self.heads, self.head_dim = heads, inner_dim // heads
        self.input_norm = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * inner_dim, bias=False)
        self.query_norm, self.key_norm = RMSNorm(self.head_dim), RMSNorm(self.head_dim)
        self.rotary = RotaryTime(self.head_dim)
        self.output = nn.Linear(inner_dim, dim, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, context: torch.Tensor, valid: torch.Tensor, seconds: torch.Tensor) -> torch.Tensor:
        batch, atoms, bands, dim = context.shape
        flat_valid = valid.flatten(1)
        state = torch.where(valid[..., None], context, 0.).reshape(batch, atoms * bands, dim)
        qkv = self.qkv(self.input_norm(state)).reshape(batch, atoms * bands, 3, self.heads, self.head_dim)
        query, key, value = qkv.permute(2, 0, 3, 1, 4)
        times = seconds.repeat_interleave(bands)
        query = self.rotary(self.query_norm(query), times)
        key = self.rotary(self.key_norm(key), times)
        key = torch.where(flat_valid[:, None, :, None], key, 0.)
        value = torch.where(flat_valid[:, None, :, None], value, 0.)
        has_memory = flat_valid.any(-1)
        safe_visible = flat_valid.clone()
        safe_visible[:, 0] |= ~has_memory
        bias = state.new_zeros(batch, 1, 1, atoms * bands).masked_fill(~safe_visible[:, None, None, :], -torch.inf)
        attended = F.scaled_dot_product_attention(query, key, value, attn_mask=bias, dropout_p=0.)
        update = self.output(attended.transpose(1, 2).reshape(batch, atoms * bands, -1))
        update = torch.where((flat_valid & has_memory[:, None])[..., None], update, 0.)
        return update.reshape(batch, atoms, bands, dim)


class RelationTemporalBlock(nn.Module):
    """Per band: depthwise temporal convolution over atoms, then rotary attention and SwiGLU."""

    def __init__(self, dim: int, heads: int, *, kernel: int = 3, drop_path_rate: float = 0.) -> None:
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.drop_path_rate = float(drop_path_rate)
        self.local_norm = RMSNorm(dim)
        self.local = nn.Conv1d(dim, dim, kernel, padding=kernel // 2, groups=dim, bias=False)
        self.local_scale = LayerScale(dim)
        self.attention_norm = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.query_norm, self.key_norm = RMSNorm(self.head_dim), RMSNorm(self.head_dim)
        self.rotary = RotaryTime(self.head_dim)
        self.projection = nn.Linear(dim, dim, bias=False)
        self.attention_scale = LayerScale(dim)
        self.mlp_norm, self.mlp = RMSNorm(dim), SwiGLU(dim)
        self.mlp_scale = LayerScale(dim)

    def forward(self, value: torch.Tensor, valid: torch.Tensor, seconds: torch.Tensor) -> torch.Tensor:
        def zero_invalid(z):
            return torch.where(valid[..., None], z, torch.zeros_like(z))

        value = zero_invalid(value)
        local = self.local(zero_invalid(self.local_norm(value)).transpose(1, 2)).transpose(1, 2)
        value = zero_invalid(value + drop_path(self.local_scale(local), self.drop_path_rate, self.training))
        batch, atoms, dim = value.shape
        qkv = self.qkv(zero_invalid(self.attention_norm(value))).reshape(batch, atoms, 3, self.heads, self.head_dim)
        query, key, content = qkv.permute(2, 0, 3, 1, 4)
        query = self.rotary(self.query_norm(query), seconds)
        key = self.rotary(self.key_norm(key), seconds)
        safe_keys = valid.clone()
        safe_keys[:, 0] |= ~safe_keys.any(-1)
        bias = value.new_zeros(batch, 1, 1, atoms).masked_fill(~safe_keys[:, None, None, :], -torch.inf)
        attended = F.scaled_dot_product_attention(query, key, content, attn_mask=bias)
        attended = attended.transpose(1, 2).reshape(batch, atoms, dim)
        value = zero_invalid(value + drop_path(self.attention_scale(self.projection(attended)),
                                               self.drop_path_rate, self.training))
        return zero_invalid(value + drop_path(self.mlp_scale(self.mlp(self.mlp_norm(value))),
                                              self.drop_path_rate, self.training))


class BalancedReadout(nn.Module):
    """Fixed node/ordered-pair allocation of the exported width: ``(K + 2) · dim`` per (atom, band).

    Each anchor keeps ``dim - (K-1)·r`` coordinates of its node state and ``r = ⌊⌊dim/2⌋/(K-1)⌋``
    of each ordered pair state toward every other anchor, all through one fixed orthogonal
    rotation drawn from ``seed``; the summary and scale states follow unchanged.
    """

    def __init__(self, dim: int, seed: int) -> None:
        super().__init__()
        self.dim = int(dim)
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        q, r = torch.linalg.qr(torch.randn(self.dim, self.dim, generator=generator, dtype=torch.float64))
        q *= torch.where(torch.diag(r) < 0, -1., 1.)
        self.register_buffer("projection", q.float(), persistent=False)

    def forward(self, node: torch.Tensor, edge: torch.Tensor, hidden: torch.Tensor, scale_hidden: torch.Tensor,
                valid: torch.Tensor) -> torch.Tensor:
        """``node [..., K, D]``, ``edge [..., K, K, D]``, ``hidden``/``scale_hidden [..., D]``, ``valid [...]``."""
        anchors = node.shape[-2]
        if anchors < 2:
            raise ValueError("the relation readout needs at least two anchors")
        pair_width = (self.dim // 2) // (anchors - 1)
        node_width = self.dim - (anchors - 1) * pair_width
        # Contiguous before the projection: the matmul's rounding follows the memory layout.
        node = torch.where(valid[..., None, None], node, 0.).contiguous()
        edge = torch.where(valid[..., None, None, None], edge, 0.).contiguous()
        q = self.projection.to(device=node.device, dtype=node.dtype)
        off_diagonal = ~torch.eye(anchors, device=node.device, dtype=torch.bool)
        rows = (edge @ q[:, :pair_width])[..., off_diagonal, :].reshape(*node.shape[:-2], anchors,
                                                                        (anchors - 1) * pair_width)
        output = torch.cat((torch.cat((node @ q[:, :node_width], rows), -1).flatten(-2), hidden, scale_hidden), -1)
        return torch.where(valid[..., None], output, 0.)


# ---------------------------------------------------------------- tower

class RelationTower(nn.Module):
    """Anchor-equivariant node/edge graph over the standardised chart, temporal blocks, decoders, readout."""

    def __init__(self, dim: int = 192, heads: int = 8, max_drop_path: float = 0.1, temporal_depth: int = 2,
                 temporal_kernel: int = 3, readout_seed: int = 20260930) -> None:
        super().__init__()
        self.dim = dim
        self.band_embedding = nn.Embedding(BANDS, dim)
        self.node_value_projection = nn.Linear(1, dim)
        self.edge_value_projection = nn.Linear(2, dim)
        self.node_geometry_projection = nn.Sequential(nn.Linear(3, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.edge_geometry_projection = nn.Sequential(nn.Linear(10, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.node_visibility_embedding = nn.Embedding(2, dim)
        self.edge_visibility_embedding = nn.Embedding(2, dim)
        self.node_evidence_encoder = _EvidenceEncoder(dim)
        self.edge_evidence_encoder = _EvidenceEncoder(dim)
        rates = torch.linspace(0.0, max_drop_path, 3).tolist()
        self.within_band_blocks = nn.ModuleList(
            [_WithinBandMessagePassing(dim, heads, drop_path_rate=float(rates[index])) for index in range(2)])
        self.node_across_band = _AcrossBandMixer(dim, heads, drop_path_rate=float(rates[2]))
        self.edge_across_band = _AcrossBandMixer(dim, heads, drop_path_rate=float(rates[2]))
        self.node_norm = RMSNorm(dim)
        self.edge_norm = RMSNorm(dim)
        self.diagonal_head = nn.Linear(dim, 1)
        self.real_edge_head = nn.Linear(dim, 1)
        self.imaginary_edge_head = nn.Linear(dim, 1, bias=False)
        self.context_score = nn.Linear(dim, 1, bias=False)
        self.readout_projection = nn.Linear(2 * dim, dim)
        self.scale_band_embedding = nn.Embedding(BANDS, dim)
        self.scale_input_projection = nn.Linear(1, dim)
        self.scale_norm = RMSNorm(dim)
        self.scale_head = nn.Linear(dim, 1)
        self.bandpower_head = nn.Linear(dim + BANDS, 5)
        temporal_rates = torch.linspace(0., max_drop_path, temporal_depth).tolist()
        self.temporal_blocks = nn.ModuleList([RelationTemporalBlock(dim, heads, kernel=temporal_kernel,
                                                                    drop_path_rate=rate) for rate in temporal_rates])
        self.temporal_modulation = nn.Linear(dim, 2 * dim, bias=False)
        self.scale_context = VisibleScaleContext(dim)
        self.readout = BalancedReadout(dim, readout_seed)

    def _graph(self, chart, valid, anchor_xyz, off_diagonal, hidden=None):
        """Within-band message passing and across-band mixing -> node, edge and band states.

        Without ``hidden`` every node and edge of a valid band is visible. With ``hidden [B, 6, K²]``
        the chart's hidden coordinates are already zero; a node is visible when its diagonal is,
        an edge (either direction) when its pair is, independently of its anchors.
        """
        batch, parents, bands = valid.shape
        anchors, dim = anchor_xyz.shape[0], self.dim
        dtype = self.node_value_projection.weight.dtype
        matrix = _matrix_from_chart(chart.to(dtype), anchors)
        node_value = torch.diagonal(matrix.real, dim1=-2, dim2=-1).unsqueeze(-1)
        edge_value = torch.stack((matrix.real, matrix.imag), dim=-1)
        anchor_visible = valid.unsqueeze(-1).expand(*valid.shape, anchors)
        if hidden is None:
            edge_visible = (anchor_visible.unsqueeze(-1) & anchor_visible.unsqueeze(-2)
                            & off_diagonal.view(1, 1, 1, anchors, anchors))
        else:
            rows, columns = torch.triu_indices(anchors, anchors, offset=1, device=hidden.device)
            pair_hidden = hidden.new_zeros(*hidden.shape[:-1], anchors, anchors)
            pair_hidden[..., rows, columns] = hidden[..., anchors:anchors + rows.numel()]
            pair_hidden[..., columns, rows] = hidden[..., anchors:anchors + rows.numel()]
            anchor_visible = anchor_visible & ~hidden[:, None, :, :anchors]
            edge_visible = valid[..., None, None] & ~pair_hidden[:, None] & off_diagonal.view(1, 1, 1, anchors, anchors)
        band = self.band_embedding(torch.arange(bands, device=valid.device)).view(1, 1, bands, 1, dim)
        node_geometry = self.node_geometry_projection(anchor_xyz.to(dtype)).view(1, 1, 1, anchors, dim)
        left = anchor_xyz[:, None, :].expand(anchors, anchors, 3)
        right = anchor_xyz[None, :, :].expand(anchors, anchors, 3)
        difference = left - right
        pair_geometry = torch.cat((left, right, difference, difference.square().sum(-1, keepdim=True)),
                                  dim=-1).to(dtype)
        edge_geometry = self.edge_geometry_projection(pair_geometry).view(1, 1, 1, anchors, anchors, dim)
        node = (self.node_value_projection(node_value.to(dtype))
                + self.node_visibility_embedding((~anchor_visible).long()) + node_geometry + band)
        edge = (self.edge_value_projection(edge_value.to(dtype))
                + self.edge_visibility_embedding((~edge_visible).long()) + edge_geometry + band.unsqueeze(-2))
        node = torch.where(valid[..., None, None], node, torch.zeros_like(node))
        edge = torch.where(valid[..., None, None, None], edge, torch.zeros_like(edge))
        node_evidence = self.node_evidence_encoder(node)
        edge_evidence = self.edge_evidence_encoder(edge)
        node_evidence = torch.where(anchor_visible.unsqueeze(-1), node_evidence, torch.zeros_like(node_evidence))
        edge_evidence = torch.where(edge_visible.unsqueeze(-1), edge_evidence, torch.zeros_like(edge_evidence))

        groups = batch * parents * bands
        node_query = node.reshape(groups, anchors, dim)
        edge_query = edge.reshape(groups, anchors * anchors, dim)
        memory = torch.cat((node_evidence.reshape(groups, anchors, dim),
                            edge_evidence.reshape(groups, anchors * anchors, dim)), dim=1)
        memory_visible = torch.cat((anchor_visible.reshape(groups, anchors),
                                    edge_visible.reshape(groups, anchors * anchors)), dim=1)
        node_valid = valid.reshape(groups, 1).expand(-1, anchors)
        edge_valid = (valid[..., None, None] & off_diagonal).reshape(groups, anchors * anchors)
        for block in self.within_band_blocks:
            node_query, edge_query = (block.node_update(node_query, memory, memory_visible, node_valid),
                                      block.edge_update(edge_query, memory, memory_visible, edge_valid))
        node = node_query.reshape(batch, parents, bands, anchors, dim)
        edge = edge_query.reshape(batch, parents, bands, anchors, anchors, dim)

        node_band = node.permute(0, 1, 3, 2, 4).reshape(batch * parents * anchors, bands, dim)
        node_band_valid = valid[:, :, None, :].expand(-1, -1, anchors, -1).reshape(batch * parents * anchors, bands)
        node = self.node_across_band.update(node_band, node_band, node_band_valid, node_band_valid).reshape(
            batch, parents, anchors, bands, dim).permute(0, 1, 3, 2, 4)
        edge_band = edge.permute(0, 1, 3, 4, 2, 5).reshape(batch * parents * anchors * anchors, bands, dim)
        edge_band_valid = (valid[:, :, None, None, :] & off_diagonal[None, None, :, :, None]).reshape(
            batch * parents * anchors * anchors, bands)
        edge = self.edge_across_band.update(edge_band, edge_band, edge_band_valid, edge_band_valid).reshape(
            batch, parents, anchors, anchors, bands, dim).permute(0, 1, 4, 2, 3, 5)
        node = self.node_norm(node)
        edge = self.edge_norm(edge)

        context_values = torch.cat((node, edge.reshape(batch, parents, bands, -1, dim)), dim=-2)
        # Visible nodes and edges only (without a mask, every edge of a valid band).
        context_valid = torch.cat((anchor_visible, edge_visible.reshape(batch, parents, bands, -1)), dim=-1)
        scores = self.context_score(context_values).squeeze(-1)
        safe_context_valid = context_valid.clone()
        safe_context_valid[..., 0] |= ~safe_context_valid.any(dim=-1)
        weights = torch.softmax(scores.masked_fill(~safe_context_valid, -torch.inf), dim=-1)
        context = (weights.unsqueeze(-1) * context_values).sum(dim=-2)
        context = torch.where(valid.unsqueeze(-1), context, torch.zeros_like(context))
        visible_count = anchor_visible.sum(dim=-1, keepdim=True).clamp_min(1)
        node_mean = (node * anchor_visible.unsqueeze(-1).to(node.dtype)).sum(dim=-2) / visible_count.to(node.dtype)
        hidden = self.readout_projection(torch.cat((node_mean, context), dim=-1))
        hidden = torch.where(valid.unsqueeze(-1), hidden, torch.zeros_like(hidden))
        return node, edge, hidden

    def forward(self, csd: torch.Tensor, valid: torch.Tensor, table: tuple[torch.Tensor, ...],
                atom_seconds: torch.Tensor, waveform_atoms: torch.Tensor | None = None,
                hidden_units: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """``csd [B, P, 6, K, K]``, ``valid [B, P, 6]``; retention terms when ``waveform_atoms`` is given;
        ``hidden_units [B, 6, K²]`` hides those chart coordinates in every atom (``chart_unit_mask``)."""
        shape_mean, shape_rms, scale_mean, scale_rms = table
        batch, atoms, bands = valid.shape
        anchors, dim = int(csd.shape[-1]), self.dim
        anchor_xyz = fibonacci_anchors(anchors).to(csd.device)
        off_diagonal = ~torch.eye(anchors, dtype=torch.bool, device=csd.device)
        with torch.no_grad():
            chart, log_scale = shape_and_scale(csd, valid)
            target = (chart - shape_mean.view(1, 1, BANDS, -1)) / shape_rms.view(1, 1, BANDS, -1)
            target = torch.where(valid.unsqueeze(-1), target, torch.zeros_like(target))
            target_scale = (log_scale - scale_mean.view(1, 1, BANDS)) / scale_rms.view(1, 1, BANDS)
            target_scale = torch.where(valid, target_scale, torch.zeros_like(target_scale))
            log_scale = torch.where(valid, log_scale, torch.zeros_like(log_scale))
            # The mask applies here, to the standardised chart, before any learned path reads it.
            # The CSD reaches the tower only through this chart and log q: every visible coordinate
            # is a function of the whole CSD, hidden pairs' raw entries included, but the hidden
            # coordinates are free parameters of the chart (up to the one trace equation in the
            # module docstring), so the visible ones carry no copy of them, and log q is independent
            # of the chart. Nothing below reads ``target`` except the loss.
            observed = target if hidden_units is None else torch.where(hidden_units[:, None], 0., target)
        node, edge, local_hidden = self._graph(observed, valid, anchor_xyz, off_diagonal, hidden_units)

        seconds = torch.as_tensor(atom_seconds, device=csd.device, dtype=torch.float32)
        scale_band = self.scale_band_embedding(torch.arange(bands, device=csd.device)).view(1, 1, bands, dim)
        scale_state = self.scale_input_projection(
            target_scale.to(self.node_value_projection.weight.dtype).unsqueeze(-1)) + scale_band
        scale_state = scale_state + self.scale_context(scale_state, valid, seconds)
        scale_hidden = self.scale_norm(scale_state)
        scale_prediction = torch.where(valid, self.scale_head(scale_hidden).squeeze(-1), 0.)
        scale_hidden = torch.where(valid[..., None], scale_hidden, 0.)

        sequence = local_hidden.permute(0, 2, 1, 3).reshape(batch * bands, atoms, dim)
        sequence_valid = valid.permute(0, 2, 1).reshape(batch * bands, atoms)
        for block in self.temporal_blocks:
            sequence = block(sequence, sequence_valid, seconds)
        hidden = sequence.reshape(batch, bands, atoms, dim).permute(0, 2, 1, 3)
        gain, shift = self.temporal_modulation(hidden - local_hidden).chunk(2, -1)
        gain = gain.tanh()
        node = node * (1. + gain.unsqueeze(-2)) + shift.unsqueeze(-2)
        edge = edge * (1. + gain.unsqueeze(-2).unsqueeze(-2)) + shift.unsqueeze(-2).unsqueeze(-2)
        node = torch.where(valid[..., None, None], node, torch.zeros_like(node))
        edge = torch.where(valid[..., None, None, None], edge, torch.zeros_like(edge))
        diagonal = self.diagonal_head(node + hidden.unsqueeze(-2)).squeeze(-1)
        conditioned_edge = edge + hidden.unsqueeze(-2).unsqueeze(-2)
        directed_real = self.real_edge_head(conditioned_edge).squeeze(-1)
        directed_imaginary = self.imaginary_edge_head(conditioned_edge).squeeze(-1)
        real = .5 * (directed_real + directed_real.transpose(-1, -2))
        imaginary = .5 * (directed_imaginary - directed_imaginary.transpose(-1, -2))
        eye = torch.eye(real.shape[-1], device=real.device, dtype=real.dtype)
        real = real * (1. - eye) + torch.diag_embed(diagonal)
        imaginary = imaginary * (1. - eye)
        matrix = torch.where(valid[..., None, None], torch.complex(real.float(), imaginary.float()), 0.)
        prediction = torch.where(valid[..., None], chart_from_hermitian(matrix), 0.)
        output = dict(shape_prediction=prediction, shape_target=target, hidden_units=hidden_units,
                      scale_prediction=scale_prediction,
                      scale_target=target_scale.to(scale_prediction.dtype), hidden=hidden, scale_hidden=scale_hidden,
                      valid=valid,
                      representation=self.readout(node, edge, hidden, scale_hidden.to(hidden.dtype), valid))
        if waveform_atoms is not None:
            samples = waveform_atoms.shape[-1]
            power, window_valid = channel_mean_log_band_power(waveform_atoms, patch_samples=samples,
                                                              window_samples=samples)
            weight = valid.to(hidden.dtype).unsqueeze(-1)
            pooled = (hidden * weight).sum(2) / weight.sum(2).clamp_min(1.)
            # Gain-equivariant head: learned residual on (shape state, between-band log-q
            # contrast) plus the valid-band mean of the raw log q.
            log_q = log_scale.to(pooled.dtype)
            band_weight = valid.to(pooled.dtype)
            mean_log_q = (log_q * band_weight).sum(dim=-1, keepdim=True) / band_weight.sum(
                dim=-1, keepdim=True).clamp_min(1.0)
            contrast = torch.where(valid, log_q - mean_log_q, torch.zeros_like(log_q))
            output.update(bandpower_prediction=self.bandpower_head(torch.cat((pooled, contrast), dim=-1)) + mean_log_q,
                          bandpower_target=power.reshape(batch, atoms, -1),
                          bandpower_valid=valid.any(-1) & window_valid[0])
        return output


@torch.no_grad()
def _chart_mask_terms(error, reference, hidden, hidden_units, support_seconds) -> dict[str, torch.Tensor]:
    """Hidden unit fraction at this support and the hidden error over the zero predictor per family."""
    anchors = int(math.isqrt(hidden.shape[-1]))
    pairs = anchors * (anchors - 1) // 2
    units = hidden_units[..., :anchors].sum(-1) + hidden_units[..., anchors:anchors + pairs].sum(-1)
    terms = {f"mask_fraction_{support_seconds}s": units.float().mean() / (anchors * (anchors + 1) // 2)}
    for name, (start, stop) in (("diagonal", (0, anchors)), ("real", (anchors, anchors + pairs)),
                                ("imaginary", (anchors + pairs, anchors * anchors))):
        family = hidden[..., start:stop]
        if bool(family.any()):
            terms[f"mask_ratio_{name}"] = (selected_mean(error[..., start:stop], family)
                                           / selected_mean(reference[..., start:stop], family).clamp_min(1e-12))
    return terms


# ---------------------------------------------------------------- model

class RelationModel(nn.Module):
    """Relation encoder with pooled per-(support, K) training tables and retention references."""

    view = "relation"

    def __init__(self, dim: int = 192, heads: int = 8, max_anchors: int = 14, max_drop_path: float = 0.1,
                 temporal_depth: int = 2, temporal_kernel: int = 3, readout_seed: int = 20260930) -> None:
        super().__init__()
        self.max_anchors = int(max_anchors)
        self.supports = {s: support_config(s, self.max_anchors) for s in SUPPORTS}
        self.tower = RelationTower(dim, heads, max_drop_path, temporal_depth, temporal_kernel, readout_seed)
        self.register_buffer("reference_means", torch.zeros(len(SUPPORTS), 5))
        self.register_buffer("reference_risks", torch.zeros(len(SUPPORTS)))
        self.table_indices: dict[tuple[int, int], int] = {}
        # Signed measurements of training buckets without point positions (bucket number -> measurement).
        self.measurements: dict[int, dict] = {}
        self.latent_interface = ContinuousNativeSlots(dim)

    # ---- statistics
    def install_statistics(self, statistics: Mapping) -> None:
        """Install the pooled (support, K) tables, the per-support retention references and the
        signed measurements of training buckets."""
        self.table_indices = {}
        self.measurements = {int(k): v for k, v in statistics.get("measurements", {}).items()}
        for row in statistics["pooled"]:
            self.add_table(row)
        with torch.no_grad():
            for row in statistics["retention"]:
                index = SUPPORTS.index(int(row["support_seconds"]))
                self.reference_means[index].copy_(torch.as_tensor(row["mean"]))
                self.reference_risks[index].fill_(float(row["huber_risk"]))

    def add_table(self, row: Mapping) -> None:
        """Install (or replace) the table of ``(row['support_seconds'], row['anchors'])``.

        ``install_statistics`` calls it for every pooled row, including the evaluation-montage tables
        (e.g. 8 channels -> K = 7) that ``scripts/fit_relation_tables.py`` fits with ``atom_rows`` and
        ``table_from_moments`` and appends to ``target_statistics["pooled"]``.
        """
        key = (int(row["support_seconds"]), int(row["anchors"]))
        anchors = key[1]
        index = self.table_indices.get(key, len(self.table_indices))
        values = (torch.as_tensor(row["shape_mean"]).detach().to(torch.float32).clone(),
                  _family_scale_vector(torch.as_tensor(row["shape_family_rms"]).detach().to(torch.float32), anchors),
                  torch.as_tensor(row["scale_mean"]).detach().to(torch.float32).clone(),
                  torch.as_tensor(row["scale_rms"]).detach().to(torch.float32).clone())
        device = self.reference_means.device
        for name, value in zip(("shape_mean", "shape_rms", "scale_mean", "scale_rms"), values):
            self.register_buffer(f"table{index}_{name}", value.to(device), persistent=False)
        self.table_indices[key] = index

    def table(self, support_seconds: int, anchors: int) -> tuple[torch.Tensor, ...]:
        key = (int(support_seconds), int(anchors))
        if key not in self.table_indices:
            raise KeyError(f"no relation statistics table for (support, K) = {key}; "
                           "add one with scripts/fit_relation_tables.py")
        index = self.table_indices[key]
        return tuple(getattr(self, f"table{index}_{name}") for name in ("shape_mean", "shape_rms", "scale_mean",
                                                                         "scale_rms"))

    # ---- forward
    def _run(self, x_uv, xyz, support_seconds, retention, measurement, mask_generator=None,
             mask_fraction=MASK_FRACTION):
        s = int(support_seconds)
        config = self.supports[s]
        fixed = relation_operator(x_uv, xyz, config, measurement=measurement)
        csd, valid = fixed["csd"], fixed["valid"]
        anchors = int(csd.shape[-1])
        seconds = (fixed["atom_start_samples"].float() + config.parent_samples / 2) / RATE_HZ
        hidden = (None if mask_generator is None
                  else chart_unit_mask(csd.shape[0], anchors, mask_generator, device=csd.device,
                                       fraction=mask_fraction))
        output = self.tower(csd, valid, self.table(s, anchors), seconds,
                            waveform_atoms=waveform_atoms(x_uv, config) if retention else None,
                            hidden_units=hidden)
        output.update(support_seconds=s, actual_anchors=anchors, view_missing=not bool(valid.any()),
                      tail_uncovered_samples=fixed["tail_uncovered_samples"])
        if retention:
            index = SUPPORTS.index(s)
            output["bandpower_reference_mean"] = self.reference_means[index]
            output["bandpower_reference_risk"] = self.reference_risks[index]
        return output

    def forward(self, x_uv: torch.Tensor, xyz: torch.Tensor | None, *, support_seconds: int,
                measurement: dict | None = None, mask_generator: torch.Generator | None = None,
                mask_fraction: float = MASK_FRACTION) -> dict:
        """Training forward at one support (retention targets included).

        ``measurement`` replaces ``xyz`` for signed derivations (``signed_measurement``). Every valid
        chart coordinate is visible unless ``mask_generator`` is given: then ``chart_unit_mask``
        draws the hidden coordinates (``mask_fraction`` of each band's units) once K is known."""
        return self._run(x_uv, xyz, support_seconds, True, measurement, mask_generator, mask_fraction)

    def loss(self, output: Mapping) -> dict[str, torch.Tensor]:
        """Shape MSE over every valid coordinate + 0.25 scale MSE, fixed-reference retention, slot auxiliary.

        With hidden coordinates the shape term is the MSE over hidden ones plus 0.25 times the MSE
        over visible ones (trivial: the same of the zero predictor); ``mask_*`` terms report the
        hidden unit fraction of the support and, per family (diagonal, Re, Im), the hidden error
        over the zero predictor. A batch without any valid band has no objective: zero terms.
        """
        if output["view_missing"]:
            zero = output["hidden"].new_zeros(())
            return {"loss": zero, "trivial_loss": zero.clone()}
        valid = output["valid"]
        prediction, target = output["shape_prediction"].float(), output["shape_target"].float()
        selected = valid.unsqueeze(-1).expand_as(target)
        error, reference = (prediction - target).square(), target.square()
        mask_terms = {}
        if output.get("hidden_units") is None:
            shape_loss = error[selected].mean()
            shape_trivial = reference[selected].mean()
        else:
            hidden = selected & output["hidden_units"][:, None]
            visible = selected & ~hidden
            shape_loss = selected_mean(error, hidden) + VISIBLE_LOSS_WEIGHT * selected_mean(error, visible)
            shape_trivial = selected_mean(reference, hidden) + VISIBLE_LOSS_WEIGHT * selected_mean(reference, visible)
            mask_terms = _chart_mask_terms(error, reference, hidden, output["hidden_units"], output["support_seconds"])
        scale_target = output["scale_target"].float()
        scale_loss = (output["scale_prediction"].float() - scale_target).square()[valid].mean()
        trivial = shape_trivial + SCALE_LOSS_WEIGHT * scale_target.square()[valid].mean()
        base = {"loss": shape_loss + SCALE_LOSS_WEIGHT * scale_loss, "trivial_loss": trivial.detach()}
        terms = bandpower_retention_terms(base, prediction=output["bandpower_prediction"],
                                          target=output["bandpower_target"], valid=output["bandpower_valid"],
                                          weight=output["hidden"].new_tensor(RETENTION_WEIGHT, dtype=torch.float32),
                                          reference_mean=output["bandpower_reference_mean"],
                                          reference_risk=output["bandpower_reference_risk"])
        terms.update(shape_loss=shape_loss.detach(), scale_loss=scale_loss.detach(), **mask_terms)
        return add_slot_loss(terms, self._slot_loss(output) if self.training else None)

    def _slot_loss(self, output: Mapping) -> torch.Tensor:
        """Slot auxiliary over the detached summary and scale states (no gradient into the encoder)."""
        hidden, support = output["hidden"], output["support_seconds"]
        atoms, bands = hidden.shape[1:3]
        seconds = (torch.arange(atoms, device=hidden.device)[:, None] + 1) * support / 2
        frequency = hidden.new_tensor(BAND_CENTRES_HZ)[None, :bands]
        coords = state_coordinates((atoms, bands), hidden.device, seconds=seconds, support_seconds=support,
                                   frequency=frequency)
        summary = flatten_states(hidden.detach(), coords, output["valid"])
        scale_coords = summary[1].clone()
        scale_coords[..., 7] = 1
        scale = (output["scale_hidden"].detach().reshape(hidden.shape[0], -1, hidden.shape[-1]), scale_coords,
                 summary[2])
        return slot_loss(self.latent_interface, [summary, scale])

    def encode(self, x_uv: torch.Tensor, xyz: torch.Tensor | None, *, support_seconds: int,
               measurement: dict | None = None) -> dict[str, torch.Tensor]:
        """Export ``representation [B, P, 6, (K + 2)·192]`` (anchor node/pair states, summary, scale)."""
        output = self._run(x_uv, xyz, support_seconds, False, measurement)
        valid = output["valid"]
        return {
            "representation": output["representation"],
            "dense": output["hidden"],
            "dense_scale": output["scale_hidden"],
            "valid": valid,
            "actual_anchors": output["actual_anchors"],
            "availability": valid.flatten(1).any(-1),
            "tail_uncovered_samples": output["tail_uncovered_samples"],
        }


# ---------------------------------------------------------------- statistics

def table_from_moments(chart: Moments, scale: Moments, anchors: int, support_seconds: int) -> dict:
    """Table row: per-band shape mean, per-family (diagonal / real / imaginary) RMS, scale mean and RMS."""
    if chart.count < 2:
        raise ValueError("statistics need at least two rows")
    mean, rms, count = chart.finish()
    scale_mean, scale_rms, scale_count = scale.finish()
    if count != scale_count:
        raise ValueError("shape and scale populations differ")
    mean, variance = mean.reshape(BANDS, anchors * anchors), rms.reshape(BANDS, -1).square()
    pairs = anchors * (anchors - 1) // 2
    family = torch.stack((variance[:, :anchors].mean(-1).sqrt(), variance[:, anchors:anchors + pairs].mean(-1).sqrt(),
                          variance[:, anchors + pairs:].mean(-1).sqrt()), -1).clamp_min(1e-6)
    return dict(support_seconds=int(support_seconds), shape_mean=mean, shape_family_rms=family,
                scale_mean=scale_mean, scale_rms=scale_rms, count=count, anchors=anchors)


@torch.no_grad()
def atom_rows(model: RelationModel, x_uv: torch.Tensor, xyz: torch.Tensor | None, support_seconds: int,
              *, retention: bool = True, measurement: dict | None = None) -> dict:
    """Statistics rows of one batch at one support, from a single operator call.

    ``chart [N, 6·K²]`` and ``scale [N, 6]``: unstandardised shape chart and log q of fully
    valid atoms; ``retention [M, 5]``: float64 channel-mean log band power of atoms with at
    least one valid band; ``anchors``: K.
    """
    config = model.supports[int(support_seconds)]
    fixed = relation_operator(x_uv, xyz, config, measurement=measurement)
    anchors = int(fixed["csd"].shape[-1])
    chart, scale = shape_and_scale(fixed["csd"], fixed["valid"])
    keep = fixed["valid"].all(-1)
    rows = dict(chart=chart[keep].reshape(-1, BANDS * anchors * anchors), scale=scale[keep].reshape(-1, BANDS),
                anchors=anchors)
    if retention:
        atoms = waveform_atoms(x_uv, config)
        values, valid = channel_mean_log_band_power(atoms, patch_samples=config.parent_samples,
                                                    window_samples=config.parent_samples)
        keep = fixed["valid"].any(-1).flatten() & valid.expand(atoms.shape[0], -1).flatten()
        rows["retention"] = values.flatten(0, 1)[keep].double()
    return rows


def fit_table(model: RelationModel, x_uv: torch.Tensor, xyz: torch.Tensor, support_seconds: int) -> dict:
    """Fit one table from unlabelled training rows of one montage (e.g. a K = 7 LOSO fold).

    Install it with ``model.add_table(row)``.
    """
    rows = atom_rows(model, x_uv, xyz, support_seconds, retention=False)
    chart, scale = Moments(BANDS * rows["anchors"] ** 2), Moments(BANDS)
    chart.update(rows["chart"])
    scale.update(rows["scale"])
    return table_from_moments(chart, scale, rows["anchors"], support_seconds)


@torch.no_grad()
def fit_statistics(model: RelationModel, batches: Callable[[], Iterable[tuple[torch.Tensor, torch.Tensor, int]]],
                   measurements: Mapping[int, dict] | None = None) -> dict:
    """Two passes over a replayable training stream of ``(x_uv, xyz, bucket)``.

    Pass one: pooled tables for every (support, K) that occurs and the per-support
    retention mean; pass two: the retention Huber risk about that mean. Buckets in
    ``measurements`` are read through their signed measurement instead of ``xyz``.
    Installs and returns the statistics dict.
    """
    measurements = {int(k): v for k, v in (measurements or {}).items()}
    pooled: dict[tuple, tuple[Moments, Moments]] = {}
    reference = {s: Moments(5) for s in SUPPORTS}
    for x, xyz, bucket in batches():
        measurement = measurements.get(int(bucket))
        if measurement is not None:
            xyz = None
        for s in SUPPORTS:
            if x.shape[-1] < s * 256:
                continue
            rows = atom_rows(model, x, xyz, s, measurement=measurement)
            anchors = rows["anchors"]
            chart, scale = pooled.setdefault((s, anchors), (Moments(BANDS * anchors * anchors), Moments(BANDS)))
            chart.update(rows["chart"])
            scale.update(rows["scale"])
            reference[s].update(rows["retention"])
    means = {s: reference[s].total / reference[s].count for s in SUPPORTS}
    losses, counts = {s: 0. for s in SUPPORTS}, {s: 0 for s in SUPPORTS}
    for x, xyz, bucket in batches():
        measurement = measurements.get(int(bucket))
        if measurement is not None:
            xyz = None
        for s in SUPPORTS:
            if x.shape[-1] < s * 256:
                continue
            values = atom_rows(model, x, xyz, s, measurement=measurement)["retention"]
            losses[s] += float(F.smooth_l1_loss(values, means[s].to(values.device).expand_as(values), reduction="sum"))
            counts[s] += values.shape[0]
    statistics = dict(
        pooled=[table_from_moments(*pooled[(s, k)], k, s) for s, k in sorted(pooled)],
        retention=[dict(support_seconds=s, mean=means[s], huber_risk=losses[s] / (5 * counts[s]), count=counts[s])
                   for s in SUPPORTS],
        measurements=measurements)
    model.install_statistics(statistics)
    return statistics
