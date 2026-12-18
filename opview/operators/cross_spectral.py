"""Relation operator: reference-free anchor projection, then band-mean Welch cross-spectra.

Each support (1, 2 or 4 s) cuts the input into complete atoms with a half-atom hop,
projects the channels onto ``K = min(K_support, C - 1)`` zero-sum anchor patterns
and estimates one complex ``K x K`` cross-spectral density per atom and band
(periodic Hann, constant detrend, one-sided density, float64). Signed derivations
without point positions use the same anchors evaluated at their endpoints
(``derivation_basis``, ``K = min(K_support, rank)``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .amplitude import amplitude_coordinates

RATE_HZ = 256.0
RELATION_BANDS_HZ: tuple[tuple[float, float], ...] = (
    (0.5, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0), (45.0, 75.0),
)
WELCH_SECONDS = {1: 0.5, 2: 1.0, 4: 4.0}
ANCHOR_WIDTH = 0.45
MAXIMUM_BASIS_CONDITION = 1e8
RELATIVE_RIDGE = 1e-3
MINIMUM_TRACE = 1e-12


@dataclass(frozen=True)
class SupportConfig:
    """One atom length, its Welch segment length (50 % overlap) and anchor cap."""

    support_seconds: int
    segment_seconds: float
    anchors: int

    @property
    def parent_samples(self) -> int:
        return int(round(self.support_seconds * RATE_HZ))

    @property
    def segment_samples(self) -> int:
        return int(round(self.segment_seconds * RATE_HZ))

    @property
    def step_samples(self) -> int:
        return self.segment_samples - self.segment_samples // 2

    @property
    def segment_count(self) -> int:
        return 1 + (self.parent_samples - self.segment_samples) // self.step_samples

    @property
    def atom_hop_samples(self) -> int:
        return self.parent_samples // 2


def band_bin_mask(segment_samples: int, device=None) -> torch.Tensor:
    """``[6, F]`` rFFT-bin membership: bands ``[low, high)``, the last one closed."""
    frequency = torch.fft.rfftfreq(segment_samples, d=1.0 / RATE_HZ, device=device, dtype=torch.float64)
    final = len(RELATION_BANDS_HZ) - 1
    masks = []
    for index, (low, high) in enumerate(RELATION_BANDS_HZ):
        upper = frequency <= high if index == final else frequency < high
        masks.append((frequency >= low) & upper)
    return torch.stack(masks, dim=0)


def support_config(support_seconds: int, max_anchors: int = 12) -> SupportConfig:
    """Anchor cap = min(max_anchors, fewest bins in a band x Welch segments)."""
    low = SupportConfig(int(support_seconds), WELCH_SECONDS[int(support_seconds)], 2)
    count = int(band_bin_mask(low.segment_samples).sum(-1).min()) * low.segment_count
    return SupportConfig(low.support_seconds, low.segment_seconds, min(int(max_anchors), count))


def fibonacci_anchors(count: int, *, device=None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """``[count, 3]`` fixed points on the upper unit hemisphere."""
    index = torch.arange(count, device=device, dtype=dtype)
    golden_angle = torch.pi * (3.0 - torch.tensor(5.0, device=device, dtype=dtype).sqrt())
    height = 1.0 - 0.9 * index / max(count - 1, 1)
    radius = (1.0 - height.square()).clamp_min(0.0).sqrt()
    angle = golden_angle * index
    return torch.stack((radius * angle.cos(), radius * angle.sin(), height), dim=-1)


def anchor_basis(coordinates: torch.Tensor, anchors: int) -> torch.Tensor:
    """``W [C, K]`` (float64): Gaussian RBFs of electrode directions around Fibonacci anchors,
    projected off the common mode and symmetrically whitened (``W.T @ 1 = 0``)."""
    channels = coordinates.shape[0]
    if coordinates.shape != (channels, 3) or not bool(torch.isfinite(coordinates).all()):
        raise ValueError("coordinates must be finite [C, 3]")
    if not 2 <= anchors <= channels - 1:
        raise ValueError(f"{anchors} anchors need at least {anchors + 1} channels")
    coordinate64 = coordinates.to(dtype=torch.float64)
    radius = torch.linalg.vector_norm(coordinate64, dim=-1, keepdim=True)
    if bool((radius <= torch.finfo(torch.float64).eps).any()):
        raise ValueError("every sensor coordinate must have non-zero radius")
    unit = coordinate64 / radius
    centres = fibonacci_anchors(anchors, device=unit.device, dtype=unit.dtype)
    raw = torch.exp(-0.5 * (torch.cdist(unit, centres) / ANCHOR_WIDTH).square())
    ones = torch.ones(channels, 1, device=unit.device, dtype=torch.float64)
    projector = torch.eye(channels, device=unit.device, dtype=torch.float64) - (ones @ ones.transpose(0, 1)) / channels
    centred = projector @ raw
    singular = torch.linalg.svdvals(centred)
    rank = int((singular > max(centred.shape) * torch.finfo(torch.float64).eps * singular[0]).sum().item())
    condition = float((singular[0] / singular[-1]).item())
    if rank != anchors or not math.isfinite(condition) or condition > MAXIMUM_BASIS_CONDITION:
        raise ValueError(f"montage cannot support {anchors} anchors (rank {rank}, condition {condition:.3g})")
    basis = centred
    # Whiten, re-project onto the zero-sum subspace and whiten again.
    for _ in range(2):
        eigenvalues, eigenvectors = torch.linalg.eigh(basis.transpose(0, 1) @ basis)
        inverse_root = (eigenvectors * eigenvalues.rsqrt().unsqueeze(0)) @ eigenvectors.transpose(0, 1)
        basis = projector @ (basis @ inverse_root)
    return basis


def derivation_basis(endpoint_xyz: torch.Tensor, incidence: torch.Tensor, anchors: int) -> torch.Tensor:
    """``[C, K]`` (float64) basis of signed derivations ``y = B v``: the polar factor of ``B Φ``,
    where ``Φ`` are the anchor RBFs at the endpoints ``[E, 3]`` and ``B [C, E]`` holds one +1
    and one -1 per row. No average reference and no invented row positions."""
    if endpoint_xyz.ndim != 2 or endpoint_xyz.shape[1] != 3 or incidence.ndim != 2 \
            or incidence.shape[1] != len(endpoint_xyz):
        raise ValueError("a derivation needs endpoints [E, 3] and incidence [C, E]")
    b = incidence.to(device=endpoint_xyz.device, dtype=torch.float64)
    if not bool(((b == 1).sum(1) == 1).all() & ((b == -1).sum(1) == 1).all() & ((b == 0) | (b == 1) | (b == -1)).all()):
        raise ValueError("each derivation row needs one positive and one negative endpoint")
    k = min(int(anchors), int(torch.linalg.matrix_rank(b)))
    if k < 2:
        raise ValueError("signed derivations need at least two observable relation modes")
    xyz = endpoint_xyz.to(torch.float64)
    radius = torch.linalg.vector_norm(xyz, dim=-1, keepdim=True)
    if bool((radius <= torch.finfo(torch.float64).eps).any()):
        raise ValueError("endpoint radius must be positive")
    centres = fibonacci_anchors(k, device=xyz.device, dtype=xyz.dtype)
    design = b @ torch.exp(-.5 * (torch.cdist(xyz / radius, centres) / ANCHOR_WIDTH).square())
    u, singular, vh = torch.linalg.svd(design, full_matrices=False)
    tolerance = max(design.shape) * torch.finfo(torch.float64).eps * singular[0]
    condition = float(singular[0] / singular[-1])
    if int((singular > tolerance).sum()) != k or not math.isfinite(condition) or condition > MAXIMUM_BASIS_CONDITION:
        raise ValueError("derivation anchor design is rank deficient or ill-conditioned")
    return u @ vh


def welch_band_csd(segments: torch.Tensor, segment_samples: int) -> torch.Tensor:
    """``[B, P, M, K, N]`` real segments -> ``[B, P, 6, K, K]`` complex128 band-mean density."""
    working = segments.to(dtype=torch.float64)
    working = working - working.mean(dim=-1, keepdim=True)
    window = torch.hann_window(segment_samples, periodic=True, device=working.device, dtype=torch.float64)
    spectrum = torch.fft.rfft(working * window, dim=-1)
    spectrum = spectrum / math.sqrt(RATE_HZ * float(window.square().sum().item()))
    one_sided = torch.ones(spectrum.shape[-1], device=spectrum.device, dtype=torch.float64)
    if segment_samples % 2 == 0:
        one_sided[1:-1] = math.sqrt(2.0)
    else:
        one_sided[1:] = math.sqrt(2.0)
    spectrum = spectrum * one_sided.to(spectrum.dtype)
    segment_count = spectrum.shape[2]
    estimates = []
    for mask in band_bin_mask(segment_samples, device=spectrum.device):
        selected = spectrum[..., mask]
        estimate = torch.einsum("...mkf,...mlf->...kl", selected, selected.conj()) / float(
            segment_count * int(mask.sum().item()))
        estimates.append((0.5 * (estimate + estimate.conj().transpose(-1, -2))).to(torch.complex128))
    return torch.stack(estimates, dim=2)


def ridge_validity(csd: torch.Tensor) -> torch.Tensor:
    """Bands whose CSD is finite, has trace > 1e-12 and is positive definite after the
    trace-relative ridge ``1e-3 · trace / K``."""
    working = csd.to(torch.complex128)
    working = 0.5 * (working + working.conj().transpose(-1, -2))
    finite = torch.isfinite(working.real).all(dim=(-2, -1)) & torch.isfinite(working.imag).all(dim=(-2, -1))
    raw_trace = torch.diagonal(working, dim1=-2, dim2=-1).real.sum(dim=-1)
    valid = finite & torch.isfinite(raw_trace) & (raw_trace > MINIMUM_TRACE)
    trace = torch.where(valid, raw_trace, torch.zeros_like(raw_trace))
    size = working.shape[-1]
    identity = torch.eye(size, device=working.device, dtype=torch.complex128).expand_as(working)
    safe = torch.where(valid[..., None, None], working, identity)
    ridge = torch.where(valid, RELATIVE_RIDGE * trace / size, torch.zeros_like(trace))
    hpd = safe + ridge[..., None, None].to(safe.dtype) * identity
    hpd = torch.where(valid[..., None, None], hpd, identity)
    hpd = 0.5 * (hpd + hpd.conj().transpose(-1, -2))
    eigenvalues = torch.linalg.eigvalsh(hpd)
    return valid & torch.isfinite(eigenvalues).all(dim=-1) & (eigenvalues[..., 0] > 0)


def waveform_atoms(waveform: torch.Tensor, config: SupportConfig) -> torch.Tensor:
    """Complete atoms with a half-atom hop, carrier-major: ``[B * P, C, atom]``."""
    atoms = waveform.unfold(-1, config.parent_samples, config.atom_hop_samples)
    return atoms.permute(0, 2, 1, 3).reshape(-1, waveform.shape[1], config.parent_samples)


def relation_operator(waveform_uv: torch.Tensor, coordinates: torch.Tensor | None, config: SupportConfig, *,
                      measurement: dict | None = None) -> dict[str, torch.Tensor]:
    """Microvolt ``[B, C, T]`` and ``[C, 3]`` point coordinates (or, instead, a signed
    ``measurement`` with ``endpoint_xyz`` and ``incidence``) -> ``csd [B, P, 6, K, K]``, ``valid``.

    Also returns ``atom_start_samples [P]`` and ``tail_uncovered_samples`` (samples after
    the last complete atom). Inputs shorter than one atom are refused, never padded.
    """
    if waveform_uv.ndim != 3 or waveform_uv.shape[0] < 1:
        raise ValueError("waveform must be a non-empty [B, C, T] tensor")
    if not bool(torch.isfinite(waveform_uv).all()):
        raise ValueError("waveform contains NaN or infinity")
    batch, channels, samples = waveform_uv.shape
    atom, hop = config.parent_samples, config.atom_hop_samples
    if samples < atom:
        raise ValueError(f"no complete {atom}-sample atom; no padding is permitted")
    if measurement is None:
        if coordinates is None or coordinates.shape != (channels, 3):
            raise ValueError(f"point coordinates must have shape ({channels}, 3)")
        anchors = min(config.anchors, channels - 1)
        if anchors < 2:
            raise ValueError("relation needs at least 3 channels")
        basis = anchor_basis(coordinates, anchors)
    else:
        if coordinates is not None:
            raise ValueError("signed derivations must not also carry point coordinates")
        incidence = torch.as_tensor(measurement["incidence"], device=waveform_uv.device, dtype=torch.float64)
        if incidence.shape[0] != channels:
            raise ValueError("the measurement does not match the waveform rows")
        basis = derivation_basis(torch.as_tensor(measurement["endpoint_xyz"], device=waveform_uv.device,
                                                 dtype=torch.float64), incidence, config.anchors)
        anchors = basis.shape[-1]
    stacked = waveform_atoms(waveform_uv, config)
    parents = stacked.shape[0] // batch
    projected = torch.einsum("ck,bct->bkt", basis, amplitude_coordinates(stacked.to(torch.float64)))
    # One atom per row, split into overlapping Welch segments: [B*P, 1, M, K, N].
    segments = projected.reshape(projected.shape[0], anchors, 1, atom).permute(0, 2, 1, 3)
    segments = segments.unfold(-1, config.segment_samples, config.step_samples).permute(0, 1, 3, 2, 4).contiguous()
    csd = welch_band_csd(segments, config.segment_samples)
    valid = ridge_validity(csd)
    starts = torch.arange(parents, device=waveform_uv.device, dtype=torch.long) * hop
    return {
        "csd": csd.reshape(batch, parents, *csd.shape[2:]),
        "valid": valid.reshape(batch, parents, *valid.shape[2:]),
        "atom_start_samples": starts,
        "tail_uncovered_samples": samples - (int(starts[-1]) + atom),
    }
