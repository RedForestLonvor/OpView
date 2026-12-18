"""Band-power retention term of Waveform, Dynamics, Relation and Projective (Frequency has none).

``loss = pretext + w · pretext_trivial · retention / retention_reference``, where the
reference is either the batch's per-band mean predictor (W, D) or a fixed
training-fitted mean and Huber risk (R, P).
"""
from __future__ import annotations

from typing import Mapping

import torch
from torch.nn import functional as F

from .trunk import masked_average

RETENTION_WEIGHT = 0.2
RETENTION_TRIVIAL_FLOOR = 1e-3


def bandpower_retention_terms(base: Mapping[str, torch.Tensor], *, prediction: torch.Tensor,
                              target: torch.Tensor, valid: torch.Tensor, weight: torch.Tensor,
                              reference_mean: torch.Tensor | None = None,
                              reference_risk: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """Combine a pretext's ``loss``/``trivial_loss`` with the retention Huber term.

    ``prediction`` and ``target`` are ``[..., K]``; ``valid`` is bool over
    ``target.shape[:-1]``. Without any valid position the pretext loss is kept and
    the head is tied to the graph by a zero term.
    """
    prediction = prediction.float()
    target = target.float()
    pretext_loss = base["loss"]
    pretext_trivial = base["trivial_loss"].detach()
    weight = weight.to(pretext_loss)
    terms = {"pretext_loss": pretext_loss.detach(), "pretext_trivial_loss": pretext_trivial}
    if reference_mean is not None:
        reference_mean = reference_mean.to(target)
        reference_risk = reference_risk.to(target)
    if not bool(valid.any()):
        terms.update(loss=pretext_loss + 0.0 * prediction.sum(), trivial_loss=pretext_trivial)
        return terms
    expanded = valid.unsqueeze(-1).expand_as(target)
    retention = masked_average(F.smooth_l1_loss(prediction, target, reduction="none"), expanded)
    if reference_mean is None:
        selected = expanded.to(target.dtype)
        reduce_all = tuple(range(target.ndim - 1))
        total_weight = selected.sum(reduce_all, keepdim=True).clamp_min(1e-12)
        centre = (target * selected).sum(reduce_all, keepdim=True) / total_weight
    else:
        centre = reference_mean
    trivial_retention = masked_average(F.smooth_l1_loss(centre.expand_as(target), target, reduction="none"),
                                       expanded)
    if reference_mean is None:
        ratio = retention / trivial_retention.detach().clamp_min(RETENTION_TRIVIAL_FLOOR)
        trivial_total = pretext_trivial + weight * pretext_trivial
    else:
        ratio = retention / reference_risk
        trivial_total = pretext_trivial + weight * pretext_trivial * trivial_retention.detach() / reference_risk
    terms.update(loss=pretext_loss + weight * pretext_trivial * ratio, trivial_loss=trivial_total,
                 retention_loss=retention.detach(), retention_trivial_loss=trivial_retention.detach())
    return terms
