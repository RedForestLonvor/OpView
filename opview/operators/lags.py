"""Causal lag differences: the Dynamics view's input coordinates."""
from __future__ import annotations

from typing import Sequence

import torch

from .amplitude import amplitude_coordinates

LAGS = (1, 2, 4, 8, 16, 32, 64, 128)


def causal_difference_coordinates(waveform_uv: torch.Tensor, lags: Sequence[int] = LAGS
                                  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Current level plus past-only differences ``x[t] - x[t - l]`` in µV/10.

    Returns ``fields [B, C, 1 + L, T]`` and ``valid [1 + L, T]``; the first ``l``
    samples of difference ``l`` are zero and marked invalid.
    """
    scaled = amplitude_coordinates(waveform_uv)
    time = scaled.shape[-1]
    fields = [scaled]
    valid = [torch.ones(time, dtype=torch.bool, device=scaled.device)]
    for lag in lags:
        lag = int(lag)
        if lag < 1 or lag >= time:
            raise ValueError(f"lag {lag} must lie in [1, {time - 1}]")
        difference = torch.zeros_like(scaled)
        difference[..., lag:] = scaled[..., lag:] - scaled[..., :-lag]
        fields.append(difference)
        mask = torch.zeros(time, dtype=torch.bool, device=scaled.device)
        mask[lag:] = True
        valid.append(mask)
    return torch.stack(fields, dim=2), torch.stack(valid, dim=0)
