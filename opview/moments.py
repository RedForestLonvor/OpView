"""Float64 running moments of a ``[N, width]`` stream, used to fit target statistics."""
from __future__ import annotations

import torch


class Moments:
    """Sums and squares on the CPU in float64."""

    def __init__(self, width: int) -> None:
        self.count = 0
        self.total = torch.zeros(width, dtype=torch.float64)
        self.square = torch.zeros_like(self.total)

    def update(self, values: torch.Tensor) -> None:
        if values.shape[0] == 0:
            return
        clean = values.detach().to(dtype=torch.float64)
        if not bool(torch.isfinite(clean).all()):
            raise ValueError("statistics received NaN or infinity")
        self.count += int(clean.shape[0])
        self.total += clean.sum(dim=0).cpu()
        self.square += clean.square().sum(dim=0).cpu()

    def absorb(self, other: "Moments") -> None:
        self.count += other.count
        self.total += other.total
        self.square += other.square

    def finish(self, minimum_scale: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Mean and standard deviation (floored at ``minimum_scale``), as float32."""
        mean = self.total / self.count
        variance = (self.square / self.count - mean.square()).clamp_min(0.0)
        return mean.float(), variance.sqrt().clamp_min(torch.tensor(minimum_scale, dtype=torch.float64)).float(), self.count

    def finish_global_scale(self, minimum_scale: float = 1e-6) -> tuple[torch.Tensor, float, int]:
        """Mean (float32) and one scalar scale: the root mean variance over the width, floored."""
        mean = self.total / self.count
        variance = (self.square / self.count - mean.square()).clamp_min(0.0)
        return mean.float(), max(float(variance.mean().sqrt().item()), float(minimum_scale)), self.count

    def finish_with_second(self, minimum_scale: float = 1e-6
                           ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Mean, raw second moment and floored standard deviation, as float32."""
        mean = self.total / self.count
        second = self.square / self.count
        scale = (second - mean.square()).clamp_min(0.0).sqrt().clamp_min(torch.tensor(minimum_scale, dtype=torch.float64))
        return mean.float(), second.float(), scale.float(), self.count
