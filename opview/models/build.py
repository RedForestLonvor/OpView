"""Build view models (and controls) from a config, seeded initialisation, and loading of released checkpoints.

A released checkpoint is ``{view, resolved_config, target_statistics, model, global_step}``;
``resolved_config["model"]`` holds the constructor arguments.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

import torch
from torch import nn

from .dynamics import DynamicsModel
from .frequency import FrequencyModel
from .frequency_target import FrequencyTargetModel
from .projective import ProjectiveModel
from .relation import RelationModel
from .waveform import WaveformModel

MODELS: dict[str, type[nn.Module]] = {
    "waveform": WaveformModel,
    "dynamics": DynamicsModel,
    "frequency": FrequencyModel,
    "relation": RelationModel,
    "projective": ProjectiveModel,
}
# Controls: not views of the model, but built, trained, loaded and exported under their name like one.
CONTROLS: dict[str, type[nn.Module]] = {
    "frequency_target": FrequencyTargetModel,
}


def build_model(view: str, config: Mapping) -> nn.Module:
    """Construct an untrained model of a view or control from ``config["model"]`` (initialised by the global RNG)."""
    models = {**MODELS, **CONTROLS}
    if view not in models:
        raise ValueError(f"unknown view {view!r}; expected one of {sorted(models)}")
    return models[view](**config["model"])


def random_init(view: str, config: Mapping, seed: int = 0) -> nn.Module:
    """An untrained model whose parameters depend only on ``seed`` (the caller's RNG is left untouched)."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        return build_model(view, config)


def load(path: str | Path, device: str | torch.device = "cpu") -> tuple[str, nn.Module, dict]:
    """Load a released checkpoint, frozen in eval mode: ``(view, model, resolved_config)``."""
    return from_payload(torch.load(path, map_location="cpu", weights_only=True), device)


def from_payload(payload: Mapping, device: str | torch.device = "cpu") -> tuple[str, nn.Module, dict]:
    """``load`` of a checkpoint payload already in memory (``opview.hub`` rebuilds one from a Hugging Face folder)."""
    view, config = payload["view"], payload["resolved_config"]
    model = build_model(view, config)
    model.install_statistics(payload["target_statistics"])
    model.load_state_dict(payload["model"], strict=True)
    # requires_grad off as in the original loaders: it selects the same CPU matmul kernels.
    model.to(device).eval().requires_grad_(False)
    return view, model, config
