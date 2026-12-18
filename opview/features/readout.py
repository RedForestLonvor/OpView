"""The fixed-width readout of one view and arm: token blocks of a window batch through the count sketch.

Arms: ``T`` (trained checkpoint), ``RC`` (same architecture, ``random_init(view, config, config["seed"])``,
i.e. the initialisation training started from, with the checkpoint's target statistics) and ``O`` (the
view's operator, ``operator_blocks``). T and RC share the encoder block widths and hash namespaces;
each arm has its own calibration (``encoder`` for T, ``random`` for RC, ``operator`` for O), fitted on
the same pretraining windows. Frequency calibrations are kept per atom and Relation calibrations per
support, because those views have atom- or support-specific parameters.

Relation reads either the longest support that tiles the window (bare block names, ``anchor``) or
every support of 4, 2 and 1 s (one set of blocks per support, ``anchor@support4``; a support that does
not tile the window keeps its blocks with no token). Its operator arm reads per-band mean and std over
atoms (``pooled``) or every atom's state (``local``).

Each family (``encoder`` for T and RC, ``operator`` for O) of each view applies its calibration with
``standardize`` ``dimension`` (per-dimension centre and scale) or ``none`` (no centre, one RMS scale per
block; ``count_sketch.standardization``), set per family and view in ``sketch.standardize``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np
import torch
from torch import nn

from ..models.build import load, random_init
from .count_sketch import (STANDARDIZE, Calibration, namespace, project_tokens_torch, sketch, standardization,
                           token_keys)
from .export import TokenBlock, encode
from .operator_blocks import operator_tokens

ARMS = ("T", "RC", "O")
CALIBRATION_ARM = {"T": "encoder", "RC": "random", "O": "operator"}   # calibration file section
FAMILY = {"T": "encoder", "RC": "encoder", "O": "operator"}            # block widths and hash namespaces
FREQUENCY_ATOMS = (1024, 512, 256)
RELATION_SUPPORTS = (4, 2, 1)


def window_options(view: str, samples: int, supports: str = "all") -> dict:
    """Encoder options for whole windows of ``samples``: the largest Frequency atom that tiles the window;
    the Relation supports s whose half-overlapping atoms cover it exactly (T ≥ 256s, (T − 256s) divisible
    by 128s), ``{"supports": (...)}`` for ``all`` or ``{"support_seconds": s}`` for the ``longest``."""
    if view == "frequency":
        atoms = [a for a in FREQUENCY_ATOMS if samples % a == 0]
        if not atoms:
            raise ValueError(f"no frequency atom tiles {samples} samples")
        return {"atom_samples": atoms[0]}
    if view == "relation":
        tiling = tuple(s for s in RELATION_SUPPORTS if samples >= 256 * s and (samples - 256 * s) % (128 * s) == 0)
        if not tiling:
            raise ValueError(f"no relation support covers {samples} samples")
        if supports not in ("all", "longest"):
            raise ValueError(f"unknown relation supports {supports!r}")
        return {"supports": tiling} if supports == "all" else {"support_seconds": tiling[0]}
    return {}


def arm_options(view: str, arm: str, samples: int, relation: Mapping | None = None) -> dict:
    """The options of one arm for windows of ``samples``; the operator arm reads other views whole. Relation
    reads the switches ``relation["encoder_supports"]`` or ``["operator_supports"]`` (``all`` or ``longest``)
    and, for the operator arm, ``["operator_states"]`` (``local`` or ``pooled``)."""
    if view != "relation":
        return {} if arm == "O" else window_options(view, samples)
    options = window_options(view, samples, relation[f"{FAMILY[arm]}_supports"])
    return dict(options, states=relation["operator_states"]) if arm == "O" else options


def standardize_setting(settings: Mapping, view: str, arm: str) -> str:
    """``sketch.standardize.<family>.<view>`` of the eval config's ``sketch`` section for this arm's family;
    ``dimension`` when the config does not name it."""
    value = settings.get("standardize", {}).get(FAMILY[arm], {}).get(view, "dimension")
    if value not in STANDARDIZE:
        raise ValueError(f"sketch.standardize.{FAMILY[arm]}.{view} must be one of {STANDARDIZE}, not {value!r}")
    return value


def block_widths(table: Mapping, options: Mapping) -> dict[str, int]:
    """Block widths of one view and family for these options: Relation's operator table is chosen by its
    ``states``, and with ``supports`` every block is read once per support (``anchor@support4``, ...)."""
    if "states" in options:
        table = table[options["states"]]
    if "supports" in options:
        return {f"{block}@support{s}": int(width) for s in RELATION_SUPPORTS for block, width in table.items()}
    return {block: int(width) for block, width in table.items()}


def calibration_key(block: str, options: Mapping) -> str:
    """``dense@atom256``, ``anchor@support4`` or the bare block name (blocks read per support carry it)."""
    if "atom_samples" in options:
        return f"{block}@atom{int(options['atom_samples'])}"
    if "support_seconds" in options:
        return f"{block}@support{int(options['support_seconds'])}"
    return block


def load_arm(view: str, arm: str, checkpoint: str | Path, device: str | torch.device) -> tuple[nn.Module | None, dict]:
    """``(model, resolved_config)``; the O arm has no model."""
    if arm == "T":
        loaded_view, model, config = load(checkpoint, device)
        if loaded_view != view:
            raise ValueError(f"{checkpoint} holds {loaded_view}, not {view}")
        return model, config
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload["view"] != view:
        raise ValueError(f"{checkpoint} holds {payload['view']}, not {view}")
    config = payload["resolved_config"]
    if arm == "O":
        return None, config
    if arm != "RC":
        raise ValueError(f"unknown arm {arm!r}")
    model = random_init(view, config, int(config["seed"]))
    model.install_statistics(payload["target_statistics"])
    return model.to(device).eval().requires_grad_(False), config


def _empty(block: TokenBlock) -> TokenBlock:
    """The same block with no token."""
    return TokenBlock(block.states[:, :0], block.valid[:, :0], None if block.xyz is None else block.xyz[:0],
                      block.index[:0])


def arm_tokens(view: str, arm: str, model: nn.Module | None, config: Mapping, x_uv: torch.Tensor,
               xyz: torch.Tensor | None, options: Mapping) -> dict:
    """The token blocks of one batch: the encoder's export (T, RC) or the operator's (O).

    ``options`` may carry a Relation ``measurement`` (signed derivations, read with ``xyz`` None). With
    Relation ``supports``, one encoder or operator pass per listed support gives blocks ``<block>@support<s>``
    for every s of 4, 2 and 1; a support not listed gets the same blocks with no token."""
    if "supports" in options:
        single = {key: value for key, value in options.items() if key != "supports"}
        read = {s: arm_tokens(view, arm, model, config, x_uv, xyz, dict(single, support_seconds=s))
                for s in options["supports"]}
        first = read[options["supports"][0]]
        return {f"{name}@support{s}": block for s in RELATION_SUPPORTS
                for name, block in (read[s] if s in read else {n: _empty(b) for n, b in first.items()}).items()}
    with torch.no_grad():
        if arm == "O":
            return operator_tokens(view, x_uv, xyz, support_seconds=options.get("support_seconds"),
                                   max_anchors=int(config["model"].get("max_anchors", 12)),
                                   measurement=options.get("measurement"), states=options.get("states", "local"))
        return encode(view, model, x_uv, xyz, **options)["tokens"]


class Readout:
    """Sketch of one view and arm with frozen calibrations, block widths and seed; ``options`` are the arm's
    (``arm_options``), ``standardize`` how every block's calibration is applied (``standardize_setting``)."""

    def __init__(self, view: str, arm: str, calibration: Mapping[str, Mapping[str, Calibration]],
                 widths: Mapping[str, Mapping[str, Mapping]], seed: int, options: Mapping,
                 standardize: str = "dimension") -> None:
        self.view, self.arm, self.seed, self.standardize = view, arm, int(seed), standardize
        self.calibration_arm, self.family = CALIBRATION_ARM[arm], FAMILY[arm]
        self.tables: dict = {}   # hash tables of ``differentiable`` per montage, window and device
        self.options = dict(options)
        self.widths = block_widths(widths[self.family][view], self.options)
        if self.calibration_arm not in calibration:
            raise KeyError(f"{view} {arm}: the calibration file has no {self.calibration_arm!r} section")
        table = calibration[self.calibration_arm]
        self.calibration = {}
        for block in self.widths:
            key = calibration_key(block, self.options)
            if key not in table:
                raise KeyError(f"{view} {arm}: no calibration {key!r}")
            self.calibration[block] = standardization(table[key], standardize)

    @property
    def width(self) -> int:
        return sum(self.widths.values())

    def __call__(self, tokens: Mapping) -> tuple[np.ndarray, dict[str, int]]:
        return sketch(self.view, tokens, self.widths, self.calibration, seed=self.seed, arm=self.family)

    def differentiable(self, tokens: Mapping) -> torch.Tensor:
        """The columns of ``__call__`` as float32 ``[B, width]`` on the tokens' device, with gradients into the token
        states (``count_sketch.project_tokens_torch``)."""
        if set(self.widths) != set(tokens):
            raise ValueError(f"{self.view}: widths {sorted(self.widths)} do not name the blocks {sorted(tokens)}")
        return torch.cat([project_tokens_torch(tokens[name].states, token_keys(self.view, tokens[name]),
                                               tokens[name].valid, seed=self.seed, k=int(width), tables=self.tables,
                                               block=namespace(self.view, name, self.family),
                                               calibration=self.calibration[name])
                          for name, width in self.widths.items()], dim=1)
