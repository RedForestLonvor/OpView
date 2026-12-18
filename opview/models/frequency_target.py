"""Operator-as-target control of the Frequency view: the Waveform encoder trained to predict the Frequency operator.

The Frequency view feeds its encoder the operator's output (standardised log power per channel,
one-hertz group and atom) and completes hidden units of it. This control keeps the operator and
moves it to the output. Input, tokens and encoder are the Waveform view's (``waveform.py``): the
window divided by its visible common RMS, a quarter of the channel × 250 ms atoms hidden, micro
and macro tokens, the criss-cross trunk. The target is the Frequency view's reconstruction target
(``FrequencyModel.power`` under the Frequency training tables) of the whole window, hidden samples
included. One linear head per atom size reads the macro states of an atom's seconds, and the loss
is the Frequency autoencoder's mean squared error over every bin. The Waveform objective is absent:
no spectral head, whitening metric, retention or slot auxiliary.

The encoder's input carries no absolute amplitude and the target does. The head therefore predicts
the log power of the normalised window, and the scale the tokenizer divided out is put back
analytically before the Frequency standardisation (``standardised``), so the target is a function
of what the model is given: nothing about the window's scale has to be guessed.
"""
from __future__ import annotations

from typing import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .frequency import ATOMS, GROUPS, FrequencyModel
from .waveform import MICROS_PER_MACRO, PATCH_SAMPLES, WaveformModel, visible_common_rms

# What ``WaveformModel`` builds for its own objective; the encoder does not use it.
WAVEFORM_OBJECTIVE = ("head", "bandpower_head", "latent_interface", "coefficient_realness", "spectral_taper",
                      "fixed_train_spectral_power", "fixed_train_spectral_count")


class FrequencyTargetModel(WaveformModel):
    """Waveform encoder with the Frequency operator's output as its training target.

    Config: as ``WaveformModel``. The parameters are drawn in the Waveform order before the objective's
    parts are removed, so a seed gives the Waveform view's initial encoder; ``encode`` is the Waveform
    view's. Each atom (1, 2, 4 s) has its own head (to the log power of the normalised window) and the
    Frequency view's training-fitted power table.
    """

    view = "frequency_target"

    def __init__(self, dim: int = 192, heads: int = 8, depth: int = 8, max_drop_path: float = 0.1,
                 amplitude_floor_uv: float = 0.1) -> None:
        super().__init__(dim, heads, depth, max_drop_path, amplitude_floor_uv)
        for name in WAVEFORM_OBJECTIVE:
            delattr(self, name)
        self.target_head = nn.ModuleDict()
        for atom in ATOMS:
            k = atom // PATCH_SAMPLES
            self.target_head[str(atom)] = nn.Linear(k * dim, GROUPS * k)
            for name, value in (("pair_scale", torch.ones(GROUPS * k)), ("log_power_mean", torch.zeros(GROUPS * k)),
                                ("log_power_scale", torch.ones(GROUPS * k))):
                self.register_buffer(f"{name}_{atom}", value)

    def install_statistics(self, statistics: Mapping) -> None:
        """The Frequency view's pooled training tables per atom (``FrequencyModel.install_statistics``)."""
        FrequencyModel.install_statistics(self, statistics)

    def power(self, waveform_uv: torch.Tensor, atom: int):
        """The Frequency view's standardised log power ``[B, C, 75, N, k]`` under these tables, by its own code."""
        return FrequencyModel.power(self, waveform_uv, atom)

    def standardised(self, log_power: torch.Tensor, rms_uv: torch.Tensor, atom: int) -> torch.Tensor:
        """Frequency target coordinates ``[B, C, 75, N, k]`` of windows from the log power of their normalised form.

        ``log_power`` is ln|Z|² of the window divided by ``rms_uv [B]`` (orthonormal rFFT of each atom, the
        target's bins). The window's own spectrum is X = (rms / 10)·Z in the target's µV/10, so its target is
        ``(softplus(log_power + 2 ln(rms / 10) − 2 ln pair) − mean) / scale``, since log1p(e^v) = softplus(v).
        Nothing here is learned. float32 with autocast off.
        """
        seconds = atom // PATCH_SAMPLES
        pair, mean, scale = (getattr(self, f"{name}_{atom}").float().reshape(GROUPS, 1, seconds)
                             for name in ("pair_scale", "log_power_mean", "log_power_scale"))
        with torch.autocast(device_type=log_power.device.type, enabled=False):
            shift = 2.0 * (rms_uv.float() / 10.0).log()[:, None, None, None, None] - 2.0 * pair.log()
            return (F.softplus(log_power.float() + shift) - mean) / scale

    def forward(self, waveform_uv: torch.Tensor, xyz: torch.Tensor | None, micro_mask: torch.Tensor, *,
                atom_samples: int) -> dict:
        """Training forward on a support of complete ``atom_samples`` atoms.

        ``micro_mask [B, C, N, 8]`` marks the hidden 32-sample blocks of the input, as in the Waveform
        view; the target reads every sample of the support. ``log_power`` is the head's output, the
        predicted log power of the normalised window; ``prediction`` is in the target's coordinates.
        """
        batch, channels, samples = waveform_uv.shape
        atom = int(atom_samples)
        seconds = atom // PATCH_SAMPLES
        if micro_mask.dtype != torch.bool or micro_mask.shape != (batch, channels, samples // PATCH_SAMPLES,
                                                                   MICROS_PER_MACRO):
            raise ValueError("micro_mask must be boolean [B, C, N, 8]")
        target, _ = self.power(waveform_uv, atom)
        # The scale ``relative_patches`` divides the input by: the encoder never sees it, the head's output gets it.
        rms = visible_common_rms(waveform_uv, micro_mask, self.amplitude_floor_uv)
        hidden, _, _ = self._encode(self.relative_patches(waveform_uv, micro_mask), xyz, micro_mask)
        # One prediction per channel and atom from the macro states of the atom's seconds.
        states = hidden.reshape(batch, channels, -1, seconds * hidden.shape[-1])
        log_power = self.target_head[str(atom)](states).reshape(batch, channels, -1, GROUPS, seconds).transpose(2, 3)
        return dict(prediction=self.standardised(log_power, rms, atom), target=target.detach(), hidden=hidden,
                    micro_mask=micro_mask, log_power=log_power)

    @staticmethod
    def loss(output: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """The Frequency autoencoder's loss (``FrequencyModel.loss`` without hidden units): mean over windows
        of the per-window mean squared error over every bin; trivial predictor zero."""
        return FrequencyModel.loss(output)
