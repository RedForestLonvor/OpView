"""The released encoders as a Hugging Face model folder: its per-view file format and ``from_pretrained``.

A folder (written by ``scripts/export_hf.py``) holds ``config.json`` (the checkpoint set, the views, the readout
settings of ``configs/eval/compass.json``, every file's sha256 and size) and per view ``<view>/``:

- ``model.safetensors`` (or ``model.pt``, a ``torch.save`` of the same dictionary when ``safetensors`` is not
  installed; ``config.json`` names the format): the state dict under ``model.<key>`` and every tensor of the target
  statistics under ``target_statistics.<path>``;
- ``config.json``: ``view``, ``global_step``, ``resolved_config``, the target statistics with each tensor replaced by
  ``{"__tensor__": name}`` (dictionaries with integer keys as ``{"__int_keys__": {...}}``) and, for Relation, the
  provenance of its evaluation tables (``evaluation_tables``, local paths reduced to file names);
- ``calibration.npz``: the readout calibration (``count_sketch.save_calibration``; paths in ``meta`` reduced to
  file names).

``read_view`` rebuilds the checkpoint payload ``{view, resolved_config, target_statistics, model, global_step}``
that ``models.build.from_payload`` loads; the readout is ``features.readout`` with the folder's settings.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from torch import nn

from .data.geometry import standard_1005_085
from .data.preprocess import TARGET_SAMPLE_RATE_HZ, resample_recording
from .features.count_sketch import load_calibration
from .features.readout import Readout, arm_options, arm_tokens, standardize_setting
from .models.build import from_payload

VIEWS = ("waveform", "dynamics", "frequency", "relation", "projective")
FORMATS = {"safetensors": "model.safetensors", "torch": "model.pt"}
_PATH = re.compile(r"(?<![\w.])/(?:[^\s/'\"]+/)+([^\s/'\"]+)")
PUBLIC_ORIGINS = {
    "waveform": "OpView Waveform: 25% masked 250-ms channel atoms, whitened spectral loss",
    "dynamics": "OpView Dynamics: causal multi-scale future-change prediction",
    "frequency": "OpView Frequency: standardized log-power autoencoder",
    "relation": "OpView Relation: reference-free anchor cross-spectral graph autoencoder",
    "projective": "OpView Projective: spherical-harmonic spatial-topographic autoencoder",
}


def redact_paths(value):
    """``value`` with every absolute path inside its strings reduced to the file name (provenance only)."""
    if isinstance(value, str):
        return _PATH.sub(r"\1", value)
    if isinstance(value, dict):
        return {key: redact_paths(item) for key, item in value.items()}
    if isinstance(value, list):
        return [redact_paths(item) for item in value]
    return value


def redact_payload_metadata(payload: Mapping) -> dict:
    """Shallow copy of ``payload`` with local paths and internal training-run labels redacted."""
    out = dict(payload)
    view = out.get("view")
    rc = out.get("resolved_config")
    if isinstance(rc, Mapping):
        rc_clean = redact_paths(dict(rc))
        if (isinstance(rc_clean.get("origin"), str) and not rc_clean["origin"].startswith("OpView ")
                and view in PUBLIC_ORIGINS):
            rc_clean["origin"] = PUBLIC_ORIGINS[view]
        out["resolved_config"] = rc_clean
    if "evaluation_tables" in out:
        out["evaluation_tables"] = redact_paths(out["evaluation_tables"])
    return out


def _pack(value, name: str, tensors: dict):
    """JSON skeleton of ``value``; its tensors go to ``tensors`` under their dotted path ``name``."""
    if isinstance(value, torch.Tensor):
        if name in tensors:
            raise ValueError(f"two tensors named {name}")
        tensors[name] = value
        return {"__tensor__": name}
    if isinstance(value, dict):
        if all(isinstance(key, str) and not key.startswith("__") for key in value):
            return {key: _pack(item, f"{name}.{key}", tensors) for key, item in value.items()}
        if all(isinstance(key, int) for key in value):
            return {"__int_keys__": {str(key): _pack(item, f"{name}.{key}", tensors) for key, item in value.items()}}
        raise TypeError(f"{name}: dictionary keys must be all strings or all integers")
    if isinstance(value, list):
        return [_pack(item, f"{name}.{index}", tensors) for index, item in enumerate(value)]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"{name}: cannot store {type(value).__name__}")


def _unpack(value, tensors: Mapping):
    if isinstance(value, dict):
        if set(value) == {"__tensor__"}:
            return tensors[value["__tensor__"]]
        if set(value) == {"__int_keys__"}:
            return {int(key): _unpack(item, tensors) for key, item in value["__int_keys__"].items()}
        return {key: _unpack(item, tensors) for key, item in value.items()}
    if isinstance(value, list):
        return [_unpack(item, tensors) for item in value]
    return value


def write_view(payload: Mapping, folder: str | Path, fmt: str) -> list[Path]:
    """Write one checkpoint payload as ``<folder>/<view>/`` (weights and config; the calibration is the caller's)."""
    if fmt not in FORMATS:
        raise ValueError(f"unknown format {fmt!r}; expected one of {sorted(FORMATS)}")
    payload = redact_payload_metadata(payload)
    view = payload["view"]
    target = Path(folder) / view
    target.mkdir(parents=True, exist_ok=True)
    tensors = {f"model.{key}": value for key, value in payload["model"].items()}
    skeleton = _pack(payload["target_statistics"], "target_statistics", tensors)
    # Own contiguous copies: safetensors refuses tensors that share memory.
    tensors = {key: value.detach().cpu().contiguous().clone() for key, value in tensors.items()}
    weights = target / FORMATS[fmt]
    if fmt == "safetensors":
        from safetensors.torch import save_file
        save_file(tensors, str(weights), metadata={"format": "pt"})
    else:
        torch.save(tensors, weights)
    config = dict(view=view, global_step=payload["global_step"], resolved_config=payload["resolved_config"],
                  target_statistics=skeleton)
    if "evaluation_tables" in payload:
        config["evaluation_tables"] = payload["evaluation_tables"]
    (target / "config.json").write_text(json.dumps(config, indent=1) + "\n")
    return [weights, target / "config.json"]


def read_view(folder: str | Path, view: str, fmt: str) -> dict:
    """The checkpoint payload of ``<folder>/<view>/`` (``evaluation_tables`` included when present)."""
    source = Path(folder) / view
    weights = source / FORMATS[fmt]
    if fmt == "safetensors":
        from safetensors.torch import load_file
        tensors = load_file(str(weights), device="cpu")
    else:
        tensors = torch.load(weights, map_location="cpu", weights_only=True)
    config = json.loads((source / "config.json").read_text())
    if config["view"] != view:
        raise ValueError(f"{source} holds {config['view']}, not {view}")
    payload = dict(view=view, resolved_config=config["resolved_config"],
                   target_statistics=_unpack(config["target_statistics"], tensors),
                   model={key[len("model."):]: value for key, value in tensors.items() if key.startswith("model.")},
                   global_step=config["global_step"])
    if "evaluation_tables" in config:
        payload["evaluation_tables"] = config["evaluation_tables"]
    return payload


class Pretrained:
    """The released views of one folder: ``encoders[view]`` (frozen, eval mode), ``configs[view]`` (resolved
    training config), ``calibrations[view]`` and ``readout`` (the ``sketch`` settings of the evaluation)."""

    def __init__(self, folder: Path, config: dict, encoders: dict[str, nn.Module], configs: dict[str, dict],
                 calibrations: dict) -> None:
        self.folder, self.config, self.readout = folder, config, config["readout"]
        self.encoders, self.configs, self.calibrations = encoders, configs, calibrations

    def features(self, view: str, x_uv, channel_names: Sequence[str] | None = None,
                 sample_rate: float = TARGET_SAMPLE_RATE_HZ, xyz=None, batch_size: int = 16) -> np.ndarray:
        """Readout features ``float32 [B, k]`` of windows ``x_uv`` (``[B, C, T]`` or ``[C, T]``, microvolts).

        ``sample_rate`` other than 256 Hz is resampled with the store resampler (``preprocess.resample_recording``);
        electrode positions are ``standard_1005_085(channel_names)`` unless ``xyz`` (``[C, 3]`` metres on the
        0.085 m sphere) is given. The window, at 256 Hz, must suit the view (``features.readout.window_options``,
        ``models/README.md``); 4 s (1024 samples) suits every view. This is the T arm of
        ``scripts/extract_features.py`` with the folder's readout settings; no filtering and no reference change.
        """
        x = np.asarray(x_uv, dtype=np.float32)
        x = x[None] if x.ndim == 2 else x
        if x.ndim != 3:
            raise ValueError(f"x_uv must be [B, C, T] or [C, T], not {x.shape}")
        if sample_rate != TARGET_SAMPLE_RATE_HZ:
            x = resample_recording(x, sample_rate)
        if xyz is None:
            if channel_names is None:
                raise ValueError("give channel_names or xyz")
            xyz = standard_1005_085(channel_names)
        model = self.encoders[view]
        device = next(model.parameters()).device
        xyz = torch.as_tensor(np.asarray(xyz, dtype=np.float32), device=device)
        options = arm_options(view, "T", x.shape[2], self.readout.get("relation", {}))
        readout = Readout(view, "T", self.calibrations[view], self.readout["widths"], self.readout["seed"], options,
                          standardize_setting(self.readout, view, "T"))
        out = np.empty((len(x), readout.width), dtype=np.float32)
        for start in range(0, len(x), batch_size):
            batch = torch.as_tensor(x[start:start + batch_size], device=device)
            out[start:start + batch_size] = readout(arm_tokens(view, "T", model, self.configs[view], batch, xyz,
                                                               options))[0]
        return out


def from_pretrained(source: str | Path, views: Sequence[str] | None = None, revision: str | None = None,
                    device: str | torch.device = "cpu") -> Pretrained:
    """Load ``views`` (default: all in the folder) from a folder of ``scripts/export_hf.py`` or a Hugging Face repo
    id (fetched with ``huggingface_hub.snapshot_download`` at ``revision``, only the files of those views)."""
    folder = Path(source)
    if not folder.is_dir():
        from huggingface_hub import snapshot_download
        patterns = ["config.json"] + ([f"{view}/*" for view in views] if views is not None else ["*/*"])
        folder = Path(snapshot_download(str(source), revision=revision, allow_patterns=patterns))
    config = json.loads((folder / "config.json").read_text())
    views = list(views) if views is not None else list(config["views"])
    missing = [view for view in views if view not in config["views"]]
    if missing:
        raise KeyError(f"{folder} holds {list(config['views'])}, not {missing}")
    encoders, configs, calibrations = {}, {}, {}
    for view in views:
        _, encoders[view], configs[view] = from_payload(read_view(folder, view, config["format"]), device)
        calibrations[view] = load_calibration(folder / view / "calibration.npz")[0]
    return Pretrained(folder, config, encoders, configs, calibrations)
