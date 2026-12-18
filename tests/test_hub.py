"""Hugging Face export (``scripts/export_hf.py``), ``opview.hub`` and ``scripts/push_to_hub.py`` on the shipped
30k set."""
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from opview import hub
from opview.data.geometry import standard_1005_085
from opview.features.count_sketch import load_calibration
from opview.features.readout import Readout, arm_options, arm_tokens, load_arm, standardize_setting

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["Fz", "C3", "Cz", "C4", "Pz", "O1", "O2", "Oz"]   # 8 channels: Relation anchors 3 / 7 / 7


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


export_hf, push_to_hub = script("export_hf"), script("push_to_hub")
HAS_LOCAL_WEIGHTS = (ROOT / "weights/30k").is_dir() and (ROOT / "weights/MANIFEST.tsv").is_file()
requires_local_weights = pytest.mark.skipif(not HAS_LOCAL_WEIGHTS, reason="Local weights/ checkpoints not bundled in git")


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """The 30k set in the fallback format (``torch.save``), checked by the export itself."""
    out = tmp_path_factory.mktemp("hf") / "opview-30k"
    export_hf.export("30k", out, fmt="torch")
    return out


@requires_local_weights
def test_export_layout_and_manifest(folder):
    config = json.loads((folder / "config.json").read_text())
    assert config["format"] == "torch" and config["views"] == list(hub.VIEWS)
    assert config["readout"] == json.loads((ROOT / "configs/eval/compass.json").read_text())["sketch"]
    rows = export_hf.manifest(ROOT / "weights/MANIFEST.tsv")
    for view, info in config["per_view"].items():
        assert set((folder / view).iterdir()) == {folder / view / name for name in
                                                  ("model.pt", "config.json", "calibration.npz")}
        assert info["source"]["path"] == f"weights/30k/{view}.pt"
        assert info["source"]["sha256"] == rows[info["source"]["path"]]["sha256"]
        assert info["parameters"] == sum(p.numel() for p in load_arm(view, "T", ROOT / info["source"]["path"],
                                                                     "cpu")[0].parameters())
    assert config["files"] == export_hf.listing(folder)
    assert (folder / "LICENSE").read_bytes() == (ROOT / "LICENSE").read_bytes()
    card = (folder / "README.md").read_text()
    assert card.startswith("---\nlicense: mit\nlibrary_name: pytorch\npipeline_tag: feature-extraction\n")
    assert "{{" not in card and f"{sum(i['parameters'] for i in config['per_view'].values()):,}" in card
    with pytest.raises(FileExistsError):
        export_hf.export("30k", folder, fmt="torch")


@requires_local_weights
def test_sources_are_checked_against_the_manifest(tmp_path):
    rows = export_hf.manifest(ROOT / "weights/MANIFEST.tsv")
    source = ROOT / "weights/30k/dynamics.pt"
    assert export_hf.verified(source, rows)["sha256"] == export_hf.sha256(source)
    wrong = {key: dict(row, sha256="0" * 64) for key, row in rows.items()}
    with pytest.raises(ValueError, match="sha256"):
        export_hf.verified(source, wrong)
    with pytest.raises(KeyError):
        export_hf.verified(ROOT / "weights/MANIFEST.tsv", rows)


@requires_local_weights
def test_every_tensor_equals_the_source(folder):
    for view in hub.VIEWS:
        source = hub.redact_payload_metadata(
            torch.load(ROOT / f"weights/30k/{view}.pt", map_location="cpu", weights_only=True)
        )
        exported = hub.read_view(folder, view, "torch")
        assert set(exported["model"]) == set(source["model"])
        for key, tensor in source["model"].items():
            assert exported["model"][key].dtype == tensor.dtype and torch.equal(exported["model"][key], tensor), key
        assert json.loads((folder / view / "config.json").read_text())["resolved_config"]["origin"].startswith("OpView ")
        export_hf.same(exported, source, view)   # statistics, configs and step too
        changed = dict(exported, model=dict(exported["model"]))
        key = next(iter(changed["model"]))
        changed["model"][key] = changed["model"][key].clone()
        changed["model"][key].view(-1)[0] += 1
        with pytest.raises(ValueError, match="differs"):
            export_hf.same(changed, source, view)


@requires_local_weights
def test_check_refuses_a_changed_file(folder, tmp_path):
    copy = tmp_path / "copy"
    copy.mkdir()
    for path in folder.rglob("*"):
        if path.is_file():
            (copy / path.relative_to(folder)).parent.mkdir(parents=True, exist_ok=True)
            (copy / path.relative_to(folder)).write_bytes(path.read_bytes())
    export_hf.check(copy)
    with (copy / "LICENSE").open("a") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="config.json"):
        export_hf.check(copy)


def test_statistics_format_and_redaction():
    statistics = {"atoms": {256: {"mean": torch.arange(3.0), "count": 7}},
                  "per": [{"scale": torch.ones(2, dtype=torch.float64), "names": ["Cz"], "risk": 0.5}]}
    tensors = {}
    skeleton = hub._pack(statistics, "target_statistics", tensors)
    assert set(tensors) == {"target_statistics.atoms.256.mean", "target_statistics.per.0.scale"}
    export_hf.same(hub._unpack(json.loads(json.dumps(skeleton)), tensors), statistics, "statistics")
    with pytest.raises(TypeError):
        hub._pack({1: 0, "a": 0}, "x", {})
    assert hub.redact_paths({"a": ["cell not loaded: File not found: /data/x/y/cell.pkl"], "b": "runs/relation"}) == \
        {"a": ["cell not loaded: File not found: cell.pkl"], "b": "runs/relation"}
    cleaned = hub.redact_payload_metadata({
        "view": "frequency",
        "resolved_config": {"origin": "internal_run_spec"},
    })
    assert cleaned["resolved_config"]["origin"] == hub.PUBLIC_ORIGINS["frequency"]
    cleaned_dyn = hub.redact_payload_metadata({
        "view": "dynamics",
        "resolved_config": {"origin": "internal_dynamics_spec"},
    })
    assert cleaned_dyn["resolved_config"]["origin"] == hub.PUBLIC_ORIGINS["dynamics"]


@requires_local_weights
def test_calibration_without_local_paths(folder):
    for view in hub.VIEWS:
        arrays, meta = load_calibration(folder / view / "calibration.npz")
        source, source_meta = load_calibration(ROOT / f"weights/calibration/30k/{view}.npz")
        assert meta["checkpoint"] == f"{view}.pt" and meta["checkpoint_sha256"] == source_meta["checkpoint_sha256"]
        assert set(arrays) == set(source) and all(set(arrays[arm]) == set(source[arm]) for arm in source)


@requires_local_weights
def test_from_pretrained_features_equal_extraction(folder):
    """Every view from the local folder; 4 s of random data through each gives the features ``extract_features.py``
    computes from the original checkpoint and calibration, bit for bit."""
    model = hub.from_pretrained(folder)
    assert list(model.encoders) == list(hub.VIEWS)
    settings = json.loads((ROOT / "configs/eval/compass.json").read_text())["sketch"]
    x_uv = np.random.default_rng(0).normal(scale=20.0, size=(2, len(NAMES), 1024)).astype(np.float32)
    xyz = torch.as_tensor(standard_1005_085(NAMES))
    for view, encoder in model.encoders.items():
        assert not encoder.training and not any(p.requires_grad for p in encoder.parameters())
        features = model.features(view, x_uv, NAMES)
        options = arm_options(view, "T", 1024, settings["relation"])
        original, config = load_arm(view, "T", ROOT / f"weights/30k/{view}.pt", "cpu")
        readout = Readout(view, "T", load_calibration(ROOT / f"weights/calibration/30k/{view}.npz")[0],
                          settings["widths"], settings["seed"], options, standardize_setting(settings, view, "T"))
        expected = readout(arm_tokens(view, "T", original, config, torch.as_tensor(x_uv), xyz, options))[0]
        assert features.shape == (2, readout.width) and features.dtype == np.float32
        assert np.isfinite(features).all() and np.array_equal(features, expected), view
    assert np.array_equal(model.features("dynamics", x_uv[0], NAMES), model.features("dynamics", x_uv, NAMES)[:1])
    assert model.features("waveform", x_uv[:, :, :1000], NAMES, sample_rate=250).shape == (2, 32768)
    with pytest.raises(KeyError):
        hub.from_pretrained(folder, views=["waveform", "spectral"])


@requires_local_weights
def test_from_pretrained_repo_id(folder, monkeypatch):
    """A repo id goes through ``snapshot_download`` with the view's files only (no network: the call is replaced)."""
    calls = []

    def snapshot_download(repo_id, revision=None, allow_patterns=None):
        calls.append((repo_id, revision, allow_patterns))
        return str(folder)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=snapshot_download))
    model = hub.from_pretrained("owner/opview-30k", views=["projective"], revision="main")
    assert list(model.encoders) == ["projective"]
    assert calls == [("owner/opview-30k", "main", ["config.json", "projective/*"])]


@requires_local_weights
def test_safetensors_format(tmp_path):
    pytest.importorskip("safetensors")
    out = tmp_path / "st"
    config = export_hf.export("mask25_30k", out, fmt="safetensors")
    assert config["views"] == ["frequency", "relation", "projective"]
    assert (out / "relation" / "model.safetensors").is_file()
    assert list(hub.from_pretrained(out).encoders) == ["frequency", "relation", "projective"]


@requires_local_weights
def test_push_uses_the_ambient_login(folder, monkeypatch, tmp_path):
    """Private by default, ``exist_ok``, no token argument (the API object is replaced; nothing is uploaded)."""
    calls = []

    class Api:
        def __init__(self, **kwargs):
            calls.append(("init", kwargs))

        def create_repo(self, repo_id, **kwargs):
            calls.append(("create_repo", repo_id, kwargs))

        def create_branch(self, repo_id, **kwargs):
            calls.append(("create_branch", repo_id, kwargs))

        def upload_folder(self, **kwargs):
            calls.append(("upload_folder", kwargs))
            return "commit"

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=Api))
    assert push_to_hub.push(folder, "owner/opview-30k") == "commit"
    assert calls == [("init", {}),
                     ("create_repo", "owner/opview-30k", dict(repo_type="model", private=True, exist_ok=True)),
                     ("upload_folder", dict(repo_id="owner/opview-30k", folder_path=str(folder), repo_type="model",
                                            revision=None, commit_message=f"Upload {folder.name}"))]
    calls.clear()
    push_to_hub.push(folder, "owner/opview-30k", private=False, revision="mask25")
    assert calls[1][2]["private"] is False and calls[2] == ("create_branch", "owner/opview-30k",
                                                            dict(branch="mask25", repo_type="model", exist_ok=True))
    assert not any("token" in str(call) for call in calls)
    with pytest.raises(FileNotFoundError):
        push_to_hub.push(tmp_path, "owner/opview-30k")


def test_synthetic_hub_roundtrip(tmp_path):
    """Self-contained write_view / read_view round-trip without local checkpoint binaries."""
    from opview.models.build import build_model
    cfg = json.loads((ROOT / "configs/pretrain/dynamics.json").read_text())
    model = build_model("dynamics", cfg)
    payload = {
        "view": "dynamics",
        "global_step": 100,
        "resolved_config": cfg,
        "target_statistics": {"scale": torch.ones(3)},
        "model": model.state_dict(),
    }
    hub.write_view(payload, tmp_path, "torch")
    loaded = hub.read_view(tmp_path, "dynamics", "torch")
    assert loaded["view"] == "dynamics" and loaded["global_step"] == 100
    for k, v in payload["model"].items():
        assert torch.equal(loaded["model"][k], v)


def test_model_card_template_renders_cleanly():
    """Verify docs/huggingface_model_card.md has no unmatched template placeholders."""
    template = (ROOT / "docs/huggingface_model_card.md").read_text()
    cfg = {
        "checkpoint_set": "30k",
        "format": "safetensors",
        "code_commit": "0" * 40,
        "per_view": {
            "dynamics": {
                "objective": "future-change prediction",
                "parameters": 4359792,
                "feature_width": 32768,
                "files": {"weights": "dynamics/model.safetensors"},
            }
        },
        "files": {"dynamics/model.safetensors": {"bytes": 17500000}},
    }
    card = export_hf.model_card(template, cfg, "org/opview-30k", "https://github.com/org/opview.git")
    assert "{{" not in card and "}}" not in card
    assert "ICLR" in card and "Anonymous" not in card
