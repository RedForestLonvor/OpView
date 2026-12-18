"""Operator-as-target control of the Frequency view (``frequency_target``).

Its training target, target statistics and data path are the Frequency view's bit for bit; its input, mask,
encoder and export are the Waveform view's; the window's scale, which the encoder never sees, is restored
analytically in the prediction; one optimisation step; the shipped configs; a tiny run through the trainer,
resumed, then calibrated and extracted like any view at both readout widths.
"""
import importlib.util
import json
import math
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from opview.data.geometry import standard_1005_085
from opview.data.sampler import MixedUpdateSampler
from opview.features import readout
from opview.features.count_sketch import load_calibration
from opview.features.export import encode
from opview.features.operator_blocks import operator_tokens
from opview.models.build import MODELS, load, random_init
from opview.models.frequency import FrequencyModel
from opview.models.frequency_target import WAVEFORM_OBJECTIVE
from opview.models.waveform import granular_mask, visible_common_rms
from opview.operators.spectral import rfft_patch_coordinates
from opview.pretrain import train as trainer
from opview.pretrain.steps import check_mask, data_view, training_step, window_signal
from test_training import corpus_root  # noqa: F401  (pytest fixture)

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["Fp1", "Fp2", "C3", "C4", "P3", "P4", "O1", "O2"]
CONTROL = json.loads((ROOT / "configs" / "pretrain_control" / "frequency_target.json").read_text())
TINY = {"frequency": {"dim": 16, "heads": 4, "depth": 2, "max_drop_path": 0.0},
        "frequency_target": {"dim": 16, "heads": 2, "depth": 2, "max_drop_path": 0.0, "amplitude_floor_uv": 0.1}}
TINY_RUN = {"corpus": "toy_corpus", "support_rule": "default", "steps": 4, "schedule_steps": 4, "warmup": 1,
            "sampler": {"updates_per_epoch": 2, "windows_per_update": 4, "cost_budget": 10 * 8192 * 2, "max_batch": 2},
            "statistics": {"batches": 4, "minimum_windows": 8}, "checkpoint_every": 2, "seed": 0, "lr": 1e-3,
            "weight_decay": 0.05, "gradient_clip": 1.0}


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def views():
    return torch.load(ROOT / "tests" / "fixtures" / "views.pt", weights_only=False)


def seeded(view, views, seed=0):
    """The seeded model of a view, or the control with the Frequency view's fixture statistics."""
    if view == "frequency_target":
        model = random_init(view, CONTROL, seed)
        model.install_statistics(views["frequency"]["statistics"])
    else:
        model = random_init(view, views[view]["config"], seed)
        model.install_statistics(views[view]["statistics"])
    return model


def signal(samples, seed, channels=len(NAMES), batch=2):
    x = 20 * torch.randn(batch, channels, samples, generator=torch.Generator().manual_seed(seed))
    return x, torch.as_tensor(standard_1005_085(NAMES[:channels]), dtype=torch.float32)


def recorded_step(view, model, x, xyz, update, **options):
    """One ``training_step`` (mask seed 1, drop-path seed 3): its terms and the model's forward inputs and output."""
    seen = {}
    handle = model.register_forward_hook(lambda module, args, kwargs, output: seen.update(
        args=args, kwargs=kwargs, output=output), with_kwargs=True)
    torch.manual_seed(3)
    terms = training_step(view, model, x, xyz, 0, update=update, mask_generator=torch.Generator().manual_seed(1),
                          scale_generator=torch.Generator().manual_seed(2), **options)
    handle.remove()
    return terms, seen


# ---------------------------------------------------------------- the Frequency view's target and data path

@pytest.mark.parametrize("samples,update", [(8192, 1), (2048, 2), (2048, 4), (2048, 6), (768, 3)])
def test_target_is_the_frequency_reconstruction_target_bitwise(samples, update, views):
    """Same window, update and mask-generator seed: the control's step crops the support the masked Frequency
    step crops, and its target is that step's reconstruction target bit for bit, under the autoencoder's loss."""
    x, xyz = signal(samples, samples + update)
    _, frequency = recorded_step("frequency", seeded("frequency", views).train(), x, xyz, update, mask="channel_1hz")
    terms, control = recorded_step("frequency_target", seeded("frequency_target", views).train(), x, xyz, update)
    support, atom = frequency["args"][0], frequency["kwargs"]["atom_samples"]
    assert torch.equal(control["args"][0], support) and control["kwargs"]["atom_samples"] == atom
    expected, target = frequency["output"]["target"], control["output"]["target"]
    assert expected.shape == (2, len(NAMES), 75, support.shape[-1] // atom, atom // 256)
    assert target.dtype == expected.dtype == torch.float32 and not target.requires_grad
    assert torch.equal(target, expected)
    prediction = control["output"]["prediction"]
    assert prediction.shape == expected.shape
    reference = FrequencyModel.loss(dict(prediction=prediction, target=expected))
    assert set(terms) == {"loss", "trivial_loss"}
    assert all(float(terms[key].detach()) == float(reference[key].detach()) for key in terms)
    by_hand = (prediction.detach() - expected).square().flatten(1).mean(1).mean()
    assert float(terms["loss"].detach()) == pytest.approx(float(by_hand), rel=1e-5)
    assert float(terms["trivial_loss"]) == pytest.approx(float(expected.square().flatten(1).mean(1).mean()), rel=1e-5)


def test_trains_on_the_frequency_views_data_path(corpus_root):  # noqa: F811
    """With a Frequency share column only: the training buckets, delivery weights, signal time, the windows of
    every update and the fitted target statistics are those of a Frequency run with the same seed."""
    path = corpus_root / "corpora" / "toy_corpus.json"
    corpus = json.loads(path.read_text())
    corpus["weights"] = {"frequency": {"toy": 0.6, "small": 0.4}}
    path.write_text(json.dumps(corpus))
    torch.set_num_threads(2)
    prepared = {}
    for view in ("frequency", "frequency_target"):
        config = dict(TINY_RUN, view=view, model=TINY[view])
        _, _, specs, weights, statistics, _ = trainer.prepare(config, corpus_root / "stores",
                                                              corpus_root / "quality", torch.device("cpu"))
        sampler = MixedUpdateSampler(specs, weights, seed=0, **config["sampler"])
        prepared[view] = dict(specs=specs, weights=weights, statistics=statistics, updates=list(sampler),
                              signal=[window_signal(view, spec.samples) for spec in specs])
    frequency, control = prepared["frequency"], prepared["frequency_target"]
    assert len(control["specs"]) >= 3 and control["updates"]
    for key in ("specs", "weights", "updates", "signal"):
        assert control[key] == frequency[key], key
    assert control["signal"] != [float(spec.samples) for spec in control["specs"]]   # the consumed length
    assert sorted(control["statistics"]) == ["1024", "256", "512"]
    for atom, table in frequency["statistics"].items():
        assert control["statistics"][atom]["count"] == table["count"] > 0
        for name in ("pair_scale", "log_power_mean", "log_power_scale"):
            assert torch.equal(control["statistics"][atom][name], table[name]), (atom, name)


# ---------------------------------------------------------------- the Waveform view's input, mask and encoder

def test_input_mask_and_encoder_are_the_waveform_views(views):
    """Same seed: the control starts from the Waveform view's initial encoder; on a support neither step crops
    the same mask generator hides the same atoms, and the encoder states are the Waveform model's bit for bit."""
    waveform, control = seeded("waveform", views).train(), seeded("frequency_target", views).train()
    initial = waveform.state_dict()
    encoder = {name: value for name, value in control.named_parameters() if not name.startswith("target_head.")}
    assert len(encoder) == 120 and all(torch.equal(value, initial[name]) for name, value in encoder.items())
    assert not any(name.split(".")[0] in WAVEFORM_OBJECTIVE for name in control.state_dict())
    x, xyz = signal(1024, 9)
    _, first = recorded_step("waveform", waveform, x, xyz, 6)           # update 6: no 1 s crop, a 4 s support
    _, second = recorded_step("frequency_target", control, x, xyz, 6)
    assert torch.equal(second["args"][0], x) and torch.equal(first["args"][0], x)
    mask = second["args"][2]
    assert mask.dtype == torch.bool and torch.equal(mask, first["args"][2])
    atoms = mask.reshape(2, len(NAMES), 4, 4, 2)                        # channel x second x 250 ms atom x micro
    assert torch.equal(atoms[..., 0], atoms[..., 1]) and atoms[..., 0].flatten(1).sum(1).tolist() == [32, 32]
    assert torch.equal(second["output"]["hidden"], first["output"]["hidden"])
    assert torch.equal(second["output"]["micro_mask"], mask)


def test_hidden_samples_reach_the_target_but_not_the_encoder(views):
    """Changing the hidden samples changes the target (it reads the whole support) and leaves every encoder
    state and the prediction bitwise unchanged; changing visible samples changes them."""
    model = seeded("frequency_target", views).eval()
    x, xyz = signal(1024, 4)
    mask = granular_mask(2, len(NAMES), 4, torch.Generator().manual_seed(1), x.device)
    hidden = mask.repeat_interleave(32, -1).reshape(x.shape)
    noise = 50 * torch.randn(x.shape, generator=torch.Generator().manual_seed(5))
    with torch.no_grad():
        first = model(x, xyz, mask, atom_samples=1024)
        second = model(torch.where(hidden, x + noise, x), xyz, mask, atom_samples=1024)
        third = model(torch.where(hidden, x, x + noise), xyz, mask, atom_samples=1024)
    assert torch.equal(second["hidden"], first["hidden"]) and torch.equal(second["prediction"], first["prediction"])
    assert not torch.equal(second["target"], first["target"])
    assert not torch.equal(third["hidden"], first["hidden"])
    with pytest.raises(ValueError):
        model(x, xyz, mask[:, :, :2], atom_samples=1024)
    with pytest.raises(ValueError):
        model(x[..., :768], xyz, mask[:, :, :3], atom_samples=1024)     # not complete atoms


def normalised_log_power(x, rms, atom):
    """ln|Z|² ``[B, C, 75, N, k]`` of the windows divided by ``rms [B]``: what an exact head would output."""
    spectrum = rfft_patch_coordinates(x / rms[:, None, None], patch_size=atom, max_frequency_hz=75.)
    power = spectrum.real[..., 1:].square() + spectrum.imag[..., 1:].square()
    batch, channels, atoms = power.shape[:3]
    return power.log().reshape(batch, channels, atoms, 75, atom // 256).permute(0, 1, 3, 2, 4)


@pytest.mark.parametrize("samples,atom", [(1024, 1024), (2048, 512), (1024, 256)])
def test_window_scale_is_restored_analytically_not_guessed(samples, atom, views):
    """The encoder never sees the window's scale (its input is divided by the visible RMS) and the target moves
    with it. The head's output, the log power of the normalised window, does not move either; ``standardised``
    puts the scale back, so the prediction moves with the target: an exact head output gives the target itself
    at every scale (also under the 0.1 µV floor), and in power coordinates a doubled window quadruples both."""
    model = seeded("frequency_target", views).eval()
    x, xyz = signal(samples, 4)
    mask = granular_mask(2, len(NAMES), samples // 256, torch.Generator().manual_seed(1), x.device)
    factors = (1.0, 2.0, 3.0, 1e-3)
    with torch.no_grad():
        first, doubled, tripled, floored = (model(factor * x, xyz, mask, atom_samples=atom) for factor in factors)
    assert torch.equal(doubled["hidden"], first["hidden"]) and torch.equal(doubled["log_power"], first["log_power"])
    assert (tripled["hidden"] - first["hidden"]).abs().max() < 1e-5      # not a power of two: float rounding
    assert float((doubled["target"] - first["target"]).mean()) > 1.0     # the target is not scale-free
    for factor, output in zip(factors, (first, doubled, tripled, floored)):
        rms = visible_common_rms(factor * x, mask, model.amplitude_floor_uv)
        assert bool((rms == model.amplitude_floor_uv).all()) == (factor == 1e-3)
        exact = model.standardised(normalised_log_power(factor * x, rms, atom), rms, atom)
        assert exact.shape == output["target"].shape
        assert (exact - output["target"]).abs().max() < 1e-4             # the targets have RMS 0.02 to 5
        assert float(model.loss(dict(prediction=exact, target=output["target"]))["loss"]) < 1e-9
    # The untrained head: the same log-power error at every scale, moved through log1p with the target.
    table = {name: getattr(model, f"{name}_{atom}").reshape(75, 1, atom // 256)
             for name in ("log_power_mean", "log_power_scale")}

    def ratio(output, key):   # |X|²/pair² behind a standardised value: expm1 undoes log1p
        return torch.expm1(output[key] * table["log_power_scale"] + table["log_power_mean"])

    large = ratio(first, "prediction") > 1e-2                            # away from the float32 rounding of tiny ratios
    for key in ("prediction", "target"):
        assert not torch.equal(doubled[key], first[key])
        quotient = (ratio(doubled, key) / ratio(first, key))[large & (ratio(first, "target") > 1e-2)]
        assert quotient.numel() > 1000 and (quotient - 4.0).abs().max() < 1e-2, key


def test_one_optimisation_step(views):
    """Finite terms; the gradient reaches every encoder parameter and the head of the step's atom only; AdamW
    moves the first and last encoder layers; repeated on one batch the loss falls."""
    model = seeded("frequency_target", views).train()
    x, xyz = signal(2048, 6)
    parameters = list(model.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=CONTROL["lr"], weight_decay=CONTROL["weight_decay"])
    before = {name: value.detach().clone() for name, value in model.named_parameters()}
    losses = []
    for _ in range(6):
        optimizer.zero_grad(set_to_none=True)
        terms, seen = recorded_step("frequency_target", model, x, xyz, 6)   # a random 4 s crop, the same each time
        terms["loss"].backward()
        if not losses:
            assert seen["args"][0].shape == (2, len(NAMES), 1024) and seen["kwargs"] == {"atom_samples": 1024}
            assert all(math.isfinite(float(value.detach())) and float(value.detach()) > 0 for value in terms.values())
            grads = {name: value.grad for name, value in model.named_parameters() if value.grad is not None}
            assert set(grads) == {name for name in before if not name.startswith("target_head.")} | {
                "target_head.1024.weight", "target_head.1024.bias"}
            assert all(bool(torch.isfinite(grad).all()) for grad in grads.values())
            for name in ("micro_projection.weight", "macro_projection.weight", "trunk.blocks.0.attention.qkv.weight",
                         "trunk.blocks.7.attention.qkv.weight", "trunk.norm.weight", "target_head.1024.weight"):
                assert float(grads[name].norm()) > 0, name
        norm = torch.nn.utils.clip_grad_norm_(parameters, CONTROL["gradient_clip"])
        assert math.isfinite(float(norm))
        optimizer.step()
        losses.append(float(terms["loss"].detach()))
    after = dict(model.named_parameters())
    for name in ("micro_projection.weight", "trunk.blocks.7.attention.qkv.weight", "target_head.1024.weight"):
        assert not torch.equal(after[name], before[name]), name
    assert torch.equal(after["target_head.256.weight"], before["target_head.256.weight"])   # no gradient, no decay
    assert all(math.isfinite(loss) for loss in losses) and losses[-1] < losses[0]


# ---------------------------------------------------------------- export and evaluation path

@pytest.mark.parametrize("channels,samples,geometry", [(8, 1024, True), (5, 512, False)])
def test_export_is_the_waveform_views_encoder_output(channels, samples, geometry, views):
    """``encode`` gives the Waveform view's blocks and shapes, bit for bit the Waveform encoder's states at
    equal parameters, and depends on neither the prediction heads nor the target tables."""
    waveform = seeded("waveform", views).eval().requires_grad_(False)
    control = seeded("frequency_target", views).eval().requires_grad_(False)
    x, xyz = signal(samples, 7, channels)
    xyz = xyz if geometry else None
    with torch.no_grad():
        expected, out = encode("waveform", waveform, x, xyz), encode("frequency_target", control, x, xyz)
    assert out["dense"].shape == (2, channels, samples // 256, 192)
    assert out["dense_micro"].shape == (2, channels, samples // 256, 8, 64)
    assert set(out) == set(expected) and list(out["tokens"]) == list(expected["tokens"]) == ["macro", "micro"]
    for key in ("dense", "dense_valid", "dense_micro", "dense_micro_valid", "availability"):
        assert torch.equal(out[key], expected[key]), key
    for name, block in out["tokens"].items():
        other = expected["tokens"][name]
        assert torch.equal(block.states, other.states) and torch.equal(block.valid, other.valid)
        assert torch.equal(block.index, other.index)
        assert (block.xyz is None and other.xyz is None) if xyz is None else torch.equal(block.xyz, other.xyz)
    tables = {atom: {name: 2 * torch.as_tensor(value) + 1 for name, value in table.items()}
              for atom, table in views["frequency"]["statistics"].items()}
    with torch.no_grad():
        for head in control.target_head.values():
            head.weight.add_(1.0)
        control.install_statistics(tables)
        again = encode("frequency_target", control, x, xyz)
    assert torch.equal(again["dense"], out["dense"]) and torch.equal(again["dense_micro"], out["dense_micro"])
    with pytest.raises(ValueError):
        encode("waveform", control, x, xyz)


def test_operator_arm_is_the_frequency_operator():
    x, xyz = signal(1024, 2)
    blocks, expected = (operator_tokens(view, x, xyz) for view in ("frequency_target", "frequency"))
    assert list(blocks) == list(expected) == ["power", "coherence"]
    assert all(torch.equal(blocks[name].states, expected[name].states) for name in blocks)


def test_release_checkpoint_loads_and_the_random_arm_is_the_seeded_initialisation(views, tmp_path):
    statistics = views["frequency"]["statistics"]
    model = seeded("frequency_target", views, seed=1)
    path = tmp_path / "frequency_target.pt"
    torch.save(dict(view="frequency_target", resolved_config=CONTROL, target_statistics=statistics,
                    model=model.state_dict(), global_step=0), path)
    view, loaded, config = load(path)
    assert view == "frequency_target" and config == CONTROL and not loaded.training
    assert not any(value.requires_grad for value in loaded.parameters())
    assert list(loaded.state_dict()) == list(model.state_dict())
    assert all(torch.equal(loaded.state_dict()[name], value) for name, value in model.state_dict().items())
    state = torch.get_rng_state()
    random, _ = readout.load_arm("frequency_target", "RC", path, "cpu")
    assert torch.equal(torch.get_rng_state(), state) and not random.training
    initial = seeded("frequency_target", views, seed=CONTROL["seed"]).state_dict()
    assert all(torch.equal(value, initial[name]) for name, value in random.state_dict().items())
    assert readout.load_arm("frequency_target", "O", path, "cpu")[0] is None
    with pytest.raises(ValueError):
        readout.load_arm("waveform", "T", path, "cpu")


# ---------------------------------------------------------------- configs

def test_config_is_masked_frequency_with_the_waveform_model():
    """The run's config is the masked Frequency config under the control's name with the Waveform model block,
    no ``mask`` field (the Waveform mask is part of the step) and its own ``origin``; nothing else differs."""
    mae = json.loads((ROOT / "configs" / "pretrain_mae" / "frequency.json").read_text())
    waveform = json.loads((ROOT / "configs" / "pretrain" / "waveform.json").read_text())
    control = dict(CONTROL)
    assert (control.pop("view"), mae.pop("view")) == ("frequency_target", "frequency")
    width = mae.pop("model")
    assert control.pop("model") == waveform["model"] and {key: waveform["model"][key] for key in width} == width
    assert (width["dim"], width["depth"], width["heads"]) == (192, 8, 8)
    assert "mask" not in control and mae.pop("mask") == "channel_1hz"
    assert control.pop("origin") != mae.pop("origin")
    assert control == mae
    assert (control["steps"], control["schedule_steps"], control["seed"]) == (30000, 30000, 0)
    assert control["sampler"]["windows_per_update"] == 32
    assert data_view("frequency_target") == "frequency" and data_view("waveform") == "waveform"
    assert "frequency_target" not in MODELS                              # the five views are as they were
    check_mask("frequency_target", "none")
    with pytest.raises(ValueError):
        check_mask("frequency_target", "channel_1hz")


@pytest.mark.parametrize("k", [32768, 8192])
def test_evaluation_configs_read_the_control_as_the_waveform_view(k):
    """``compass_frequency_target_k<k>.json`` is ``compass.json`` plus the control's entries, with the control's T
    and RC planned. The entries are the Waveform view's (blocks, standardisation, reference, transforms); the
    width is the Waveform view's 32768 or the Frequency view's 8192, split evenly between the two blocks."""
    shipped = json.loads((ROOT / "configs" / "eval" / "compass.json").read_text())
    control = json.loads((ROOT / "configs" / "eval" / f"compass_frequency_target_k{k}.json").read_text())
    assert (control["views"], control["arms"]) == (["frequency_target"], ["T", "RC"])
    sketch = control["sketch"]
    assert sketch["k"]["waveform"] == 32768 and sketch["k"]["frequency"] == 8192
    assert sketch["k"].pop("frequency_target") == k
    assert sketch["widths"]["encoder"].pop("frequency_target") == {"macro": k // 2, "micro": k // 2}
    assert list(sketch["widths"]["encoder"]["waveform"]) == ["macro", "micro"]
    for table in (sketch["standardize"]["encoder"], control["transforms"]):
        assert table.pop("frequency_target") == table["waveform"]
    for rules in control["reference"].values():
        assert rules.pop("frequency_target") == rules["waveform"] == rules["frequency"]
    control.update(views=shipped["views"], arms=shipped["arms"])
    assert control == shipped


# ---------------------------------------------------------------- a tiny run, calibrated and extracted

def test_tiny_run_resumes_and_is_calibrated_and_extracted(corpus_root, capsys, monkeypatch):  # noqa: F811
    """A few CPU updates through the trainer: finite, release checkpoints of the control, resuming bitwise. Then
    the evaluation path of any view: ``fit_calibration.py`` on the windows the control trained on and
    ``extract_features.py`` with each shipped evaluation config give T and RC features of that config's width."""
    path = corpus_root / "corpora" / "toy_corpus.json"
    corpus = json.loads(path.read_text())
    corpus["weights"] = {"frequency": corpus["weights"]["dynamics"]}
    path.write_text(json.dumps(corpus))
    torch.set_num_threads(2)
    config = dict(TINY_RUN, view="frequency_target", model=TINY["frequency_target"])
    roots = dict(store_root=corpus_root / "stores", quality_root=corpus_root / "quality", device="cpu", log_every=1)
    run = corpus_root / "run"
    model = trainer.train(config, output=run, full_checkpoints=True, **roots)
    lines = [line.split() for line in capsys.readouterr().out.splitlines() if line.startswith("step ")]
    assert len(lines) == 4 and all(math.isfinite(float(line[3])) and float(line[5]) > 0 for line in lines)
    payload = torch.load(run / "step_00000004.pt", weights_only=True)
    assert payload["view"] == "frequency_target" and payload["resolved_config"] == config
    assert sorted(payload["target_statistics"]) == ["1024", "256", "512"]
    resumed = trainer.train(config, output=corpus_root / "resumed", resume=run / "resume_00000002.pt", **roots)
    for (name, a), b in zip(model.state_dict().items(), resumed.state_dict().values()):
        assert torch.equal(a, b), name

    fit_calibration, extract_features = script("fit_calibration"), script("extract_features")
    (corpus_root / "weights").mkdir()
    checkpoint = corpus_root / "weights" / "frequency_target.pt"
    shutil.copy(run / "step_00000004.pt", checkpoint)
    monkeypatch.setattr("sys.argv", ["fit_calibration.py", "--checkpoint", str(checkpoint), "--store-root",
                                     str(roots["store_root"]), "--quality-root", str(roots["quality_root"]),
                                     "--output", str(corpus_root / "calibration" / "frequency_target.npz"),
                                     "--windows", "16", "--batch", "4", "--device", "cpu"])
    fit_calibration.main()
    calibration, meta = load_calibration(corpus_root / "calibration" / "frequency_target.npz")
    assert meta["view"] == "frequency_target" and meta["windows"] == 16
    assert {arm: sorted(blocks) for arm, blocks in calibration.items()} == {
        "encoder": ["macro", "micro"], "random": ["macro", "micro"], "operator": ["coherence", "power"]}
    assert (calibration["encoder"]["macro"].width, calibration["encoder"]["micro"].width) == (16, 64)

    cell = SimpleNamespace(name="bnci2014004", x=(20 * np.random.default_rng(0).standard_normal((4, 8, 512))
                                                  ).astype(np.float32),
                           y=np.array([0, 1, 0, 1]), subjects=np.array([1, 1, 2, 2]), xyz=standard_1005_085(NAMES),
                           usage=None, image_features=None, channel_names=NAMES,
                           meta=dict(name="bnci2014004", task="classification", metric="balanced_accuracy",
                                     split_method="LOSO", channel_names=NAMES))
    monkeypatch.setattr(extract_features.compass_datasets, "load", lambda *args, **kwargs: cell)
    for k in (32768, 8192):                                             # one calibration, one folder per width
        out = corpus_root / f"features_k{k}"
        monkeypatch.setattr("sys.argv", ["extract_features.py", "--dataset", "bnci2014004", "--checkpoints",
                                         str(corpus_root / "weights"), "--calibration",
                                         str(corpus_root / "calibration"), "--out", str(out), "--device", "cpu",
                                         "--config", str(ROOT / "configs" / "eval" /
                                                         f"compass_frequency_target_k{k}.json")])
        extract_features.main()
        folder = out / "bnci2014004"
        assert sorted(p.name for p in folder.glob("frequency_target_*")) == [
            "frequency_target_RC.json", "frequency_target_RC.npy", "frequency_target_T.json", "frequency_target_T.npy"]
        features = {arm: np.load(folder / f"frequency_target_{arm}.npy") for arm in ("T", "RC")}
        for arm, values in features.items():
            note = json.loads((folder / f"frequency_target_{arm}.json").read_text())
            assert note["status"] == "ok" and note["sketch"]["widths"] == {"macro": k // 2, "micro": k // 2}
            assert values.shape == (4, k) and np.isfinite(values).all() and np.abs(values).max() > 0
        assert not np.array_equal(features["T"], features["RC"])
