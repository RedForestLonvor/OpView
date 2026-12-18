"""Compass full fine-tuning: the differentiable sketch, the plugin's readout at initialisation against extracted
features, gradients into the encoder, eval-mode stochastic layers, the RC arm's determinism, the frozen probe left
as it was, one tiny end-to-end run, and interrupted runs resumed fold by fold."""
import csv
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from opview.data import compass_datasets
from opview.data.geometry import standard_1005_085
from opview.eval import finetune
from opview.eval.compass import Logger, cross_splits, import_model
from opview.features import readout
from opview.features.count_sketch import (Calibration, load_calibration, project_tokens, project_tokens_torch,
                                          save_calibration)
from opview.models.build import random_init

ROOT = Path(__file__).resolve().parents[1]


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


extract_features, finetune_compass = script("extract_features"), script("finetune_compass")
MEASURED = ("seconds", "epoch_seconds", "peak_memory_gib", "gpu")   # wall time and memory, not results


def seeded_inputs(tmp_path):
    """A seeded Dynamics checkpoint, a calibration with non-trivial centres and scales, and a small sketch config."""
    fixtures = ROOT / "tests" / "fixtures"
    statistics = torch.load(fixtures / "dynamics.pt", weights_only=False)["statistics"]
    config = json.loads((ROOT / "configs" / "pretrain" / "dynamics.json").read_text())
    model = random_init("dynamics", config, 1)
    model.install_statistics(statistics)
    checkpoint = tmp_path / "dynamics.pt"
    torch.save(dict(view="dynamics", resolved_config=config, target_statistics=statistics, model=model.state_dict(),
                    global_step=0), checkpoint)
    rng = np.random.default_rng(3)
    sections = {section: {"dense": Calibration(mu=rng.normal(size=192), scale=rng.uniform(0.2, 3, size=192), count=9)}
                for section in ("encoder", "random")}
    calibration = tmp_path / "dynamics.npz"
    save_calibration(calibration, sections, dict(checkpoint_sha256=extract_features.sha256(checkpoint)))
    settings = dict(k={"dynamics": 64}, seed=7, widths={"encoder": {"dynamics": {"dense": 64}}},
                    standardize={"encoder": {"dynamics": "none"}})
    return checkpoint, calibration, settings


def synthetic_cell(rows=12, samples=256, seed=0):
    names = ["C3", "CZ", "C4"]
    subjects = np.repeat([1, 2, 3], rows // 3)
    return SimpleNamespace(name="bnci2014004", channel_names=names, xyz=standard_1005_085(names), usage=None,
                           x=(20 * np.random.default_rng(seed).standard_normal((rows, 3, samples))).astype(np.float32),
                           y=np.tile([0, 1], rows // 2), subjects=subjects,
                           meta=dict(task="classification", split_method="LOSO"))


def plugin(cell, arm, checkpoint, calibration, settings):
    spec = finetune.encoder("dynamics", arm, checkpoint, calibration, settings, cell.x.shape[2], cell.xyz)
    return import_model("OpViewFinetune", finetune.cell_data(cell, spec), finetune_strategy="full", dropout_rate=0.5)


def assert_readout_is_the_extracted_one(cell, arm, checkpoint, calibration, settings, folder):
    """Plugin features before any step against ``extract_features.extract`` of the same rows (one batch each).

    With the encoder's parameters frozen, as extraction loads them, the two are equal bitwise. Trainable parameters
    make PyTorch choose other CPU kernels for some layers, so the token states move by float32 rounding (about 1e-6
    of their size), and the features with them."""
    k = settings["k"]["dynamics"]
    extract_features.extract(cell, "dynamics", arm, {}, checkpoint, load_calibration(calibration)[0],
                             settings["widths"], k, settings["seed"], folder, "cpu", 1 << 22, "none")
    extracted = np.load(folder / f"dynamics_{arm}.npy")
    model = plugin(cell, arm, checkpoint, calibration, settings).train()
    x = torch.as_tensor(cell.x)
    trainable = model.features(x).detach().numpy()
    model.main_model.requires_grad_(False)
    with torch.no_grad():
        frozen = model.features(x).numpy()
    assert frozen.shape == (len(cell.y), k)
    assert np.array_equal(frozen, extracted)
    assert np.allclose(trainable, extracted, rtol=0, atol=1e-5 * np.sqrt(np.mean(extracted ** 2)))


def test_differentiable_sketch_equals_the_numpy_sketch():
    rng = np.random.default_rng(0)
    states = torch.as_tensor(rng.normal(size=(5, 7, 4)), dtype=torch.float32)
    coords = rng.integers(-90, 90, size=(7, 2))
    per_row = torch.as_tensor(rng.random((5, 7)) > 0.3)
    per_row[2] = False                                                   # a row without a valid token
    for calibration in (Calibration(mu=rng.normal(size=4), scale=rng.uniform(0.5, 2, size=4)),
                        Calibration(mu=np.zeros(4), scale=1.7)):
        for available in (None, per_row[0], per_row):
            options = dict(seed=5, block="dynamics", k=32, calibration=calibration)
            expected = project_tokens(states.numpy(), coords, None if available is None else available.numpy(),
                                      **options)
            assert np.array_equal(project_tokens_torch(states, coords, available, **options).numpy(), expected)
    leaf = states.clone().requires_grad_(True)
    sketched = project_tokens_torch(leaf, coords, per_row, seed=5, block="dynamics", k=32, calibration=calibration)
    sketched.sum().backward()
    assert torch.all(leaf.grad[~per_row] == 0) and torch.all(leaf.grad[per_row] != 0)


@pytest.mark.parametrize("arm", ["T", "RC"])
def test_plugin_readout_at_initialisation_is_the_extracted_one(tmp_path, arm):
    checkpoint, calibration, settings = seeded_inputs(tmp_path)
    assert_readout_is_the_extracted_one(synthetic_cell(6), arm, checkpoint, calibration, settings, tmp_path)


@pytest.mark.parametrize("arm", ["T", "RC"])
def test_plugin_readout_on_real_bnci2014001_rows(tmp_path, arm):
    """The released checkpoint and calibration on four real 2a rows, when ``$OPVIEW_CACHE_ROOT`` holds the cache and
    ``$OPVIEW_CHECKPOINTS`` / ``$OPVIEW_CALIBRATION`` hold ``dynamics.pt`` / ``dynamics.npz``."""
    cache = Path(os.environ.get("OPVIEW_CACHE_ROOT", "data/caches")) / compass_datasets.CACHE_FILES["bnci2014001"]
    checkpoint = Path(os.environ.get("OPVIEW_CHECKPOINTS", "missing")) / "dynamics.pt"
    calibration = Path(os.environ.get("OPVIEW_CALIBRATION", "missing")) / "dynamics.npz"
    if not (cache.exists() and checkpoint.exists() and calibration.exists()):
        pytest.skip("needs the BNCI2014001 cache and the Dynamics checkpoint and calibration")
    cell = compass_datasets.load("bnci2014001", cache)
    rows = np.array([0, 1, 300, 2000])
    small = SimpleNamespace(name=cell.name, channel_names=cell.channel_names, xyz=cell.xyz, usage=None, meta=cell.meta,
                            x=cell.x[rows], y=cell.y[rows], subjects=cell.subjects[rows])
    settings = dict(json.loads((ROOT / "configs" / "eval" / "compass.json").read_text())["sketch"],
                    standardize={"encoder": {"dynamics": "none"}})
    assert_readout_is_the_extracted_one(small, arm, checkpoint, calibration, settings, tmp_path)


def test_gradients_reach_the_encoder_and_one_step_moves_it(tmp_path):
    checkpoint, calibration, settings = seeded_inputs(tmp_path)
    cell = synthetic_cell(4)
    model = plugin(cell, "T", checkpoint, calibration, settings).train()
    encoder = model.main_model
    watched = dict(first=encoder.input_projection.value.weight, fine=encoder.trunk.fine.blocks[0].mlp.down.weight,
                   last=encoder.trunk.coarse.blocks[-1].attention.qkv.weight, norm=encoder.trunk.norm.weight,
                   head=model.task_head.clshead[1].weight)
    before = {name: p.detach().clone() for name, p in watched.items()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    torch.nn.functional.cross_entropy(model(torch.as_tensor(cell.x)), torch.as_tensor(cell.y)).backward()
    for name, p in watched.items():
        assert p.requires_grad and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, name
    assert encoder.head.weight.grad is None and encoder.bandpower_head.weight.grad is None   # unused SSL heads
    optimizer.step()
    assert all(not torch.equal(p, before[name]) for name, p in watched.items())


def test_encoder_stays_in_eval_mode_while_the_head_trains(tmp_path):
    checkpoint, calibration, settings = seeded_inputs(tmp_path)
    cell = synthetic_cell(4)
    model = plugin(cell, "T", checkpoint, calibration, settings).train()
    assert model.training and model.task_head.training
    assert not any(m.training for m in model.main_model.modules())
    x = torch.as_tensor(cell.x)
    assert torch.equal(model.features(x), model.features(x))             # no drop-path draw
    model.eval()
    assert not model.task_head.training and not model.main_model.training


def test_rc_is_deterministic_and_building_either_arm_draws_nothing(tmp_path):
    checkpoint, calibration, settings = seeded_inputs(tmp_path)
    cell = synthetic_cell(4)
    torch.manual_seed(11)
    first = plugin(cell, "RC", checkpoint, calibration, settings)
    after_rc = torch.rand(3)
    torch.manual_seed(11)
    trained = plugin(cell, "T", checkpoint, calibration, settings)
    assert torch.equal(torch.rand(3), after_rc)                         # same head draws, nothing else
    assert torch.equal(first.task_head.clshead[1].weight, trained.task_head.clshead[1].weight)
    torch.manual_seed(12345)
    second = plugin(cell, "RC", checkpoint, calibration, settings)
    reference, _ = readout.load_arm("dynamics", "RC", checkpoint, "cpu")
    for state in (second.main_model.state_dict(), reference.state_dict()):
        assert all(torch.equal(v, state[k]) for k, v in first.main_model.state_dict().items())
    assert not all(torch.equal(v, trained.main_model.state_dict()[k]) for k, v in first.main_model.state_dict().items())
    x = torch.as_tensor(cell.x)
    assert torch.equal(first.features(x), second.features(x))


def test_finetune_recipe_is_what_compass_receives():
    args = finetune.finetune_args(2)
    assert all(getattr(args, key) == value for key, value in finetune.FINETUNE_RECIPE.items())
    assert args.finetune_strategy == "full" and args.task_mode == "Cross" and args.seeds == [2]
    assert args.class_weights is False and args.use_grad_clipping is False and args.label_smoothing == 0
    defaults = finetune.official.create_parser().parse_args([])
    assert all(getattr(defaults, key) == value for key, value in finetune.FINETUNE_RECIPE.items())


def test_the_frozen_probe_is_unchanged_by_the_finetuning_plugin():
    """The head-only probe gives the same metrics whether or not the fine-tuning module and plugin are imported."""
    program = """
import json, sys
import numpy as np
if sys.argv[1] == "with":
    import opview.eval.finetune
    from opview.eval.compass import MODEL_CATEGORY
    assert MODEL_CATEGORY["OpViewFinetune"] == "DL"
from opview.eval.compass import MODEL_CATEGORY
from opview.eval.frozen import score
assert MODEL_CATEGORY["OpViewFrozen"] == "DL"
rng = np.random.default_rng(0)
matrix = rng.normal(size=(60, 12)).astype(np.float32)
targets = np.tile([0, 1], 30)
matrix[:, 0] += 2.0 * targets
out = score(matrix, targets, np.repeat([1, 2, 3], 20), "cross", "colstd", 0, device="cpu")
print(json.dumps(out["splits"]))
"""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2")
    runs = [subprocess.run([sys.executable, "-c", program, flag], cwd=ROOT, env=env, capture_output=True, text=True,
                           check=True).stdout.strip().splitlines()[-1] for flag in ("with", "without")]
    assert runs[0] == runs[1]


def test_one_tiny_run_through_the_compass_loop(tmp_path):
    checkpoint, calibration, settings = seeded_inputs(tmp_path)
    cell = synthetic_cell(12)
    spec = finetune.encoder("dynamics", "RC", checkpoint, calibration, settings, cell.x.shape[2], cell.xyz)
    recipe = dict(finetune.FINETUNE_RECIPE, epochs=2, batch_size=4, warmup_epochs=1)
    splits = finetune.run(cell, spec, 0, folds=2, recipe=recipe, device="cpu")
    assert [s["test_subjects"] for s in splits] == [[1], [2]]
    assert all((s["n_train"], s["n_test"]) == (8, 4) for s in splits)
    assert all(len(s["epoch_seconds"]) == len(s["train_log"]) == 2 and s["seconds"] > 0 for s in splits)
    assert all(0 <= s["metrics"]["balanced_accuracy"] <= 1 and "balanced_accuracy" in s["train_metrics"]
               for s in splits)
    again = finetune.run(cell, spec, 0, folds=1, recipe=recipe, device="cpu")
    assert again[0]["metrics"] == splits[0]["metrics"]                  # the first fold of a longer run


def results(splits):
    return [{key: value for key, value in split.items() if key not in MEASURED} for split in splits]


class Interrupted(Exception):
    pass


def test_an_interrupted_run_resumed_from_its_last_fold_equals_an_uninterrupted_one(tmp_path):
    checkpoint, calibration, settings = seeded_inputs(tmp_path)
    cell = synthetic_cell(12)
    spec = finetune.encoder("dynamics", "T", checkpoint, calibration, settings, cell.x.shape[2], cell.xyz)
    recipe = dict(finetune.FINETUNE_RECIPE, epochs=2, batch_size=4, warmup_epochs=1)
    whole = finetune.run(cell, spec, 0, recipe=recipe, device="cpu")
    # One process_all_splits_dl call per fold is Compass's single call over all folds.
    data, args = finetune.cell_data(cell, spec), finetune.finetune_args(0, recipe)
    with finetune._quiet(), patch.object(finetune.trainer, "evaluate_model", finetune._skipped_evaluation):
        finetune.official.set_seed(0)
        model = import_model("OpViewFinetune", data, **finetune.official.build_model_import_kwargs(args))
        single, _, _ = finetune.official.process_all_splits_dl(cross_splits(data, "LOSO"), model, data,
                                                               "classification", data.is_binary, torch.device("cpu"),
                                                               args, Logger())
    assert [s["metrics"] for s in whole] == [{k: float(v) for k, v in s["final_metrics"].items()} for s in single]
    assert [[e["loss"] for e in s["train_log"]] for s in whole] == [s["train_log"]["loss"] for s in single]
    kept = []

    def keep(index, result, rng):
        kept.append((result, rng))
        if index == 1:
            raise Interrupted

    with pytest.raises(Interrupted):
        finetune.run(cell, spec, 0, recipe=recipe, device="cpu", on_fold=keep)
    done = [result for result, _ in kept]
    resumed = finetune.run(cell, spec, 0, recipe=recipe, device="cpu", start=(done, kept[-1][1]))
    assert resumed[:2] == done and len(resumed) == 3
    assert results(resumed) == results(whole)
    # Fold 2 depends on the draws of folds 0 and 1: continuing from the state after fold 0 changes it.
    other = finetune.run(cell, spec, 0, recipe=recipe, device="cpu", start=(done, kept[0][1]))
    assert results(other)[2] != results(whole)[2]


def tiny_script(tmp_path, monkeypatch):
    """``main(out, *flags)`` of ``finetune_compass.py`` on the tiny cell (arm RC, seed 0, three folds) and the list of
    ``process_all_splits_dl`` calls; ``control["limit"]`` interrupts the call after that many, ``control["after"]``
    runs after every call."""
    checkpoint, calibration, settings = seeded_inputs(tmp_path)
    (tmp_path / "eval.json").write_text(json.dumps(dict(sketch=settings)))
    cell = synthetic_cell(12)
    monkeypatch.setattr(finetune_compass.compass_datasets, "load", lambda *args, **kwargs: cell)
    for key, value in dict(epochs=2, batch_size=4, warmup_epochs=1).items():
        monkeypatch.setitem(finetune.FINETUNE_RECIPE, key, value)
    calls, control = [], dict(limit=None, after=None)
    original = finetune.official.process_all_splits_dl

    def counted(*args, **kwargs):
        calls.append(1)
        if control["limit"] is not None and len(calls) > control["limit"]:
            raise Interrupted
        out = original(*args, **kwargs)
        if control["after"] is not None:
            control["after"]()
        return out

    monkeypatch.setattr(finetune.official, "process_all_splits_dl", counted)

    def main(out, *flags):
        monkeypatch.setattr("sys.argv", ["finetune_compass.py", "--dataset", "bnci2014004", "--checkpoints",
                                         str(tmp_path), "--calibration", str(tmp_path), "--out", str(tmp_path / out),
                                         "--config", str(tmp_path / "eval.json"), "--arms", "RC", "--seeds", "0",
                                         "--device", "cpu", "--threads", str(torch.get_num_threads()), *flags])
        finetune_compass.main()
        path = tmp_path / out / "bnci2014004" / "dynamics_RC__seed0.json"
        return json.loads(path.read_text()) if path.exists() else None

    return main, calls, control


def strip(record):
    return dict({k: v for k, v in record.items() if k not in MEASURED + ("splits",)}, splits=results(record["splits"]))


def test_the_script_resumes_kept_folds_and_writes_the_uninterrupted_record(tmp_path, monkeypatch):
    main, calls, control = tiny_script(tmp_path, monkeypatch)
    whole = main("whole")
    control["limit"], calls[:] = 2, []                   # the third fold is interrupted
    with pytest.raises(Interrupted):
        main("resumed")
    folds = tmp_path / "resumed" / "bnci2014004" / "dynamics_RC__seed0.folds"
    assert sorted(f.name for f in folds.iterdir()) == ["fold000.json", "fold001.json"]
    assert not (folds.parent / "dynamics_RC__seed0.json").exists()
    control["limit"], calls[:] = None, []
    resumed = main("resumed")
    assert len(calls) == 1                               # only the third fold ran
    assert strip(resumed) == strip(whole)
    assert resumed["seconds"] == round(sum(s["seconds"] for s in resumed["splits"]), 1)
    assert resumed["machine"] == finetune_compass.socket.gethostname()
    main("resumed")                                      # a finished record is kept
    assert len(calls) == 1


def test_stop_files_and_the_memory_wait_act_before_folds_outside_the_identity(tmp_path, monkeypatch, capsys):
    main, calls, control = tiny_script(tmp_path, monkeypatch)
    free = iter([1.0, 2.0] + [9.0] * 10)
    monkeypatch.setattr(finetune_compass, "free_gib", lambda device: next(free))
    naps = []
    monkeypatch.setattr(finetune_compass.time, "sleep", naps.append)
    stop = tmp_path / "STOP"
    control["after"] = stop.touch                        # the stop file appears during fold 0
    flags = ("--stop-file", str(tmp_path / "absent"), "--stop-file", str(stop), "--wait-free-gib", "5")
    assert main("run", *flags) is None                   # stopped cleanly before fold 1
    assert naps == [60, 60] and capsys.readouterr().out.count("GiB free < 5.0, waiting 60 s") == 2
    folds = tmp_path / "run" / "bnci2014004" / "dynamics_RC__seed0.folds"
    assert [f.name for f in folds.iterdir()] == ["fold000.json"] and len(calls) == 1
    assert main("run", *flags) is None and len(calls) == 1   # still stopped: no fold starts
    stop.unlink()
    control["after"] = None
    record = main("run", "--wait-free-gib", "5")
    assert len(calls) == 3 and [len(s["train_log"]) for s in record["splits"]] == [2, 2, 2]
    main("run")                                          # the flags are not part of the identity: kept
    assert len(calls) == 3


def test_summary_of_complete_runs(tmp_path, monkeypatch):
    folder = tmp_path / "out" / "bnci2014004"
    folder.mkdir(parents=True)
    accuracy = {("T", 0): 0.6, ("T", 1): 0.7, ("T", 2): 0.8, ("RC", 0): 0.5, ("RC", 1): 0.5, ("RC", 2): 0.6}
    for (arm, seed), value in accuracy.items():
        (folder / f"dynamics_{arm}__seed{seed}.json").write_text(json.dumps(dict(
            status="ok", view="dynamics", arm=arm, seed=seed, identity=dict(folds=None, recipe="r"),
            mean=dict(balanced_accuracy=value), splits=[{}] * 9, seconds=1800, machine="m")))
    (folder / "dynamics_T__seed3.json").write_text(json.dumps(dict(   # a partial run is left out
        status="ok", view="dynamics", arm="T", seed=3, identity=dict(folds=1, recipe="r"),
        mean=dict(balanced_accuracy=0.1), splits=[{}], seconds=1, machine="m")))
    monkeypatch.setattr("sys.argv", ["finetune_compass.py", "--out", str(tmp_path / "out"), "--summary-only"])
    finetune_compass.main()
    rows = list(csv.DictReader((tmp_path / "out" / "summary.csv").open()))
    assert len(rows) == 1
    row = rows[0]
    assert row["T_seeds"] == "0:60.00 1:70.00 2:80.00" and float(row["T_mean"]) == pytest.approx(70)
    assert float(row["T_sd"]) == pytest.approx(np.std([60, 70, 80]), abs=1e-4)
    assert float(row["RC_mean"]) == pytest.approx(160 / 3, abs=1e-4)
    assert float(row["T_minus_RC_mean"]) == pytest.approx(np.mean([10, 20, 20]), abs=1e-4)
    assert float(row["T_minus_RC_sd"]) == pytest.approx(np.std([10, 20, 20]), abs=1e-4)
    assert (row["folds"], row["paired_seeds"], row["identities"], row["machines"], row["hours"]) == \
        ("9", "3", "1", "m", "3.0")


def random_trials(subjects=(1, 2, 3), per_subject=6, channels=8, samples=256, seed=0):
    """Float32 trials [N, C, T] with each subject's own channel mixing and a common-mode signal (the reference's)."""
    rng = np.random.default_rng(seed)
    x = np.concatenate([np.einsum("ij,njt->nit", rng.standard_normal((channels, channels)),
                                  rng.standard_normal((per_subject, channels, samples))) for _ in subjects])
    x += 3 * rng.standard_normal((len(x), 1, samples))
    return (20 * x).astype(np.float32), np.repeat(subjects, per_subject)


def euclidean_aligned_reference(x, subjects):
    """Reference ``finetune_compass.euclidean_aligned`` implementation on full-rank trials."""
    from scipy.linalg import fractional_matrix_power
    out = np.empty(x.shape, dtype=np.float64)
    variances = []
    for subject in np.unique(subjects):
        rows = np.flatnonzero(subjects == subject)
        reference = np.mean([np.cov(trial) for trial in x[rows].astype(np.float64)], axis=0)
        variances.append(float(np.mean(np.diag(reference))))
        root = fractional_matrix_power(reference, -0.5)
        for row in rows:
            out[row] = np.dot(root, x[row].astype(np.float64))
    return (np.real(out) * np.sqrt(np.mean(variances))).astype(np.float32)


def common_average_referenced(x):
    """``x`` [N, C, T] under ``compass_datasets.referenced(·, "car")``."""
    cell = SimpleNamespace(name="bnci2014001", channel_names=[f"c{i}" for i in range(x.shape[1])], x=x,
                           y=np.zeros(len(x), np.int64), subjects=np.zeros(len(x), np.int64),
                           xyz=np.zeros((x.shape[1], 3), np.float32), usage=None)
    return compass_datasets.referenced(cell, "car")[0].x


def test_pseudo_alignment_after_car_whitens_the_remaining_subspace():
    x, subjects = random_trials()
    channels = x.shape[1]
    referenced = common_average_referenced(x)
    aligned = finetune_compass.euclidean_aligned(referenced, subjects, pseudo=True)
    assert aligned.dtype == np.float32 and np.isfinite(aligned).all()
    references = [np.mean([np.cov(t) for t in referenced[subjects == s].astype(np.float64)], axis=0)
                  for s in np.unique(subjects)]
    assert all(np.linalg.matrix_rank(r, tol=1e-8 * np.linalg.norm(r, 2)) == channels - 1 for r in references)
    expected = np.mean([np.mean(np.diag(r)) for r in references]) * (np.eye(channels) - 1 / channels)
    for subject in np.unique(subjects):
        covariance = np.mean([np.cov(t) for t in aligned[subjects == subject].astype(np.float64)], axis=0)
        assert np.linalg.norm(covariance - expected) <= 1e-5 * np.linalg.norm(expected)
    # On full-rank trials the pseudo-inverse root is Compass's R^-1/2.
    full = finetune_compass.euclidean_aligned(x, subjects)
    assert np.max(np.abs(finetune_compass.euclidean_aligned(x, subjects, pseudo=True) - full)) <= \
        1e-5 * np.sqrt(np.mean(full.astype(np.float64) ** 2))


def test_default_alignment_is_the_one_before_pseudo_bitwise():
    x, subjects = random_trials(seed=1)
    assert np.array_equal(finetune_compass.euclidean_aligned(x, subjects), euclidean_aligned_reference(x, subjects))


def test_reference_then_ea_transform_the_cell_in_order_and_enter_the_identity(tmp_path, monkeypatch):
    main, _, _ = tiny_script(tmp_path, monkeypatch)
    monkeypatch.setattr(finetune_compass.compass_datasets, "load", lambda *args, **kwargs: synthetic_cell(12))
    seen = []

    def run(cell, spec, seed, **kwargs):                 # records what the Compass loop would receive
        seen.append(cell.x.copy())
        return [dict(metrics=dict(balanced_accuracy=0.5), seconds=0.0)]

    monkeypatch.setattr(finetune_compass.finetune, "run", run)
    subjects = synthetic_cell(12).subjects
    under = {rule: compass_datasets.referenced(synthetic_cell(12), rule) for rule in compass_datasets.REFERENCES}
    raw, car, rescaled = (under[rule][0].x for rule in compass_datasets.REFERENCES)
    assert under["car_rescaled"][1]["k"] > 1 and np.array_equal(car, common_average_referenced(raw))
    settings = json.loads((tmp_path / "eval.json").read_text())
    for name, table in dict(table_mi={"bnci2014004": "car_rescaled"},
                            table_view={"bnci2014004": {"waveform": "car", "dynamics": "recorded"}}).items():
        (tmp_path / f"{name}.json").write_text(json.dumps(dict(settings, reference=table)))
    aligned = finetune_compass.euclidean_aligned
    cases = {(): ("recorded", raw, {}),          # eval.json has no reference table: every dataset as recorded
             ("--reference", "recorded"): ("recorded", raw, {}),
             ("--ea",): ("recorded", aligned(raw, subjects), dict(ea=finetune_compass.EA_RULE)),
             ("--car",): ("car", car, {}),
             ("--reference", "car"): ("car", car, {}),
             ("--car", "--ea"): ("car", aligned(car, subjects, pseudo=True), dict(ea=finetune_compass.EA_PSEUDO_RULE)),
             ("--reference", "car_rescaled"): ("car_rescaled", rescaled, {}),
             ("--reference", "car_rescaled", "--ea"): ("car_rescaled", aligned(rescaled, subjects, pseudo=True),
                                                       dict(ea=finetune_compass.EA_PSEUDO_RULE)),
             ("--config", str(tmp_path / "table_mi.json")): ("car_rescaled", rescaled, {}),
             ("--config", str(tmp_path / "table_view.json"), "--reference", "rule"): ("recorded", raw, {})}
    identities = []
    for index, (flags, (rule, x, rules)) in enumerate(cases.items()):
        identity = main(f"run{index}", *flags)["identity"]
        assert np.array_equal(seen[-1], x)
        assert identity.pop("reference") == under[rule][1] == dict(
            rule=rule, k=under[rule][1]["k"], cell_sha256=compass_datasets.cell_sha256(under[rule][0]))
        assert {key: identity.pop(key) for key in ("ea",) if key in identity} == rules
        identities.append(identity)
    assert all(identity == identities[0] for identity in identities)   # the rest, the loaded cell's hash included
    with pytest.raises(SystemExit):                                    # --car is plain CAR only
        main("conflict", "--car", "--reference", "car_rescaled")
