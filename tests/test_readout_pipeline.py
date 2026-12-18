"""Readout arms, Relation tables for evaluation montages, calibration windows, and the reuse rules of
extraction and evaluation."""
import csv
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from opview.data.geometry import standard_1005_085
from opview.features import readout
from opview.features.count_sketch import Calibration, load_calibration, save_calibration, sketch
from opview.features.export import TokenBlock
from opview.models.build import random_init
from opview.models.relation import RelationModel, signed_measurement

ROOT = Path(__file__).resolve().parents[1]


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


extract_features, evaluate_compass, fit_relation_tables = (script(n) for n in (
    "extract_features", "evaluate_compass", "fit_relation_tables"))


# ----------------------------------------------------------------------------- arms

def test_rc_has_its_own_calibration_but_the_encoder_readout():
    widths = {"encoder": {"dynamics": {"dense": 64}}, "operator": {"dynamics": {"moments": 64}}}
    rng = np.random.default_rng(0)
    trained, random = (Calibration(mu=rng.normal(size=4), scale=rng.uniform(1, 2, size=4)) for _ in range(2))
    calibration = {"encoder": {"dense": trained}, "random": {"dense": random}}
    t = readout.Readout("dynamics", "T", calibration, widths, 3, {})
    rc = readout.Readout("dynamics", "RC", calibration, widths, 3, {})
    assert (t.calibration["dense"], rc.calibration["dense"]) == (trained, random)
    tokens = {"dense": TokenBlock(torch.randn(2, 5, 4), torch.ones(2, 5, dtype=torch.bool), None,
                                  torch.arange(5)[:, None])}
    same = readout.Readout("dynamics", "RC", {"random": {"dense": trained}}, widths, 3, {})
    assert np.array_equal(t(tokens)[0], same(tokens)[0])          # same hash namespace and widths as T
    with pytest.raises(KeyError):
        readout.Readout("dynamics", "RC", {"encoder": {"dense": trained}}, widths, 3, {})


def test_standardize_setting_per_family_and_view_and_the_default_readout_bitwise():
    widths = {"encoder": {"dynamics": {"dense": 64}}, "operator": {"dynamics": {"moments": 64}}}
    rng = np.random.default_rng(1)
    trained = Calibration(mu=rng.normal(size=4), scale=rng.uniform(0.2, 3, size=4))
    operator = Calibration(mu=rng.normal(size=4), scale=rng.uniform(0.2, 3, size=4))
    calibration = {"encoder": {"dense": trained}, "random": {"dense": trained}, "operator": {"moments": operator}}
    tokens = {"dense": TokenBlock(torch.randn(3, 5, 4), torch.ones(3, 5, dtype=torch.bool), None,
                                  torch.arange(5)[:, None])}
    before = sketch("dynamics", tokens, {"dense": 64}, {"dense": trained}, seed=3)[0]   # the readout before the switch
    default = readout.Readout("dynamics", "T", calibration, widths, 3, {})
    assert np.array_equal(default(tokens)[0], before)
    assert np.array_equal(readout.Readout("dynamics", "T", calibration, widths, 3, {}, "dimension")(tokens)[0], before)
    plain = readout.Readout("dynamics", "RC", calibration, widths, 3, {}, "none")
    assert plain.calibration["dense"].scale == float(np.sqrt(np.mean(trained.scale ** 2)))
    assert not np.allclose(plain(tokens)[0], before)
    settings = {"standardize": {"encoder": {"dynamics": "none"}, "operator": {"dynamics": "dimension"}}}
    assert [readout.standardize_setting(settings, "dynamics", arm) for arm in ("T", "RC", "O")] == \
        ["none", "none", "dimension"]
    assert readout.standardize_setting(settings, "frequency", "T") == "dimension"     # not named: the default
    assert readout.standardize_setting({}, "dynamics", "O") == "dimension"
    shipped = json.loads((ROOT / "configs" / "eval" / "compass.json").read_text())["sketch"]
    assert all(readout.standardize_setting(shipped, view, arm) == "none"    # default frozen readout
               for view in ("waveform", "dynamics", "frequency", "relation", "projective") for arm in readout.ARMS)
    with pytest.raises(ValueError):
        readout.standardize_setting({"standardize": {"operator": {"dynamics": "block"}}}, "dynamics", "O")


def test_rc_is_initialised_with_the_config_seed(tmp_path, monkeypatch):
    path = tmp_path / "view.pt"
    torch.save(dict(view="dynamics", resolved_config={"seed": 7, "model": {}}, target_statistics={"s": 1}), path)
    seen = {}

    class Stub(torch.nn.Module):
        def install_statistics(self, statistics):
            seen["statistics"] = statistics

    def random_init(view, config, seed):
        seen["seed"] = seed
        return Stub()

    monkeypatch.setattr(readout, "random_init", random_init)
    readout.load_arm("dynamics", "RC", path, "cpu")
    assert seen == {"seed": 7, "statistics": {"s": 1}}


# ----------------------------------------------------------------------------- relation tables

def test_required_relation_tables():
    model = RelationModel(max_anchors=14)
    key = fit_relation_tables.required_keys
    assert key(model, dict(channels=["C3", "CZ", "C4"], samples=1024)) == [(4, 2), (2, 2), (1, 2)]
    assert key(model, dict(channels=list("ABCDEFGH"), samples=1024)) == [(4, 7), (2, 7), (1, 3)]
    assert key(model, dict(channels=list("ABCDEFGH"), samples=256)) == [(1, 3)]
    assert key(model, dict(channels=list("ABCDEFGHIJKLM"), samples=1280)) == [(2, 9), (1, 3)]
    assert key(model, dict(channels=list("ABCDEFGHIJKLMNOPQR"), samples=1024)) == [(4, 14), (2, 9), (1, 3)]
    assert isinstance(key(model, dict(channels=["FPZ-CZ", "PZ-OZ"], samples=7680)), str)


class FakeBatcher:
    """Two point-montage training buckets (one without C4) and their deterministic windows."""

    def __init__(self):
        names = [["C3", "CZ", "C4", "FZ", "PZ", "O1"], ["C3", "CZ", "FZ", "PZ", "O1", "O2", "F3"]]
        self.corpus = SimpleNamespace(indices=[
            SimpleNamespace(store=SimpleNamespace(channel_names=n), samples=2048, name=f"b{i}",
                            union_hours=lambda rows: float(len(rows))) for i, n in enumerate(names)])
        self.coordinates = [torch.from_numpy(standard_1005_085(n)) for n in names]
        self.allowed = [np.arange(20), np.arange(30)]
        self.offsets = [0, 20, 50]
        self.requests = []

    def batch(self, indices, device="cpu"):
        number = 0 if indices[0] < 20 else 1
        self.requests.append(number)
        channels = len(self.corpus.indices[number].store.channel_names)
        x = torch.stack([torch.randn(channels, 2048, generator=torch.Generator().manual_seed(int(i)))
                         for i in indices]) * 10
        return x, self.coordinates[number], number


def test_tables_come_from_named_channels_or_random_subsets():
    model = RelationModel(max_anchors=14)
    batcher = FakeBatcher()
    named = dict(dataset="bnci2014004", channels=["C3", "CZ", "C4"], samples=1024)
    row, provenance = fit_relation_tables.fit_key(model, batcher, 4, 2, [named], 16, 4, "cpu")
    assert set(batcher.requests) == {0}                             # only the bucket that has C4
    assert row["anchors"] == 2 and row["support_seconds"] == 4 and row["count"] == provenance["atoms"] > 0
    assert provenance["montages"][0]["source"] == "channel names"
    model.add_table(row)
    assert model.table(4, 2)[0].shape == (6, 4)
    batcher.requests.clear()
    bipolar = dict(dataset="x", channels=["A-B", "B-C", "C-D", "D-E"], samples=1024)
    _, provenance = fit_relation_tables.fit_key(model, batcher, 4, 3, [bipolar], 16, 4, "cpu")
    assert provenance["montages"][0]["source"] == "random channel subsets" and provenance["atoms"] > 0


# ----------------------------------------------------------------------------- extraction reuse

def fake_cell(y):
    return SimpleNamespace(name="bnci2014004", x=np.zeros((len(y), 3, 8), np.float32), y=np.asarray(y),
                           subjects=np.arange(len(y)) % 2, xyz=np.zeros((3, 3), np.float32), usage=None,
                           image_features=None, channel_names=["C3", "CZ", "C4"],
                           meta=dict(name="bnci2014004", task="classification", metric="balanced_accuracy",
                                     split_method="LOSO", channel_names=["C3", "CZ", "C4"]))


def test_write_cell_never_relabels_existing_features(tmp_path):
    first = extract_features.write_cell(fake_cell([0, 1, 0, 1]), tmp_path)
    stamp = (tmp_path / "y.npy").stat().st_mtime_ns
    assert extract_features.write_cell(fake_cell([0, 1, 0, 1]), tmp_path) == first
    assert (tmp_path / "y.npy").stat().st_mtime_ns == stamp
    assert extract_features.write_cell(fake_cell([1, 1, 0, 1]), tmp_path) != first   # no features yet
    np.save(tmp_path / "waveform_T.npy", np.zeros((4, 2), np.float32))
    np.save(tmp_path / "image_features.npy", np.zeros((4, 2), np.float32))
    with pytest.raises(ValueError, match="different cell"):
        extract_features.write_cell(fake_cell([0, 0, 0, 1]), tmp_path)


def test_outputs_are_reused_only_with_matching_identity(tmp_path):
    features = tmp_path / "waveform_T.npy"
    np.save(features, np.zeros((4, 2), np.float32))
    expected = dict(cell_sha256="c", checkpoint_sha256="k", calibration_sha256="a", sketch=dict(k=2))
    sidecar = tmp_path / "waveform_T.json"
    sidecar.write_text(json.dumps(dict(expected, status="ok", feature_bytes=features.stat().st_size)))
    assert extract_features.reusable(sidecar, expected)
    assert not extract_features.reusable(sidecar, dict(expected, checkpoint_sha256="other"))
    assert not extract_features.reusable(sidecar, dict(expected, sketch=dict(k=4)))
    np.save(features, np.zeros((5, 2), np.float32))
    assert not extract_features.reusable(sidecar, expected)


# ----------------------------------------------------------------------------- evaluation reuse

def probe_folder(tmp_path):
    """Features of one dataset (3 subjects x 20 rows) with only ``waveform_T`` extracted, and a narrowed config."""
    features, out = tmp_path / "features", tmp_path / "out"
    folder = features / "bnci2014004"
    folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    y, subjects = np.tile([0, 1], 30), np.repeat(np.arange(1, 4), 20)
    np.save(folder / "y.npy", y)
    np.save(folder / "subjects.npy", subjects)
    np.save(folder / "waveform_T.npy", (rng.normal(size=(60, 6)) + y[:, None]).astype(np.float32))
    (folder / "cell.json").write_text(json.dumps(dict(task="classification", metric="balanced_accuracy",
                                                      split_method="LOSO", cell_sha256="c")))
    note = dict(status="ok", cell_sha256="c", checkpoint_sha256="k", calibration_sha256="a", feature_sha256="f")
    (folder / "waveform_T.json").write_text(json.dumps(note))
    config = json.loads((ROOT / "configs" / "eval" / "compass.json").read_text())
    config.update(views=["waveform"], arms=["T"])
    config["datasets"] = {"bnci2014004": {"within": None, "within_na": "not defined"}}
    config["probe"]["seeds"] = [0]
    config["transforms"] = {view: ["raw", "colstd"] for view in config["transforms"]}
    return features, out, folder, note, config


def probe_all(config, features, out, device="cpu"):
    """The script's run loop without sharding; returns the runs it executed."""
    args = SimpleNamespace(datasets=None, views=None, arms=None, protocols=["cross", "within"], seeds=None)
    done = []
    for run in evaluate_compass.planned_runs(config, features, args):
        path = evaluate_compass.run_path(out, run)
        if evaluate_compass.needs_run(path, config, features, device, False):
            inputs = evaluate_compass.dataset_inputs(features / run["dataset"])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(evaluate_compass.execute(run, config, features, inputs, device, {}, 1.0)))
            done.append(run)
    return done


def summary_rows(out, config, features, device="cpu"):
    with evaluate_compass.summarise(out, config, features, device).open() as handle:
        return list(csv.DictReader(handle))


def test_runs_follow_their_features(tmp_path):
    features, out, folder, note, config = probe_folder(tmp_path)
    args = SimpleNamespace(datasets=None, views=None, arms=None, protocols=["cross", "within"], seeds=None)
    runs = evaluate_compass.planned_runs(config, features, args)
    assert [(r["protocol"], r["transform"]) for r in runs] == [("cross", "raw"), ("cross", "colstd"),
                                                              ("within", "raw"), ("within", "colstd")]
    assert probe_all(config, features, out) == runs
    assert not any(evaluate_compass.needs_run(evaluate_compass.run_path(out, r), config, features, "cpu", False)
                   for r in runs)
    assert [json.loads(evaluate_compass.run_path(out, r).read_text())["status"] for r in runs] == \
        ["ok", "ok", "n/a", "n/a"]
    failed = evaluate_compass.run_path(out, runs[0])
    failed.write_text(json.dumps(dict(json.loads(failed.read_text()), status="failed", reason="x")))
    assert not evaluate_compass.needs_run(failed, config, features, "cpu", False)
    assert evaluate_compass.needs_run(failed, config, features, "cpu", True)
    (folder / "waveform_T.json").write_text(json.dumps(dict(note, feature_sha256="new")))
    assert evaluate_compass.needs_run(evaluate_compass.run_path(out, runs[1]), config, features, "cpu", False)
    summary = evaluate_compass.summarise(out, config, features, "cpu").read_text()
    assert "stale run file" in summary and "not defined" in summary
    np.save(folder / "y.npy", np.tile([0, 1], 31))
    with pytest.raises(RuntimeError, match="feature rows"):
        evaluate_compass.execute(runs[0], config, features, evaluate_compass.dataset_inputs(folder), "cpu", {}, 1.0)


def test_changed_probe_settings_redo_runs_and_leave_the_summary(tmp_path, monkeypatch):
    features, out, _, _, config = probe_folder(tmp_path)
    config["datasets"]["bnci2014004"] = {"within": 0.5}
    runs = probe_all(config, features, out)
    assert len(runs) == 4 and probe_all(config, features, out) == []
    rows = summary_rows(out, config, features)
    assert len(rows) == 4 and all(row["T_mean"] and not row["notes"] for row in rows)

    def redone(changed, device="cpu"):
        return [(r["protocol"], r["transform"]) for r in runs
                if evaluate_compass.needs_run(evaluate_compass.run_path(out, r), changed, features, device, False)]

    everything = [(r["protocol"], r["transform"]) for r in runs]
    for key, value in (("rng", "per_fold"), ("epoch_eval", True)):
        changed = json.loads(json.dumps(config))
        changed["probe"][key] = value
        assert redone(changed) == everything
        assert all(not row["T_mean"] and "stale run file" in row["notes"]
                   for row in summary_rows(out, changed, features))
    changed = json.loads(json.dumps(config))
    changed["datasets"]["bnci2014004"]["within"] = 0.25
    assert redone(changed) == [("within", "raw"), ("within", "colstd")]
    assert redone(config, device="cuda") == everything
    assert not any(row["T_mean"] for row in summary_rows(out, config, features, device="cuda"))
    changed = json.loads(json.dumps(config))
    changed["transforms"]["waveform"] = ["raw"]    # colstd run files stay on disk but leave the summary
    assert [(row["protocol"], row["transform"]) for row in summary_rows(out, changed, features)] == \
        [("cross", "raw"), ("within", "raw")]
    monkeypatch.setattr(evaluate_compass, "PROBE_RECIPE", dict(evaluate_compass.PROBE_RECIPE, epochs=19))
    assert redone(config) == everything


def test_views_that_were_not_extracted_are_not_probed(tmp_path):
    features, out, _, _, config = probe_folder(tmp_path)
    config.update(views=["waveform", "dynamics"], arms=["T", "O"])
    runs = probe_all(config, features, out)
    assert {(r["view"], r["arm"]) for r in runs} == {("waveform", "T")}
    rows = {(row["protocol"], row["transform"], row["view"]): row for row in summary_rows(out, config, features)}
    assert len(rows) == 8
    dynamics = rows[("cross", "raw", "dynamics")]
    assert dynamics["T_mean"] == "" and dynamics["notes"] == "O seed 0 not extracted; T seed 0 not extracted"
    assert rows[("cross", "raw", "waveform")]["T_mean"] != ""
    assert rows[("cross", "raw", "waveform")]["notes"] == "O seed 0 not extracted"


def test_probe_recipe_is_what_compass_receives():
    from opview.eval import head

    args = head.probe_args(3)
    assert all(getattr(args, key) == value for key, value in head.PROBE_RECIPE.items())
    assert args.class_weights is False and args.use_grad_clipping is False and args.use_lr_scheduler is True


# ----------------------------------------------------------------------------- extraction

def test_only_unreadable_montages_and_windows_become_na():
    three, eight = (standard_1005_085(n) for n in (["C3", "CZ", "C4"], ["FZ", "C3", "CZ", "C4", "PZ", "O1", "OZ", "O2"]))
    assert "at least 4 channels" in extract_features.not_readable("projective", three, 1024)
    assert extract_features.not_readable("projective", eight, 1024) is None
    assert "at least 3 channels" in extract_features.not_readable("relation", three[:2], 1024)
    assert extract_features.not_readable("relation", three, 1024) is None
    assert "no frequency atom" in extract_features.not_readable("frequency", three, 1000)
    assert extract_features.not_readable("waveform", three[:1], 256) is None


def extraction_inputs(tmp_path, drop=None):
    """Seeded Dynamics and Projective checkpoints, their calibrations (``drop``: a key left out) and a small config."""
    fixtures = ROOT / "tests" / "fixtures"
    statistics = dict(dynamics=torch.load(fixtures / "dynamics.pt", weights_only=False)["statistics"],
                      projective=torch.load(fixtures / "views.pt", weights_only=False)["projective"]["statistics"])
    widths = {"encoder": {"dynamics": {"dense": 16}, "projective": {"dense": 16}},
              "operator": {"dynamics": {"moments": 16}, "projective": {"moments": 16}}}
    dims = {"dynamics": {"encoder": {"dense": 192}, "operator": {"moments": 288}},
            "projective": {"encoder": {"dense": 192}, "operator": {"moments": 242}}}
    (tmp_path / "weights").mkdir()
    (tmp_path / "calibration").mkdir()
    for view in ("dynamics", "projective"):
        config = json.loads((ROOT / "configs" / "pretrain" / f"{view}.json").read_text())
        model = random_init(view, config, 1)
        model.install_statistics(statistics[view])
        path = tmp_path / "weights" / f"{view}.pt"
        torch.save(dict(view=view, resolved_config=config, target_statistics=statistics[view],
                        model=model.state_dict(), global_step=0), path)
        sections = {section: {key: Calibration(mu=np.zeros(d), scale=np.ones(d), count=10)
                              for key, d in dims[view][family].items() if (view, section, key) != drop}
                    for section, family in (("encoder", "encoder"), ("random", "encoder"), ("operator", "operator"))}
        save_calibration(tmp_path / "calibration" / f"{view}.npz", sections,
                         dict(checkpoint_sha256=extract_features.sha256(path)))
    settings = dict(sketch=dict(k={"dynamics": 16, "projective": 16}, seed=7, widths=widths), views=["dynamics", "projective"], arms=["T", "O"])
    (tmp_path / "eval.json").write_text(json.dumps(settings))
    names = ["C3", "CZ", "C4"]
    cell = SimpleNamespace(name="bnci2014004", x=(20 * np.random.default_rng(0).standard_normal((4, 3, 256))
                                                  ).astype(np.float32),
                           y=np.array([0, 1, 0, 1]), subjects=np.array([1, 1, 2, 2]), xyz=standard_1005_085(names),
                           usage=None, image_features=None, channel_names=names,
                           meta=dict(name="bnci2014004", task="classification", metric="balanced_accuracy",
                                     split_method="LOSO", channel_names=names))
    return cell, ["extract_features.py", "--dataset", "bnci2014004", "--checkpoints", str(tmp_path / "weights"),
                  "--calibration", str(tmp_path / "calibration"), "--out", str(tmp_path / "features"),
                  "--config", str(tmp_path / "eval.json"), "--device", "cpu"]


def test_extraction_writes_na_only_for_known_limits_and_stops_on_errors(tmp_path, monkeypatch):
    cell, argv = extraction_inputs(tmp_path)
    monkeypatch.setattr(extract_features.compass_datasets, "load", lambda *args, **kwargs: cell)
    monkeypatch.setattr("sys.argv", argv)
    extract_features.main()
    folder = tmp_path / "features" / "bnci2014004"
    notes = {name: json.loads((folder / f"{name}.json").read_text())
             for name in ("dynamics_T", "dynamics_O", "projective_T", "projective_O")}
    assert notes["dynamics_T"]["status"] == notes["dynamics_O"]["status"] == "ok"
    assert np.load(folder / "dynamics_T.npy").shape == (4, 16)
    assert all(notes[f"projective_{arm}"]["status"] == "n/a" and "at least 4 channels" in notes[f"projective_{arm}"]
               ["reason"] for arm in ("T", "O"))
    stamps = {name: (folder / f"{name}.json").stat().st_mtime_ns for name in notes}
    extract_features.main()                                                 # everything is reused
    assert {name: (folder / f"{name}.json").stat().st_mtime_ns for name in notes} == stamps
    broken = tmp_path / "broken"
    broken.mkdir()
    cell, argv = extraction_inputs(broken, drop=("dynamics", "encoder", "dense"))
    monkeypatch.setattr("sys.argv", argv + ["--views", "dynamics", "--arms", "T"])
    with pytest.raises(KeyError, match="calibration"):
        extract_features.main()
    assert not (broken / "features" / "bnci2014004" / "dynamics_T.json").exists()


def test_standardize_is_part_of_the_feature_identity(tmp_path, monkeypatch):
    """Switching one family re-extracts only that family's arms; the default leaves the sidecar identity unchanged."""
    cell, argv = extraction_inputs(tmp_path)
    monkeypatch.setattr(extract_features.compass_datasets, "load", lambda *args, **kwargs: cell)
    monkeypatch.setattr("sys.argv", argv)
    extract_features.main()
    folder = tmp_path / "features" / "bnci2014004"
    note = lambda name: json.loads((folder / f"{name}.json").read_text())
    assert set(note("dynamics_T")["sketch"]) == {"k", "seed", "widths"}
    first = {name: np.load(folder / f"{name}.npy") for name in ("dynamics_T", "dynamics_O")}
    stamps = {name: (folder / f"{name}.json").stat().st_mtime_ns for name in first}
    settings = json.loads((tmp_path / "eval.json").read_text())
    settings["sketch"]["standardize"] = {"encoder": {"dynamics": "none"}}
    (tmp_path / "eval.json").write_text(json.dumps(settings))
    extract_features.main()
    assert note("dynamics_T")["sketch"]["standardize"] == "none" and "standardize" not in note("dynamics_O")["sketch"]
    assert (folder / "dynamics_O.json").stat().st_mtime_ns == stamps["dynamics_O"]           # reused
    assert (folder / "dynamics_T.json").stat().st_mtime_ns != stamps["dynamics_T"]           # re-extracted
    # the fixture calibration has mu 0 and scale 1, so "none" (centre 0, RMS scale 1) gives the same columns
    assert np.array_equal(np.load(folder / "dynamics_T.npy"), first["dynamics_T"])
    settings["sketch"]["standardize"] = {"encoder": {"dynamics": "dimension"}}
    (tmp_path / "eval.json").write_text(json.dumps(settings))
    extract_features.main()
    assert set(note("dynamics_T")["sketch"]) == {"k", "seed", "widths"}


def test_each_view_reads_its_reference_and_the_reference_is_part_of_the_feature_identity(tmp_path, monkeypatch):
    """The config's ``reference`` table, per view: a changed rule re-extracts that view only; the features are those
    of the referenced cell; the sidecar records rule, k and the referenced cell's hash."""
    cell, argv = extraction_inputs(tmp_path)
    monkeypatch.setattr(extract_features.compass_datasets, "load", lambda *args, **kwargs: cell)
    monkeypatch.setattr("sys.argv", argv)
    extract_features.main()                                          # no table: every view as recorded
    folder = tmp_path / "features" / "bnci2014004"
    note = lambda name: json.loads((folder / f"{name}.json").read_text())
    loaded = json.loads((folder / "cell.json").read_text())["cell_sha256"]
    names = ("dynamics_T", "dynamics_O", "projective_T", "projective_O")
    assert all(note(name)["reference"] == dict(rule="recorded", k=None, cell_sha256=loaded) for name in names)
    stamps = {name: (folder / f"{name}.json").stat().st_mtime_ns for name in names}
    settings = json.loads((tmp_path / "eval.json").read_text())
    table = {"bnci2014004": {"dynamics": "car_rescaled"}}
    (tmp_path / "eval.json").write_text(json.dumps(dict(settings, reference=table)))
    extract_features.main()
    rescaled, record = extract_features.compass_datasets.referenced(cell, "car_rescaled")
    assert record["k"] > 0 and record["cell_sha256"] != loaded
    assert note("dynamics_T")["reference"] == note("dynamics_O")["reference"] == record
    assert note("dynamics_T")["cell_sha256"] == loaded                                   # cell.json's, as loaded
    assert all((folder / f"{name}.json").stat().st_mtime_ns != stamps[name] for name in names[:2])   # re-extracted
    assert all((folder / f"{name}.json").stat().st_mtime_ns == stamps[name] for name in names[2:])   # reused
    (tmp_path / "plain.json").write_text(json.dumps(settings))       # the referenced cell, extracted as recorded
    monkeypatch.setattr(extract_features.compass_datasets, "load", lambda *args, **kwargs: rescaled)
    monkeypatch.setattr("sys.argv", argv + ["--out", str(tmp_path / "direct"), "--config", str(tmp_path / "plain.json"),
                                            "--views", "dynamics"])
    extract_features.main()
    for name in names[:2]:
        direct = np.load(tmp_path / "direct" / "bnci2014004" / f"{name}.npy")
        assert np.array_equal(np.load(folder / f"{name}.npy"), direct)


def test_write_cell_removes_the_files_of_an_earlier_cell(tmp_path):
    with_usage = fake_cell([0, 1, 0, 1])
    with_usage.usage, with_usage.meta = np.array(["train", "test"] * 2), dict(with_usage.meta, build="paper")
    extract_features.write_cell(with_usage, tmp_path)
    assert (tmp_path / "usage.npy").exists() and json.loads((tmp_path / "cell.json").read_text())["build"] == "paper"
    extract_features.write_cell(fake_cell([1, 1, 0, 1]), tmp_path)
    assert not (tmp_path / "usage.npy").exists() and "build" not in json.loads((tmp_path / "cell.json").read_text())


# ----------------------------------------------------------------------------- calibration windows

def test_relation_operator_reads_signed_derivations_through_their_measurement():
    measurement = signed_measurement("hmc-sleep", ["C3", "C4", "F4", "O2"])
    x = 20 * torch.randn(2, 4, 1024, generator=torch.Generator().manual_seed(0))
    config = {"model": {"max_anchors": 14}}
    tokens = readout.arm_tokens("relation", "O", None, config, x, None, {"support_seconds": 2,
                                                                         "measurement": measurement})
    assert set(tokens) == {"shape", "scale"}
    assert bool(tokens["scale"].valid.all())
    with pytest.raises(ValueError, match="point coordinates"):
        readout.arm_tokens("relation", "O", None, config, x, None, {"support_seconds": 2})


def test_calibration_draws_only_the_windows_the_view_trains_on(tmp_path, monkeypatch):
    """A store in the corpus without a Dynamics share, and the dev subject, never reach the calibration."""
    from opview.data.geometry import standard_1005_unit
    from opview.data.quality import scan_store
    from opview.data.store import Recording, Store, write_store
    from opview.pretrain import train as trainer

    fit_calibration = script("fit_calibration")
    names = ["FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4"]
    corpus = {"stores": [], "banks": [], "weights": {"dynamics": {"toy": 0.7, "small": 0.3}}}
    (tmp_path / "corpora" / "splits").mkdir(parents=True)
    for name, lengths in (("toy", {"r0": 40, "r1": 20}), ("small", {"r2": 12}), ("other", {"r3": 40})):
        recordings = [Recording(r, "2" if r == "r1" else "1", "s", "1", 256.0, s * 256, "average", r)
                      for r, s in lengths.items()]

        def render(recording, start, span):
            rng = np.random.default_rng([int(recording.recording_id[1:]), start])
            return (20.0 * rng.standard_normal((len(names), span))).astype(np.float32)

        write_store(tmp_path / "stores" / name, dataset_id=name, recordings=recordings, channel_names=names,
                    channel_coordinates=standard_1005_unit(names), coordinate_frame="head",
                    coordinate_units="unit_sphere", coordinate_source="standard_1005", grain_seconds=4,
                    preprocessing_contract_id="test", render=render)
        scan_store(Store(tmp_path / "stores" / name), {"interpolate": True, "car": False,
                                                       "derivation": "common_monopolar"},
                   tmp_path / "quality", gross_uv=5000.0, flat_ptp_uv=0.01, max_bad_fraction=0.1)
        (tmp_path / "corpora" / "splits" / f"{name}.json").write_text(
            json.dumps({"pretrain": ["1"], "dev": ["2"], "test": []}))
        corpus["stores"].append({"dataset_id": name, "store": name, "split": f"{name}.json"})
    (tmp_path / "corpora" / "toy_corpus.json").write_text(json.dumps(corpus))
    monkeypatch.setattr(trainer, "CORPORA", tmp_path / "corpora")
    config = {"view": "dynamics", "model": {"dim": 16, "heads": 2, "depth": 2, "max_drop_path": 0.0},
              "corpus": "toy_corpus", "support_rule": "default", "seed": 0,
              "sampler": {"cost_budget": 8 * 8192 * 2, "max_batch": 2},
              "statistics": {"batches": 4, "minimum_windows": 8}}
    roots = dict(store_root=tmp_path / "stores", quality_root=tmp_path / "quality")
    model, _, _, _, statistics, _ = trainer.prepare(config, device=torch.device("cpu"), **roots)
    checkpoint = tmp_path / "dynamics.pt"
    torch.save(dict(view="dynamics", resolved_config=config, target_statistics=statistics,
                    model=model.state_dict(), global_step=0), checkpoint)
    monkeypatch.setattr("sys.argv", ["fit_calibration.py", "--checkpoint", str(checkpoint), "--store-root",
                                     str(roots["store_root"]), "--quality-root", str(roots["quality_root"]),
                                     "--output", str(tmp_path / "dynamics.npz"), "--windows", "64", "--batch", "4",
                                     "--device", "cpu"])
    fit_calibration.main()
    calibration, meta = load_calibration(tmp_path / "dynamics.npz")
    assert set(meta["buckets"]) == {"toy::s8192", "small::s3072"} and meta["windows"] == 64
    assert meta["buckets"]["toy::s8192"] > meta["buckets"]["small::s3072"]
    assert set(calibration) == {"encoder", "random", "operator"} and set(calibration["operator"]) == {"moments"}
