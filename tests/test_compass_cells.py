"""Cell format handed to evaluation and the evaluation reference; raw/cached checks run only when caches are
present."""
import json
import math
import os
import pickle
from pathlib import Path

import numpy as np
import pytest

from opview.data import compass_datasets
from opview.data.geometry import bipolar_midpoint_085, standard_1005_085


def test_nakanishi_cell_format(tmp_path):
    names = ["PO7", "PO3", "POZ", "PO4", "PO8", "O1", "OZ", "O2"]
    path = tmp_path / "nakanishi.npz"
    np.savez(path, x=np.zeros((4, 8, 1024), np.float32), y=np.arange(4), subject_ids=np.asarray(["S1", "S1", "S2", "S2"]),
             channel_names=np.asarray(names), class_names=np.asarray([f"{f}Hz" for f in range(4)]))
    x, y, subjects, xyz, usage, meta = compass_datasets.load("nakanishi2015", path)
    assert x.shape == (4, 8, 1024) and subjects.tolist() == [1, 1, 2, 2] and usage is None
    assert meta["channel_names"] == names and np.array_equal(xyz, standard_1005_085(names))
    assert meta["class_names"] == [f"{f}Hz" for f in range(4)] and meta["split_method"] == "LOSO"


CACHES = Path(os.environ.get("OPVIEW_CACHE_ROOT", "data/caches"))


@pytest.mark.skipif(not (CACHES / compass_datasets.CACHE_FILES["chbmit"]).exists(), reason="no CHB-MIT cache")
def test_chbmit_paper_build_rows():
    cell = compass_datasets.load("chbmit")
    assert len(cell.y) == 27436 and cell.meta["channel_names"] == list(compass_datasets.CHBMIT_CHANNELS)


@pytest.mark.skipif(not (CACHES / compass_datasets.CHBMIT_BUILDS["aligned"][0]).exists(), reason="no aligned cache")
def test_chbmit_aligned_build_rows():
    cell = compass_datasets.load("chbmit", chbmit_build="aligned")
    assert len(cell.y) == 29841 and int((cell.y == 1).sum()) == 2691 and int((cell.usage == "train").sum()) == 3806
    assert cell.meta["build"] == "aligned"


def test_chbmit_build_files_and_row_checks(tmp_path, monkeypatch):
    monkeypatch.setenv("OPVIEW_CACHE_ROOT", str(tmp_path))
    assert compass_datasets.CHBMIT_BUILDS["paper"][0] == compass_datasets.CACHE_FILES["chbmit"]
    for n, (build, (filename, rows)) in enumerate(compass_datasets.CHBMIT_BUILDS.items(), start=2):
        np.savez(tmp_path / filename, x=np.zeros((n, 18, 1024), np.float32), y=np.zeros(n, np.int64),
                 subject_ids=np.ones(n, np.int64), usage=np.asarray(["train"] * n),
                 channel_names=np.asarray(compass_datasets.CHBMIT_CHANNELS))
        with pytest.raises(ValueError, match=f"{build} build should hold {rows} windows, found {n}"):
            compass_datasets.load("chbmit", chbmit_build=build)
    with pytest.raises(ValueError):
        compass_datasets.load("chbmit", chbmit_build="other")
    with pytest.raises(ValueError):
        compass_datasets.build_cache("seed", tmp_path, tmp_path, chbmit_build="aligned")


def test_chbmit_aligned_generator_reads_multi_space_seizure_lines(tmp_path, monkeypatch):
    """Two spaces after "Time:" make the Compass generator drop a seizure; the aligned build keeps it."""
    highlevel = pytest.importorskip("pyedflib.highlevel")
    for variable in ("MNE_DATA", "CHB_MIT_RAW_DIR", "CHB_MIT_OUTPUT_DIR"):
        monkeypatch.setenv(variable, str(tmp_path))
    case = tmp_path / "raw" / "physionet" / "chbmit" / "1.0.0" / "chb01"
    case.mkdir(parents=True)
    signals = np.random.default_rng(0).uniform(-150, 150, (18, 256 * 1800))
    headers = highlevel.make_signal_headers(list(compass_datasets.CHBMIT_CHANNELS), sample_frequency=256)
    highlevel.write_edf(str(case / "chb01_01.edf"), signals, headers)
    (case / "chb01-summary.txt").write_text(
        "File Name: chb01_01.edf\nFile Start Time: 10:00:00\nFile End Time: 10:30:00\n"
        "Number of Seizures in File: 2\nSeizure 1 Start Time: 700 seconds\nSeizure 1 End Time:  720 seconds\n"
        "Seizure 2 Start Time: 1500 seconds\nSeizure 2 End Time: 1512 seconds\n")
    builds = {}
    for build in ("paper", "aligned"):
        path = compass_datasets.build_cache("chbmit", tmp_path / "raw", tmp_path / build, chbmit_build=build)
        assert path.name == compass_datasets.CHBMIT_BUILDS[build][0]
        with np.load(path) as z:
            builds[build] = {key: z[key] for key in z.files}
    paper, aligned = builds["paper"], builds["aligned"]
    assert (tmp_path / "paper" / "CHB_MIT.pkl").exists() and not (tmp_path / "aligned" / "CHB_MIT.pkl").exists()
    assert {k: (v.dtype, v.shape[1:]) for k, v in paper.items()} == {k: (v.dtype, v.shape[1:]) for k, v in aligned.items()}
    # paper: only seizure 2 (3 ictal windows + 150 pre-ictal); aligned: seizure 1 (5 + 150) then seizure 2
    assert paper["y"].tolist() == [1] * 3 + [0] * 150 and (paper["usage"] == "train").all()
    assert aligned["y"].tolist() == [1] * 5 + [0] * 150 + [1] * 3 + [0] * 150
    assert aligned["usage"].tolist() == ["train"] * 155 + ["test"] * 153
    assert np.array_equal(aligned["x"][155:], paper["x"])
    stored, _, _ = highlevel.read_edf(str(case / "chb01_01.edf"))
    ictal = stored[:, 700 * 256:720 * 256].reshape(18, 5, 1024).transpose(1, 0, 2)
    assert np.array_equal(aligned["x"][:5], ictal.astype(np.float32))


# ----------------------------------------------------------------------------- evaluation reference

ROOT = Path(__file__).resolve().parents[1]


def reference_cell(rows=12, channels=8, samples=256, seed=0):
    """A float32 cell of three subjects whose windows share a large common mode (the recording reference's) and
    differ in amplitude."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((rows, channels, samples)) + 3 * rng.standard_normal((rows, 1, samples))
    x *= rng.uniform(0.5, 2, size=(rows, 1, 1))
    names = ["PO7", "PO3", "POZ", "PO4", "PO8", "O1", "OZ", "O2"][:channels]
    return compass_datasets.Cell("nakanishi2015", (20 * x).astype(np.float32), np.tile([0, 1], rows // 2),
                                 np.repeat([1, 2, 3], rows // 3), standard_1005_085(names), names, ["a", "b"])


def common_average_referenced_ref(x):
    """Reference ``common_average_referenced`` implementation."""
    return (x - x.mean(axis=1, keepdims=True)).astype(np.float32)


def car_rescaled_ref(x):
    """Reference CAR with median window RMS rescaling."""
    y = common_average_referenced_ref(x)
    k = float(np.median(np.sqrt((np.asarray(x, np.float64) ** 2).mean(axis=(1, 2))))
              / np.median(np.sqrt((np.asarray(y, np.float64) ** 2).mean(axis=(1, 2)))))
    return (y * k).astype(y.dtype)


def median_window_rms(x) -> float:
    """By hand, in Python floats: per window the RMS over channels and samples, then the median over windows."""
    rms = sorted(math.sqrt(sum(float(v) ** 2 for v in window.ravel()) / window.size) for window in x)
    middle = len(rms) // 2
    return rms[middle] if len(rms) % 2 else (rms[middle - 1] + rms[middle]) / 2


def test_reference_rules_against_compass_the_fine_tuning_code_and_by_hand():
    compass_datasets._compass_imports()
    from utils.preprocessing import Preprocessor        # Compass's
    cell = reference_cell()
    loaded, peak = cell.x.copy(), float(np.max(np.abs(cell.x)))
    same, record = compass_datasets.referenced(cell, "recorded")
    assert same is cell and record == dict(rule="recorded", k=None, cell_sha256=compass_datasets.cell_sha256(cell))

    car, record = compass_datasets.referenced(cell, "car")
    assert car.x.dtype == np.float32 and car.x.shape == loaded.shape and record["k"] is None
    assert np.array_equal(car.x, Preprocessor().common_average_reference(loaded))   # same float32 operations
    assert np.array_equal(car.x, common_average_referenced_ref(loaded))             # what --car applied
    assert np.sqrt(np.mean(loaded.astype(np.float64).sum(axis=1) ** 2)) > 0.1 * peak      # the raw sum is far from 0
    assert np.max(np.abs(car.x.astype(np.float64).sum(axis=1))) <= 1e-5 * peak            # every window and sample

    rescaled, rescaled_record = compass_datasets.referenced(cell, "car_rescaled")
    k = median_window_rms(loaded) / median_window_rms(car.x)
    assert rescaled_record["rule"] == "car_rescaled" and rescaled_record["k"] == pytest.approx(k, rel=1e-12)
    assert k > 1.5                                                                # the common mode was large
    assert np.array_equal(rescaled.x, car.x * np.float32(rescaled_record["k"]))  # CAR x k, product in float32
    assert np.max(np.abs(rescaled.x - car.x.astype(np.float64) * k)) <= 1e-6 * k * peak
    assert median_window_rms(rescaled.x) == pytest.approx(median_window_rms(loaded), rel=1e-6)
    assert np.array_equal(rescaled.x, car_rescaled_ref(loaded))                     # rescaled input, bitwise

    assert np.array_equal(cell.x, loaded)                                         # the loaded cell is untouched
    assert all(getattr(out, name) is getattr(cell, name) for out in (car, rescaled)
               for name in ("y", "subjects", "xyz", "channel_names", "meta"))
    digests = [record["cell_sha256"], rescaled_record["cell_sha256"], compass_datasets.cell_sha256(cell)]
    assert digests[:2] == [compass_datasets.cell_sha256(car), compass_datasets.cell_sha256(rescaled)]
    assert len(set(digests)) == 3
    with pytest.raises(ValueError):
        compass_datasets.referenced(cell, "CAR")


def test_shipped_reference_table():
    """Every average-referenced dataset gets its recorded amplitude back: monopolar motor imagery (2a, 2015001) and
    the CMS recording (Nakanishi2015) read CAR x k in the views that see the reference (waveform, dynamics,
    frequency); relation and projective average-reference inside their operators and read the cell as recorded, as
    in pretraining; every other dataset as recorded."""
    table = json.loads((ROOT / "configs" / "eval" / "compass.json").read_text())["reference"]
    views = ("waveform", "dynamics", "frequency", "relation", "projective")
    rules = {(name, view): compass_datasets.reference_rule(table, name, view)
             for name in compass_datasets.DATASETS for view in views}
    assert set(rules.values()) <= set(compass_datasets.REFERENCES)
    assert {key: rule for key, rule in rules.items() if rule != "recorded"} == {
        (name, view): "car_rescaled" for name in ("bnci2014001", "bnci2015001", "nakanishi2015")
        for view in ("waveform", "dynamics", "frequency")}


@pytest.mark.parametrize("name, k", [("bnci2014001", 2.4294), ("bnci2015001", 2.2338)])
def test_motor_imagery_rescale_constant_on_the_real_cell(name, k):
    path = CACHES / compass_datasets.CACHE_FILES[name]
    if not path.exists():
        pytest.skip(f"no {name} cache")
    assert round(compass_datasets.referenced(compass_datasets.load(name, path), "car_rescaled")[1]["k"], 4) == k


# ----------------------------------------------------------------------------- the four large Compass datasets
# Inputs are synthesised in tmp_path; the full-size equivalence with the unmodified Compass

def test_protocol_metadata():
    assert set(compass_datasets.PROTOCOLS) == set(compass_datasets.DATASETS) and len(compass_datasets.DATASETS) == 13
    assert compass_datasets.PROTOCOLS["seed_vig"] == ("regression", "RMSE", "LOSO")
    assert compass_datasets.PROTOCOLS["things_eeg2"] == ("matching", "v2_top1", "LOSO")
    assert compass_datasets.PROTOCOLS["tuab"][2] == compass_datasets.PROTOCOLS["sleepedf"][2] == "10-fold"
    assert compass_datasets.PROTOCOLS["seed"] == ("classification", "balanced_accuracy", "LOSO")


def test_seed_vig_windows_targets_and_cell(tmp_path):
    from scipy.io import savemat

    names = ["FT7", "FT8", "T7", "T8", "TP7", "TP8", "CP1", "CP2", "P1", "PZ", "P2", "PO3", "POZ", "PO4", "O1",
             "OZ", "O2"]
    rng = np.random.default_rng(0)
    for folder in ("Raw_Data", "perclos_labels"):
        (tmp_path / folder).mkdir()
    signals = {}
    for filename in ("4_20151105_noon.mat", "12_20150928_noon.mat", "4_20151107_noon.mat"):
        signals[filename] = rng.standard_normal((2 * 1600, 17)) * 10
        chn = np.empty((1, 17), dtype=object)
        chn[0, :] = [np.array([n]) for n in names]
        savemat(tmp_path / "Raw_Data" / filename, {"EEG": {"data": signals[filename], "chn": chn,
                                                            "sample_rate": 200}})
        savemat(tmp_path / "perclos_labels" / filename, {"perclos": rng.random((2, 1))})
    data = compass_datasets.seed_vig_data(tmp_path)
    assert data.eeg_data.shape == (6, 17, 1600) and data.channel_names == names and data.dataset_type == "regression"
    assert data.subject_ids.tolist() == [12, 12, 4, 4, 4, 4]                 # sorted file names
    first = signals["12_20150928_noon.mat"]
    assert np.array_equal(data.eeg_data[1], first[1600:].T) and data.regression_values.shape == (6, 1)
    path = tmp_path / "SEED_VIG.pkl"
    with open(path, "wb") as handle:
        pickle.dump(data, handle)
    cell = compass_datasets.load("seed_vig", path)
    assert cell.x.shape == (6, 17, 2048) and cell.y.dtype == np.float64 and cell.meta["metric"] == "RMSE"
    assert np.array_equal(cell.xyz, standard_1005_085(names))


def _fake_edf(monkeypatch, recordings: dict, annotations: dict | None = None):
    import mne

    def read_raw_edf(path, preload=True, verbose=None):
        names, rate, signal = recordings[Path(path).name]
        return mne.io.RawArray(signal, mne.create_info(names, rate, "eeg"), verbose="error")

    monkeypatch.setattr(mne.io, "read_raw_edf", read_raw_edf)
    if annotations is not None:
        monkeypatch.setattr(mne, "read_annotations", lambda path: annotations[Path(path).name])


def test_sleepedf_epochs_labels_and_subjects(tmp_path, monkeypatch):
    import mne

    names = ["EEG Fpz-Cz", "EEG Pz-Oz", "EOG horizontal"]
    rng = np.random.default_rng(1)
    recordings, hypnograms = {}, {}
    for psg, hyp, epochs in (("SC4012E0-PSG.edf", "SC4012EC-Hypnogram.edf", 4),
                             ("SC4001E0-PSG.edf", "SC4001EC-Hypnogram.edf", 5),
                             ("SC4011E0-PSG.edf", "SC4011EH-Hypnogram.edf", 3)):
        recordings[psg] = (names, 100.0, rng.standard_normal((3, epochs * 3000 + 1234)) * 1e-5)
        hypnograms[hyp] = mne.Annotations([0, 30, 60, 90], [30, 30, 30, 1e4],
                                          ["Sleep stage W", "Sleep stage ?", "Sleep stage 4", "Sleep stage R"])
        (tmp_path / psg).touch()
        (tmp_path / hyp).touch()
    _fake_edf(monkeypatch, recordings, hypnograms)
    data = compass_datasets.sleepedf_data(tmp_path)
    # person 00 (one night of 5 epochs), then person 01 (nights SC4011, SC4012); the "?" epoch is dropped
    assert data.subject_ids.tolist() == [0] * 4 + [1] * 2 + [1] * 3
    assert data.labels.tolist() == [0, 3, 4, 4, 0, 3, 0, 3, 4]
    assert data.eeg_data.shape == (9, 2, 3000) and data.split_method == "10-fold"
    assert np.array_equal(data.eeg_data[1], recordings["SC4001E0-PSG.edf"][2][:2, 6000:9000])
    path = tmp_path / "SleepEDF.pkl"
    with open(path, "wb") as handle:
        pickle.dump(data, handle)
    cell = compass_datasets.load("sleepedf", path)
    assert cell.x.shape == (9, 2, 7680) and 1 < np.abs(cell.x).mean() < 100          # volts -> µV
    assert np.array_equal(cell.xyz, bipolar_midpoint_085(["Fpz-Cz", "Pz-Oz"]))


def test_tuab_crop_resample_labels_and_subject_order(tmp_path, monkeypatch):
    channels = list(compass_datasets.TUAB_CHANNELS)
    rng = np.random.default_rng(2)
    layout = {("train", "abnormal"): [("aaaaaaab_s001_t000.edf", 250.0, 200)],
              ("train", "normal"): [("aaaaaaaa_s001_t000.edf", 500.0, 35), ("aaaaaaab_s002_t000.edf", 250.0, 25)],
              ("eval", "normal"): [("aaaaaaac_s001_t000.edf", 250.0, 9)], ("eval", "abnormal"): []}
    recordings = {}
    for (partition, folder), files in layout.items():
        (tmp_path / partition / folder / "01_tcp_ar").mkdir(parents=True)
        for filename, rate, seconds in files:
            extra = ["EEG EKG1-REF"] + channels[::-1]                                 # unordered, with extras
            recordings[filename] = (extra, rate, rng.standard_normal((22, int(seconds * rate))) * 1e-5)
            (tmp_path / partition / folder / "01_tcp_ar" / filename).touch()
    _fake_edf(monkeypatch, recordings)
    data = compass_datasets.tuab_data(tmp_path)
    assert data.eeg_data.shape == (18 + 3 + 2, 21, 2500)                               # 3 min cap; 10 s windows
    assert data.labels.tolist() == [1] * 18 + [0] * 5
    assert data.subject_ids.tolist() == [0] * 18 + [1] * 3 + [0] * 2                    # aaaaaaab first, then aaaaaaaa
    assert data.channel_names[12] == "T3" and data.is_binary and data.split_method == "10-fold"
    first = recordings["aaaaaaab_s001_t000.edf"]
    assert np.allclose(data.eeg_data[0, 0], first[2][first[0].index("EEG FP1-REF"), :2500] * 1e6)
    path = tmp_path / "TUAB.pkl"
    with open(path, "wb") as handle:
        pickle.dump(data, handle)
    cell = compass_datasets.load("tuab", path)
    assert cell.x.shape == (23, 21, 2560) and cell.meta["split_method"] == "10-fold"
    assert np.array_equal(cell.xyz, standard_1005_085(data.channel_names))


def test_things_eeg2_mean_labels_features_and_cell(tmp_path):
    rng = np.random.default_rng(3)
    (tmp_path / "features").mkdir()
    features = rng.standard_normal((5, 1, 768)).astype(np.float32)
    np.save(tmp_path / "features" / "clip_feature_maps_training.npy", features)
    trees = {}
    for subject, images in ((1, 6), (2, 4)):
        trees[subject] = rng.standard_normal((images, 4, 63, 1001)).astype(np.float32)
        (tmp_path / "eeg" / f"sub-{subject:02d}").mkdir(parents=True)
        with open(tmp_path / "eeg" / f"sub-{subject:02d}" / "preprocessed_eeg_training.npy", "wb") as handle:
            pickle.dump({"preprocessed_eeg_data": trees[subject]}, handle)
    data = compass_datasets.things_eeg2_data(tmp_path / "eeg", tmp_path / "features", [1, 2])
    assert data.eeg_data.shape == (9, 63, 1001) and data.labels.tolist() == [0, 1, 2, 3, 4, 0, 1, 2, 3]
    assert data.subject_ids.tolist() == [1] * 5 + [2] * 4 and data.dataset_name == "Things2_training_2subjects_clip"
    assert np.array_equal(data.eeg_data[6], trees[2][1].mean(axis=0))
    assert np.array_equal(data.img_feature[6], features[1, 0])
    path = tmp_path / "ThingsEEG2.pkl"
    with open(path, "wb") as handle:
        pickle.dump(data, handle)
    cell = compass_datasets.load("things_eeg2", path)
    assert cell.x.shape == (9, 63, 256) and cell.image_features.shape == (9, 768)
    assert cell.meta["task"] == "matching" and cell.meta["metric"] == "v2_top1"


def test_chbmit_summary_overlap_and_midnight(tmp_path):
    from opview.data.chbmit_corrected import parse_summary

    files = [("chb99_01.edf", "22:00:00", "23:00:00", ""),
             ("chb99_02.edf", "22:59:58", "23:59:58", "Seizure Start Time: 100 seconds\nSeizure End Time: 150 seconds\n"),
             ("chb99_03.edf", "00:00:03", "01:00:03", ""),
             ("chb99_04.edf", "22:30:00", "23:30:00", "")]
    text = "Data Sampling Rate: 256 Hz\n\n" + "".join(
        f"File Name: {name}\nFile Start Time: {start}\nFile End Time: {end}\n"
        f"Number of Seizures in File: {1 if marks else 0}\n{marks}\n" for name, start, end, marks in files)
    (tmp_path / "chb99-summary.txt").write_text(text)
    records, seizures = parse_summary(tmp_path / "chb99-summary.txt")
    hours = [(r.start - records[0].start).total_seconds() / 3600 for r in records]
    # a 2 s overlap stays on the same day; a clock that wrapped, or lies far before the last end, is a new day
    assert np.allclose(hours, [0.0, 3598 / 3600, 2 + 3 / 3600, 24.5])
    assert [(s.file, (s.start - records[1].start).total_seconds()) for s in seizures] == [("chb99_02.edf", 100.0)]
