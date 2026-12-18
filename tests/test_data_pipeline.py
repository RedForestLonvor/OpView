"""QC scan, record-local supports, repair/CAR and batch assembly on tiny synthetic stores and banks."""
import json

import numpy as np
import pytest
import torch

from opview.data.banks import open_signal_banks
from opview.data import geometry
from opview.data.geometry import standard_1005_unit
from opview.data.quality import BankQualityIndex, QualityIndex, scan_bank, scan_store
from opview.data.sampler import SupportBatcher, bucket_weights
from opview.data.store import Recording, Store, write_store
from opview.data.supports import MultiCorpusSupports, open_corpus, record_local_supports

NAMES = ["FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2"]
POLICY = {"interpolate": True, "car": True, "derivation": "common_monopolar"}
LENGTHS = {"r0": 40, "r1": 12, "r2": 20}  # seconds; r0/r1 subject 1 (pretrain), r2 subject 2 (dev)


def render(recording, start, span):
    rng = np.random.default_rng([int(recording.recording_id[1:]), start])
    grain = (20.0 * rng.standard_normal((len(NAMES), span))).astype(np.float32)
    if recording.recording_id == "r0" and start == 3 * span:
        grain[2, 100] = 6000.0  # one gross channel: repairable (capacity 1 of 10)
    if recording.recording_id == "r1" and start == span:
        grain[[0, 1]] = 1.0  # two flat channels: grain rejected
    return grain


@pytest.fixture()
def corpus_dir(tmp_path):
    recordings = [Recording(name, "1" if name != "r2" else "2", "s", "1", 256.0, seconds * 256, "average", name)
                  for name, seconds in LENGTHS.items()]
    write_store(tmp_path / "stores" / "toy", dataset_id="toy", recordings=recordings, channel_names=NAMES,
                channel_coordinates=standard_1005_unit(NAMES), coordinate_frame="head", coordinate_units="unit_sphere",
                coordinate_source="standard_1005", grain_seconds=4, preprocessing_contract_id="test", render=render)
    (tmp_path / "splits").mkdir()
    (tmp_path / "splits" / "toy.json").write_text(json.dumps({"pretrain": ["1"], "dev": ["2"], "test": []}))
    scan_store(Store(tmp_path / "stores" / "toy"), POLICY, tmp_path / "quality", gross_uv=5000.0, flat_ptp_uv=0.01,
               max_bad_fraction=0.1)
    return tmp_path


def test_scan_and_supports(corpus_dir):
    store = Store(corpus_dir / "stores" / "toy")
    quality = QualityIndex(corpus_dir / "quality" / "toy.npz", store)
    assert quality.capacity == 1
    assert np.flatnonzero(~quality.keep).tolist() == [11]  # r1 grain 1
    buckets, summary = record_local_supports(store, quality)
    assert [b.name for b in buckets] == ["toy::s1024", "toy::s5120", "toy::s8192"]
    assert [b.starts.tolist() for b in buckets] == [[10, 12], [13], [0, 1, 2]]
    assert summary["rejected_grains"] == 1 and summary["good_runs"] == 4
    assert buckets[2].union_hours(np.arange(3)) == pytest.approx(40 / 3600)
    assert buckets[0].union_hours(np.arange(2)) == pytest.approx(8 / 3600)


def test_repair_and_common_average(corpus_dir):
    from mne.channels.interpolation import _make_interpolation_matrix

    store = Store(corpus_dir / "stores" / "toy")
    quality = QualityIndex(corpus_dir / "quality" / "toy.npz", store)
    raw = store.contiguous(0, 8).astype(np.float64)
    good = np.ones(len(NAMES), dtype=bool)
    good[2] = False
    xyz = store.coordinates().astype(np.float64)
    raw[2] = _make_interpolation_matrix(xyz[good], xyz[~good]) @ raw[good]
    expected = (raw - raw.mean(axis=0, keepdims=True)).astype(np.float32)
    np.testing.assert_array_equal(quality.signal(0, 8), expected)


def test_open_corpus_and_batches(corpus_dir):
    corpus = {"stores": [{"dataset_id": "toy", "store": "toy", "split": "toy.json"}]}
    supports, train, held, _ = open_corpus(corpus, corpus_dir / "stores", corpus_dir / "quality",
                                           split_root=corpus_dir / "splits")
    assert train.tolist() == [0, 1, 3, 4, 5] and held.tolist() == [2]
    batcher = SupportBatcher(supports, train)
    assert [(s.name, s.supports) for s in batcher.specs()] == [("toy::s1024", 2), ("toy::s8192", 3)]
    signal, xyz, number = batcher.batch([2, 4])
    assert number == 2 and signal.shape == (2, len(NAMES), 8192) and signal.dtype == torch.float32
    np.testing.assert_array_equal(xyz.numpy(), standard_1005_unit(NAMES) * np.float32(0.085))
    np.testing.assert_array_equal(signal[1].numpy(), supports.indices[2].signal(2))
    with pytest.raises(ValueError):
        batcher.batch([0, 2])


def test_store_subjects_must_be_in_the_split(corpus_dir):
    corpus = {"stores": [{"dataset_id": "toy", "store": "toy", "split": "toy.json"}]}
    (corpus_dir / "splits" / "toy.json").write_text(json.dumps({"pretrain": ["01"], "dev": ["2"], "test": []}))
    with pytest.raises(ValueError, match=r"toy: store subjects in neither .*\['1'\]"):
        open_corpus(corpus, corpus_dir / "stores", corpus_dir / "quality", split_root=corpus_dir / "splits")


def angle_degrees(a, b):
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return np.degrees(np.arccos(np.clip((a * b).sum(1), -1.0, 1.0)))


def test_mamem_stores_read_the_gsn_template_frame(tmp_path):
    """MAMEM I/II recorded head-frame GSN directions; training (batches and repair) reads the template's own frame."""
    names = [f"E{i}" for i in range(1, 21)]
    head_frame = geometry.unit_sphere(np.stack([geometry.gsn_hydrocel_256_positions()[n] for n in names]))
    recordings = [Recording("r0", "1", "s", "1", 256.0, 8 * 256, "VREF", "r0")]
    write_store(tmp_path / "mamem1", dataset_id="mamem1", recordings=recordings, channel_names=names,
                channel_coordinates=head_frame, coordinate_frame="head", coordinate_units="unit_sphere",
                coordinate_source="official_E1_E256_order_GSN_HydroCel_256_template", grain_seconds=1,
                preprocessing_contract_id="test",
                render=lambda recording, start, span: np.random.default_rng(start).standard_normal(
                    (len(names), span)).astype(np.float32))
    store = Store(tmp_path / "mamem1")
    assert np.array_equal(np.load(tmp_path / "mamem1" / "channel_coordinates.npy"), head_frame)
    native = geometry.gsn_hydrocel_256_unit(names)
    assert np.array_equal(store.coordinates(), native) and angle_degrees(head_frame, native).max() > 10
    scan_store(store, {"interpolate": True, "car": False, "derivation": "common_monopolar"}, tmp_path / "quality",
               gross_uv=5000.0, flat_ptp_uv=0.01, max_bad_fraction=0.1)
    assert np.array_equal(QualityIndex(tmp_path / "quality" / "mamem1.npz", store).xyz, native.astype(np.float64))
    buckets, _ = record_local_supports(store, QualityIndex(tmp_path / "quality" / "mamem1.npz", store))
    _, xyz, _ = SupportBatcher(MultiCorpusSupports(buckets), np.arange(len(buckets[0]))).batch([0])
    np.testing.assert_array_equal(xyz.numpy(), native * np.float32(0.085))


def test_bank_rows_quality_and_partitions(tmp_path):
    root = tmp_path / "dong2023"
    root.mkdir()
    records = []
    for number, (partition, samples) in enumerate((("pretrain", 2560), ("dev", 2048))):
        x = (10.0 * np.random.default_rng(number).standard_normal((3, samples))).astype(np.float32)
        if number == 0:
            x[1, 300] = 9000.0  # grain 1 bad; coordinate-free banks repair nothing
        np.save(root / f"r{number}.npy", x)
        records.append({"recording_id": f"r{number}", "subject_id": str(number + 1), "partition": partition,
                        "status": "accepted", "signal_path": f"r{number}.npy", "samples": samples})
    manifest = {"dataset_id": "dong2023", "format": "coordinate_free_trial_signal_bank_v1",
                "channel_names": ["C3", "Cz", "C4"], "records": records}
    (root / "manifest.json").write_text(json.dumps(manifest))
    scan_bank(root / "manifest.json", tmp_path / "quality", gross_uv=5000.0, flat_ptp_uv=0.01, max_bad_fraction=0.1)
    overlay = BankQualityIndex(tmp_path / "quality" / "dong2023.npz", root / "manifest.json")
    corpus, train, held = open_signal_banks([root], {"dong2023": overlay})
    bank = corpus.indices[0]
    assert bank.samples == 1280 and len(bank) == 6 + 4  # 1 + (2560-1280)//256, 1 + (2048-1280)//256
    assert train.tolist() == [2, 3, 4, 5]  # crops at 0 and 256 touch the bad grain 1
    assert held.tolist() == [6, 7, 8, 9]
    np.testing.assert_array_equal(bank.signal(9), np.load(root / "r1.npy")[:, 768:2048])


def test_chbmit_bank_opens_one_bucket_per_montage(tmp_path):
    root = tmp_path / "chbmit"
    root.mkdir()
    layouts = [["FP1-F7", "F7-T7"], ["FP1-F7", "F7-T7", "T7-P7"]]
    records = []
    for number, layout in enumerate((0, 1, 0)):
        channels = [{"source_index": i, "source_label": label} for i, label in enumerate(layouts[layout])]
        np.save(root / f"r{number}.npy", np.zeros((len(channels), 8192 + 256), dtype=np.float32))
        records.append({"recording_id": f"r{number}", "subject_id": "1", "partition": "pretrain", "status": "accepted",
                        "signal_path": f"r{number}.npy", "samples": 8192 + 256, "channels": channels})
    manifest = {"dataset_id": "chbmit", "format": "coordinate_free_record_signal_bank_v1", "channel_names": None,
                "records": records}
    (root / "manifest.json").write_text(json.dumps(manifest))
    corpus, train, _ = open_signal_banks([root])
    banks = {bank.channels: bank for bank in corpus.indices}
    assert sorted(banks) == [2, 3] and all(bank.name.startswith("chbmit::montage-") for bank in corpus.indices)
    assert len(banks[2]) == 4 and len(banks[3]) == 2 and len(train) == 6  # 2 crops of 32 s per record
    assert banks[2].coordinates() is None and banks[2].signal(3).shape == (2, 8192)
    assert sorted(bucket_weights({"chbmit": 1.0}, SupportBatcher(corpus, train).specs()).values()) == pytest.approx([1 / 3, 2 / 3])


BANK_NAMES = ["F3", "FC5", "AF3", "F7", "T7", "P7", "O1", "O2", "P8", "T8"]


def named_bank(tmp_path, samples=(1024, 768)):
    """A DICIS-like bank (3 s crops) whose manifest records fiducial-head-frame metres."""
    root = tmp_path / "dicis_eegfmmi"
    root.mkdir()
    records = []
    for number, length in enumerate(samples):
        x = (10.0 * np.random.default_rng(number).standard_normal((len(BANK_NAMES), length))).astype(np.float32)
        if number == 0:
            x[4, 600] = 9000.0  # grain 2 has one gross channel: repaired (capacity 1 of 10)
        np.save(root / f"r{number}.npy", x)
        records.append({"recording_id": f"r{number}", "subject_id": str(number + 1), "partition": "pretrain",
                        "status": "accepted", "signal_path": f"r{number}.npy", "samples": length})
    manifest = {"dataset_id": "dicis_eegfmmi", "format": "named_montage_epoch_signal_bank_v1",
                "channel_names": BANK_NAMES, "coordinate_frame": "head", "coordinate_units": "m",
                "channel_positions_xyz": geometry.template_head_frame(BANK_NAMES, "standard_1020").tolist(),
                "records": records}
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


def test_named_bank_reads_standard_1005_085_of_its_names(tmp_path):
    from mne.channels.interpolation import _make_interpolation_matrix

    root = named_bank(tmp_path)
    scan_bank(root / "manifest.json", tmp_path / "quality", gross_uv=5000.0, flat_ptp_uv=0.01, max_bad_fraction=0.1)
    overlay = BankQualityIndex(tmp_path / "quality" / "dicis_eegfmmi.npz", root / "manifest.json")
    corpus, train, _ = open_signal_banks([root], {"dicis_eegfmmi": overlay})
    chart = geometry.standard_1005_085(BANK_NAMES)
    recorded = np.asarray(json.loads((root / "manifest.json").read_text())["channel_positions_xyz"])
    assert np.array_equal(corpus.indices[0].coordinates(), chart) and angle_degrees(recorded, chart).max() > 15
    assert train.tolist() == [0, 1, 2]  # 1 + (1024 - 768) // 256 crops of r0, one of r1
    _, xyz, _ = SupportBatcher(corpus, train).batch([1])
    np.testing.assert_array_equal(xyz.numpy(), chart)
    # The spherical-spline repair of the gross channel uses the same chart.
    raw = np.load(root / "r0.npy")[:, 256:1024].astype(np.float64)
    good = np.arange(len(BANK_NAMES)) != 4
    raw[4] = _make_interpolation_matrix(chart[good].astype(np.float64), chart[~good].astype(np.float64)) @ raw[good]
    np.testing.assert_array_equal(corpus.indices[0].signal(1), raw.astype(np.float32))


def test_bank_record_shorter_than_a_crop_raises(tmp_path):
    root = named_bank(tmp_path, samples=(1024, 700))
    with pytest.raises(ValueError, match=r"dicis_eegfmmi: records shorter than one 768-sample crop: \['r1'\]"):
        open_signal_banks([root])


# ----------------------------------------------------------------------------- builders

def test_build_store_records_the_corpus_reference_when_a_scan_has_none(tmp_path):
    from opview.data.builders.common import Corpus, SourceRecording, build_store

    names = ("FP1", "FP2", "C3", "C4", "O1", "O2")

    def scan(roots):
        return [SourceRecording(f"r{i}", "1", "s", "1", tmp_path / f"r{i}", "", 256.0, 8 * 256, names, reference=ref)
                for i, ref in enumerate(("unknown", "Cz"))]

    def load(path, member):
        return 20.0 * np.random.default_rng(int(path.name[1:])).standard_normal((len(names), 8 * 256))

    split = {"dataset_id": "toy", "study_id": "toy", "subjects": ["1"], "train": ["1"], "pretrain": ["1"], "dev": [],
             "test": []}
    build_store(Corpus("toy", (tmp_path,), scan, load, "linked mastoids"), tmp_path / "toy", split)
    assert [r["reference"] for r in Store(tmp_path / "toy").recordings] == ["linked mastoids", "Cz"]


def test_electrodes_tsv_matches_whole_entities(tmp_path):
    from opview.data.builders.bids_readers import electrodes_tsv

    folder = tmp_path / "sub-10" / "eeg"
    folder.mkdir(parents=True)
    for name, x in (("sub-1_ses-1_electrodes.tsv", 1.0), ("sub-10_electrodes.tsv", 2.0),
                    ("sub-10_ses-2_electrodes.tsv", 3.0)):
        (folder / name).write_text(f"name\tx\ty\tz\nCz\t{x}\t0\t1\n")
    recording = folder / "sub-10_ses-1_task-rest_eeg.edf"
    assert electrodes_tsv(recording, [tmp_path])["CZ"][0] == 2.0        # "sub-1" and "ses-2" do not fit sub-10_ses-1
    (folder / "sub-10_ses-1_space-CapTrak_electrodes.tsv").write_text("name\tx\ty\tz\nCz\t4\t0\t1\n")
    assert electrodes_tsv(recording, [tmp_path])["CZ"][0] == 4.0        # an entity the recording lacks does not count
