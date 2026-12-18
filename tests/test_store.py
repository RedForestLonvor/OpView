"""Store write/read round trip, contiguous runs and refusal across recordings."""
import json

import numpy as np
import pytest

from opview.data.geometry import standard_1005_unit
from opview.data.store import Recording, Store, write_store

NAMES = ["Fz", "Cz", "Pz"]


def render(recording, start, span):
    t = np.arange(start, start + span, dtype=np.float64) / recording.source_sample_rate_hz
    offset = 100.0 * int(recording.recording_id[1:])
    return np.stack([offset + t + c for c in range(len(NAMES))]).astype(np.float32)  # 256 Hz source


@pytest.fixture()
def store(tmp_path):
    recordings = [Recording("r1", "7", "s1", "1", 256.0, 256 * 3 + 100, "average", "a.edf"),
                  Recording("r0", "3", "s1", "1", 256.0, 256 * 2, "average", "b.edf")]
    root = write_store(tmp_path / "toy", dataset_id="toy", recordings=recordings, channel_names=NAMES,
                       channel_coordinates=standard_1005_unit(NAMES), coordinate_frame="head",
                       coordinate_units="unit_sphere", coordinate_source="standard_1005", grain_seconds=1,
                       preprocessing_contract_id="bandpass_0p1_75hz_notch_50_60hz_v1", render=render)
    return Store(root)


def test_round_trip(store):
    assert store.grains == 5 and list(store.channel_names) == ["FZ", "CZ", "PZ"]
    assert [store.recording_id(i) for i in range(5)] == ["r0", "r0", "r1", "r1", "r1"]  # sorted recordings
    assert [store.subject(i) for i in range(5)] == ["3", "3", "7", "7", "7"]
    assert store.source_start_sample.tolist() == [0, 256, 0, 256, 512]
    xyz = store.coordinates()
    xyz[:] = 0
    assert np.array_equal(store.coordinates(), standard_1005_unit(NAMES))
    manifest = json.loads((store.root / "manifest.json").read_text())
    assert manifest["window_count"] == 5 and all("sha256" in f for f in manifest["files"].values())


def test_contiguous_joins_one_recording(store):
    signal = store.contiguous(2, 3)
    assert signal.shape == (3, 768)
    assert np.allclose(signal[0], 100.0 + np.arange(768) / 256.0)


def test_contiguous_refuses_across_recordings(store):
    with pytest.raises(ValueError):
        store.contiguous(1, 2)
    with pytest.raises(IndexError):
        store.contiguous(4, 2)


def test_existing_destination_refused(store):
    with pytest.raises(FileExistsError):
        write_store(store.root, dataset_id="toy", recordings=[], channel_names=NAMES,
                    channel_coordinates=standard_1005_unit(NAMES), coordinate_frame="head",
                    coordinate_units="unit_sphere", coordinate_source="standard_1005", grain_seconds=1,
                    preprocessing_contract_id="x", render=render)
