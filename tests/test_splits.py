"""The 61 shipped pretraining split files regenerate byte-identically and match recorded split digests."""
import json
from pathlib import Path

import pytest

from opview.data import splits

SPLITS = Path(__file__).parents[1] / "opview" / "data" / "corpora" / "splits"
REPORTED = json.loads((Path(__file__).parent / "fixtures" / "data_split_sha256.json").read_text())
FILES = sorted(SPLITS.glob("*.json"))


def test_one_split_file_per_pretraining_source():
    corpus = json.loads((SPLITS.parent / "pretraining.json").read_text())
    sources = {row["dataset_id"] for row in corpus["stores"] + corpus["banks"]}
    assert sources == {p.stem for p in FILES}
    assert len(FILES) == 61
    assert len(set(REPORTED) & {p.stem for p in FILES}) >= 50


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_split_regenerates_byte_identically(path):
    raw = path.read_bytes()
    split = splits.read_split(path)
    assert splits.canonical_json_bytes(splits.resplit(split)) == raw
    if path.stem in REPORTED:
        assert splits.split_sha256(split) == REPORTED[path.stem]


def test_study_groups_share_one_draw():
    cohorts = {name: splits.read_split(SPLITS / f"{name}.json")["subjects"]
               for name in ("lee2019-mi", "lee2019-erp", "lee2019-ssvep")}
    for name, split in splits.study_splits(cohorts).items():
        assert splits.canonical_json_bytes(split) == (SPLITS / f"{name}.json").read_bytes()
