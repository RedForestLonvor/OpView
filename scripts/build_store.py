"""Build one continuous store or signal bank from raw data.

``python scripts/build_store.py <dataset_id> --raw-root <datasets/raw> --store-root <stores>`` writes it at the
path the pretraining corpus JSON names (``<stores>/shards_nonbids/lee2019-mi``, ...), using the shipped split.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from opview.data.builders import build
from opview.data.splits import read_split

CORPORA = Path(__file__).resolve().parents[1] / "opview" / "data" / "corpora"


def corpus_parent(dataset_id: str) -> Path:
    corpus = json.loads((CORPORA / "pretraining.json").read_text())
    for entry in corpus["stores"] + corpus["banks"]:
        if entry["dataset_id"] == dataset_id:
            return Path(entry.get("store") or entry["bank"]).parent
    raise KeyError(dataset_id)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_id")
    parser.add_argument("--raw-root", type=Path, required=True, help="the datasets/raw tree (see docs/data.md)")
    parser.add_argument("--store-root", type=Path, help="root of the corpus layout (the --store-root of pretraining)")
    parser.add_argument("--destination", type=Path, help="parent directory of the new store (instead of --store-root)")
    parser.add_argument("--split", type=Path, help="split JSON (default: opview/data/corpora/splits/<dataset_id>.json)")
    parser.add_argument("--cache", type=Path, default=None, help="scan cache directory (Lee2019, Stieger2021)")
    args = parser.parse_args()
    if (args.store_root is None) == (args.destination is None):
        parser.error("give exactly one of --store-root and --destination")
    destination = args.destination or args.store_root / corpus_parent(args.dataset_id)
    destination.mkdir(parents=True, exist_ok=True)
    split = read_split(args.split or CORPORA / "splits" / f"{args.dataset_id}.json")
    report = build(args.dataset_id, args.raw_root, split, destination, args.cache)
    print(json.dumps({k: report.get(k) for k in ("dataset_id", "recordings", "windows", "channels")}))


if __name__ == "__main__":
    main()
