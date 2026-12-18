"""Build the caches of the four development cells (Lee2019 MI, ERP, SSVEP; FACED) and check each by loading it.

Usage: python scripts/build_dev_cells.py all --raw-root <datasets/raw> --caches <dir> [--workers 3]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from opview.data import dev_cells


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tasks", nargs="+", choices=(*dev_cells.TASKS, "all"))
    parser.add_argument("--raw-root", required=True)
    parser.add_argument("--caches", required=True)
    parser.add_argument("--workers", type=int, default=1, help="subjects rendered in parallel")
    args = parser.parse_args()
    for task in dev_cells.TASKS if "all" in args.tasks else args.tasks:
        began = time.time()
        if not (Path(args.caches) / task).exists():
            dev_cells.build(task, args.raw_root, args.caches, args.workers)
        cell = dev_cells.load(task, args.caches)
        meta = json.loads((Path(args.caches) / task / "cell.json").read_text())
        counts = np.asarray(list(meta["per_subject"].values()))
        print(task, cell.x.shape, "classes", dict(zip(cell.class_names, meta["class_counts"])),
              "subjects", len(np.unique(cell.subjects)), "rows per subject and class min/max",
              counts.min(0).tolist(), counts.max(0).tolist(), f"{time.time() - began:.0f}s", flush=True)


if __name__ == "__main__":
    main()
