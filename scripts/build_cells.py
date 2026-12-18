"""Build the evaluation caches: raw data -> the cache each of the 13 Compass cells is loaded from.

``python scripts/build_cells.py all --raw-root <datasets/raw> --caches data/caches``
(``--from-cache`` skips the raw step). Each cache is then loaded once as its cell
(``compass_datasets.load``, which checks it); ``extract_features.py`` and
``fit_relation_tables.py`` load their cells from these caches, so no cell file is written.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from opview.data import compass_datasets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+", help="dataset names, or 'all'")
    parser.add_argument("--raw-root", type=Path, help="the datasets/raw tree (see docs/data.md)")
    parser.add_argument("--caches", type=Path, required=True)
    parser.add_argument("--from-cache", action="store_true")
    parser.add_argument("--chbmit-build", choices=tuple(compass_datasets.CHBMIT_BUILDS), default="aligned",
                        help="'aligned' = the generator with its seizure-time parsing fixed, 29,841 windows "
                             "(default, 29,841 windows); 'paper' = unmodified Compass generator (27,436); "
                             "'corrected' = 29,410")
    args = parser.parse_args()
    names = compass_datasets.DATASETS if args.names == ["all"] else args.names
    for name in names:
        build = args.chbmit_build if name == "chbmit" else "paper"
        if args.from_cache:
            cache = args.caches / (compass_datasets.CHBMIT_BUILDS[build][0] if name == "chbmit"
                                   else compass_datasets.CACHE_FILES[name])
        else:
            cache = compass_datasets.build_cache(name, args.raw_root, args.caches, chbmit_build=build)
        cell = compass_datasets.load(name, cache, chbmit_build=args.chbmit_build)
        print(name, cell.x.shape, cache)


if __name__ == "__main__":
    main()
