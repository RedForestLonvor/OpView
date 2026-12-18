"""Add the Relation (support, K) tables the evaluation montages need to a trained checkpoint (run after training).

A Relation window is standardised with the pooled table of its (support, K), fitted during
pretraining for every (support, K) that occurred there. An evaluation montage can need one that
did not occur (BNCI2014004: 3 channels, K = 2; Nakanishi2015: 8 channels, K = 7 at 2 and 4 s). For
each dataset, and each ``--montage`` given by its channel names and window length, this reads only
the channel names and window length (every support that tiles the window, ``window_options``, with
``K = min(K_support, C - 1)``) and, for every missing (support, K), fits the table from the windows
Relation was trained on (``opview.pretrain.train.prepare`` with the checkpoint's
config: the view's sources, pretrain subjects, QC overlay), never from evaluation data:

- the point-montage training buckets whose stores contain all of the montage's channel names
  (case-insensitive), restricted to exactly those channels in the montage's order;
- a montage with no such bucket (e.g. bipolar derivations) uses random subsets of as many channels
  of the point-montage training buckets.

Signed-derivation buckets (hmc-sleep, read through their measurement in training) are not point
montages and are never drawn. Buckets are drawn with probability proportional to hours ** 0.5, as
the pretraining statistics are, rows uniformly; seed 20260916; ``--windows`` per montage.
Montages that need the same (support, K) are pooled into one table
(``opview.models.relation.table_from_moments``). The output is the input checkpoint with the
tables appended to ``target_statistics["pooled"]`` (so the T and RC arms read the same tables) and
their provenance in ``evaluation_tables``; nothing else changes. Fit the readout calibration on
the output.

Usage: python scripts/fit_relation_tables.py --checkpoint runs/relation/step_00030000.pt \
           --store-root <stores> --quality-root <quality> --caches <cache dir> --output weights/relation.pt \
           [--montage <name> <samples> <channel,channel,...>]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from opview.data import compass_datasets
from opview.data.sampler import SupportBatcher
from opview.features.readout import window_options
from opview.models.build import build_model
from opview.models.relation import BANDS, atom_rows, table_from_moments
from opview.moments import Moments
from opview.pretrain.statistics import relation_measurements
from opview.pretrain.train import prepare

TABLE_SEED = 20260916


def montage(name: str, cache: Path | None) -> dict:
    """Channel names, channel count and window length of one evaluation cell (its signals are not used)."""
    cell = compass_datasets.load(name, cache)
    out = dict(dataset=name, channels=[str(c).strip().upper() for c in cell.channel_names],
               samples=int(cell.x.shape[2]))
    del cell
    return out


def required_keys(model, spec: dict) -> list[tuple[int, int]] | str:
    """The (support, K) of every support that tiles a montage's windows, or why Relation cannot read it."""
    try:
        supports = window_options("relation", spec["samples"])["supports"]
    except ValueError as error:
        return str(error)
    if len(spec["channels"]) < 3:
        return "relation needs at least 3 channels"
    return [(s, min(model.supports[s].anchors, len(spec["channels"]) - 1)) for s in supports]


def bucket_channels(index) -> list[str]:
    store = getattr(index, "store", None)
    if store is not None:
        return [str(c).strip().upper() for c in store.channel_names]
    manifest = json.loads(Path(index.manifest_path).read_text())
    return [str(c).strip().upper() for c in manifest["channel_names"]]


def draw(batcher: SupportBatcher, numbers: list[int], windows: int, batch: int, rng) -> list[list[int]]:
    """Single-bucket batches of flat training rows: buckets by hours ** 0.5, rows uniformly."""
    hours = np.array([batcher.corpus.indices[b].union_hours(batcher.allowed[b]) for b in numbers])
    chosen = rng.choice(len(numbers), size=windows, p=np.sqrt(hours) / np.sqrt(hours).sum())
    out = []
    for position in np.unique(chosen):
        number = numbers[position]
        local = rng.integers(0, len(batcher.allowed[number]), size=int((chosen == position).sum()))
        flat = (batcher.offsets[number] + local).tolist()
        out.extend(flat[start:start + batch] for start in range(0, len(flat), batch))
    return out


def fit_key(model, batcher, support: int, anchors: int, montages: list[dict], windows: int, batch: int,
            device: str) -> tuple[dict, dict]:
    """One pooled table from the training windows of every montage that needs (support, K), and its provenance."""
    chart, scale = Moments(BANDS * anchors * anchors), Moments(BANDS)
    channels = {b: bucket_channels(index) for b, index in enumerate(batcher.corpus.indices)}
    derivations = relation_measurements(batcher)
    points = [b for b, index in enumerate(batcher.corpus.indices)
              if len(batcher.allowed[b]) and batcher.coordinates[b] is not None and b not in derivations
              and index.samples >= 256 * support]
    provenance = dict(support_seconds=support, anchors=anchors, montages=[])
    for number, spec in enumerate(montages):
        rng = np.random.default_rng([TABLE_SEED, support, anchors, number])
        named = [b for b in points if set(spec["channels"]) <= set(channels[b])]
        source = "channel names" if named else "random channel subsets"
        eligible = named or [b for b in points if len(channels[b]) >= len(spec["channels"])]
        if not eligible:
            raise ValueError(f"{spec['dataset']}: no training bucket holds {len(spec['channels'])} point channels")
        used: dict[str, int] = {}
        atoms = skipped = 0
        for indices in draw(batcher, eligible, windows, batch, rng):
            x, xyz, bucket = batcher.batch(indices, device)
            if named:
                keep = [channels[bucket].index(c) for c in spec["channels"]]
            else:
                keep = np.sort(rng.choice(x.shape[1], size=len(spec["channels"]), replace=False)).tolist()
            try:
                rows = atom_rows(model, x[:, keep], xyz[keep], support, retention=False)
            except ValueError:                     # a random subset whose anchor basis is ill-conditioned
                skipped += len(indices)
                continue
            if rows["anchors"] != anchors:
                raise ValueError(f"{spec['dataset']}: expected K = {anchors}, the operator gave {rows['anchors']}")
            chart.update(rows["chart"])
            scale.update(rows["scale"])
            atoms += int(rows["chart"].shape[0])
            name = batcher.corpus.indices[bucket].name
            used[name] = used.get(name, 0) + len(indices)
        provenance["montages"].append(dict(dataset=spec["dataset"], channels=spec["channels"], source=source,
                                           windows=sum(used.values()), skipped_windows=skipped, atoms=atoms,
                                           buckets=used))
    row = table_from_moments(chart, scale, anchors, support)
    provenance["atoms"] = int(row["count"])
    return row, provenance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--store-root", required=True)
    parser.add_argument("--quality-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--caches", help="directory of the cells' cache files (default: $OPVIEW_CACHE_ROOT)")
    parser.add_argument("--datasets", nargs="*", default=list(compass_datasets.DATASETS))
    parser.add_argument("--montage", nargs=3, action="append", default=[], metavar=("NAME", "SAMPLES", "CHANNELS"),
                        help="a montage without a cell: name, window samples, comma-separated channel names")
    parser.add_argument("--windows", type=int, default=1024, help="training windows per montage")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if Path(args.output).resolve() == Path(args.checkpoint).resolve():
        raise ValueError("write the extended checkpoint to a new file")

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if payload["view"] != "relation":
        raise ValueError(f"{args.checkpoint} holds {payload['view']}, not relation")
    config = payload["resolved_config"]
    model = build_model("relation", config)
    model.install_statistics(payload["target_statistics"])
    started = time.time()
    needed: dict[tuple[int, int], list[dict]] = {}
    readable = {}
    specs = [dict(dataset=name, channels=[c.strip().upper() for c in channels.split(",")], samples=int(samples))
             for name, samples, channels in args.montage]
    for name in args.datasets:
        cache = Path(args.caches) / compass_datasets.CACHE_FILES[name] if args.caches else None
        try:
            specs.append(montage(name, cache))
        except (OSError, KeyError, ValueError) as error:
            readable[name] = f"cell not loaded: {type(error).__name__}: {error}"
    for spec in specs:
        keys = required_keys(model, spec)
        if isinstance(keys, str):
            readable[spec["dataset"]] = f"n/a: {keys}"
        else:
            readable[spec["dataset"]] = "; ".join(
                f"{key} {'from pretraining' if key in model.table_indices else 'added'}" for key in keys)
            for key in keys:
                if key not in model.table_indices:
                    needed.setdefault(key, []).append(spec)
        print(spec["dataset"], readable[spec["dataset"]], flush=True)
    added = []
    if needed:
        _, batcher, _, _, _, _ = prepare(config, args.store_root, args.quality_root, torch.device(args.device),
                                         payload["target_statistics"])
        for (support, anchors), montages in sorted(needed.items()):
            row, provenance = fit_key(model, batcher, support, anchors, montages, args.windows, args.batch,
                                      args.device)
            payload["target_statistics"]["pooled"].append(row)
            added.append(provenance)
            print(json.dumps(provenance)[:400], flush=True)
    digest = hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()
    payload["evaluation_tables"] = dict(parent=str(args.checkpoint), parent_sha256=digest, seed=TABLE_SEED,
                                        windows_per_montage=args.windows, datasets=readable, tables=added,
                                        seconds=round(time.time() - started, 1))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(".partial")
    torch.save(payload, partial)
    partial.rename(output)
    print(f"{len(added)} tables added -> {output}", flush=True)


if __name__ == "__main__":
    main()
