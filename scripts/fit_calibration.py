"""Fit one view's readout calibration on the windows the view was trained on (run after training).

The training windows are those of ``opview.pretrain.train.prepare`` with the checkpoint's config:
the view's own sources in ``corpus["weights"][view]``, their pretrain subjects, the same support
rule, QC overlay (repair, CAR), electrode coordinates and, for Projective, admitted rows.
``--windows`` 4 s crops are drawn from the training buckets with supports of at least 4 s,
buckets with probability proportional to their share of the training signal (the share the
trainer gives each bucket), rows uniformly; seed 20260916. The same crops are encoded with the
trained checkpoint (T) and with its random control (RC: ``random_init(view, config,
config["seed"])`` with the checkpoint's statistics) and run through the operator (O); Relation
reads signed-derivation buckets (hmc-sleep) through their measurement, as in training. Stored
per arm and block: the mean and per-dimension standard deviation of the valid token states:
``encoder`` (T) and ``random`` (RC) blocks (Frequency per atom 256/512/1024, Relation per
support 1/2/4 s) and ``operator`` blocks (Relation per support, local and pooled states). A 4 s
crop tiles all three Relation supports, so every support is fitted on the same crops. Any error
stops the fit.
Relation: run it on the checkpoint that ``fit_relation_tables.py`` wrote.

Usage: python scripts/fit_calibration.py --checkpoint runs/dynamics/step_00030000.pt \
           --store-root <stores> --quality-root <quality> --output calibration/dynamics.npz
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from opview.data.sampler import SupportBatcher
from opview.features.count_sketch import CalibrationFit, save_calibration
from opview.features.readout import ARMS, CALIBRATION_ARM, arm_tokens, calibration_key, load_arm
from opview.pretrain.statistics import relation_measurements
from opview.pretrain.steps import window_signal
from opview.pretrain.train import prepare

CALIBRATION_SEED = 20260916
WINDOW_SAMPLES = 1024
VARIANTS = {"frequency": [{"atom_samples": atom} for atom in (256, 512, 1024)],
            "relation": [{"support_seconds": seconds} for seconds in (1, 2, 4)]}
OPERATOR_VARIANTS = {"relation": [{"support_seconds": seconds, "states": states} for seconds in (1, 2, 4)
                                  for states in ("local", "pooled")]}


def training_windows(config: dict, store_root, quality_root, statistics: dict,
                     device) -> tuple[SupportBatcher, dict[str, float]]:
    """The view's training batcher (as the trainer builds it) and each training bucket's share of the
    training signal (its update allocation ``weight / samples`` times the signal one window carries)."""
    _, batcher, specs, weights, _, _ = prepare(config, store_root, quality_root, torch.device(device), statistics)
    shares = {spec.name: weights[spec.name] * window_signal(config["view"], spec.samples) / spec.samples
              for spec in specs}
    return batcher, shares


def draws(batcher: SupportBatcher, shares: dict[str, float], windows: int, batch: int,
          seed: int) -> list[list[int]]:
    """Single-bucket batches of flat training-row indices; buckets in proportion to their share."""
    numbers = [b for b, index in enumerate(batcher.corpus.indices)
               if index.name in shares and index.samples >= WINDOW_SAMPLES]
    if not numbers:
        raise ValueError("no training bucket holds 4 s supports")
    weight = np.array([shares[batcher.corpus.indices[b].name] for b in numbers])
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(numbers), size=windows, p=weight / weight.sum())
    out = []
    for position in np.unique(chosen):
        number = numbers[position]
        local = rng.integers(0, len(batcher.allowed[number]), size=int((chosen == position).sum()))
        flat = (batcher.offsets[number] + local).tolist()
        out.extend(flat[start:start + batch] for start in range(0, len(flat), batch))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--store-root", required=True)
    parser.add_argument("--quality-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--windows", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    view, config = payload["view"], payload["resolved_config"]
    models = {arm: load_arm(view, arm, args.checkpoint, args.device)[0] for arm in ARMS}
    batcher, shares = training_windows(config, args.store_root, args.quality_root, payload["target_statistics"],
                                       args.device)
    measurements = relation_measurements(batcher) if view == "relation" else {}
    fits = {CALIBRATION_ARM[arm]: CalibrationFit() for arm in models}
    drawn: dict[str, int] = {}
    started = time.time()
    for indices in draws(batcher, shares, args.windows, args.batch, CALIBRATION_SEED):
        x, xyz, number = batcher.batch(indices, args.device)
        x = x[..., :WINDOW_SAMPLES]
        measurement = measurements.get(number)
        if measurement is not None:
            xyz = None
        for arm, model in models.items():
            variants = OPERATOR_VARIANTS.get(view, [{}]) if arm == "O" else VARIANTS.get(view, [{}])
            for options in variants:
                read = options if measurement is None else dict(options, measurement=measurement)
                for name, block in arm_tokens(view, arm, model, config, x, xyz, read).items():
                    fits[CALIBRATION_ARM[arm]].update(calibration_key(name, options), block.states, block.valid)
        bucket = batcher.corpus.indices[number].name
        drawn[bucket] = drawn.get(bucket, 0) + len(indices)
    calibrations = {arm: fit.finish() for arm, fit in fits.items()}
    digest = hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()
    meta = dict(view=view, checkpoint=str(args.checkpoint), checkpoint_sha256=digest, corpus=config["corpus"],
                random_init_seed=int(config["seed"]), windows=sum(drawn.values()), window_samples=WINDOW_SAMPLES,
                seed=CALIBRATION_SEED, buckets=dict(sorted(drawn.items())),
                tokens={arm: {k: v.count for k, v in blocks.items()} for arm, blocks in calibrations.items()},
                seconds=round(time.time() - started, 1))
    save_calibration(args.output, calibrations, meta)
    print(json.dumps({k: meta[k] for k in ("view", "windows", "tokens", "seconds")}, indent=1), flush=True)


if __name__ == "__main__":
    main()
