"""Pretrain one view from a config in configs/pretrain (e.g. configs/pretrain/dynamics.json)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from opview.pretrain.train import train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--store-root", type=Path, required=True, help="directory holding the built stores and banks")
    parser.add_argument("--quality-root", type=Path, required=True, help="QC overlays (<dataset>.npz, banks/)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", type=Path, help="a resume_XXXXXXXX.pt written with --full-checkpoints")
    parser.add_argument("--full-checkpoints", action="store_true",
                        help="also write resume_XXXXXXXX.pt (optimizer, schedule, RNG and sampler state)")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    train(config, store_root=args.store_root, quality_root=args.quality_root, output=args.output, device=args.device,
          resume=args.resume, full_checkpoints=args.full_checkpoints)


if __name__ == "__main__":
    main()
