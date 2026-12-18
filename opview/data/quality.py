"""Training-time quality control: per-grain bad-channel scan, support filtering, repair and CAR.

A QC overlay marks bad channels per stored grain. Supports that cross a gap, touch a
rejected grain or need more repaired channels than allowed are dropped; the rest get
one MNE spherical-spline repair for the union of their bad channels, then optional CAR.
"""
from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from opview.data.banks import bank_coordinates

RATE_HZ = 256


def detect_bad_channels(data_uv: np.ndarray, *, gross_uv: float, flat_ptp_uv: float) -> dict[str, np.ndarray]:
    """[window, channel] masks; a channel is bad if non-finite, gross (max|x| or ptp) or flat."""
    x = np.asarray(data_uv, dtype=np.float64)
    if x.ndim != 3 or x.shape[-1] < 2:
        raise ValueError("QC expects [window, channel, time] with at least two samples")
    finite = np.isfinite(x)
    nonfinite = ~finite.all(axis=-1)
    safe = np.where(finite, x, 0.0)
    maximum = np.abs(safe).max(axis=-1)
    ptp = np.ptp(safe, axis=-1)
    gross = (maximum > gross_uv) | (ptp > gross_uv)
    flat = (ptp < flat_ptp_uv) & ~nonfinite
    return {"bad": nonfinite | gross | flat, "nonfinite": nonfinite, "gross": gross, "flat": flat,
            "max_abs": maximum, "ptp": ptp}


def _geometry(xyz, channels: int) -> np.ndarray:
    points = np.asarray(xyz, dtype=np.float64)
    if points.shape != (channels, 3) or not np.isfinite(points).all():
        raise ValueError("interpolation needs finite channel-aligned [C, 3] positions")
    return points


@lru_cache(maxsize=256)
def _spline_matrix(xyz_bytes: bytes, channels: int, bad_bytes: bytes) -> np.ndarray:
    from mne.channels.interpolation import _make_interpolation_matrix

    xyz = np.frombuffer(xyz_bytes, dtype=np.float64).reshape(channels, 3)
    bad = np.unpackbits(np.frombuffer(bad_bytes, dtype=np.uint8), count=channels, bitorder="little").astype(bool)
    matrix = _make_interpolation_matrix(xyz[~bad], xyz[bad])  # spherical spline, origin (0, 0, 0)
    matrix.setflags(write=False)
    return matrix


def _repair(x: np.ndarray, union_packed: np.ndarray, xyz: np.ndarray | None, car: bool) -> np.ndarray:
    """Replace the union of bad channels once, then optionally re-reference to the average."""
    channels = x.shape[0]
    bad = np.unpackbits(union_packed, count=channels, bitorder="little").astype(bool)
    if bad.any():
        x[bad] = _spline_matrix(xyz.tobytes(), channels, union_packed.tobytes()) @ x[~bad]
    if car:
        x -= x.mean(axis=0, keepdims=True)
    if not np.isfinite(x).all():
        raise ValueError("repaired support is not finite")
    return np.array(x, dtype=np.float32, order="C")


def scan_store(store, policy: dict, output: str | Path, *, gross_uv: float, flat_ptp_uv: float,
               max_bad_fraction: float, chunk_rows: int = 64) -> dict:
    """Scan every grain of one store and write ``<output>/<dataset>.npz`` (keep, packed bad channels, report)."""
    if (policy["interpolate"] or policy["car"]) and policy.get("derivation") != "common_monopolar":
        raise ValueError(f"{store.dataset_id}: interpolation/CAR need a common monopolar derivation")
    x = store.x
    rows, channels, _ = x.shape
    capacity = int(np.floor(max_bad_fraction * channels)) if policy["interpolate"] else 0
    packed = np.empty((rows, (channels + 7) // 8), dtype=np.uint8)
    keep = np.empty(rows, dtype=bool)
    for start in range(0, rows, chunk_rows):
        stop = min(rows, start + chunk_rows)
        bad = detect_bad_channels(x[start:stop], gross_uv=gross_uv, flat_ptp_uv=flat_ptp_uv)["bad"]
        packed[start:stop] = np.packbits(bad, axis=1, bitorder="little")
        keep[start:stop] = bad.sum(axis=1) <= capacity
    report = {"dataset_id": store.dataset_id, "source": str(store.root), "shape": list(x.shape),
              "grain_seconds": float(store.grain_seconds), "policy": dict(policy),
              "capacity_channels": capacity, "gross_uv": float(gross_uv), "flat_ptp_uv": float(flat_ptp_uv),
              "max_bad_fraction": float(max_bad_fraction), "rejected_grains": int((~keep).sum())}
    path = Path(output) / f"{store.dataset_id}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, keep=keep, bad_channels_packed=packed, report_json=np.asarray(json.dumps(report)))
    return report


class QualityIndex:
    """QC overlay bound to one store; repairs a whole support with one interpolation matrix."""

    def __init__(self, path: str | Path, store) -> None:
        with np.load(path, allow_pickle=False) as data:
            self.keep = data["keep"].copy()
            self.bad_packed = data["bad_channels_packed"].copy()
            self.report = json.loads(str(data["report_json"]))
        self.store = store
        if self.report["dataset_id"] != store.dataset_id or self.report["shape"] != list(store.x.shape):
            raise ValueError(f"{path}: QC overlay does not belong to store {store.dataset_id}")
        self.channels = store.channel_count
        self.samples = store.grain_samples
        self.car = bool(self.report["policy"]["car"])
        self.capacity = int(self.report["capacity_channels"])
        self.xyz = _geometry(store.coordinates(), self.channels) if self.report["policy"]["interpolate"] else None

    def valid_starts(self, starts: np.ndarray, grains: int) -> np.ndarray:
        """Keep starts whose support stays in one gap-free recording and passes grain and union QC."""
        starts = np.asarray(starts, dtype=np.int64)
        offsets = np.arange(int(grains))
        codes, sources, spans = self.store.recording_codes, self.store.source_start_sample, self.store.source_spans
        kept = []
        for begin in range(0, len(starts), 8192):
            batch = starts[begin:begin + 8192]
            rows = batch[:, None] + offsets
            records = codes[rows]
            valid = (records == records[:, :1]).all(axis=1)
            expected = sources[rows[:, :1]] + spans[records[:, :1]] * offsets
            valid &= (sources[rows] == expected).all(axis=1)
            union = np.bitwise_or.reduce(self.bad_packed[rows], axis=1)
            count = np.unpackbits(union, axis=1, count=self.channels, bitorder="little").sum(axis=1)
            kept.append(batch[valid & self.keep[rows].all(axis=1) & (count <= self.capacity)])
        return np.concatenate(kept) if kept else starts.copy()

    def signal(self, start: int, grains: int) -> np.ndarray:
        """``[C, grains * samples]`` µV read from the original grains, repaired and optionally CAR'd."""
        block = self.store.x[start:start + grains]
        x = np.empty((self.channels, grains * self.samples), dtype=np.float32)
        x.reshape(self.channels, grains, self.samples)[...] = block.transpose(1, 0, 2)
        union = np.bitwise_or.reduce(self.bad_packed[start:start + grains], axis=0)
        return _repair(x.astype(np.float64), union, self.xyz, self.car)


def _crop_starts(keep, packed, *, channels, capacity, record_samples, starts, samples) -> np.ndarray:
    """Bank crops (sample offsets) whose 1 s grains are all kept and whose bad-channel union is repairable."""
    starts = np.asarray(starts, dtype=np.int64)
    out = []
    for begin in range(0, len(starts), 8192):
        current = starts[begin:begin + 8192]
        if not len(current):
            continue
        first, last = current // RATE_HZ, (current + samples - 1) // RATE_HZ
        grains = np.minimum(first[:, None] + np.arange(int((last - first).max()) + 1), last[:, None])
        union = np.bitwise_or.reduce(packed[grains], axis=1)
        count = np.unpackbits(union, axis=1, count=channels, bitorder="little").sum(axis=1)
        out.append(current[keep[grains].all(axis=1) & (count <= capacity)])
    return np.concatenate(out) if out else starts.copy()


def _bank_geometry(manifest: dict) -> np.ndarray | None:
    xyz = bank_coordinates(manifest)
    return None if xyz is None else _geometry(xyz, len(manifest["channel_names"]))


def scan_bank(manifest_path: str | Path, output: str | Path, *, gross_uv: float, flat_ptp_uv: float,
              max_bad_fraction: float) -> dict:
    """Scan the accepted records of one signal bank in 1 s grains (a shorter tail is its own grain)."""
    path = Path(manifest_path)
    manifest = json.loads(path.read_text())
    dataset = manifest["dataset_id"]
    geometry = _bank_geometry(manifest)
    records, all_keep, all_packed = [], [], []
    grain_offset = byte_offset = 0
    for record in (row for row in manifest["records"] if row.get("status") == "accepted"):
        x = np.load(path.parent / record["signal_path"], mmap_mode="r", allow_pickle=False)
        channels, samples = x.shape
        capacity = int(np.floor(channels * max_bad_fraction)) if geometry is not None else 0
        grains, width, full = (samples + RATE_HZ - 1) // RATE_HZ, (channels + 7) // 8, samples // RATE_HZ
        packed = np.empty((grains, width), dtype=np.uint8)
        keep = np.empty(grains, dtype=bool)
        for begin in range(0, full, 64):
            end = min(full, begin + 64)
            block = x[:, begin * RATE_HZ:end * RATE_HZ].reshape(channels, end - begin, RATE_HZ).transpose(1, 0, 2)
            bad = detect_bad_channels(block, gross_uv=gross_uv, flat_ptp_uv=flat_ptp_uv)["bad"]
            packed[begin:end] = np.packbits(bad, axis=1, bitorder="little")
            keep[begin:end] = bad.sum(axis=1) <= capacity
        tail = samples % RATE_HZ
        if tail:
            values = np.asarray(x[:, full * RATE_HZ:], dtype=np.float64)
            if tail >= 2:
                bad = detect_bad_channels(values[None], gross_uv=gross_uv, flat_ptp_uv=flat_ptp_uv)["bad"][0]
            else:  # one sample cannot show flatness
                finite = np.isfinite(values).all(axis=1)
                bad = ~finite | (np.abs(np.where(np.isfinite(values), values, 0.0)).max(axis=1) > gross_uv)
            packed[-1] = np.packbits(bad, bitorder="little")
            keep[-1] = bad.sum() <= capacity
        records.append({"recording_id": str(record["recording_id"]), "signal_path": record["signal_path"],
                        "samples": samples, "channels": channels, "grain_offset": grain_offset,
                        "packed_byte_offset": byte_offset, "grains": grains, "packed_width": width,
                        "capacity_channels": capacity})
        all_keep.append(keep)
        all_packed.append(packed.reshape(-1))
        grain_offset += grains
        byte_offset += packed.size
    report = {"dataset_id": dataset, "manifest": str(path), "format": manifest["format"],
              "interpolation": geometry is not None, "car": False, "gross_uv": gross_uv,
              "flat_ptp_uv": flat_ptp_uv, "max_bad_fraction": max_bad_fraction, "records": records}
    target = Path(output) / f"{dataset}.npz"
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, keep=np.concatenate(all_keep), bad_channels_packed=np.concatenate(all_packed),
                        report_json=np.asarray(json.dumps(report)))
    return report


class BankQualityIndex:
    """QC overlay of one signal bank, addressed by record id and sample offset; repairs, never CARs."""

    def __init__(self, path: str | Path, manifest_path: str | Path) -> None:
        with np.load(path, allow_pickle=False) as data:
            self.keep = data["keep"].copy()
            self.packed = data["bad_channels_packed"].copy()
            self.report = json.loads(str(data["report_json"]))
        self.manifest_path = Path(manifest_path)
        manifest = json.loads(self.manifest_path.read_text())
        if manifest["dataset_id"] != self.report["dataset_id"]:
            raise ValueError(f"{path}: bank QC overlay belongs to another bank")
        self.xyz = _bank_geometry(manifest)
        self.records = {str(row["recording_id"]): row for row in self.report["records"]}

    def _masks(self, record_id: str):
        record = self.records[str(record_id)]
        offset, length = record["grain_offset"], record["grains"]
        start, width = record["packed_byte_offset"], record["packed_width"]
        return record, self.keep[offset:offset + length], self.packed[start:start + length * width].reshape(length, width)

    def valid_starts(self, record_id: str, starts: np.ndarray, samples: int) -> np.ndarray:
        record, keep, packed = self._masks(record_id)
        return _crop_starts(keep, packed, channels=record["channels"], capacity=record["capacity_channels"],
                            record_samples=record["samples"], starts=starts, samples=samples)

    @lru_cache(maxsize=16)
    def _array(self, record_id: str) -> np.ndarray:
        record = self.records[record_id]
        return np.load(self.manifest_path.parent / record["signal_path"], mmap_mode="r", allow_pickle=False)

    def signal(self, record_id: str, start: int, samples: int) -> np.ndarray:
        record, _, packed = self._masks(record_id)
        union = np.bitwise_or.reduce(packed[start // RATE_HZ:(start + samples - 1) // RATE_HZ + 1], axis=0)
        x = np.array(self._array(str(record_id))[:, start:start + samples], dtype=np.float64)
        return _repair(x, union, self.xyz, car=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Write QC overlays for a corpus (stores and banks).")
    parser.add_argument("--corpus", type=Path, required=True, help="corpus JSON from opview/data/corpora")
    parser.add_argument("--store-root", type=Path, required=True)
    parser.add_argument("--policies", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gross-uv", type=float, default=5000.0)
    parser.add_argument("--flat-ptp-uv", type=float, default=0.01)
    parser.add_argument("--max-bad-fraction", type=float, default=0.1)
    args = parser.parse_args()
    from opview.data.store import Store

    corpus = json.loads(args.corpus.read_text())
    policies = json.loads(args.policies.read_text())
    thresholds = dict(gross_uv=args.gross_uv, flat_ptp_uv=args.flat_ptp_uv, max_bad_fraction=args.max_bad_fraction)
    for row in corpus["stores"]:
        report = scan_store(Store(args.store_root / row["store"]), policies[row["dataset_id"]], args.output, **thresholds)
        print(row["dataset_id"], "rejected grains", report["rejected_grains"], flush=True)
    for row in corpus.get("banks", []):
        scan_bank(args.store_root / row["bank"] / "manifest.json", args.output / "banks", **thresholds)
        print(row["dataset_id"], "scanned", flush=True)


if __name__ == "__main__":
    main()
