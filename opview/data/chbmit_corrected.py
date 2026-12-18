"""Corrected CHB-MIT build (29,410 windows). NOT used by any paper number; the paper uses
the Compass generator's 27,436-window build.

Same 23 case groups, 18 bipolar rows, 256 Hz, 4 s windows, 10 min pre-ictal control
(post-ictal fallback) and first-seizure usage as the Compass generator, with four
fixes: seizures are paired with summary files by file and number (checked against
the PhysioNet ``.seizures`` annotations), missing bipolar rows are derived from a
shared reference instead of zero-filled, every kept window has complete real samples,
and control windows overlapping any seizure are dropped.
"""
from __future__ import annotations

import re
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

RATE, WINDOW, CONTROL = 256, 4, 600
OVERLAP = timedelta(minutes=5)   # consecutive files may overlap this much; an earlier start clock is a new day
CHANNELS = ("FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP1-F3", "F3-C3", "C3-P3", "P3-O1", "FP2-F4", "F4-C4",
            "C4-P4", "P4-O2", "FP2-F8", "F8-T8", "T8-P8", "P8-O2", "FZ-CZ", "CZ-PZ")


@dataclass(frozen=True)
class Recording:
    name: str
    start: datetime
    end: datetime


@dataclass(frozen=True)
class Seizure:
    file: str
    start: datetime
    end: datetime


def _clock(value: str) -> datetime:
    hour, minute, second = map(int, re.fullmatch(r"(\d{1,2}):(\d{2}):(\d{2})", value.strip()).groups())
    return datetime(1900, 1, 1) + timedelta(hours=hour, minutes=minute, seconds=second)


def _annotated_intervals(directory: Path, filename: str) -> list[tuple[int, int]]:
    """Seizure [start, end) seconds from PhysioNet's independent WFDB ``.seizures`` file."""
    import wfdb

    samples = np.asarray(wfdb.rdann(str(directory / filename), "seizures").sample)
    return [tuple(map(int, pair)) for pair in (samples // RATE).reshape(-1, 2)]


def parse_summary(path: Path) -> tuple[list[Recording], list[Seizure]]:
    """Recordings (clock times unwrapped past midnight) and seizures, matched by file and seizure number.

    Files are listed in recording order: a start up to ``OVERLAP`` before the previous file's end overlaps
    it; a start clock earlier than that means midnight passed."""
    records, seizures, previous_end = [], [], None
    for chunk in re.split(r"(?m)^\s*File Name:\s*", path.read_text())[1:]:
        lines = chunk.splitlines()
        name = lines[0].strip()
        fields, marks = {}, []
        for line in (line.strip() for line in lines[1:]):
            match = re.fullmatch(r"(File Start Time|File End Time|Number of Seizures in File):\s*(.+)", line)
            if match:
                fields[match[1]] = match[2]
            elif line.startswith("Seizure"):
                match = re.fullmatch(r"Seizure(?:\s+(\d+))?\s+(Start|End)\s+Time:\s*(\d+)\s+seconds", line)
                marks.append((int(match[1]) if match[1] else None, match[2], int(match[3])))
        count = int(fields["Number of Seizures in File"])
        start, end = _clock(fields["File Start Time"]), _clock(fields["File End Time"])
        while previous_end is not None and start < previous_end - OVERLAP:
            start += timedelta(days=1)
        while end < start:
            end += timedelta(days=1)
        previous_end = end
        records.append(Recording(name, start, end))
        if len(marks) != 2 * count:
            raise ValueError(f"{name}: {count} seizures declared, {len(marks)} Start/End fields")
        pairs = [(marks[2 * i], marks[2 * i + 1]) for i in range(count)]
        numbered = all(a[0] in ((i + 1, None) if count == 1 else (i + 1,)) and a[0] == b[0]
                       for i, (a, b) in enumerate(pairs))
        if not numbered and _annotated_intervals(path.parent, name) != [(a[2], b[2]) for a, b in pairs]:
            raise ValueError(f"{name}: summary seizure numbering disagrees with the .seizures annotations")
        for a, b in pairs:
            seizures.append(Seizure(name, start + timedelta(seconds=a[2]), start + timedelta(seconds=b[2])))
    return records, seizures


def channel_plan(labels: list[str], filename: str) -> list[tuple[tuple[int, float], ...]]:
    """Each target row from a direct bipolar channel, else as the difference of two same-reference channels."""
    labels = [x.strip().upper() for x in labels]
    if "01" in labels:  # chb12_28/29 label O1 as "01" at row 9
        if filename not in ("chb12_28.edf", "chb12_29.edf") or labels[8] != "01":
            raise ValueError(f"{filename}: unexpected electrode label 01")
        labels[8] = "O1"
    index: dict[str, int] = {}
    for i, label in enumerate(labels):
        index.setdefault(label, i)
    plan = []
    for target in CHANNELS:
        if target in index:
            plan.append(((index[target], 1.0),))
            continue
        a, b = target.split("-")
        choices = [((index[a], 1.0), (index[b], -1.0))] if a in index and b in index else []
        refs_a = {label[len(a) + 1:]: i for label, i in index.items() if label.startswith(a + "-")}
        refs_b = {label[len(b) + 1:]: i for label, i in index.items() if label.startswith(b + "-")}
        choices += [((refs_a[r], 1.0), (refs_b[r], -1.0)) for r in sorted(refs_a.keys() & refs_b.keys())]
        if len(choices) != 1:
            raise ValueError(f"{filename}: {target} has {len(choices)} derivations")
        plan.append(choices[0])
    return plan


class SourceReader:
    """Reads physical samples (µV) of one case's EDF files, keeping at most four open."""

    def __init__(self, root: Path, case: str) -> None:
        self.root, self.case, self.cache = Path(root), case, OrderedDict()

    def close(self) -> None:
        for reader, *_ in self.cache.values():
            reader.close()
        self.cache.clear()

    def read(self, name: str, first: int, last: int) -> np.ndarray | None:
        import pyedflib

        if name not in self.cache:
            path = self.root / f"chb{self.case}" / name
            if not path.exists():
                return None
            reader = pyedflib.EdfReader(str(path))
            plan = channel_plan(reader.getSignalLabels(), name)
            used = sorted({i for terms in plan for i, _ in terms})
            scale = {i: {"uv": 1.0, "mv": 1e3, "v": 1e6}[reader.getPhysicalDimension(i).strip().replace("µ", "u").replace("μ", "u").lower()]
                     for i in used}
            self.cache[name] = (reader, plan, scale, int(reader.getNSamples()[used[0]]))
            if len(self.cache) > 4:
                self.cache.popitem(last=False)[1][0].close()
        self.cache.move_to_end(name)
        reader, plan, scale, length = self.cache[name]
        last = min(last, length)
        if first >= last:
            return None
        signals = {i: reader.readSignal(i, start=first, n=last - first) * factor for i, factor in scale.items()}
        return np.stack([sum(weight * signals[i] for i, weight in terms) for terms in plan])


def _segment(reader: SourceReader, start: datetime, end: datetime, records: list[Recording]):
    n = round((end - start).total_seconds() * RATE)
    data, covered = np.full((18, n), np.nan), np.zeros(n, dtype=bool)
    for record in records:
        a, b = max(start, record.start), min(end, record.end)
        if b <= a:
            continue
        part = reader.read(record.name, round((a - record.start).total_seconds() * RATE),
                           round((b - record.start).total_seconds() * RATE))
        if part is None:
            continue
        target = round((a - start).total_seconds() * RATE)
        data[:, target:target + part.shape[1]] = part
        covered[target:target + part.shape[1]] = True
    return data, covered


def _keep(signal: np.ndarray, covered: np.ndarray, when: datetime, label: int, seizures: list[Seizure]) -> bool:
    if not covered.all() or not np.isfinite(signal).all() or np.all(np.ptp(signal, axis=1) == 0):
        return False
    stop = when + timedelta(seconds=WINDOW)
    return label == 1 or not any(when < s.end and stop > s.start for s in seizures)


def build(raw: str | Path, output: str | Path) -> Path:
    """Write ``output/chbmit_corrected.npz`` (x float32 [N,18,1024] µV, y, subject_ids, usage)."""
    raw, output = Path(raw), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    windows, labels, cases, usages = [], [], [], []

    def add(signal, case, label, group):
        windows.append(signal.astype(np.float32))
        labels.append(label), cases.append(case), usages.append("train" if group == 0 else "test")

    for case in [f"{i:02}" for i in range(1, 24)]:
        records, seizures = parse_summary(raw / f"chb{case}" / f"chb{case}-summary.txt")
        included = seizures[1:] if case == "19" else seizures   # the Compass generator drops chb19's first seizure
        reader, control_group = SourceReader(raw, case), 0
        try:
            for group, seizure in enumerate(included):
                pre = _segment(reader, seizure.start - timedelta(seconds=CONTROL), seizure.start, records)
                if pre[1].mean() >= 0.9:
                    control = (seizure.start - timedelta(seconds=CONTROL), pre)
                else:
                    post = _segment(reader, seizure.end, seizure.end + timedelta(seconds=CONTROL), records)
                    control = (seizure.end, post) if post[1].mean() >= 0.9 else None
                ictal = _segment(reader, seizure.start, seizure.end, records)
                if ictal[1].mean() >= 0.9:
                    for j in range(ictal[0].shape[1] // (WINDOW * RATE)):
                        a, b = j * WINDOW * RATE, (j + 1) * WINDOW * RATE
                        when = seizure.start + timedelta(seconds=j * WINDOW)
                        if _keep(ictal[0][:, a:b], ictal[1][a:b], when, 1, seizures):
                            add(ictal[0][:, a:b], case, 1, group)
                if control is not None:
                    start, (data, covered) = control
                    for j in range(CONTROL // WINDOW):
                        a, b = j * WINDOW * RATE, (j + 1) * WINDOW * RATE
                        when = start + timedelta(seconds=j * WINDOW)
                        if _keep(data[:, a:b], covered[a:b], when, 0, seizures):
                            add(data[:, a:b], case, 0, control_group)
                    control_group += 1
        finally:
            reader.close()
    path = output / "chbmit_corrected.npz"
    np.savez(path, x=np.stack(windows), y=np.asarray(labels, dtype=np.int64), subject_ids=np.asarray(cases, dtype="U2"),
             usage=np.asarray(usages, dtype="U5"), channel_names=np.asarray(CHANNELS))
    return path


__all__ = ["CHANNELS", "build", "parse_summary", "channel_plan"]
