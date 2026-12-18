"""Fixed three-way subject splits: 70/15/15 over the people of one study.

Each study's cohort is permuted once by a seed derived from its name; the
first 15% of people are test, the next 15% dev, the rest pretrain. Tasks of one
study (Lee2019, EyeBCI, ERP CORE, Hinss2021, MAMEM, ReGAIT) inherit the same assignment;
``study_splits`` derives all but ReGAIT, whose files regenerate only through ``resplit``.
Every split file carries its own inputs (study cohort and person mapping), so
``resplit`` regenerates it exactly; stores hold only pretrain and dev subjects.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

SPLIT_SALT = "opview-pretraining-subject-split-v1"
SCHEMA = "opview_pretraining_subject_split_three_way_v1"
POLICY = "study_subject_70_15_15_v1"

STUDY_GROUPS = {
    "lee2019-mi": "lee2019",
    "lee2019-erp": "lee2019",
    "lee2019-ssvep": "lee2019",
    "nm000136": "eyebci",
    "nm000227": "eyebci",
    "nm000265": "eyebci",
    "nm000310": "eyebci",
    "hinss2021_rsraw": "hinss2021_rsraw",
    "hinss2021_workload_epochs": "hinss2021_rsraw",
    "mamem1": "mamem",
    "mamem2": "mamem",
    "mamem3": "mamem",
}
# Documented aliases of one numbered participant within a study.
PERSON_PATTERNS = {
    "lee2019": r"(?:subj|sub-)?(\d+)",
    "eyebci": r"(?:sub-)?(\d+)",
    "erpcore": r"(?:sub-|S)?(\d+)",
}


def canonical_json_bytes(value: object) -> bytes:
    """Sorted-key compact ASCII JSON plus a newline: the byte form of every split file."""
    return (json.dumps(value, allow_nan=False, ensure_ascii=True, separators=(",", ":"),
                       sort_keys=True) + "\n").encode("utf-8")


def study_id(dataset_id: str) -> str:
    if dataset_id.startswith(("erpcore_", "erpcore-")):
        return "erpcore"
    return STUDY_GROUPS.get(dataset_id, dataset_id)


def study_person(dataset_id: str, local_id: str) -> str:
    """The study-level person id of a corpus-local subject id."""
    pattern = PERSON_PATTERNS.get(study_id(dataset_id))
    if pattern is None:
        return local_id
    match = re.fullmatch(pattern, local_id)
    if match is None:
        raise ValueError(f"{dataset_id}: unrecognised study-person id {local_id!r}")
    return str(int(match.group(1)))


def three_way_split(
    dataset_id: str,
    subjects: Iterable[str],
    *,
    study: str | None = None,
    study_subjects: Iterable[str] | None = None,
    subject_to_study: Mapping[str, str] | None = None,
) -> dict:
    """The split manifest of one corpus (a JSON-ready dict)."""
    study = study or dataset_id
    local = sorted(subjects)
    mapping = dict(subject_to_study) if subject_to_study is not None else {s: s for s in local}
    if set(mapping) != set(local):
        raise ValueError(f"{dataset_id}: subject_to_study must name exactly the local subjects")
    cohort = sorted(study_subjects if study_subjects is not None else {mapping[s] for s in local})
    if not {mapping[s] for s in local} <= set(cohort) or len(cohort) < 3:
        raise ValueError(f"{dataset_id}: invalid study cohort")
    count = max(1, round(0.15 * len(cohort)))
    digest = hashlib.sha256(f"{SPLIT_SALT}|{study}|three-way-70-15-15-v1".encode()).digest()
    order = np.random.default_rng(int.from_bytes(digest[:8], "big")).permutation(len(cohort))
    ordered = [cohort[index] for index in order]
    test_people, dev_people = set(ordered[:count]), set(ordered[count:2 * count])
    test = [s for s in local if mapping[s] in test_people]
    dev = [s for s in local if mapping[s] in dev_people]
    pretrain = [s for s in local if mapping[s] not in test_people | dev_people]
    return {
        "schema": SCHEMA, "policy": POLICY, "dataset_id": dataset_id, "subjects": local,
        "study_id": study, "study_subjects": cohort,
        "subject_to_study": dict(sorted(mapping.items())),
        "pretrain": pretrain, "dev": dev, "test": test,
        "train": sorted(pretrain + dev), "held_out": test,
    }


def study_splits(cohorts: Mapping[str, Sequence[str]]) -> dict[str, dict]:
    """Splits for many corpora at once; corpora of one study share one draw."""
    mappings = {d: {s: study_person(d, s) for s in subjects} for d, subjects in cohorts.items()}
    people: dict[str, set[str]] = {}
    for dataset, mapping in mappings.items():
        people.setdefault(study_id(dataset), set()).update(mapping.values())
    return {
        dataset: three_way_split(dataset, cohorts[dataset], study=study_id(dataset),
                                 study_subjects=people[study_id(dataset)],
                                 subject_to_study=mappings[dataset])
        for dataset in sorted(cohorts)
    }


def resplit(split: Mapping) -> dict:
    """Regenerate a split from its own declared inputs."""
    return three_way_split(split["dataset_id"], split["subjects"], study=split["study_id"],
                           study_subjects=split["study_subjects"],
                           subject_to_study=split["subject_to_study"])


def split_sha256(split: Mapping) -> str:
    return hashlib.sha256(canonical_json_bytes(dict(split))).hexdigest()


def read_split(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def write_split(split: Mapping, path: str | Path) -> None:
    Path(path).write_bytes(canonical_json_bytes(dict(split)))


__all__ = ["SPLIT_SALT", "SCHEMA", "POLICY", "STUDY_GROUPS", "canonical_json_bytes", "study_id",
           "study_person", "three_way_split", "study_splits", "resplit", "split_sha256",
           "read_split", "write_split"]
