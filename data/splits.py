"""Train / val / test splits by speaker, fixed in a CSV file.

A detector can learn to recognise a voice instead of learning what makes speech fake, so
nobody heard in training may appear in validation or test. The split is drawn once and
written to a file; from then on the file decides. Speakers it does not list yet are added
without moving anyone who is already there.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np

SPLITS = ("train", "val", "test")
SHARES = {"train": 0.6, "val": 0.1, "test": 0.3}


def read_split_file(path: Path) -> dict[str, str]:
    """Map speaker -> split. Rejects files that would leak speakers between splits."""
    assignment: dict[str, str] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            speaker, split = row["speaker"], row["split"]
            if split not in SPLITS:
                raise ValueError(f"{path}: {speaker!r} has unknown split {split!r}")
            if assignment.setdefault(speaker, split) != split:
                raise ValueError(f"{path}: {speaker!r} is in two splits")
    return assignment


def write_split_file(path: Path, assignment: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["speaker", "split"])
        writer.writerows(sorted(assignment.items(), key=lambda kv: (SPLITS.index(kv[1]), kv[0])))
    os.replace(tmp, path)


def assign_speakers(clip_counts: dict[str, int], seed: int,
                    existing: dict[str, str] | None = None) -> dict[str, str]:
    """Give every speaker in ``clip_counts`` a split: about 60 / 10 / 30 % of the speakers.

    Each split draws from the whole range of speakers, from those with many clips to those
    with few, so the shares of clips stay roughly in line too.
    """
    existing = dict(existing or {})
    new = sorted(set(clip_counts) - set(existing), key=lambda s: (-clip_counts[s], s))
    total = len(existing) + len(new)
    if total < 3:
        raise ValueError(f"Need at least 3 speakers for a train/val/test split, found {total}")
    target = {s: max(1, round(SHARES[s] * total)) for s in ("val", "test")}
    taken = list(existing.values())
    quota = {s: max(0, n - taken.count(s)) for s, n in target.items()}
    while sum(quota.values()) > len(new):
        quota[max(quota, key=quota.get)] -= 1
    quota["train"] = len(new) - sum(quota.values())

    # k speakers of a split take one random position in each k-th of the size ranking.
    rng = np.random.default_rng(seed)
    slots = [((i + rng.random()) / quota[s], s) for s in SPLITS for i in range(quota[s])]
    return existing | {speaker: split for speaker, (_, split) in zip(new, sorted(slots))}


def speaker_split(path: Path, clip_counts: dict[str, int], seed: int,
                  align_with: Path | None = None) -> dict[str, str]:
    """Load the split at ``path``, creating it or adding new speakers where needed.

    ``align_with`` names the split file of another dataset. Speakers found in both get the
    split they have there, so that training on one never leaks into the test set of the other.
    """
    saved = read_split_file(path) if path.exists() else {}
    assignment = dict(saved)
    if align_with is not None and align_with.exists():
        elsewhere = {s.casefold(): split for s, split in read_split_file(align_with).items()}
        for speaker in clip_counts:
            split = elsewhere.get(speaker.casefold())
            if split and assignment.setdefault(speaker, split) != split:
                raise ValueError(f"{speaker!r} is in {assignment[speaker]!r} in {path} but in "
                                 f"{split!r} in {align_with}")
    if set(clip_counts) - set(assignment):
        assignment = assign_speakers(clip_counts, seed, assignment)
    if assignment != saved:
        write_split_file(path, assignment)
    return assignment
