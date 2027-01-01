"""Train / val / test splits by speaker, fixed in a CSV file.

A detector can learn to recognise a voice instead of learning what makes speech fake, so
nobody heard in training may appear in validation or test. The split is drawn once and
written to a file; from then on the file decides. Speakers it does not list yet are added
without moving anyone who is already there.

Some voice-cloning models mark their output, and a detector could learn the mark instead. Their
fakes are for testing only. The file says so in rows with a ``generator`` in place of a speaker,
and clips of such a model are left out of the other splits.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np

SPLITS = ("train", "val", "test")
SHARES = {"train": 0.6, "val": 0.1, "test": 0.3}
# Chatterbox adds an inaudible watermark to every clip. Piper is kept unheard, to test on an unknown tool.
TEST_ONLY_GENERATORS = ("chatterbox", "piper")


def is_test_only(generator: str) -> bool:
    return any(name in generator.casefold() for name in TEST_ONLY_GENERATORS)


def read_split_file(path: Path) -> dict[str, str]:
    """Map speaker -> split. Rejects files that would leak speakers between splits."""
    assignment: dict[str, str] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            speaker, split, generator = row["speaker"], row["split"], row.get("generator")
            if split not in SPLITS:
                raise ValueError(f"{path}: {speaker!r} has unknown split {split!r}")
            if generator:
                if is_test_only(generator) and split != "test":
                    raise ValueError(f"{path}: {generator} may only be used for testing")
                continue
            if assignment.setdefault(speaker, split) != split:
                raise ValueError(f"{path}: {speaker!r} is in two splits")
    return assignment


def read_generators(path: Path) -> set[str]:
    """The test-only models that the file lists."""
    with open(path, newline="") as f:
        return {row["generator"] for row in csv.DictReader(f) if row.get("generator")}


def write_split_file(path: Path, assignment: dict[str, str], generators=()) -> None:
    """``generators`` are the models whose fakes may only be used for testing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        rows = sorted(assignment.items(), key=lambda kv: (SPLITS.index(kv[1]), kv[0]))
        if generators:
            rows = [(*row, "") for row in rows] + [("", "test", g) for g in sorted(generators)]
        writer.writerow(["speaker", "split", "generator"] if generators else ["speaker", "split"])
        writer.writerows(rows)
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
                  align_with: Path | list[Path] | None = None, generators=()) -> dict[str, str]:
    """Load the split at ``path``, creating it or adding new speakers where needed.

    ``align_with`` names other split files. Speakers found there keep the split they have there,
    so that training on one dataset never leaks into the test set of another. ``generators`` are
    the models in the dataset; the test-only ones among them are written to the file.
    """
    saved = read_split_file(path) if path.exists() else {}
    listed = read_generators(path) if path.exists() else set()
    test_only = listed | {g for g in generators if is_test_only(g)}
    assignment = dict(saved)
    others = [align_with] if isinstance(align_with, Path) else align_with or []
    for other in (o for o in others if o.exists()):
        elsewhere = {s.casefold(): split for s, split in read_split_file(other).items()}
        for speaker in clip_counts:
            split = elsewhere.get(speaker.casefold())
            if split and assignment.setdefault(speaker, split) != split:
                raise ValueError(f"{speaker!r} is in {assignment[speaker]!r} in {path} but in "
                                 f"{split!r} in {other}")
    if set(clip_counts) - set(assignment):
        assignment = assign_speakers(clip_counts, seed, assignment)
    if assignment != saved or test_only != listed:
        write_split_file(path, assignment, test_only)
    return assignment
