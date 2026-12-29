"""Guard against testing on people the model already heard in training."""

from __future__ import annotations

import json
from pathlib import Path

from data.adapters import Utterance

DATA_FILE = "data.json"  # written by train.train: clip counts and speakers per dataset


class LeakageError(ValueError):
    """Test speakers were used for training or for choosing the cutoff."""


def _uses_speaker_split(cfg: dict, dataset: str) -> bool:
    return bool(cfg["data"]["datasets"].get(dataset, {}).get("split_file"))


def check_held_out(run_dir: Path, cfg: dict, items: list[Utterance],
                   parts: tuple[str, ...] = ("train", "dev")) -> None:
    """Raise LeakageError if a test speaker was in ``parts`` of the run's training data.

    Datasets divided by speaker are compared with each other too: someone in both In-the-Wild
    and your own fakes counts as one person. Corpora with official splits are left alone.
    """
    path = Path(run_dir) / DATA_FILE
    if not path.exists():  # a run from before multi-dataset training: one corpus, no speaker split
        return
    used = json.loads(path.read_text())
    known = {speaker.casefold() for part in parts for name, info in used[part].items()
             if _uses_speaker_split(cfg, name) for speaker in info["speakers"]}
    tested = {u.metadata["speaker"].casefold() for u in items
              if u.metadata["dataset"] in cfg["data"]["datasets"]
              and _uses_speaker_split(cfg, u.metadata["dataset"])}
    if overlap := sorted(known & tested):
        raise LeakageError(f"{len(overlap)} speakers were already used to build {Path(run_dir).name}, "
                           f"so testing on them would be unfair: {', '.join(overlap[:5])}. "
                           "Use the split called 'test'.")
