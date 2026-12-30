"""Dataset adapters: map each corpus to one list of ``Utterance`` records.

To add a corpus, subclass ``DatasetAdapter``, implement ``_load`` and decorate it
with ``@register_adapter("name")``; it can then be named in a config.
"""

from __future__ import annotations

import csv
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from data.splits import SPLITS, is_test_only, speaker_split
from utils.config import resolve_path
from utils.runtime import get_logger

REAL, FAKE = 0, 1
LABEL_NAMES = {REAL: "REAL", FAKE: "FAKE"}


class DatasetNotFoundError(FileNotFoundError):
    """The corpus is not on disk (as opposed to being malformed)."""


@dataclass(frozen=True)
class Utterance:
    path: Path
    label: int  # REAL or FAKE
    metadata: dict = field(default_factory=dict)  # utt_id, speaker, attack, dataset


ADAPTERS: dict[str, type["DatasetAdapter"]] = {}


def register_adapter(name: str):
    def decorator(cls):
        ADAPTERS[name] = cls
        return cls
    return decorator


class DatasetAdapter(ABC):
    splits: tuple[str, ...] = ("all",)

    def __init__(self, name: str, root: str | Path, **options):
        self.name = name
        self.root = resolve_path(root)
        self.options = options

        # Datasets without official splits are divided by speaker when given a split file.
        if options.get("split_file"):
            self.splits = (*self.splits, *SPLITS)

    def load(self, split: str) -> list[Utterance]:
        if split not in self.splits:
            raise ValueError(f"{self.name} has splits {self.splits}, not {split!r}")
        self._require(self.root)
        by_speaker = split in SPLITS and bool(self.options.get("split_file"))
        utterances = self._load("all" if by_speaker else split)
        if by_speaker:
            utterances = self._speaker_subset(utterances, split)
        if not utterances:
            raise ValueError(f"No utterances found for {self.name}/{split} in {self.root}")
        return utterances

    def _speaker_subset(self, utterances: list[Utterance], split: str) -> list[Utterance]:
        clips = Counter(u.metadata["speaker"] for u in utterances)
        if {"", "unknown"} & set(clips):
            raise ValueError(f"{self.name}: some clips have no speaker name, so they can't be split "
                             "by speaker")
        # A dataset may bring its own split. It was made with that split in mind, so keep it.
        align_with = [self.root / "splits.csv"]
        if self.options.get("align_with"):
            align_with.append(resolve_path(self.options["align_with"]))
        generators = {u.metadata["attack"] for u in utterances}
        assignment = speaker_split(resolve_path(self.options["split_file"]), clips,
                                   self.options.get("split_seed", 42),
                                   align_with, generators)
        return [u for u in utterances if assignment[u.metadata["speaker"]] == split
                and (split == "test" or not is_test_only(u.metadata["attack"]))]

    def _require(self, path: Path) -> Path:
        if not path.exists():
            raise DatasetNotFoundError(
                f"{self.name}: {path} does not exist. "
                "See scripts/download_instructions.md, or run scripts/make_dummy_data.py "
                "and use a configs/dummy_*.yaml config.")
        return path

    def _utterance(self, path: Path, label: int, utt_id: str, speaker: str, attack: str):
        return Utterance(path, label, {
            "utt_id": utt_id, "speaker": speaker, "attack": attack, "dataset": self.name})

    @abstractmethod
    def _load(self, split: str) -> list[Utterance]: ...


@register_adapter("asvspoof2019_la")
class ASVspoof2019LA(DatasetAdapter):
    """ASVspoof 2019 Logical Access, using the official CM protocol files."""

    splits = ("train", "dev", "eval")
    _protocol_suffix = {"train": "trn", "dev": "trl", "eval": "trl"}

    def _load(self, split: str) -> list[Utterance]:
        protocol = self._require(
            self.root / "ASVspoof2019_LA_cm_protocols"
            / f"ASVspoof2019.LA.cm.{split}.{self._protocol_suffix[split]}.txt")
        audio_dir = self._require(self.root / f"ASVspoof2019_LA_{split}" / "flac")
        # The corpus is FLAC; the dummy copy is WAV.
        ext = ".flac" if next(audio_dir.glob("*.flac"), None) else ".wav"
        utterances = []
        for line in protocol.read_text().splitlines():
            if not line.strip():
                continue
            speaker, utt_id, _, attack, key = line.split()
            if key not in ("bonafide", "spoof"):
                raise ValueError(f"Unexpected label {key!r} in {protocol}")
            utterances.append(self._utterance(
                audio_dir / f"{utt_id}{ext}", REAL if key == "bonafide" else FAKE,
                utt_id, speaker, attack))
        return utterances

    def asv_scores_path(self, split: str) -> Path | None:
        """Official speaker-verification scores used by min t-DCF, if present."""
        path = (self.root / "ASVspoof2019_LA_asv_scores"
                / f"ASVspoof2019.LA.asv.{split}.gi.trl.scores.txt")
        return path if path.exists() else None


@register_adapter("in_the_wild")
class InTheWild(DatasetAdapter):
    """In-the-Wild (Mueller et al., 2022): public figures, real and deepfaked."""

    _labels = {"bona-fide": REAL, "bonafide": REAL, "real": REAL, "spoof": FAKE, "fake": FAKE}

    def _load(self, split: str) -> list[Utterance]:
        with open(self._require(self.root / "meta.csv"), newline="") as f:
            return [
                self._utterance(self.root / row["file"], self._labels[row["label"].strip().lower()],
                                Path(row["file"]).stem, row["speaker"], "unknown")
                for row in csv.DictReader(f)]


@register_adapter("wavefake")
class WaveFake(DatasetAdapter):
    """WaveFake (Frank & Schoenherr, 2021).

    WaveFake ships only vocoded audio, so real clips come from the corpus it was
    built on (LJSpeech for the ``ljspeech_*`` folders) through ``real_root``.
    """

    def _load(self, split: str) -> list[Utterance]:
        real_root = self._require(resolve_path(self.options["real_root"]))
        folders = sorted({folder for pattern in self.options.get("include", ["*"])
                          for folder in self.root.glob(pattern) if folder.is_dir()})
        utterances = [self._utterance(p, REAL, p.stem, "source", "-")
                      for p in sorted(real_root.glob("*.wav"))]
        n_real = len(utterances)
        for folder in folders:
            utterances += [
                self._utterance(p, FAKE, f"{folder.name}/{p.stem}", "source", folder.name)
                for p in sorted(folder.rglob("*.wav"))]
        if n_real == 0 or len(utterances) == n_real:
            raise ValueError(f"wavefake needs both real clips ({real_root}) and "
                             f"vocoded clips ({self.root}); one of them is empty")
        return utterances


@register_adapter("real_fake_folder")
class RealFakeFolder(DatasetAdapter):
    """Your own clips in ``real/`` and ``fake/``. Every clip needs a known speaker.

    The speaker comes from a sub-folder, as in ``fake/alice/01.wav``, or from a ``meta.csv``
    with the In-the-Wild columns ``file,speaker,label``. A cloned voice belongs to the
    person who was cloned, so use the same name under ``real/`` and ``fake/``. An optional
    ``generator`` column (which model made the fake) is kept as the clip's attack type.
    """

    _labels = {"real": REAL, "fake": FAKE}
    _suffixes = {".wav", ".flac", ".mp3", ".ogg"}

    def _load(self, split: str) -> list[Utterance]:
        listed = {}
        meta = self.root / "meta.csv"
        if meta.exists():
            with open(meta, newline="") as f:
                listed = {(InTheWild._labels[row["label"].strip().lower()],
                           Path(row["file"]).name): row for row in csv.DictReader(f)}
        utterances, other = [], Counter()
        for folder, label in self._labels.items():
            for path in sorted(self._require(self.root / folder).rglob("*")):
                if not path.is_file() or path.name.startswith("."):
                    continue
                if path.suffix.lower() not in self._suffixes:
                    other[path.suffix.lower() or path.name] += 1
                    continue
                inside = path.relative_to(self.root / folder)
                row = listed.get((label, path.name), {})
                speaker = row.get("speaker") or (
                    inside.parts[0] if len(inside.parts) > 1 else "")
                if not speaker.strip():
                    raise ValueError(f"{self.name}: no speaker for {path}. Put it in a folder named "
                                     f"after the speaker, such as {folder}/alice/{path.name}, or "
                                     "list it in meta.csv.")
                utterances.append(self._utterance(path, label, str(Path(folder) / inside),
                                                  speaker.strip().casefold(),
                                                  row.get("generator") or "generated"))
                if row.get("language"):
                    utterances[-1].metadata["language"] = row["language"]
        if other:
            get_logger().warning("%s: ignored files that are not WAV, FLAC, MP3 or OGG: %s",
                                 self.name, dict(other))
        return utterances


def build_adapter(data_cfg: dict, dataset: str) -> DatasetAdapter:
    if dataset not in data_cfg["datasets"]:
        raise KeyError(f"Unknown dataset {dataset!r}; configured: {list(data_cfg['datasets'])}")
    options = dict(data_cfg["datasets"][dataset])
    return ADAPTERS[options.pop("adapter")](name=dataset, **options)


def stratified_subset(items: list[Utterance], max_items: int | None, seed: int) -> list[Utterance]:
    """Fixed random subset that keeps the class ratio and at least one clip per class."""
    if max_items is None or max_items >= len(items):
        return items
    rng = np.random.default_rng(seed)
    labels = np.array([u.label for u in items])
    chosen: list[int] = []
    for label in np.unique(labels):
        idx = np.flatnonzero(labels == label)
        n = max(1, round(max_items * len(idx) / len(items)))
        chosen += rng.choice(idx, size=n, replace=False).tolist()
    return [items[i] for i in sorted(chosen)]


def load_utterances(cfg: dict, source: dict) -> list[Utterance]:
    """Resolve a config entry such as ``{dataset, split, max_items}``."""
    items = build_adapter(cfg["data"], source["dataset"]).load(source["split"])
    return stratified_subset(items, source.get("max_items"), cfg["seed"])


def load_sources(cfg: dict, sources: dict | list[dict]) -> list[Utterance]:
    """Load one source or several. Those marked ``optional`` are skipped when not on disk."""
    items: list[Utterance] = []
    for source in [sources] if isinstance(sources, dict) else sources:
        try:
            items += load_utterances(cfg, source)
        except DatasetNotFoundError as err:
            if not source.get("optional"):
                raise
            get_logger().warning("NOT USED: %s/%s is not on disk (%s)", source["dataset"],
                                 source["split"], str(err).split(". ")[0])
    return items


def describe_items(items: list[Utterance]) -> dict[str, dict]:
    """Clip counts and speakers per dataset, to record what a run was trained on."""
    summary = {}
    for name in sorted({u.metadata["dataset"] for u in items}):
        part = [u for u in items if u.metadata["dataset"] == name]
        summary[name] = {"real": sum(u.label == REAL for u in part),
                         "fake": sum(u.label == FAKE for u in part),
                         "speakers": sorted({u.metadata["speaker"] for u in part})}
    return summary
