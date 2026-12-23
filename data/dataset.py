"""PyTorch dataset yielding the common (waveform, label, metadata) interface."""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from data.adapters import Utterance
from data.audio import fix_length, load_audio

# (waveform, sample_rate, rng) -> waveform of the same length
Transform = Callable[[np.ndarray, int, np.random.Generator], np.ndarray]


class SpoofDataset(Dataset):
    """Fixed-length clips.

    All randomness is derived from (seed, epoch, index), so results do not depend
    on the number of workers or the order in which items are read.
    """

    def __init__(self, utterances: list[Utterance], sample_rate: int, clip_samples: int,
                 random_crop: bool = False, transform: Transform | None = None, seed: int = 0):
        self.utterances = utterances
        self.sample_rate = sample_rate
        self.clip_samples = clip_samples
        self.random_crop = random_crop
        self.transform = transform
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.utterances)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, dict]:
        utt = self.utterances[index]
        rng = np.random.default_rng([self.seed, self.epoch, index])
        wave = load_audio(utt.path, self.sample_rate)
        wave = fix_length(wave, self.clip_samples, rng if self.random_crop else None)
        if self.transform is not None:
            wave = self.transform(wave, self.sample_rate, rng)
        return torch.from_numpy(np.array(wave, dtype=np.float32)), utt.label, utt.metadata


def collate(batch):
    waves, labels, metadata = zip(*batch)
    return torch.stack(waves), torch.tensor(labels), list(metadata)


def build_loader(cfg: dict, utterances: list[Utterance], batch_size: int, train: bool = False,
                 transform: Transform | None = None) -> DataLoader:
    dataset = SpoofDataset(utterances, cfg["data"]["sample_rate"], cfg["data"]["clip_samples"],
                           random_crop=train, transform=transform, seed=cfg["seed"])
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=train, collate_fn=collate,
        num_workers=cfg["data"]["num_workers"],
        generator=torch.Generator().manual_seed(cfg["seed"]),
        # A final batch of one breaks BatchNorm in training.
        drop_last=train and len(dataset) % batch_size == 1 and len(dataset) > 1)
