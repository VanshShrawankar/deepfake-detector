"""Lightweight baseline: LFCC features and a small CNN."""

from __future__ import annotations

import torch
import torchaudio
from torch import nn

from models.frontend import normalize_waveform


class LFCCCNN(nn.Module):
    """Waveform (B, samples) -> logits (B, 2)."""

    def __init__(self, sample_rate: int, n_lfcc: int = 60, n_filter: int = 70,
                 channels: list[int] = (16, 32, 64, 128), dropout: float = 0.3):
        super().__init__()
        self.lfcc = torchaudio.transforms.LFCC(
            sample_rate=sample_rate, n_filter=n_filter, n_lfcc=n_lfcc, log_lf=True,
            speckwargs={"n_fft": 512, "win_length": 320, "hop_length": 160})
        layers: list[nn.Module] = [nn.BatchNorm2d(1)]
        width = 1
        for size in channels:
            layers += [nn.Conv2d(width, size, 3, padding=1, bias=False), nn.BatchNorm2d(size),
                       nn.ReLU(), nn.MaxPool2d(2)]
            width = size
        self.cnn = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * width, 2))

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        features = self.cnn(self.lfcc(normalize_waveform(wave)).unsqueeze(1))
        pooled = torch.cat([features.mean(dim=(2, 3)), features.amax(dim=(2, 3))], dim=-1)
        return self.head(pooled)
