"""Audio loading and fixed-length cropping."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF


def resample(wave: np.ndarray, orig_sr: int, new_sr: int) -> np.ndarray:
    if orig_sr == new_sr:
        return wave
    return AF.resample(torch.from_numpy(wave), orig_sr, new_sr).numpy()


def load_audio(path: str | Path, sample_rate: int) -> np.ndarray:
    """Read any libsndfile format as mono float32 at ``sample_rate``."""
    wave, sr = sf.read(path, dtype="float32", always_2d=True)
    if len(wave) == 0:
        raise ValueError(f"Empty audio file: {path}")
    return resample(np.ascontiguousarray(wave.mean(axis=1)), sr, sample_rate)


def fix_length(wave: np.ndarray, length: int, rng: np.random.Generator | None = None) -> np.ndarray:
    """Crop or repeat-pad to ``length``.

    Cropping is random when ``rng`` is given (training) and takes the start
    otherwise (evaluation). Short clips are tiled rather than zero-padded, so
    clip duration does not leak in as a run of silence.
    """
    if len(wave) >= length:
        start = int(rng.integers(0, len(wave) - length + 1)) if rng is not None else 0
        return wave[start:start + length]
    return np.tile(wave, -(-length // len(wave)))[:length]
