"""Single-clip inference shared by the explainability CLI and the demo."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from data.audio import fix_length, load_audio
from models.detector import load_checkpoint, logits_to_score
from utils.config import resolve_path
from utils.runtime import get_device

MIN_SECONDS = 0.5
SILENCE_RMS = 1e-4


@dataclass(frozen=True)
class Prediction:
    verdict: str           # REAL, FAKE or UNSURE
    leaning: str           # REAL or FAKE: the better guess, also when unsure
    p_fake: float          # 0.5 exactly at the decision threshold; not calibrated
    score: float           # mean window score, higher = more likely real
    window_scores: list[float]
    window: np.ndarray     # most fake-looking window, as the model saw it
    window_start: float    # its position in the clip, seconds
    window_valid: int      # samples in it that are audio rather than repeat-padding

    @property
    def confidence(self) -> float:
        """In ``leaning``."""
        return max(self.p_fake, 1 - self.p_fake)


class Predictor:
    """Load a run and classify clips of any length by averaging over windows."""

    def __init__(self, run: str | Path, device: str = "auto"):
        self.device = get_device(device)
        self.model, self.cfg, self.calibration = load_checkpoint(
            resolve_path(run) / "best.pt", self.device)
        self.sample_rate = self.cfg["data"]["sample_rate"]
        self.clip_samples = self.cfg["data"]["clip_samples"]

    def predict_file(self, path: str | Path) -> Prediction:
        return self.predict(load_audio(path, self.sample_rate))

    @torch.no_grad()
    def predict(self, wave: np.ndarray) -> Prediction:
        """Classify a mono float32 waveform at the model's sample rate."""
        if len(wave) < MIN_SECONDS * self.sample_rate:
            raise ValueError(f"Clip is too short: need at least {MIN_SECONDS} s of audio")
        if np.sqrt(np.mean(wave**2)) < SILENCE_RMS:
            raise ValueError("Clip is silent, so there is nothing to analyse")

        n = self.clip_samples
        chunks = [wave[i:i + n] for i in range(0, len(wave), n)]
        # A short tail would be mostly repetition; drop it when there is other audio.
        if len(chunks) > 1 and len(chunks[-1]) < n // 4:
            chunks.pop()
        windows = [fix_length(c, n) for c in chunks]
        scores = np.concatenate([
            logits_to_score(self.model(torch.from_numpy(np.stack(windows[i:i + 8]))
                                       .to(self.device))).float().cpu().numpy()
            for i in range(0, len(windows), 8)])

        score = float(scores.mean())
        worst = int(scores.argmin())
        return Prediction(
            verdict=self.calibration.verdict(score), leaning=self.calibration.leaning(score),
            p_fake=self.calibration.fake_score(score),
            score=score, window_scores=scores.tolist(), window=windows[worst],
            window_start=worst * n / self.sample_rate, window_valid=len(chunks[worst]))
