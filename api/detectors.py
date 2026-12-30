"""What answers /predict: a trained run, or a stand-in that makes results up."""

from __future__ import annotations

import base64
import hashlib
import io
import threading
import time
from dataclasses import dataclass

import numpy as np
import torch
from matplotlib.figure import Figure

from explain.saliency import HOP, N_FFT, explain_prediction, plot_explanation
from models.calibration import Calibration
from models.inference import MIN_SECONDS, SILENCE_RMS, Prediction, Predictor

BUSY_AFTER_SECONDS = 60


class Busy(RuntimeError):
    """Too many clips are already waiting."""


@dataclass(frozen=True)
class Result:
    verdict: str       # REAL, FAKE or UNSURE
    leaning: str       # REAL or FAKE: the better guess, also when unsure
    score: float       # higher = more likely real, as everywhere in this project
    fake_score: float  # 0-1; 0.5 is the threshold; not a calibrated probability
    calibration: Calibration
    windows: int
    figure: Figure

    @property
    def confidence(self) -> float:
        return max(self.fake_score, 1 - self.fake_score)

    def spectrogram_png(self) -> str:
        buffer = io.BytesIO()
        self.figure.savefig(buffer, format="png")
        return base64.b64encode(buffer.getvalue()).decode("ascii")


class ModelDetector:
    mock = False

    def __init__(self, run_dir: str, device: str = "cpu"):
        self.predictor = Predictor(run_dir, device)
        self.sample_rate = self.predictor.sample_rate
        self.name = self.predictor.cfg["run_name"]
        self.is_dummy = bool(self.predictor.cfg["is_dummy"])
        self._lock = threading.Lock()

    def predict(self, wave: np.ndarray) -> Prediction:
        return self.predictor.predict(wave)

    def analyse(self, wave: np.ndarray) -> Result:
        # One clip at a time: each explanation holds a second copy of the model.
        if not self._lock.acquire(timeout=BUSY_AFTER_SECONDS):
            raise Busy("The detector is busy. Please try again in a minute.")
        try:
            prediction = self.predict(wave)
            figure = explain_prediction(self.predictor, prediction)
        finally:
            self._lock.release()
        return Result(prediction.verdict, prediction.leaning, prediction.score, prediction.p_fake,
                      self.predictor.calibration, len(prediction.window_scores), figure)


class MockDetector:
    """Invented verdicts over a true spectrogram. The same clip always gets the same answer."""

    mock = True
    is_dummy = False
    name = "mock"
    sample_rate = 16000
    window_samples = 64600
    calibration = Calibration(threshold=0.0, unsure_low=-0.5, unsure_high=0.5)

    def __init__(self, delay: float = 0.8):
        self.delay = delay

    def analyse(self, wave: np.ndarray) -> Result:
        if len(wave) < MIN_SECONDS * self.sample_rate:
            raise ValueError(f"Clip is too short: need at least {MIN_SECONDS} s of audio")
        if np.sqrt(np.mean(wave**2)) < SILENCE_RMS:
            raise ValueError("Clip is silent, so there is nothing to analyse")
        time.sleep(self.delay)
        seed = int.from_bytes(hashlib.sha256(wave.tobytes()).digest()[:8], "big")
        rng = np.random.default_rng(seed)
        fake = bool(rng.random() < 0.5)
        score = float(rng.uniform(0.05, 5.0)) * (-1 if fake else 1)

        window = torch.from_numpy(wave[:self.window_samples])
        stft = torch.stft(window, N_FFT, HOP, window=torch.hann_window(N_FFT),
                          return_complex=True).abs().numpy()
        figure = plot_explanation(20 * np.log10(stft + 1e-6), self._regions(rng, stft, fake),
                                  self.sample_rate, "MOCK RESULT: not from a trained model")
        return Result(self.calibration.verdict(score), self.calibration.leaning(score), score,
                      self.calibration.fake_score(score), self.calibration,
                      max(1, round(len(wave) / self.window_samples)), figure)

    @staticmethod
    def _regions(rng: np.random.Generator, stft: np.ndarray, fake: bool) -> np.ndarray:
        """A few soft blobs, brighter for FAKE, placed only where there is sound."""
        freqs, frames = stft.shape
        y, x = np.mgrid[0:freqs, 0:frames]
        mask = np.zeros(stft.shape)
        for _ in range(6):
            cy, cx = rng.uniform(0.1, 0.85) * freqs, rng.uniform(0, 1) * frames
            mask += np.exp(-((y - cy) / (0.05 * freqs))**2 - ((x - cx) / (0.06 * frames + 1))**2)
        loudness = np.clip(stft / (np.percentile(stft, 90) + 1e-9), 0, 1)
        return np.clip(mask * loudness * (1.0 if fake else 0.35), 0, 1)
