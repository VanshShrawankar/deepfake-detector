"""Random phone-quality and noise damage for training clips.

Without it, clean ASVspoof audio teaches the model that noise and phone codecs are signs of
a fake. The label plays no part in what happens to a clip, so real and fake clips are damaged
equally often and in the same ways. Only the training loader uses this.
"""

from __future__ import annotations

import numpy as np

from eval.degradations import build_degradation


class RandomDegradation:
    """With ``probability``, apply one of ``choices``; otherwise leave the clip alone.

    Each choice is ``{steps: [...], weight: 1}`` with steps as in ``eval.robustness``. A
    two-number list, such as ``snr_db: [0, 25]``, means a random value in that range.
    """

    def __init__(self, probability: float, choices: list[dict]):
        if not 0 <= probability <= 1:
            raise ValueError(f"Augmentation probability must be between 0 and 1, not {probability}")
        if not choices:
            raise ValueError("Augmentation needs at least one choice")
        self.probability = probability
        self.steps = [choice["steps"] for choice in choices]
        weights = np.array([choice.get("weight", 1) for choice in choices], dtype=float)
        if (weights < 0).any() or weights.sum() == 0:
            raise ValueError("Augmentation weights must not be negative or all zero")
        self.weights = weights / weights.sum()
        for steps in self.steps:  # a typo should fail now, not hours into training
            build_degradation(self._draw(steps, np.random.default_rng(0)))

    @staticmethod
    def _draw(steps: list[dict], rng: np.random.Generator) -> list[dict]:
        return [{key: float(rng.uniform(*value)) if isinstance(value, list) else value
                 for key, value in step.items()} for step in steps]

    def __call__(self, wave: np.ndarray, sample_rate: int, rng: np.random.Generator) -> np.ndarray:
        if rng.random() >= self.probability:
            return wave
        steps = self.steps[rng.choice(len(self.steps), p=self.weights)]
        return build_degradation(self._draw(steps, rng))(wave, sample_rate, rng)


def build_augmentation(cfg: dict) -> RandomDegradation | None:
    """From ``train.augment``. None when it is absent or its probability is 0."""
    options = cfg["train"].get("augment")
    if not options or not options["probability"]:
        return None
    return RandomDegradation(**options)
