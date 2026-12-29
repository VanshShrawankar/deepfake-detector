"""Where REAL ends and FAKE begins, and the "unsure" band between them.

Both are chosen on validation data only. Test data never plays a part: a cutoff tuned on
the clips it is judged on looks better than it is.

With several validation datasets, error rates are averaged over datasets, so that a large
one cannot drown out a small one.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

from data.adapters import FAKE, LABEL_NAMES, REAL

METHODS = ("eer", "missed_fakes")
UNSURE = "UNSURE"
FILE_NAME = "calibration.json"


@dataclass(frozen=True)
class Calibration:
    """Decision rule: REAL above the band, FAKE at or below it, UNSURE in between."""

    threshold: float
    unsure_low: float
    unsure_high: float
    method: str = "eer"
    target: float | None = None           # wanted missed-fake rate, for "missed_fakes"
    val_missed_fakes: float | None = None  # at the threshold, ignoring the band
    val_false_alarms: float | None = None
    val_unsure: float | None = None

    @classmethod
    def at(cls, threshold: float) -> "Calibration":
        """A bare threshold without an unsure band, as in runs from before calibration."""
        return cls(float(threshold), float(threshold), float(threshold))

    @classmethod
    def from_dict(cls, values: dict) -> "Calibration":
        return cls(**{f.name: values[f.name] for f in fields(cls) if f.name in values})

    def to_dict(self) -> dict:
        return asdict(self)

    def leaning(self, score: float) -> str:
        """The better guess of the two, whatever the band says."""
        return LABEL_NAMES[REAL if score > self.threshold else FAKE]

    def is_unsure(self, scores):
        """Works on one score or on an array of them."""
        return (scores > self.unsure_low) & (scores <= self.unsure_high)

    def verdict(self, score: float) -> str:
        return UNSURE if self.is_unsure(score) else self.leaning(score)

    def fake_score(self, score: float) -> float:
        """0-1, where 0.5 is the threshold. Not a calibrated probability."""
        return float(1 / (1 + np.exp(np.clip(score - self.threshold, -50, 50))))


def _by_dataset(labels, scores, datasets):
    labels, scores, datasets = np.asarray(labels), np.asarray(scores, float), np.asarray(datasets)
    if not np.isfinite(scores).all():
        raise ValueError("Scores contain NaN or infinity")
    for name in np.unique(datasets):
        here = datasets == name
        yield str(name), scores[here & (labels == REAL)], scores[here & (labels == FAKE)]


def average_error_curves(labels, scores, datasets):
    """(frr, far, thresholds) as in ``eval.metrics.error_curves``, averaged over datasets."""
    values = np.unique(np.asarray(scores, float))
    points = np.concatenate([[values[0] - 1e-3], values])
    frr, far = [], []
    for _, real, fake in _by_dataset(labels, scores, datasets):
        if len(real):
            frr.append(np.searchsorted(np.sort(real), points, side="right") / len(real))
        if len(fake):
            far.append(1 - np.searchsorted(np.sort(fake), points, side="right") / len(fake))
    if not frr or not far:
        raise ValueError("Validation data must contain both real and fake clips")
    thresholds = points.copy()
    thresholds[1:-1] = (points[1:-1] + points[2:]) / 2
    return np.mean(frr, axis=0), np.mean(far, axis=0), thresholds


def fit_calibration(labels, scores, datasets, method: str = "eer", target: float = 0.02,
                    unsure_share: float = 0.0) -> Calibration:
    """Choose the threshold and the unsure band from validation scores.

    ``eer``           missed fakes and false alarms are equally common.
    ``missed_fakes``  as few false alarms as possible with at most ``target`` missed fakes.

    The band holds the ``unsure_share`` of validation clips closest to the threshold, with
    every dataset, and real and fake within it, counting equally.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown calibration method {method!r}; choose from {METHODS}")
    if not 0 <= target < 1 or not 0 <= unsure_share < 1:
        raise ValueError("target and unsure_share must be at least 0 and below 1")
    frr, far, thresholds = average_error_curves(labels, scores, datasets)
    if method == "eer":
        best = int(np.argmin(np.abs(frr - far)))
    else:
        allowed = np.flatnonzero(far <= target + 1e-12)
        # Where equally few false alarms allow it, miss even fewer fakes than the target.
        best = int(allowed[np.lexsort((far[allowed], frr[allowed]))[0]])
    threshold = float(thresholds[best])

    distances, weights = [], []
    for _, *classes in _by_dataset(labels, scores, datasets):
        for part in classes:
            distances.append(np.abs(part - threshold))
            weights.append(np.full(len(part), 1 / max(1, len(part))))
    distances, weights = np.concatenate(distances), np.concatenate(weights)
    width = 0.0
    if unsure_share > 0:
        order = np.argsort(distances, kind="stable")
        reached = np.cumsum(weights[order]) / weights.sum()
        width = float(distances[order][min(np.searchsorted(reached, unsure_share),
                                           len(order) - 1)])
    result = Calibration(threshold, threshold - width, threshold + width, method,
                         float(target) if method == "missed_fakes" else None,
                         float(far[best]), float(frr[best]))
    inside = np.concatenate([result.is_unsure(part) for _, *classes
                             in _by_dataset(labels, scores, datasets) for part in classes])
    return Calibration(**{**result.to_dict(),
                          "val_unsure": float((inside * weights).sum() / weights.sum())})


def load_calibration(run_dir: Path | None, checkpoint: dict) -> Calibration:
    """``calibration.json`` from ``eval.calibrate`` if there is one, else the one from training."""
    if run_dir is not None and (run_dir / FILE_NAME).exists():
        return Calibration.from_dict(json.loads((run_dir / FILE_NAME).read_text()))
    if "calibration" in checkpoint:
        return Calibration.from_dict(checkpoint["calibration"])
    return Calibration.at(checkpoint["threshold"])
