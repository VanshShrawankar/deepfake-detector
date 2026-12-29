"""Anti-spoofing metrics.

Conventions used everywhere:
  * score: higher means more likely REAL (bonafide)
  * decision: REAL if score > threshold, else FAKE
  * FAKE is the positive class for precision, recall, F1 and AUC
  * EER, rates and min t-DCF are fractions, not percentages
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score

from data.adapters import FAKE, REAL

# ASVspoof 2019 LA cost model (Kinnunen et al., 2018; official evaluation plan).
P_SPOOF = 0.05
P_TARGET = (1 - P_SPOOF) * 0.99
P_NONTARGET = (1 - P_SPOOF) * 0.01
C_MISS_ASV, C_FA_ASV, C_MISS_CM, C_FA_CM = 1, 10, 1, 10


def error_curves(real: np.ndarray, fake: np.ndarray):
    """Return (frr, far, thresholds) at every distinct operating point.

    frr: share of real clips rejected; far: share of fake clips accepted.
    """
    real, fake = np.sort(np.asarray(real, float)), np.sort(np.asarray(fake, float))
    if len(real) == 0 or len(fake) == 0:
        raise ValueError("Need at least one real and one fake score")
    scores = np.unique(np.concatenate([real, fake]))
    if not np.isfinite(scores).all():
        raise ValueError("Scores contain NaN or infinity")
    # First point accepts everything; each later one rejects scores <= that value.
    points = np.concatenate([[scores[0] - 1e-3], scores])
    frr = np.searchsorted(real, points, side="right") / len(real)
    far = 1 - np.searchsorted(fake, points, side="right") / len(fake)
    # Report the midpoint to the next score: same decisions, more margin on new data.
    thresholds = points.copy()
    thresholds[1:-1] = (points[1:-1] + points[2:]) / 2
    return frr, far, thresholds


def compute_eer(real: np.ndarray, fake: np.ndarray) -> tuple[float, float]:
    """Equal error rate and the threshold where it occurs."""
    frr, far, thresholds = error_curves(real, fake)
    i = int(np.argmin(np.abs(frr - far)))
    return float((frr[i] + far[i]) / 2), float(thresholds[i])


def balanced_log_loss(labels: np.ndarray, scores: np.ndarray) -> float:
    """Cross-entropy with both classes weighted equally.

    A score is ``logit_real - logit_fake``, which is all that two-class softmax needs.
    """
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    return float((np.logaddexp(0, -scores[labels == REAL]).mean()
                  + np.logaddexp(0, scores[labels == FAKE]).mean()) / 2)


def bootstrap_eer_ci(real, fake, n_resamples: int, seed: int = 0) -> tuple[float, float]:
    """95% percentile interval, resampling clips within each class."""
    rng = np.random.default_rng(seed)
    eers = [compute_eer(rng.choice(real, len(real)), rng.choice(fake, len(fake)))[0]
            for _ in range(n_resamples)]
    low, high = np.percentile(eers, [2.5, 97.5])
    return float(low), float(high)


def compute_min_tdcf(real: np.ndarray, fake: np.ndarray, asv_scores_path: str | Path) -> float:
    """Normalised min t-DCF as defined for ASVspoof 2019.

    Measures the countermeasure in tandem with the organisers' speaker-verification
    system, so it only exists where official ASV scores do. Returns NaN when the
    cost model is undefined for the given ASV scores.
    """
    rows = np.genfromtxt(asv_scores_path, dtype=str)
    keys, scores = rows[:, 1], rows[:, 2].astype(float)
    target, nontarget, spoof = (scores[keys == k] for k in ("target", "nontarget", "spoof"))

    _, asv_threshold = compute_eer(target, nontarget)
    p_miss_asv = np.mean(target <= asv_threshold)
    p_fa_asv = np.mean(nontarget > asv_threshold)
    p_miss_spoof_asv = np.mean(spoof <= asv_threshold)

    c1 = P_TARGET * (C_MISS_CM - C_MISS_ASV * p_miss_asv) - P_NONTARGET * C_FA_ASV * p_fa_asv
    c2 = C_FA_CM * P_SPOOF * (1 - p_miss_spoof_asv)
    if c1 <= 0 or c2 <= 0:
        return float("nan")
    frr, far, _ = error_curves(real, fake)
    return float(np.min(c1 * frr + c2 * far) / min(c1, c2))


def compute_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float,
                    asv_scores_path: str | Path | None = None, bootstrap: int = 0,
                    seed: int = 0, unsure: tuple[float, float] | None = None) -> dict:
    """All metrics for one evaluation set.

    EER, AUC and min t-DCF are threshold-free. The rest use ``threshold``, which
    must come from the dev set: tuning it on test data would inflate the results.

    ``unsure`` is the (low, high] score band without a verdict. The usual metrics ignore it
    and judge every clip; the ``unsure`` and ``confident`` ones report what it changes.
    """
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    real, fake = scores[labels == REAL], scores[labels == FAKE]
    eer, eer_threshold = compute_eer(real, fake)
    ci = bootstrap_eer_ci(real, fake, bootstrap, seed) if bootstrap else (float("nan"),) * 2

    predicted = np.where(scores > threshold, REAL, FAKE)
    matrix = confusion_matrix(labels, predicted, labels=[REAL, FAKE])
    (real_ok, false_alarm), (missed_fake, fake_ok) = matrix.tolist()
    precision = fake_ok / (fake_ok + false_alarm) if fake_ok + false_alarm else 0.0
    recall = fake_ok / len(fake)
    low, high = unsure or (threshold, threshold)
    n_unsure = [int(((part > low) & (part <= high)).sum()) for part in (real, fake)]
    return {
        "n_real": len(real), "n_fake": len(fake),
        "eer": eer, "eer_ci_low": ci[0], "eer_ci_high": ci[1],
        "min_tdcf": (compute_min_tdcf(real, fake, asv_scores_path)
                     if asv_scores_path else float("nan")),
        "auc": float(roc_auc_score(labels == FAKE, -scores)),
        "accuracy": (real_ok + fake_ok) / len(labels),
        "balanced_accuracy": (real_ok / len(real) + recall) / 2,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "missed_fake_rate": missed_fake / len(fake),
        "false_alarm_rate": false_alarm / len(real),
        "threshold": float(threshold), "eer_threshold": eer_threshold,
        "unsure_low": float(low), "unsure_high": float(high),
        "unsure_rate": sum(n_unsure) / len(labels),
        "n_unsure_real": n_unsure[0], "n_unsure_fake": n_unsure[1],
        # Shares of all real or fake clips that still get a wrong verdict.
        "confident_missed_fake_rate": float((fake > high).mean()),
        "confident_false_alarm_rate": float((real <= low).mean()),
        "confusion_matrix": {"real_as_real": real_ok, "real_as_fake": false_alarm,
                             "fake_as_real": missed_fake, "fake_as_fake": fake_ok},
    }
