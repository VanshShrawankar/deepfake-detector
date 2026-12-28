import numpy as np
import pytest

from eval.metrics import balanced_log_loss, compute_eer, compute_metrics, compute_min_tdcf


def test_eer_known_values():
    assert compute_eer([3, 4, 5], [0, 1, 2])[0] == 0
    assert compute_eer([0, 1, 2], [3, 4, 5])[0] == 1
    assert compute_eer([1, 1, 1], [1, 1, 1])[0] == 0.5      # a constant model is chance
    assert compute_eer([0, 2, 3, 4], [-2, -1, 0.5, 1])[0] == 0.25


def test_eer_matches_gaussian_theory():
    # Two unit Gaussians 2 apart cross at 1 sigma: EER = Phi(-1) = 0.1587
    rng = np.random.default_rng(0)
    eer, threshold = compute_eer(rng.normal(2, 1, 100_000), rng.normal(0, 1, 100_000))
    assert eer == pytest.approx(0.1587, abs=0.004)
    assert threshold == pytest.approx(1.0, abs=0.03)


def test_nan_scores_are_rejected():
    with pytest.raises(ValueError, match="NaN"):
        compute_eer([1, np.nan], [0, 1])


def test_threshold_metrics_use_fake_as_positive_class():
    m = compute_metrics(labels=[0, 0, 0, 1, 1], scores=[2, 2, -1, -2, 1], threshold=0)
    assert m["confusion_matrix"] == {"real_as_real": 2, "real_as_fake": 1,
                                     "fake_as_real": 1, "fake_as_fake": 1}
    assert m["accuracy"] == pytest.approx(3 / 5)
    assert m["precision"] == m["recall"] == 0.5
    assert m["false_alarm_rate"] == pytest.approx(1 / 3)


def test_auc_direction():
    assert compute_metrics([0, 0, 1, 1], [2, 3, 0, 1], 1.5)["auc"] == 1.0


def test_balanced_log_loss():
    assert balanced_log_loss([0, 1, 1], [0, 0, 0]) == pytest.approx(np.log(2))
    good = balanced_log_loss([0, 1], [3, -3])
    assert good < balanced_log_loss([0, 1], [1, -1])
    assert balanced_log_loss([0, 1, 1, 1], [3, -3, -3, -3]) == pytest.approx(good)


def test_min_tdcf_bounds(dummy_root):
    path = (dummy_root / "LA" / "ASVspoof2019_LA_asv_scores"
            / "ASVspoof2019.LA.asv.eval.gi.trl.scores.txt")
    assert compute_min_tdcf([3, 4, 5], [0, 1, 2], path) == 0           # perfect detector
    assert compute_min_tdcf([1, 1], [1, 1], path) == pytest.approx(1)  # useless detector
