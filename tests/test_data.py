import numpy as np
import pytest
import torch

from data.adapters import (FAKE, REAL, DatasetNotFoundError, load_utterances, stratified_subset)
from data.audio import fix_length
from data.dataset import SpoofDataset, build_loader


@pytest.mark.parametrize("dataset,split,n_real,n_fake", [
    ("asvspoof2019_la", "train", 12, 12),
    ("asvspoof2019_la", "dev", 8, 8),
    ("asvspoof2019_la", "eval", 8, 8),
    ("in_the_wild", "all", 6, 6),
    ("wavefake", "all", 8, 8),
])
def test_adapters_share_one_interface(make_cfg, dataset, split, n_real, n_fake):
    cfg = make_cfg("dummy_main")
    utts = load_utterances(cfg, {"dataset": dataset, "split": split})
    labels = [u.label for u in utts]
    assert (labels.count(REAL), labels.count(FAKE)) == (n_real, n_fake)
    assert all(u.path.exists() for u in utts)
    assert all(set(u.metadata) == {"utt_id", "speaker", "attack", "dataset"} for u in utts)

    wave, label, meta = SpoofDataset(utts, 16000, 16000)[0]
    assert wave.shape == (16000,) and wave.dtype == torch.float32
    assert label in (REAL, FAKE) and meta["dataset"] == dataset


def test_missing_dataset_error_points_to_instructions(make_cfg):
    cfg = make_cfg("dummy_main", "data.datasets.in_the_wild.root=/nope")
    with pytest.raises(DatasetNotFoundError, match="download_instructions"):
        load_utterances(cfg, {"dataset": "in_the_wild", "split": "all"})


def test_fix_length_crops_and_tiles():
    wave = np.arange(5, dtype=np.float32)
    assert fix_length(wave, 3).tolist() == [0, 1, 2]
    assert fix_length(wave, 12).tolist() == [0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1]


def test_stratified_subset_is_fixed_and_balanced(make_cfg):
    utts = load_utterances(make_cfg("dummy_main"), {"dataset": "asvspoof2019_la", "split": "train"})
    subset = stratified_subset(utts, 8, seed=1)
    assert [u.label for u in subset].count(REAL) == 4 and len(subset) == 8
    assert subset == stratified_subset(utts, 8, seed=1)


def test_random_crops_repeat_per_epoch_and_change_between_epochs(make_cfg):
    cfg = make_cfg("dummy_main", "data.clip_samples=4000")
    utts = load_utterances(cfg, cfg["data"]["train"])
    a, b = (build_loader(cfg, utts, 4, train=True) for _ in range(2))
    assert torch.equal(next(iter(a))[0], next(iter(b))[0])
    first = a.dataset[0][0]
    a.dataset.set_epoch(1)
    assert not torch.equal(first, a.dataset[0][0])
