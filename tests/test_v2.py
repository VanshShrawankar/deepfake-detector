"""Version 2: speaker splits, augmentation, calibration and the before/after comparison."""

import csv
import json
import shutil
from collections import Counter

import numpy as np
import pytest
import torch
from torch import nn

from data.adapters import FAKE, REAL, Utterance, load_sources, load_utterances
from data.splits import SPLITS, assign_speakers, read_split_file, speaker_split
from demo.app import analyse
from eval.calibrate import calibrate
from eval.compare import AFTER, BEFORE, RETUNED, compare
from eval.cross_dataset import cross_dataset_report
from eval.held_out import LeakageError, check_held_out
from eval.metrics import compute_eer, compute_metrics
from models.calibration import Calibration, fit_calibration
from models.detector import load_checkpoint
from models.inference import Predictor
from scripts.build_space import build_space
from scripts.make_dummy_data import make_generated_fakes
from train.augment import RandomDegradation, build_augmentation
from train.train import BalancedLoss, train
from utils.config import REPO_ROOT, load_config

TINY = ("model.frontend={pretrained: false, freeze: true, train_top_layers: 1, normalize_input: true,"
        " tiny: {hidden_size: 32, num_hidden_layers: 2, num_attention_heads: 2,"
        " intermediate_size: 64}}")


@pytest.fixture(scope="module")
def v2_cfg(make_cfg, dummy_root, tmp_path_factory):
    """The real v2 config, with a tiny model and dummy audio."""
    splits = tmp_path_factory.mktemp("splits")

    def factory(*overrides):
        return make_cfg("main_wav2vec2_v2", TINY, "is_dummy=true", "data.clip_samples=8000",
                        f"data.datasets.generated_fakes.root={dummy_root / 'generated_fakes'}",
                        f"data.datasets.in_the_wild.split_file={splits / 'itw.csv'}",
                        f"data.datasets.generated_fakes.split_file={splits / 'own.csv'}",
                        f"data.datasets.generated_fakes.align_with={splits / 'itw.csv'}",
                        "train.epochs=2", "train.batch_size=4", "eval.batch_size=8", *overrides)
    return factory


@pytest.fixture(scope="module")
def runs(make_cfg, v2_cfg):
    """(old run, new run)"""
    return train(make_cfg("dummy_main", "run_name=v1", "data.clip_samples=8000")), train(v2_cfg())


# --- Speaker splits ---

def test_committed_in_the_wild_split():
    assignment = read_split_file(REPO_ROOT / "splits" / "in_the_wild.csv")
    assert Counter(assignment.values()) == {"train": 33, "val": 5, "test": 16}


def test_split_is_fixed_disjoint_and_keeps_old_speakers(tmp_path):
    clips = {f"s{i}": 100 - i for i in range(30)}
    path = tmp_path / "split.csv"
    first = speaker_split(path, clips, seed=1)
    assert Counter(first.values()) == {"train": 18, "val": 3, "test": 9}
    assert speaker_split(path, clips, seed=999) == first  # the file decides, not the seed
    grown = speaker_split(path, clips | {f"new{i}": 5 for i in range(10)}, seed=1)
    assert first.items() <= grown.items() and len(grown) == 40
    assert assign_speakers(clips, 1) == assign_speakers(dict(reversed(clips.items())), 1)
    assert set(assign_speakers(dict.fromkeys("abc", 1), 0).values()) == set(SPLITS)
    with pytest.raises(ValueError, match="at least 3"):
        assign_speakers({"a": 1, "b": 1}, 0)
    path.write_text("speaker,split\na,train\na,test\n")
    with pytest.raises(ValueError, match="two splits"):
        read_split_file(path)


def test_same_person_gets_the_same_split_in_both_datasets(tmp_path):
    other = tmp_path / "itw.csv"
    other.write_text("speaker,split\nBarack Obama,test\nAyn Rand,train\n")
    split = speaker_split(tmp_path / "own.csv", dict.fromkeys(["barack obama", "x", "y", "z"], 3), 0,
                          align_with=other)
    assert split["barack obama"] == "test"


def test_adapters_split_by_speaker(v2_cfg):
    cfg = v2_cfg()
    for dataset, total in (("in_the_wild", 12), ("generated_fakes", 16)):
        parts = {s: load_utterances(cfg, {"dataset": dataset, "split": s}) for s in SPLITS}
        speakers = [{u.metadata["speaker"] for u in part} for part in parts.values()]
        assert sum(map(len, parts.values())) == total
        assert not set.intersection(*speakers) and sum(map(len, speakers)) == len(set.union(*speakers))


def test_generated_fakes_need_a_speaker(v2_cfg, tmp_path):
    root = tmp_path / "mine"
    make_generated_fakes(root, np.random.default_rng(0))
    shutil.move(root / "fake" / "alice" / "1.wav", root / "fake" / "loose.wav")
    cfg = v2_cfg(f"data.datasets.generated_fakes.root={root}")
    source = {"dataset": "generated_fakes", "split": "all"}
    with pytest.raises(ValueError, match="no speaker"):
        load_utterances(cfg, source)
    (root / "meta.csv").write_text("file,speaker,label\nloose.wav,Alice,spoof\n")
    clips = {u.metadata["utt_id"]: u.metadata["speaker"] for u in load_utterances(cfg, source)}
    assert clips["fake/loose.wav"] == "alice"


# --- Augmentation ---

CHOICES = [{"weight": 3, "steps": [{"type": "noise", "snr_db": [0, 25]}]},
           {"steps": [{"type": "codec", "codec": "gsm"}]}]


def test_augmentation_probability_and_repeatability():
    wave = np.sin(np.arange(4000) / 5).astype(np.float32)
    damage = RandomDegradation(0.4, CHOICES)
    out = [damage(wave, 16000, np.random.default_rng(i)) for i in range(400)]
    assert np.mean([not np.array_equal(o, wave) for o in out]) == pytest.approx(0.4, abs=0.08)
    assert all(o.shape == wave.shape and o.dtype == np.float32 for o in out)
    assert np.array_equal(out[7], damage(wave, 16000, np.random.default_rng(7)))
    assert build_augmentation({"train": {}}) is None
    assert build_augmentation({"train": {"augment": {"probability": 0, "choices": []}}}) is None
    with pytest.raises(ValueError, match="Unknown codec"):
        RandomDegradation(0.5, [{"steps": [{"type": "codec", "codec": "fax"}]}])


def test_only_training_clips_are_augmented(v2_cfg, monkeypatch):
    import train.train as module
    seen = []
    real = module.build_loader
    monkeypatch.setattr(module, "build_loader", lambda *a, **k: seen.append(k) or real(*a, **k))
    train(v2_cfg("run_name=aug", "train.epochs=1"))
    assert [isinstance(k.get("transform"), RandomDegradation) for k in seen] == [True, False]


def test_every_robustness_condition_type_is_trained_on():
    cfg = load_config(REPO_ROOT / "configs" / "main_wav2vec2_v2.yaml")

    def kinds(chains):
        return {(s["type"], s.get("codec"), s.get("color")) for chain in chains for s in chain}
    trained = kinds(c["steps"] for c in cfg["train"]["augment"]["choices"])
    tested = cfg["eval"]["robustness"]["conditions"]
    assert kinds(v for k, v in tested.items() if k != "white_noise_10db") <= trained
    assert not kinds([tested["white_noise_10db"]]) & trained  # the one it has not trained on


# --- Loss ---

def clip(dataset, label):
    return Utterance(None, label, {"dataset": dataset, "speaker": "s"})


def test_loss_equals_class_weighting_for_one_dataset_and_balances_each_of_several():
    items = [clip("a", REAL)] * 2 + [clip("a", FAKE)] * 8
    logits, labels = torch.randn(10, 2), torch.tensor([u.label for u in items])
    metadata = [u.metadata for u in items]
    expected = nn.CrossEntropyLoss(weight=torch.tensor([2.5, 0.625]))(logits, labels)
    assert BalancedLoss(items)(logits, labels, metadata) == pytest.approx(expected.item(), abs=1e-6)

    loss = BalancedLoss(items + [clip("b", REAL)] * 30 + [clip("b", FAKE)] * 10)
    assert 2 * loss.weights["a", REAL] == 8 * loss.weights["a", FAKE] == 5
    assert 30 * loss.weights["b", REAL] == pytest.approx(10 * loss.weights["b", FAKE])


# --- Calibration ---

def scores_for(rng, n=4000, gap=3.0):
    labels = np.repeat([REAL, FAKE], n)
    return labels, np.concatenate([rng.normal(gap, 1, n), rng.normal(0, 1, n)])


def test_calibration_methods_and_unsure_band():
    labels, scores = scores_for(np.random.default_rng(0))
    one = np.full(len(labels), "a")
    eer = fit_calibration(labels, scores, one)
    assert eer == Calibration(compute_eer(scores[labels == REAL], scores[labels == FAKE])[1],
                              eer.unsure_low, eer.unsure_high, "eer", None,
                              eer.val_missed_fakes, eer.val_false_alarms, 0.0)
    assert eer.unsure_low == eer.threshold == eer.unsure_high

    cal = fit_calibration(labels, scores, one, "missed_fakes", 0.02, 0.05)
    missed = (scores[labels == FAKE] > cal.threshold).mean()
    assert missed == pytest.approx(cal.val_missed_fakes) and missed <= 0.02
    assert cal.val_missed_fakes > 0.018  # no stricter than asked: that would cost false alarms
    assert cal.val_unsure == pytest.approx(0.05, abs=0.002)
    assert cal.verdict(cal.threshold) == cal.verdict(cal.threshold + 1e-6) == "UNSURE"
    assert (cal.verdict(cal.unsure_high + .01), cal.verdict(cal.unsure_low - .01)) == ("REAL", "FAKE")
    assert Calibration.from_dict(json.loads(json.dumps(cal.to_dict()))) == cal

    # Perfectly separated: no reason to miss any fakes just because 2% are allowed.
    labels, scores = scores_for(np.random.default_rng(0), gap=30)
    cal = fit_calibration(labels, scores, one, "missed_fakes", 0.02)
    assert cal.val_missed_fakes == cal.val_false_alarms == 0


def test_calibration_counts_every_dataset_equally():
    rng = np.random.default_rng(1)
    big, small = scores_for(rng, 5000, gap=10), scores_for(rng, 100, gap=3)
    labels, scores = (np.concatenate([a, b]) for a, b in zip(big, small))
    datasets = np.array(["big"] * 10000 + ["small"] * 200)
    cal = fit_calibration(labels, scores, datasets, "missed_fakes", 0.02)
    rates = [(scores[(datasets == d) & (labels == FAKE)] > cal.threshold).mean()
             for d in ("big", "small")]
    assert np.mean(rates) == pytest.approx(cal.val_missed_fakes) and np.mean(rates) <= 0.02


def test_unsure_metrics():
    m = compute_metrics([0, 0, 0, 1, 1], [2, .2, -1, -2, .4], threshold=0, unsure=(-.5, .5))
    assert (m["n_unsure_real"], m["n_unsure_fake"], m["unsure_rate"]) == (1, 1, 0.4)
    assert m["missed_fake_rate"] == 0.5 and m["confident_missed_fake_rate"] == 0
    assert m["confident_false_alarm_rate"] == pytest.approx(1 / 3)


# --- Whole pipeline ---

def test_v2_run_records_data_splits_and_calibration(runs, v2_cfg):
    _, new = runs
    data = json.loads((new / "data.json").read_text())
    assert set(data["train"]) == set(data["dev"]) == {"asvspoof2019_la", "in_the_wild",
                                                      "generated_fakes"}
    for name in ("in_the_wild", "generated_fakes"):
        assert not set(data["train"][name]["speakers"]) & set(data["dev"][name]["speakers"])
        assert (new / "splits" / f"{name}.csv").exists()
    _, cfg, cal = load_checkpoint(new / "best.pt")
    assert cal.method == "missed_fakes" and cal.val_missed_fakes <= 0.02
    assert cal.unsure_low < cal.threshold < cal.unsure_high

    # Resuming with a dataset missing would silently train on something else.
    with pytest.raises(ValueError, match="other training data"):
        shutil.copytree(new, new.with_name("resumed"))
        state = torch.load(new / "last.pt", weights_only=True)
        state["config"]["run_name"] = "resumed"
        cfg = v2_cfg("run_name=resumed", "train.epochs=3",
                     "data.datasets.generated_fakes.root=/nope")
        state["config"]["data"]["datasets"]["generated_fakes"]["root"] = "/nope"
        torch.save(state, new.with_name("resumed") / "last.pt")
        train(cfg, resume=True)


def test_optional_datasets_may_be_missing(v2_cfg):
    cfg = v2_cfg("data.datasets.generated_fakes.root=/nope", "data.datasets.in_the_wild.root=/nope")
    assert {u.metadata["dataset"] for u in load_sources(cfg, cfg["data"]["train"])} == {
        "asvspoof2019_la"}


def test_testing_on_training_speakers_is_refused(runs, v2_cfg):
    cfg = v2_cfg()
    for split, used in (("train", True), ("val", True), ("test", False)):
        items = load_utterances(cfg, {"dataset": "in_the_wild", "split": split})
        if used:
            with pytest.raises(LeakageError, match="already used"):
                check_held_out(runs[1], cfg, items)
        else:
            check_held_out(runs[1], cfg, items)
    with pytest.raises(LeakageError):
        cross_dataset_report([str(runs[1])], ["eval.robustness.source.max_items=8",
                             "eval.cross_dataset=[{dataset: in_the_wild, split: all}]"])
    rows = cross_dataset_report([str(runs[1])])
    assert [r["n_real"] + r["n_fake"] for r in rows if r["tested_on"] == "in_the_wild"] == [4]


def test_before_after_comparison(runs, v2_cfg, monkeypatch, tmp_path):
    old, new = runs
    out = [f"output.results_dir={tmp_path}"]
    rows = compare(old, new, out)
    conditions = v2_cfg()["eval"]["robustness"]["conditions"]
    assert len(rows) == 3 * (3 + 1 + len(conditions))
    for i in range(0, len(rows), 3):
        a, b, c = rows[i:i + 3]
        assert [r["variant"] for r in (a, b, c)] == [BEFORE, RETUNED, AFTER]
        assert len({(r["test"], r["n_real"], r["n_fake"]) for r in (a, b, c)}) == 1
        assert a["eer"] == b["eer"]  # same model, so only the cutoff may differ
    text = (tmp_path / "before_after.md").read_text()
    assert "DUMMY DATA" in text and "white_noise_10db" in text
    assert len(list(csv.DictReader(open(tmp_path / "before_after.csv")))) == len(rows)

    # Second time everything comes from disk, and gives the same table.
    monkeypatch.setattr("eval.compare.build_loader", lambda *a, **k: pytest.fail("scored again"))
    assert compare(old, new, out) == rows


def test_comparison_stops_at_the_time_limit(runs, tmp_path):
    rows = compare(*runs, [f"output.results_dir={tmp_path}"], max_hours=0)
    assert {r["test"] for r in rows} == {"in_the_wild_test"}
    assert "Not tested, out of time" in (tmp_path / "before_after.md").read_text()
    assert len(json.loads((tmp_path / "before_after.json").read_text())["skipped"]) > 10


def test_recalibration_reaches_demo_and_deploy_bundle(runs, dummy_root, tmp_path):
    run = shutil.copytree(runs[1], tmp_path / "run")
    clip_path = str(dummy_root / "LA"
                    / "ASVspoof2019_LA_eval" / "flac" / "LA_E_0000001.wav")
    result = calibrate(run, method="eer", unsure_share=0.0)
    predictor = Predictor(run, "cpu")
    assert predictor.calibration == result and result.method == "eer"
    assert Predictor(build_space(tmp_path / "space", run) / "model", "cpu").calibration == result

    score = predictor.predict_file(clip_path).score
    predictor.calibration = Calibration(score - .1, score - 1, score + 1)
    prediction = predictor.predict_file(clip_path)
    assert (prediction.verdict, prediction.leaning) == ("UNSURE", "REAL")
    assert "UNSURE" in analyse(predictor, clip_path)[0]
