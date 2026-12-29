"""End-to-end smoke tests on dummy data. No network, no real corpora."""

import csv
import json

import gradio as gr
import numpy as np
import pytest

from demo.app import analyse, build_app
from eval.cross_dataset import cross_dataset_report
from eval.evaluate import evaluate_in_domain
from eval.results_table import results_table
from eval.robustness import robustness_report
from explain.saliency import N_FFT, compute_saliency, explain_prediction
from models.inference import Predictor
from scripts.make_dummy_data import FAKE_TONE_HZ, SAMPLE_RATE, synth_clip
from train.train import train
from utils.config import resolve_path


@pytest.fixture(scope="module")
def smoke_runs(make_cfg):
    """Both models trained for one epoch."""
    return [str(train(make_cfg(name))) for name in ("dummy_baseline", "dummy_main")]


@pytest.fixture(scope="module")
def learned(make_cfg):
    """Both models trained until they solve the toy task."""
    return {
        "lfcc_cnn": str(train(make_cfg("dummy_baseline", "run_name=learned_baseline",
                                       "train.epochs=25", "train.lr=0.01",
                                       "train.early_stop_patience=null"))),
        "ssl": str(train(make_cfg("dummy_main", "run_name=learned_main", "train.epochs=25",
                                  "train.lr=0.003", "train.early_stop_patience=null")))}


def test_run_folder_is_complete(smoke_runs):
    for run in smoke_runs:
        for name in ("config.yaml", "environment.json", "train.log", "metrics.csv", "best.pt",
                     "last.pt"):
            assert (resolve_path(run) / name).stat().st_size > 0


def test_training_is_reproducible(make_cfg, smoke_runs):
    again = train(make_cfg("dummy_main", "run_name=repeat"))
    first, second = (list(csv.DictReader(open(resolve_path(r) / "metrics.csv")))[0]
                     for r in (smoke_runs[1], again))
    assert first["train_loss"] == second["train_loss"]
    assert first["dev_threshold"] == second["dev_threshold"]


@pytest.mark.parametrize("name,frontend", [
    ("full", "model.frontend.freeze=false"),
    ("top", "model.frontend={pretrained: false, freeze: true, train_top_layers: 1}")])
def test_resumed_run_matches_an_uninterrupted_one(make_cfg, name, frontend):
    # Dropout and random crops are on, so every random state has to be restored.
    options = (frontend, "model.backend.dropout=0.3", "data.clip_samples=8000",
               "train.early_stop_patience=null")
    whole = train(make_cfg("dummy_main", f"run_name=whole_{name}", "train.epochs=3", *options))
    train(make_cfg("dummy_main", f"run_name=split_{name}", "train.epochs=1", *options))
    cfg = make_cfg("dummy_main", f"run_name=split_{name}", "train.epochs=3", *options)
    split = train(cfg, resume=True)

    def rows(run):
        return [{k: v for k, v in row.items() if k != "seconds"}
                for row in csv.DictReader(open(run / "metrics.csv"))]
    assert len(rows(whole)) == 3 and rows(whole) == rows(split)

    before = (split / "last.pt").stat().st_mtime_ns
    train(cfg, resume=True)  # finished: nothing to do
    assert (split / "last.pt").stat().st_mtime_ns == before


def test_existing_run_is_protected(make_cfg):
    cfg = make_cfg("dummy_baseline", "run_name=protected")
    run = train(cfg)
    (run / "eval").mkdir()
    with pytest.raises(FileExistsError, match="--resume"):
        train(cfg)
    with pytest.raises(ValueError, match="different config"):
        train(make_cfg("dummy_baseline", "run_name=protected", "train.lr=0.5"), resume=True)
    train(cfg, overwrite=True)
    assert not (run / "eval").exists()


def test_reports(make_cfg, smoke_runs):
    results = resolve_path(make_cfg("dummy_main")["output"]["results_dir"])

    comparison = results_table(smoke_runs)
    assert [r["model"] for r in comparison] == ["dummy_baseline", "dummy_main"]
    assert np.isfinite(comparison[0]["min_tdcf"])

    cross = cross_dataset_report(smoke_runs)
    assert [r["tested_on"] for r in cross[:3]] == ["asvspoof2019_la", "in_the_wild", "wavefake"]
    assert cross[1]["generalization_gap"] == pytest.approx(cross[1]["eer"] - cross[0]["eer"])

    robust = robustness_report(smoke_runs)
    conditions = make_cfg("dummy_main")["eval"]["robustness"]["conditions"]
    assert len(robust) == 2 * (1 + len(conditions))

    for name in ("comparison", "cross_dataset", "robustness"):
        assert (results / f"{name}.csv").exists()
        assert "DUMMY DATA" in (results / f"{name}.md").read_text()
    # Reports must be strict JSON even where a metric is undefined.
    json.loads((resolve_path(smoke_runs[0]) / "eval" / "in_domain.json").read_text(),
               parse_constant=lambda c: pytest.fail(f"non-standard JSON constant {c}"))


def test_cross_dataset_can_reuse_the_in_domain_result(smoke_runs):
    run = smoke_runs[1]
    fresh = cross_dataset_report([run])
    saved = resolve_path(run) / "eval" / "in_domain.json"
    evaluate_in_domain(run)
    scores = saved.with_name("cross_asvspoof2019_la_scores.csv")
    scores.unlink()
    assert cross_dataset_report([run], reuse_in_domain=True) == fresh
    assert not scores.exists()

    # A result for other clips is not a valid reference, so they are scored after all.
    content = json.loads(saved.read_text())
    content["source"]["max_items"] = 5
    saved.write_text(json.dumps(content))
    assert cross_dataset_report([run], reuse_in_domain=True) == fresh
    assert scores.exists()


def test_robustness_stops_at_the_time_limit(smoke_runs):
    run = smoke_runs[1]
    rows = robustness_report([run], max_hours=0)
    assert [r["condition"] for r in rows] == ["clean"]
    folder = resolve_path(run) / "eval"
    assert json.loads((folder / "robustness.json").read_text())[0]["condition"] == "clean"
    n_lines = len((folder / "robustness_clean_scores.csv").read_text().splitlines())
    assert n_lines == 1 + rows[0]["n_real"] + rows[0]["n_fake"]


def test_missing_cross_dataset_is_skipped(smoke_runs):
    rows = cross_dataset_report(smoke_runs[:1], ["data.datasets.wavefake.root=/nope"])
    assert [r["tested_on"] for r in rows] == ["asvspoof2019_la", "in_the_wild"]


@pytest.mark.parametrize("kind", ["lfcc_cnn", "ssl"])
def test_models_can_learn(learned, kind):
    assert evaluate_in_domain(learned[kind])["eer"] <= 0.125


@pytest.mark.parametrize("kind", ["lfcc_cnn", "ssl"])
def test_saliency_finds_the_planted_artefact(learned, kind):
    """Dummy fakes differ only by a 3 kHz tone, so that is where evidence belongs."""
    predictor = Predictor(learned[kind], "cpu")
    freqs = np.arange(N_FFT // 2 + 1) * SAMPLE_RATE / N_FFT
    for seed in range(5):
        wave = np.tile(synth_clip(np.random.default_rng(100 + seed), fake=True), 2)[:16000]
        _, saliency = compute_saliency(predictor.model, wave)
        profile = saliency.mean(axis=1)
        assert abs(freqs[profile.argmax()] - FAKE_TONE_HZ) < 100
        assert profile.max() > 3 * np.median(profile)


def test_predictor_windows_long_clips_and_rejects_bad_ones(learned):
    predictor = Predictor(learned["lfcc_cnn"], "cpu")
    rng = np.random.default_rng(5)
    real = np.concatenate([synth_clip(rng, fake=False) for _ in range(4)])[:48000]
    fake = np.concatenate([synth_clip(rng, fake=True) for _ in range(4)])[:48000]
    assert predictor.predict(real).verdict == "REAL"
    prediction = predictor.predict(fake)
    assert prediction.verdict == "FAKE" and prediction.p_fake > 0.5
    assert len(prediction.window_scores) == 3
    with pytest.raises(ValueError, match="short"):
        predictor.predict(real[:1000])
    with pytest.raises(ValueError, match="silent"):
        predictor.predict(np.zeros(16000, dtype=np.float32))


def test_demo(learned, dummy_root, tmp_path):
    predictor = Predictor(learned["ssl"], "cpu")
    build_app(predictor)
    clip = dummy_root / "release_in_the_wild" / "1.wav"
    summary, confidences, image = analyse(predictor, str(clip))
    assert ("FAKE" in summary) == (confidences["FAKE"] >= 0.5)
    assert sum(confidences.values()) == pytest.approx(1)
    assert image.ndim == 3 and image.std() > 0
    explain_prediction(predictor, predictor.predict_file(clip)).savefig(tmp_path / "e.png")
    assert (tmp_path / "e.png").stat().st_size > 10_000

    bad = tmp_path / "bad.wav"
    bad.write_text("not audio")
    for path in (None, str(bad)):
        with pytest.raises(gr.Error):
            analyse(predictor, path)
