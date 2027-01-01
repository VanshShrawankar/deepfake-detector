"""Attacks stay within their budget, adversarial training is optional, and v3 starts from v2."""

import copy
import json

import pytest
import torch

from data.adapters import FAKE, REAL
from eval.attack import attack, eot_transforms, join, wilson
from models.adversarial import AdversarialTraining, build_adversarial, pgd, snr
from models.detector import build_model, logits_to_score
from train.train import train
from utils.config import REPO_ROOT, load_config


@pytest.fixture(scope="module")
def model(make_cfg):
    torch.manual_seed(0)
    return build_model(make_cfg("dummy_main")).eval()


@pytest.fixture
def clips():
    waves = torch.randn(4, 16000, generator=torch.Generator().manual_seed(1)) * 0.4
    return waves.clamp(-1, 1), torch.tensor([FAKE, REAL, FAKE, REAL])


@pytest.mark.parametrize("snr_db", [60, 40, 20])
@pytest.mark.parametrize("random_start", [False, True])
def test_attack_respects_budget_and_range(model, clips, snr_db, random_start):
    waves, labels = clips
    changed = pgd(model, waves, labels, snr_db, 5, random_start=random_start)
    assert (snr(waves, changed) >= snr_db - 0.01).all()
    assert changed.abs().max() <= 1


def test_loud_clips_stay_in_range(model):
    waves = torch.sign(torch.randn(2, 16000))  # every sample already at the limit
    changed = pgd(model, waves, torch.tensor([REAL, FAKE]), 20, 3)
    assert changed.abs().max() <= 1 and (snr(waves, changed) >= 20 - 0.01).all()


def test_attack_moves_scores_the_right_way(model, clips):
    waves, labels = clips
    changed = pgd(model, waves, labels, 20, 10)
    with torch.no_grad():
        move = logits_to_score(model(changed)) - logits_to_score(model(waves))
    assert (move[labels == FAKE] > 0).all() and (move[labels == REAL] < 0).all()


def test_attack_restores_training_mode_and_batchnorm(model, clips):
    ours = copy.deepcopy(model).train()
    before = {k: v.clone() for k, v in ours.state_dict().items()}
    pgd(ours, *clips, 30, 2)
    assert ours.training
    assert all(torch.equal(v, before[k]) for k, v in ours.state_dict().items())


def test_eot_respects_budget(model, clips):
    waves, labels = clips
    changed = pgd(model, waves, labels, 30, 2, transforms=eot_transforms(16000, 0))
    assert (snr(waves, changed) >= 30 - 0.01).all() and changed.abs().max() <= 1


def test_adversarial_training_is_off_by_default_and_checked(make_cfg):
    assert build_adversarial(make_cfg("dummy_main")) is None
    assert build_adversarial(load_config(REPO_ROOT / "configs/main_wav2vec2_v2.yaml")) is None
    assert build_adversarial(load_config(REPO_ROOT / "configs/main_wav2vec2_v3.yaml")).share == 0.25
    with pytest.raises(ValueError):
        AdversarialTraining(0.5, 3, [60, 30])


def test_train_from_earlier_run_then_attack(make_cfg, tmp_path):
    common = [f"output.runs_dir={tmp_path / 'runs'}", f"output.results_dir={tmp_path / 'results'}",
              "train.epochs=1"]
    first = train(make_cfg("dummy_main", *common, "run_name=first"))
    second = train(make_cfg("dummy_main", *common, "run_name=second", f"train.init_from={first}",
                            "train.adversarial={share: 1.0, steps: 2, snr_db: [30, 60]}"))
    log = (second / "train.log").read_text()
    assert "Starting from the weights of first" in log and "adversarial training: 100%" in log
    with pytest.raises(FileNotFoundError, match="init_from"):
        train(make_cfg("dummy_main", *common, "run_name=third", "train.init_from=nowhere"))

    rows = attack(second, per_class=4, steps=2, snrs=(30,), methods=("pgd", "eot"),
                  eot_per_class=2, eot_steps=1)
    assert len(rows) == 3 * 2 * 3  # none, pgd, eot x directions x encodings
    saved = json.loads((tmp_path / "results" / "second" / "attack.json").read_text())
    assert sum(n["real"] for n in saved["clips"]["eot"].values()) == 2
    assert saved["rows"][0]["method"] == "no attack" and saved["rows"][0]["fooled"] == 0

    out = tmp_path / "defended"
    rows = attack(second, per_class=3, steps=2, snrs=(30,), methods=("eot",), out=out, fast=True,
                  defence=2, channels=("opus", "gsm"))
    assert len(rows) == 2 * 2 * 3  # none, eot x directions x (as is, opus, gsm)
    saved = json.loads((out / "attack.json").read_text())
    assert saved["defence_passes"] == 2 and saved["fast"] and len(saved["clip_ids"]["eot"]) == 6
    assert saved["calibration"] != json.loads((tmp_path / "results" / "second" / "attack.json").read_text())["calibration"]

    from eval.defence import measure
    result = measure(second, passes=2, per_class=3, out=out)
    assert result["tests"] and {"plain", "defended"} <= set(result["tests"][0])


def test_wilson_interval():
    low, high = wilson(5, 10)
    assert 0.23 < low < 0.24 and 0.76 < high < 0.77
    assert wilson(0, 50)[0] == 0


def test_codec_gradient_only_keeps_what_the_codec_keeps():
    """Straight-through gradients put the attack where MP3 removes it, so it looked harmless."""
    from eval.attack import eot_transforms

    torch.manual_seed(0)
    wave = (0.1 * torch.randn(1, 32000)).requires_grad_(True)
    through_mp3 = eot_transforms(16000, 0)[1](wave)
    grad = torch.autograd.grad((through_mp3 * torch.randn(1, 32000)).sum(), wave)[0]
    energy = torch.fft.rfft(grad)[0].abs() ** 2
    kept = torch.fft.rfft(through_mp3.detach())[0].abs() ** 2
    silent = kept < 1e-4 * kept.max()
    assert silent.any() and energy[silent].mean() < 0.01 * energy[~silent].mean()


def test_every_transform_counts_equally():
    """One transform with a huge gradient must not decide the direction alone."""
    model = torch.nn.Sequential(torch.nn.Linear(100, 2, bias=False)).eval()
    waves, labels = 0.1 * torch.randn(4, 100), torch.zeros(4, dtype=torch.long)
    first, second = torch.zeros(100), torch.zeros(100)
    first[:50], second[50:] = 1, 1

    def attacked(size):
        def louder(x):
            return (x + (size - 1) * (x - x.detach())) * second
        return pgd(model, waves, labels, 30, 1, transforms=[lambda x: x * first, louder])

    assert torch.allclose(attacked(1), attacked(1000), atol=1e-6)


def test_join_takes_each_attack_from_its_own_file(tmp_path):
    def result(eot_clips, run="m"):
        rows = [{"direction": d, "method": m, "snr_db": level, "after": "none", "fooled_rate": 0.5, "ci_low": 0.1,
                 "ci_high": 0.9, "unsure_rate": 0.0, "right_before": n}
                for m, level, n in (("no attack", None, 9), ("pgd", 40, 9), ("eot", 40, eot_clips))
                for d in ("fake to real", "real to fake")]
        return {"run": run, "calibration": {"threshold": 0}, "steps": {"pgd": 20, "eot": eot_clips},
                "clips": {"pgd": {}, "eot": {}}, "rows": rows}

    a, b, c = (tmp_path / f"{n}.json" for n in "abc")
    a.write_text(json.dumps(result(1)))
    b.write_text(json.dumps(result(2)))
    c.write_text(json.dumps(result(2, run="other")))
    joined = join(a, b, tmp_path)
    assert [(r["method"], r["right_before"]) for r in joined["rows"][::2]] == [("no attack", 9), ("pgd", 9), ("eot", 2)]
    assert joined["steps"] == {"pgd": 20, "eot": 2} and (tmp_path / "attack.md").exists()
    with pytest.raises(ValueError, match="same model"):
        join(a, c, tmp_path)


def test_fast_attack_respects_budget_range_and_stops(model, clips):
    from models.adversarial import adaptive_pgd
    waves, labels = clips
    waves = waves * 3  # some samples beyond [-1, 1]
    done = adaptive_pgd(model, waves, labels, 30, 6, [lambda x: x, lambda x: x * 0.5], check_every=2,
                        stop_gain=torch.full((len(waves),), -1e9))
    assert done.abs().max() <= 1
    assert (snr(waves.clamp(-1, 1), done) >= 30 - 1e-3).all()
    # Every clip counts as done at the first check, so nothing changes.
    assert torch.equal(done, waves.clamp(-1, 1))


def test_fast_attack_moves_scores_the_right_way(model, clips):
    from models.adversarial import adaptive_pgd
    from models.detector import logits_to_score
    waves, labels = clips
    with torch.no_grad():
        before = logits_to_score(model(waves))
        after = logits_to_score(model(adaptive_pgd(model, waves, labels, 20, 8, [lambda x: x])))
    push = torch.where(labels == FAKE, 1.0, -1.0)
    assert ((after - before) * push >= -1e-6).all() and ((after - before) * push).sum() > 0


def test_defence_is_random_but_repeatable_and_keeps_the_gradient(model, clips):
    from models.defence import Defended, Randomise
    waves, _ = clips
    first, again = Randomise(16000, seed=1), Randomise(16000, seed=1)
    a, b = first(waves), again(waves)
    assert torch.equal(a, b) and not torch.equal(a, first(waves)) and a.shape == waves.shape
    x = waves.clone().requires_grad_(True)
    Defended(model, passes=2)(x).sum().backward()
    assert x.grad is not None and x.grad.abs().sum() > 0
