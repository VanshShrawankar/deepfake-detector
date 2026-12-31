"""The numbers behind the website's charts must be those of the evaluation."""

import csv
import json

import numpy as np
import pytest

from data.adapters import FAKE, REAL
from data.splits import is_test_only
from eval.metrics import compute_metrics
from scripts.build_lab_data import documents
from scripts.build_site_data import CONDITIONS, add_v3, build, from_comparison, thin, write
from scripts.go_public import SITE, switch_on
from scripts.update_docs import blocks, caveats, tools_table
from utils.config import REPO_ROOT


def make_comparison(folder, tests):
    """A small output folder like that of eval.compare."""
    rng, rows = np.random.default_rng(0), []
    cutoffs = {"before": 0.0, "after": 0.5}
    for test in tests:
        for variant, cutoff in cutoffs.items():
            labels = np.array([REAL] * 60 + [FAKE] * 90)
            scores = np.where(labels == REAL, 1.5, -1.5) + rng.normal(0, 1.5, len(labels))
            m = compute_metrics(labels, scores, cutoff, bootstrap=20, unsure=(cutoff, cutoff + 0.2))
            rows.append({"test": test, "variant": variant, **m})
            path = folder / "before_after_scores" / variant / f"{test}_0123456789.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["utt_id", "speaker", "attack", "label", "score"])
                writer.writerows([i, f"speaker{i}", "none" if y == REAL else ("x", "y")[i % 2],
                                  "REAL" if y == REAL else "FAKE", repr(float(s))]
                                 for i, (y, s) in enumerate(zip(labels, scores)))
    calibration = {v: {"threshold": c, "unsure_low": c, "unsure_high": c + 0.2}
                   for v, c in cutoffs.items()}
    (folder / "before_after.json").write_text(json.dumps(
        {"rows": rows, "calibration": calibration, "skipped": []}))
    return rows


def test_comparison_becomes_chart_data(tmp_path):
    rows = make_comparison(tmp_path, ["in_the_wild_test", "generated_fakes_test", "robustness_gsm_8k"])
    results, scores = from_comparison(tmp_path)
    assert [t["id"] for t in results["tests"]] == ["in_the_wild", "my_fakes"]  # skipped ones left out
    assert [t["id"] for t in results["robustness"]] == ["gsm_8k"]
    assert results["versions"]["v2"]["status"] == "done"
    after = next(r for r in rows if r["test"] == "in_the_wild_test" and r["variant"] == "after")
    assert results["tests"][0]["v2"]["eer"] == after["eer"]
    assert set(results["tests"][1]["v2"]["caught"]) == {"x", "y"}
    assert "caught" not in results["tests"][0]["v2"]
    write(results, scores, tmp_path)
    written = (tmp_path / "web/public/data/scores.json").read_text()
    assert "speaker" not in written and set(json.loads(written)) == {"in_the_wild", "my_fakes", "gsm_8k"}


def test_each_cloning_tool_is_compared_with_all_real_clips(tmp_path):
    make_comparison(tmp_path, ["generated_fakes_test"])
    results, _ = from_comparison(tmp_path)
    mine = results["tests"][0]["v2"]
    assert {t["clips"] for t in mine["tools"].values()} == {45} and mine["real"] == 60
    for name, share in mine["caught"].items():
        assert mine["tools"][name]["missedFakes"] == pytest.approx(1 - share)
    text = tools_table(results)
    assert text.count("\n") == 3 and "| x | 45 |" in text
    assert "made the same way" in caveats(results) and "16 speakers" not in caveats(results)


def test_a_change_that_may_be_luck_is_not_called_better(tmp_path):
    make_comparison(tmp_path, ["generated_fakes_test"])
    results, _ = from_comparison(tmp_path)
    test = results["tests"][0]
    test["v1"]["eer"], test["v2"]["eer"] = 0.0315, 0.0295
    test["v2"]["eerChange"] = [-0.0044, 0.0002]
    assert "rule out luck" in blocks(results)["summary"]
    test["v2"]["eerChange"] = [-0.0044, -0.0002]
    assert "(better)" in blocks(results)["summary"]


def test_mismatched_scores_are_refused(tmp_path):
    make_comparison(tmp_path, ["in_the_wild_test"])
    report = json.loads((tmp_path / "before_after.json").read_text())
    report["rows"][0]["eer"] += 0.01
    (tmp_path / "before_after.json").write_text(json.dumps(report))
    with pytest.raises(FileNotFoundError, match="No score file"):
        from_comparison(tmp_path)


def test_thinned_scores_keep_the_error_rates():
    rng = np.random.default_rng(1)
    labels = np.array([REAL] * 5000 + [FAKE] * 9000)
    scores = np.concatenate([rng.normal(5, 6, 5000), rng.normal(-8, 6, 9000)])
    small = thin(labels, scores)
    assert len(small["real"]) == len(small["fake"]) == 400 and small["realClips"] == 5000
    for cutoff in (-10, -3, 0, 5):
        assert abs(np.mean(np.array(small["fake"]) > cutoff) - np.mean(scores[5000:] > cutoff)) < 0.003


def test_published_site_data_is_consistent():
    results = json.loads((REPO_ROOT / "web/data/results.json").read_text())
    scores = json.loads((REPO_ROOT / "web/public/data/scores.json").read_text())
    ids = [t["id"] for t in results["tests"] + results["robustness"]]
    assert set(ids) == set(scores) and set(ids) >= {"asvspoof", "in_the_wild", "gsm_8k"}
    for test in results["tests"] + results["robustness"]:
        for version, found in ((v, test[v]) for v in ("v1", "v2", "v3") if test.get(v)):
            cutoff = results["versions"][version]["cutoff"]
            missed = np.mean(np.array(scores[test["id"]][version]["fake"]) > cutoff)
            assert abs(missed - found["missedFakes"]) < 0.004, (test["id"], version)
    assert build(results["versions"], {}, {})[0]["tests"] == [] and "clean" in CONDITIONS


def test_version_3_is_added_only_if_it_had_the_same_clips(tmp_path):
    old, new = tmp_path / "v2", tmp_path / "v3"
    for folder in (old, new):
        folder.mkdir()
        make_comparison(folder, ["generated_fakes_test"])
    # In the second comparison, version 2 is the older model.
    first = json.loads((old / "before_after.json").read_text())
    shown = json.loads((new / "before_after.json").read_text())
    after = shown["rows"][1]
    shown["rows"] = [{**first["rows"][1], "variant": "before"}, after]
    shown["calibration"]["before"] = shown["calibration"]["after"]
    (new / "before_after.json").write_text(json.dumps(shown))
    for scores in (new / "before_after_scores/before").iterdir():
        scores.write_text((old / "before_after_scores/after" / scores.name).read_text())
    results, scores = from_comparison(old)
    add_v3(results, scores, new)
    assert results["versions"]["v3"]["status"] == "done"
    assert results["tests"][0]["v3"]["eer"] == after["eer"] and "v3" in scores["my_fakes"]
    assert "v1 / v2 / v3" in blocks(results)["tests"]
    assert "v3" not in tools_table(results)  # the model card is about version 2 only

    results["tests"][0]["v2"]["eer"] += 0.1
    with pytest.raises(ValueError, match="other clips"):
        add_v3(results, scores, new)


def test_the_site_runs_a_version_that_may_be_released():
    lab = json.loads((REPO_ROOT / "web/data/lab.json").read_text())
    live = json.loads((REPO_ROOT / "web/lib/model.json").read_text())["version"]
    assert lab["gate"]["passed"] == all(c["passed"] for c in lab["gate"]["checks"])
    assert live != "v3" or lab["gate"]["passed"]
    tables = documents(lab)
    assert "**never**" in tables["sources"] and ("**no**" in tables["gate"]) != lab["gate"]["passed"]


def test_go_public_flips_one_switch():
    assert switch_on("a, launched: false, b") == "a, launched: true, b"
    with pytest.raises(ValueError):
        switch_on("launched: true")
    assert "launched:" in (REPO_ROOT / SITE).read_text()


def test_samples_are_only_allowed_sources():
    clips = json.loads((REPO_ROOT / "web/data/samples.json").read_text())["clips"]
    assert {c["maker"] for c in clips} == {None, "Chatterbox", "Qwen3-TTS"}
    assert all((c["truth"] == "REAL") == (c["maker"] is None) for c in clips)
    assert is_test_only("chatterbox")
