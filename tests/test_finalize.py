"""The command that turns a finished version 2 into the live site."""

import json
import zipfile

import numpy as np
import pytest

from data.adapters import FAKE, REAL
from models.calibration import Calibration
from scripts import finalize as f
from scripts.build_site_data import from_comparison, keep_untested, write
from scripts.update_docs import blocks, fill
from tests.test_site_data import make_comparison


def make_zip(tmp_path, name=f"deepfake_detector_{f.RUN}.zip", weights=b"new"):
    folder = tmp_path / "kaggle"
    folder.mkdir(exist_ok=True)
    make_comparison(folder, ["in_the_wild_test", "generated_fakes_test", "robustness_gsm_8k"])
    report = json.loads((folder / "before_after.json").read_text())
    (folder / "before_after.json").write_text(json.dumps(
        report | {"before": f.OLD_RUN, "after": f.RUN}))
    downloads = tmp_path / "Downloads"
    downloads.mkdir(exist_ok=True)
    with zipfile.ZipFile(downloads / name, "w") as z:
        z.writestr(f"runs/{f.RUN}/best.pt", weights)
        for path in folder.rglob("*"):
            if path.is_file():
                z.write(path, f"results/{f.RUN}/{path.relative_to(folder)}")
    return downloads


def test_only_a_complete_download_is_accepted(tmp_path):
    downloads = tmp_path / "Downloads"
    downloads.mkdir()
    with pytest.raises(f.Stop, match="Output panel"):
        f.find_download(downloads)
    (downloads / f"deepfake_detector_{f.RUN}.zip").write_text("<Error>expired</Error>")
    with pytest.raises(f.Stop, match="links expire"):
        f.find_download(downloads)
    (downloads / f"deepfake_detector_{f.RUN}.zip").unlink()
    make_zip(tmp_path, name="deepfake_detector_quick_test_v2.zip")
    with pytest.raises(f.Stop, match="quick test"):
        f.find_download(downloads)
    make_zip(tmp_path)
    assert f.find_download(downloads).name == f"deepfake_detector_{f.RUN}.zip"


def test_unpacking_keeps_an_earlier_model(tmp_path):
    root = tmp_path / "project"
    run, results = f.unpack(f.find_download(make_zip(tmp_path)), root)
    assert (run / "best.pt").read_bytes() == b"new" and (results / "before_after.json").exists()
    f.unpack(f.find_download(make_zip(tmp_path, weights=b"newer")), root)
    assert (run / "best.pt").read_bytes() == b"newer"
    kept, = root.glob(f"runs/{f.RUN}_before_*")
    assert (kept / "best.pt").read_bytes() == b"new"


def test_problems_are_found(tmp_path):
    make_comparison(tmp_path, ["in_the_wild_test", "generated_fakes_test", "asvspoof2019_la_eval"])
    results, _ = from_comparison(tmp_path)
    for test in results["tests"]:
        test["v1"] |= {"eer": 0.2}
        test["v2"] |= {"eer": 0.05, "falseAlarms": 0.04, "missedFakes": 0.02, "unsure": 0.05}
    assert f.find_problems(results, []) == ([], [])
    results["tests"][0]["v2"]["falseAlarms"] = 0.6
    results["tests"][1]["v2"]["eer"] = 0.4
    problems, notes = f.find_problems(results, ["Loud noise"])
    assert len(problems) == 2 and "60% of real voices" in problems[0] and "got worse" in problems[1]
    assert "Loud noise" in notes[0]
    results["tests"].pop()
    assert any("not tested" in p for p in f.find_problems(results, [])[0])


def test_training_data_must_match_the_texts(tmp_path):
    (tmp_path / "data.json").write_text(json.dumps({"train": {"asvspoof2019_la": {}, "in_the_wild": {}}}))
    problem, = f.check_training_data(tmp_path)
    assert "your own 2026 fakes" in problem


def test_new_cutoff_changes_the_rates_but_not_the_eer(tmp_path):
    folder = tmp_path / "results"
    folder.mkdir()
    make_comparison(folder, ["in_the_wild_test"])
    before, _ = from_comparison(folder)
    after, _ = from_comparison(f.apply_cutoff(folder, Calibration(-2.0, -2.5, -1.5, "eer")))
    old, new = (r["tests"][0] for r in (before, after))
    assert new["v2"]["eer"] == old["v2"]["eer"] and new["v1"] == old["v1"]
    assert new["v2"]["falseAlarms"] < old["v2"]["falseAlarms"]
    assert new["v2"]["missedFakes"] > old["v2"]["missedFakes"]
    assert after["versions"]["v2"]["cutoff"] == -2.0


def test_suggestion_uses_validation_scores():
    rng = np.random.default_rng(0)
    labels = np.array([REAL] * 300 + [FAKE] * 300)
    scores = np.concatenate([rng.normal(3, 2, 300), rng.normal(-3, 2, 300)])
    validation = (labels, scores, np.array(["a"] * 600))
    text = f.suggest(validation, Calibration.at(9.0), 0.05)
    assert "never the test clips" in text and "SUGGESTED: --cutoff eer" in text
    assert abs(f.choose_cutoff("eer", validation, 0.0).threshold) < 0.5
    strict = f.choose_cutoff("0.05", validation, 0.0)
    assert strict.val_missed_fakes <= 0.05
    with pytest.raises(f.Stop, match="--cutoff must be"):
        f.choose_cutoff("best", validation, 0.0)


def test_untested_sets_keep_version_1_numbers(tmp_path):
    make_comparison(tmp_path, ["in_the_wild_test", "generated_fakes_test"])
    write(*from_comparison(tmp_path), tmp_path)
    later = tmp_path / "later"
    later.mkdir()
    make_comparison(later, ["in_the_wild_test"])
    results, scores = from_comparison(later)
    keep_untested(results, scores, tmp_path)
    kept = results["tests"][1]
    assert kept["id"] == "my_fakes" and kept["v1"] and kept["v2"] is None
    assert set(scores["my_fakes"]) == {"v1"}
    assert "not tested" in blocks(results)["tests"]


def test_documents_are_filled_between_markers(tmp_path):
    text = "a\n<!-- tests:start (x) -->\nold\n<!-- tests:end -->\nb\n"
    once = fill(text, {"tests": r"new \1", "absent": "x"})
    assert once == "a\n<!-- tests:start (x) -->\nnew \\1\n<!-- tests:end -->\nb\n"
    assert fill(once, {"tests": "new"}) == once.replace(r"new \1", "new")
