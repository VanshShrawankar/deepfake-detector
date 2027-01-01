"""The v3.1 rule: every check must pass, on the same clips, and anything missing fails."""

import csv
import json

import numpy as np

from data.splits import read_split_file
from eval.gate_v3_1 import decide
from utils.config import resolve_path


def write(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def attack(fooled, ids=("a", "b")):
    rows = [{"method": "eot", "after": "none", "direction": d, "snr_db": level, "fooled_rate": fooled}
            for d in ("fake to real", "real to fake") for level in (60, 50, 40, 30)]
    return {"rows": rows, "clip_ids": {"eot": list(ids)}, "steps": {"eot": 30}, "defence_passes": 0}


def make(tmp_path, better: float):
    """Scores where the new version separates real and fake by ``better`` more than the old."""
    test = sorted(s for s, g in read_split_file(resolve_path("splits/indian_voices.csv")).items() if g == "test")[:4]
    meta = [[f"{k}/{s}/{i}.flac", s, "bona-fide" if k == "real" else "spoof", "none" if k == "real" else "knnvc", "mr"]
            for s in test + ["hi_fleurs"] for k in ("real", "fake") for i in range(5)]
    write(tmp_path / "indian_voices_meta.csv", ["file", "speaker", "label", "generator", "language"], meta)
    write(tmp_path / "indian_more_meta.csv", ["file", "speaker", "label", "generator", "language", "collection", "kind"],
          [["real/x/1.flac", "x", "bona-fide", "none", "en", "saa", "real"], ["fake/x/1.flac", "x", "spoof", "xtts", "en", "saa", "tts"]])
    write(tmp_path / "indian_more_splits.csv", ["speaker", "split"], [["x", "test"]])
    rng = np.random.default_rng(0)
    for version, gap in (("v2", 0.5), ("v3_1", 0.5 + better)):
        rows = [[m[0], m[1], m[2], m[3], (gap if m[2] == "bona-fide" else -gap) + rng.standard_normal()] for m in meta]
        write(tmp_path / version / "indian_voices_scores.csv", ["utt_id", "speaker", "label", "generator", "score"], rows)
        write(tmp_path / version / "indian_more_scores.csv", ["utt_id", "speaker", "label", "generator", "score"],
              [["real/x/1.flac", "x", "bona-fide", "none", gap], ["fake/x/1.flac", "x", "spoof", "xtts", -gap]])
        write(tmp_path / "outside" / version / "mlaad_tiny_en_scores.csv", ["utt_id", "speaker", "label", "generator", "score"],
              [[f"{k}{i}", "s", "bona-fide" if k == "r" else "spoof", "t", (1 if k == "r" else -1) * gap + rng.standard_normal()]
               for k in "rf" for i in range(40)])


def comparison(new_eer):
    return {"rows": [{"test": t, "variant": v, "eer": 0.05 if v == "before" else new_eer}
                     for t in ("asvspoof2019_la_eval", "in_the_wild_test", "generated_fakes_test") for v in ("before", "after")]}


def test_passes_only_when_everything_passes(tmp_path):
    make(tmp_path, better=3.0)
    result = decide(tmp_path, comparison(0.054), attack(0.9), attack(0.5), tmp_path / "outside")
    assert [c["check"] for c in result["checks"]] == ["a1", "a2", "b1", "b2", "c1", "c2", "c3", "c4"]
    assert result["passed"], [c for c in result["checks"] if not c["passed"]]

    assert not decide(tmp_path, comparison(0.056), attack(0.9), attack(0.5), tmp_path / "outside")["passed"]
    assert not decide(tmp_path, comparison(0.05), attack(0.5), attack(0.5), tmp_path / "outside")["passed"]
    different_clips = decide(tmp_path, comparison(0.05), attack(0.9), attack(0.5, ids=("a", "c")), tmp_path / "outside")
    assert not different_clips["passed"] and "not the same" in different_clips["checks"][2]["note"]


def test_missing_results_fail(tmp_path):
    make(tmp_path, better=3.0)
    (tmp_path / "outside" / "v3_1" / "mlaad_tiny_en_scores.csv").unlink()
    result = decide(tmp_path, {"rows": []}, attack(0.9), attack(0.5), tmp_path / "outside")
    assert not result["passed"]
    assert {c["check"] for c in result["checks"] if not c["passed"]} == {"c1", "c2", "c3", "c4"}


def test_no_fleurs_or_test_only_tool_in_training(tmp_path):
    for path in resolve_path("splits").glob("indian*.csv"):
        groups = read_split_file(path)
        assert not [s for s, g in groups.items() if "fleurs" in s and g != "test"], path
        with open(path, newline="") as f:
            assert {r["generator"] for r in csv.DictReader(f) if r.get("generator")} >= {"chatterbox"}
