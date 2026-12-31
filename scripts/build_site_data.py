"""Turn saved evaluation scores into the two small files behind the website's charts.

  web/data/results.json          error rates per test and per kind of damage, for v1 and v2
  web/public/data/scores.json    the scores themselves, thinned out, for the cutoff slider

Before version 2 exists, version 1's own test results are used:
  python -m scripts.build_site_data --v1-tests results/v1_test
Afterwards, the comparison that scored both versions on the same clips:
  python -m scripts.build_site_data --comparison results/main_wav2vec2_v2
With version 3 next to them, from its own comparison with version 2 on the same clips:
  python -m scripts.build_site_data --comparison results/main_wav2vec2_v2 --v3 results/main_wav2vec2_v3

Only totals and thinned-out scores are written: no clip names and no speakers.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from data.adapters import FAKE, REAL
from eval.metrics import compute_eer, compute_metrics
from models.calibration import Calibration
from utils.config import resolve_path

RESULTS, SCORES = "web/data/results.json", "web/public/data/scores.json"
POINTS = 400  # scores kept per class; error rates read from them are within about 0.3 points

# id on the site: (name in eval.compare, title, one sentence about it)
TESTS = {
    "asvspoof": ("asvspoof2019_la_eval", "ASVspoof 2019",
                 "Studio-quality speech, with older fakes from the same benchmark the model trained on."),
    "in_the_wild": ("in_the_wild_test", "In-the-Wild",
                    "Clips from the internet, from 16 speakers that no version trained on."),
    "my_fakes": ("generated_fakes_test", "My 2026 fakes",
                 "Voices I cloned with three current open-source tools, from 24 held-out speakers."),
}
CONDITIONS = {
    "clean": ("Undamaged", "The original clips."),
    "resample_8k": ("Phone-quality sound", "Everything above 4 kHz removed, with no codec."),
    "g711_alaw_8k": ("Landline call", "The G.711 codec of landline phones."),
    "gsm_8k": ("2G mobile call", "The GSM codec, at 13 kbps."),
    "opus_voip": ("Internet call", "The Opus codec, at about 14 kbps."),
    "mp3_low": ("Low-quality MP3", "A recording that was shared again, at 8 kbps."),
    "noise_20db": ("Light noise", "Background noise 20 dB below the voice."),
    "noise_10db": ("Clear noise", "Background noise 10 dB below the voice."),
    "noise_5db": ("Loud noise", "Background noise 5 dB below the voice."),
    "noise_0db": ("Noise as loud as the voice", "0 dB: you have to strain to hear the words."),
    "scam_call": ("Scam call", "A noisy room, then a 2G mobile call."),
    "white_noise_10db": ("Hiss", "White noise, which version 2 never practised on."),
}
V1_FILES = {"asvspoof": "in_domain", "my_fakes": "generated_fakes_test",
            "in_the_wild": "cross_in_the_wild"}
FIELDS = {"real": "n_real", "fake": "n_fake", "eer": "eer", "eerLow": "eer_ci_low",
          "eerHigh": "eer_ci_high", "auc": "auc", "missedFakes": "missed_fake_rate",
          "falseAlarms": "false_alarm_rate", "unsure": "unsure_rate"}


def read_scores(path: Path, keep=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(labels, scores, which model made each fake). ``keep`` picks rows by clip id."""
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if keep is None or r["utt_id"] in keep]
    if not rows:
        raise ValueError(f"No usable scores in {path}")
    return (np.array([REAL if r["label"] == "REAL" else FAKE for r in rows]),
            np.array([float(r["score"]) for r in rows]), np.array([r["attack"] for r in rows]))


def held_out_wild_clips(tests: Path) -> set[str]:
    """Ids of In-the-Wild clips whose speaker is in the test split."""
    from data.splits import read_split_file

    meta = tests / "in_the_wild_meta.csv"
    if not meta.exists():  # the score files of the first test didn't record speakers
        from scripts.sample_in_the_wild import open_zip
        archive = open_zip()
        name = next(n for n in archive.namelist()
                    if n.endswith("/meta.csv") and not n.startswith("__MACOSX"))
        meta.write_bytes(archive.read(name))
    splits = read_split_file(resolve_path("splits/in_the_wild.csv"))
    with open(meta, newline="", encoding="utf-8-sig") as f:
        return {Path(r["file"]).stem for r in csv.DictReader(f)
                if splits.get(r["speaker"]) == "test"}


def summary(row: dict) -> dict:
    return {ours: (int if ours in ("real", "fake") else float)(row[theirs])
            if row.get(theirs) is not None else None for ours, theirs in FIELDS.items()}


def caught(labels, scores, attacks, threshold: float) -> dict[str, float]:
    """Share of fakes caught, for each voice-cloning model."""
    return {str(name): float((scores[attacks == name] <= threshold).mean())
            for name in sorted(set(attacks[labels == FAKE]))}


def by_tool(labels, scores, attacks, calibration: dict) -> dict[str, dict]:
    """Each voice-cloning model's fakes against all the real clips of the same test."""
    band = (calibration["unsure_low"], calibration["unsure_high"])
    out = {}
    for name in sorted(set(attacks[labels == FAKE])):
        keep = (labels == REAL) | (attacks == name)
        m = compute_metrics(labels[keep], scores[keep], calibration["threshold"], bootstrap=1000, seed=42)
        fakes = scores[attacks == name]
        out[str(name)] = {"clips": len(fakes), "eer": m["eer"], "eerLow": m["eer_ci_low"],
                          "eerHigh": m["eer_ci_high"], "missedFakes": m["missed_fake_rate"],
                          "unsure": float(((fakes > band[0]) & (fakes < band[1])).mean())}
    return out


def thin(labels: np.ndarray, scores: np.ndarray) -> dict:
    """Evenly spaced quantiles, which keep the shape of each class."""
    out = {}
    for name, label in (("real", REAL), ("fake", FAKE)):
        group = scores[labels == label]
        n = min(POINTS, len(group))
        out[name] = [round(float(v), 2) for v in np.quantile(group, (np.arange(n) + 0.5) / n)]
        out[f"{name}Clips"] = len(group)
    return out


def version(calibration: dict, name: str) -> dict:
    return {"status": "done", "name": name, "cutoff": calibration["threshold"],
            "unsureLow": calibration["unsure_low"], "unsureHigh": calibration["unsure_high"]}


def from_v1_tests(tests: Path) -> tuple[dict, dict]:
    calibration = Calibration.at(json.loads((tests / "scores/in_domain.json").read_text())
                                 ["metrics"]["threshold"])
    held_out = held_out_wild_clips(tests)

    def one(stem: str, keep=None):
        labels, scores, attacks = read_scores(tests / "scores" / f"{stem}_scores.csv", keep)
        band = (calibration.unsure_low, calibration.unsure_high)
        found = summary(compute_metrics(labels, scores, calibration.threshold, bootstrap=200,
                                        seed=42, unsure=band))
        if stem == V1_FILES["my_fakes"]:
            found["caught"] = caught(labels, scores, attacks, calibration.threshold)
            found["tools"] = by_tool(labels, scores, attacks, calibration.to_dict())
        return found, thin(labels, scores)

    found = {key: one(stem, held_out if key == "in_the_wild" else None)
             for key, stem in V1_FILES.items()}
    damage = {key: one(f"robustness_{key}") for key in CONDITIONS
              if (tests / "scores" / f"robustness_{key}_scores.csv").exists()}
    versions = {"v1": version(calibration.to_dict(), "Version 1"),
                "v2": {"status": "training", "name": "Version 2"}}
    return build(versions, {k: {"v1": v} for k, v in found.items()},
                 {k: {"v1": v} for k, v in damage.items()})


def from_comparison(folder: Path, names=("v1", "v2")) -> tuple[dict, dict]:
    """From ``eval.compare``. Tests it skipped are left out for both versions."""
    old, new = names
    report = json.loads((folder / "before_after.json").read_text())
    rows = {(r["test"], r["variant"]): r for r in report["rows"]}

    def one(test: str) -> dict | None:
        if (test, "after") not in rows:
            return None
        out = {}
        for key, variant in ((old, "before"), (new, "after")):
            row = rows[test, variant]
            for path in sorted((folder / "before_after_scores" / variant).glob(f"{test}_*.csv")):
                labels, scores, attacks = read_scores(path)
                eer = compute_eer(scores[labels == REAL], scores[labels == FAKE])[0]
                if len(labels) == row["n_real"] + row["n_fake"] and abs(eer - row["eer"]) < 1e-6:
                    out[key] = (summary(row), thin(labels, scores))
                    if test == TESTS["my_fakes"][0]:
                        out[key][0]["caught"] = caught(labels, scores, attacks, row["threshold"])
                        out[key][0]["tools"] = by_tool(labels, scores, attacks,
                                                       report["calibration"][variant])
                    break
            else:
                raise FileNotFoundError(f"No score file in {folder} matches the {variant} results "
                                        f"for {test}")
        return out

    found = {key: one(name) for key, (name, *_) in TESTS.items()}
    damage = {key: one(f"robustness_{key}") for key in CONDITIONS}
    calibration = report["calibration"]
    for group, name in [(v, TESTS[k][0]) for k, v in found.items() if v] + [
            (v, f"robustness_{k}") for k, v in damage.items() if v]:
        low, high = (rows[name, "after"].get(f"eer_change_ci_{side}") for side in ("low", "high"))
        if low is not None:  # an interval that includes 0 may be luck
            group[new][0]["eerChange"] = [float(low), float(high)]
    versions = {v: version(calibration[variant], f"Version {v[1:]}")
                for v, variant in ((old, "before"), (new, "after"))}
    return build(versions, {k: v for k, v in found.items() if v},
                 {k: v for k, v in damage.items() if v})


def add_v3(results: dict, scores: dict, folder: Path) -> None:
    """Put version 3 next to the others. Its comparison must repeat version 2's published numbers."""
    newer, newer_scores = from_comparison(folder, ("v2", "v3"))
    results["versions"]["v3"] = newer["versions"]["v3"]
    for group in ("tests", "robustness"):
        found = {t["id"]: t for t in newer[group]}
        for test in results[group]:
            other = found.get(test["id"])
            if other is None:
                continue
            if test["v2"] and abs(test["v2"]["eer"] - other["v2"]["eer"]) > 1e-6:
                raise ValueError(f"{test['id']}: version 2 differs between the two comparisons, "
                                 "so version 3 was tested on other clips")
            test["v3"] = other["v3"]
            scores[test["id"]]["v3"] = newer_scores[test["id"]]["v3"]


def build(versions: dict, tests: dict, damage: dict) -> tuple[dict, dict]:
    def entry(key, title, about, found):
        return {"id": key, "title": title, "about": about,
                **{v: found[v][0] if v in found else None for v in versions}}

    results = {"versions": versions,
               "tests": [entry(k, *TESTS[k][1:], tests[k]) for k in TESTS if k in tests],
               "robustness": [entry(k, *CONDITIONS[k], damage[k]) for k in CONDITIONS if k in damage]}
    scores = {k: {v: s for v, (_, s) in found.items()} for k, found in {**tests, **damage}.items()}
    return results, scores


def keep_untested(results: dict, scores: dict, root: Path | None = None) -> None:
    """Keep version 1's published numbers for tests that a comparison left out."""
    old = json.loads((root / RESULTS if root else resolve_path(RESULTS)).read_text())
    old_scores = json.loads((root / SCORES if root else resolve_path(SCORES)).read_text())
    for group, order in (("tests", TESTS), ("robustness", CONDITIONS)):
        have = {t["id"]: t for t in results[group]}
        for test in old[group]:
            if test["id"] not in have and test["v1"]:
                have[test["id"]] = {**test, "v2": None}
                scores[test["id"]] = {"v1": old_scores[test["id"]]["v1"]}
        results[group] = [have[key] for key in order if key in have]


def write(results: dict, scores: dict, root: Path | None = None) -> None:
    def rounded(value):
        if isinstance(value, float):
            return round(value, 6)
        if isinstance(value, dict):
            return {k: rounded(v) for k, v in value.items()}
        return [rounded(v) for v in value] if isinstance(value, list) else value

    for name, content, options in ((RESULTS, rounded(results), {"indent": 2}),
                                   (SCORES, scores, {"separators": (",", ":")})):
        path = (root / name) if root else resolve_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(content, **options) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--v1-tests", help="output folder of notebooks/test_kaggle.ipynb")
    source.add_argument("--comparison", help="output folder of eval.compare")
    parser.add_argument("--v3", help="output folder of eval.compare for versions 2 and 3")
    args = parser.parse_args()
    results, scores = (from_v1_tests(resolve_path(args.v1_tests)) if args.v1_tests
                       else from_comparison(resolve_path(args.comparison)))
    if args.v3:
        add_v3(results, scores, resolve_path(args.v3))
    write(results, scores)
    print(f"Wrote {RESULTS} and {SCORES}")


if __name__ == "__main__":
    main()
