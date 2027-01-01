"""May version 3.1 replace version 2? Applies RELEASE_RULE_V3_1.md exactly, which was fixed before training.

  a1  Indian Voices overall (both Indian sets, all test clips, pooled): lower EER
  a2  FLEURS, the held-out collection: lower EER
  b1  adaptive EOT attack, fake passed as real, averaged over 60, 50, 40 and 30 dB: succeeds less often
  b2  the same, real made to look fake
  c1-c4  ASVspoof eval, In-the-Wild held-out, 2026 fakes, MLAAD-tiny English: at most 0.5 EER points worse

Point estimates decide; anything not measured fails. Both versions must be scored on the same clips.

Usage:  python -m eval.gate_v3_1 --scores results/v3_1/scores --comparison results/v3_1/before_after.json \\
            --old-attack results/v3_1/attacks/v2/eot/attack.json --new-attack results/v3_1/attacks/v3_1/eot/attack.json \\
            --old v2 --new v3_1 --out results/v3_1
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from data.adapters import FAKE, REAL
from eval.indian import cluster_interval
from eval.metrics import compute_eer
from eval.weakspots import indian_clips
from utils.runtime import write_json

MARGIN = 0.005
LEVELS = [30, 40, 50, 60]
OLD_TESTS = {"c1": "asvspoof2019_la_eval", "c2": "in_the_wild_test", "c3": "generated_fakes_test"}


def eer_pair(clips: list[dict], old: str, new: str) -> tuple:
    """EER of both versions on the same clips, with speaker-level intervals. None if the clips differ."""
    pick = {v: sorted((c["set"], c["utt_id"], c["label"], c["score"], c["cluster"]) for c in clips if c["version"] == v)
            for v in (old, new)}
    if not pick[old] or [p[:3] for p in pick[old]] != [p[:3] for p in pick[new]]:
        return None, None, None, None
    out = []
    for v in (old, new):
        label = np.array([p[2] for p in pick[v]])
        score = np.array([p[3] for p in pick[v]])
        cluster = np.array([p[4] for p in pick[v]])
        out += [compute_eer(score[label == REAL], score[label == FAKE])[0],
                cluster_interval(label, score, cluster, 1000, 42)]
    return out[0], out[2], out[1], out[3]


def mean_fooled(attack: dict, direction: str) -> tuple[float | None, list]:
    rows = [r for r in attack["rows"] if r["method"] == "eot" and r["after"] == "none" and r["direction"] == direction]
    return (float(np.mean([r["fooled_rate"] for r in rows])) if rows else None), sorted(r["snr_db"] for r in rows)


def outside_eer(folder: Path, version: str) -> tuple:
    path = folder / version / "mlaad_tiny_en_scores.csv"
    if not path.exists():
        return None, None
    with open(path, newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r["utt_id"])
    label = np.array([REAL if r["label"] == "bona-fide" else FAKE for r in rows])
    score = np.array([float(r["score"]) for r in rows])
    return compute_eer(score[label == REAL], score[label == FAKE])[0], [r["utt_id"] for r in rows]


def decide(scores: Path, comparison: dict, old_attack: dict, new_attack: dict, outside: Path,
           old: str = "v2", new: str = "v3_1") -> dict:
    checks = []

    def add(key, name, before, after, ok, note=""):
        known = before is not None and after is not None
        checks.append({"check": key, "name": name, "old": before, "new": after, "note": note,
                       "passed": bool(known and ok(before, after))})

    clips = [c for c in indian_clips(scores, (old, new)) if c["version"] in (old, new)]
    a, b, ci_a, ci_b = eer_pair(clips, old, new)
    add("a1", "Indian Voices overall: lower EER", a, b, lambda o, n: n < o, f"95% intervals {ci_a} -> {ci_b}")
    a, b, ci_a, ci_b = eer_pair([c for c in clips if c["collection"] == "fleurs"], old, new)
    add("a2", "FLEURS, the held-out collection: lower EER", a, b, lambda o, n: n < o, f"95% intervals {ci_a} -> {ci_b}")

    same = (old_attack.get("clip_ids") == new_attack.get("clip_ids") and old_attack.get("steps") == new_attack.get("steps")
            and not old_attack.get("defence_passes") and not new_attack.get("defence_passes"))
    for key, direction in (("b1", "fake to real"), ("b2", "real to fake")):
        (o, lo), (n, ln) = mean_fooled(old_attack, direction), mean_fooled(new_attack, direction)
        ok = same and lo == ln == LEVELS
        add(key, f"Adaptive attack, {direction}: succeeds less often", o if ok else None, n if ok else None,
            lambda o, n: n < o, "" if ok else "not the same clips, steps or loudness levels")

    eers = {(r["test"], r["variant"]): r["eer"] for r in comparison["rows"]}
    for key, test in OLD_TESTS.items():
        add(key, f"{test}: at most 0.5 EER points worse", eers.get((test, "before")), eers.get((test, "after")),
            lambda o, n: n <= o + MARGIN + 1e-9)
    (o, ids_o), (n, ids_n) = outside_eer(outside, old), outside_eer(outside, new)
    same = ids_o is not None and ids_o == ids_n
    add("c4", "MLAAD-tiny English: at most 0.5 EER points worse", o if same else None, n if same else None,
        lambda o, n: n <= o + MARGIN + 1e-9)
    return {"passed": len(checks) == 8 and all(c["passed"] for c in checks), "checks": checks}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("scores", "comparison", "old-attack", "new-attack", "outside", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--old", default="v2")
    parser.add_argument("--new", default="v3_1")
    args = parser.parse_args()
    result = decide(args.scores, *(json.loads(p.read_text()) for p in (args.comparison, args.old_attack, args.new_attack)),
                    args.outside, args.old, args.new)
    for c in result["checks"]:
        old, new = ("not measured" if v is None else f"{100 * v:.2f}%" for v in (c["old"], c["new"]))
        print(f"{'PASS' if c['passed'] else 'FAIL'}  {c['check']} {c['name']}: {old} -> {new} {c['note']}")
    print("\nVersion 3.1 " + ("PASSES and may replace version 2." if result["passed"]
                              else "does NOT pass. Version 2 stays live."))
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(result, args.out / "gate_v3_1.json")


if __name__ == "__main__":
    main()
