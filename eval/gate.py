"""May version 3 replace version 2? The rule was fixed before version 3 was trained.

Version 3 goes live only if all of these hold:
  1. lower EER on the Indian Voices test speakers;
  2. attacks succeed less often, averaged over loudness, in both directions, also under the
     stronger EOT attack;
  3. at most 0.5 points more EER on ASVspoof 2019, held-out In-the-Wild and the 2026 fakes.

Usage:  python -m eval.gate --comparison results/main_wav2vec2_v3/before_after.json \
            --old-attack results/main_wav2vec2_v2/attack.json \
            --new-attack results/main_wav2vec2_v3/attack.json --out results/main_wav2vec2_v3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from utils.runtime import write_json

INDIAN = "indian_voices_test"
OLD_TESTS = ("asvspoof2019_la_eval", "in_the_wild_test", "generated_fakes_test")
MARGIN = 0.005


def attack_rates(attack: dict) -> dict[tuple[str, str], float]:
    """(method, direction) -> mean success rate over loudness, for attacks on the plain clip."""
    rows = [r for r in attack["rows"] if r["snr_db"] is not None and r["after"] == "none"]
    return {key: float(np.mean([r["fooled_rate"] for r in rows if (r["method"], r["direction"]) == key]))
            for key in sorted({(r["method"], r["direction"]) for r in rows})}


def decide(comparison: dict, old_attack: dict, new_attack: dict) -> dict:
    """{passed, checks: [{check, old, new, passed}]}. Anything not measured fails."""
    eers = {(r["test"], r["variant"]): r["eer"] for r in comparison["rows"]}
    checks = []

    def add(name, old, new, ok):
        known = old is not None and new is not None
        checks.append({"check": name, "old": old, "new": new, "passed": bool(known and ok(old, new))})

    def eer(test, variant):
        return eers.get((test, variant))

    add("Indian voices: lower EER", eer(INDIAN, "before"), eer(INDIAN, "after"), lambda o, n: n < o)
    for test in OLD_TESTS:
        add(f"{test}: at most 0.5 points more EER", eer(test, "before"), eer(test, "after"),
            lambda o, n: n <= o + MARGIN + 1e-9)
    old, new = attack_rates(old_attack), attack_rates(new_attack)
    levels = [sorted({r["snr_db"] for r in a["rows"] if r["snr_db"] is not None})
              for a in (old_attack, new_attack)]
    for method in ("pgd", "eot"):
        for direction in ("fake to real", "real to fake"):
            key = (method, direction)
            add(f"Attack {method}, {direction}: succeeds less often", old.get(key), new.get(key),
                lambda o, n: n < o and levels[0] == levels[1])
    return {"passed": all(c["passed"] for c in checks), "checks": checks}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("comparison", "old-attack", "new-attack", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = decide(*(json.loads(p.read_text())
                      for p in (args.comparison, args.old_attack, args.new_attack)))
    for c in result["checks"]:
        old, new = ("not measured" if v is None else f"{100 * v:.2f}%" for v in (c["old"], c["new"]))
        print(f"{'PASS' if c['passed'] else 'FAIL'}  {c['check']}: {old} -> {new}")
    print("\nVersion 3 " + ("PASSES and may replace version 2." if result["passed"]
                            else "does NOT pass. Version 2 stays live."))
    write_json(result, args.out / "gate.json")


if __name__ == "__main__":
    main()
