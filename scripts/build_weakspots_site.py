"""Turn the weak-spot results into web/data/weakspots.json, for the website's "Weak spots" section.

  python -m scripts.build_weakspots_site --results results/weakspots

Reads weakspots.json (eval.weakspots) and attacks/<version>/defence.json (eval.defence). Only totals are
written: no clip names, no speakers and no audio.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from utils.config import resolve_path
from utils.runtime import write_json

OUT = "web/data/weakspots.json"
OUTSIDE = {"mlaad_tiny_en": "MLAAD, English", "mlaad_tiny_de": "MLAAD, German",
           "commercial_tts": "Commercial voices", "indian_lectures": "Indian lecturers (real only)"}
INDIAN = {"Everything (rule a1)": "All test clips", "Indian English": "Indian English",
          "Indian languages": "Indian languages", "Collection: openslr": "OpenSLR", "Collection: arctic": "CMU ARCTIC",
          "Collection: saa": "Speech Accent Archive", "Collection: l2arctic": "L2-ARCTIC",
          "Collection: fleurs": "FLEURS (held out)", "Fakes by voice conversion": "Voice conversion",
          "Fakes by text-to-speech": "Text-to-speech"}
TOOLS = {"knnvc": "kNN-VC", "openvoice": "OpenVoice V2", "chatterbox": "Chatterbox (never trained on)",
         "xtts": "XTTS-v2", "mms": "MMS-TTS", "piper": "Piper (never trained on)"}


def result(r: dict) -> dict:
    """The numbers a chart needs, as shares from 0 to 1."""
    out = {"speakers": r["speakers"], "real": r["n_real"], "fake": r["n_fake"], "unsure": r["unsure_rate"]}
    if "eer" in r:
        out |= {"eer": r["eer"], "eerLow": r.get("eer_ci_low"), "eerHigh": r.get("eer_ci_high")}
    for key, name in (("missed_fake", "missedFakes"), ("false_alarm", "falseAlarms")):
        if f"{key}_rate" in r:
            out |= {name: r[f"{key}_rate"], f"{name}Low": r[f"{key}_low"], f"{name}High": r[f"{key}_high"]}
    return out


def build(folder: Path) -> dict:
    found = json.loads((folder / "weakspots.json").read_text())
    data: dict = {"cutoffs": {v: c["threshold"] for v, c in found["cutoffs"].items()}, "outside": [], "indian": [],
                  "attacks": [], "defence": []}
    for r in found.get("outside", []):
        part = r["part"]
        if r["benchmark"] in OUTSIDE and (part in ("all", "tools no version trained on") or (part.startswith("tool:") and r["benchmark"] == "commercial_tts")):
            data["outside"].append({"benchmark": r["benchmark"], "title": OUTSIDE[r["benchmark"]],
                                    "part": part, "version": r["version"], **result(r)})
    for r in found["indian"]:
        name = r["group"]
        title = INDIAN.get(name) or TOOLS.get(name.removeprefix("Tool: "))
        if title:
            data["indian"].append({"group": name, "title": title, "version": r["version"],
                                   "trainedOnIt": r.get("trained_on_it"), **result(r)})
    for r in found.get("attacks", []):
        data["attacks"].append({"version": r["version"], "defended": r["attack"] == "eot_defended",
                                "direction": "fakeToReal" if r["direction"] == "fake to real" else "realToFake",
                                "after": r["after"], "clips": r["clips"], "mean": r["mean_fooled"],
                                "unsure": r["mean_unsure"],
                                "levels": {k.removeprefix("fooled_"): v for k, v in r.items() if k.startswith("fooled_")}})
    for path in sorted((folder / "attacks").glob("*/defence.json")):
        d = json.loads(path.read_text())
        for t in d["tests"]:
            data["defence"].append({"version": path.parent.name, "test": t["test"], "passes": d["passes"],
                                    **{side: {"real": t[side]["n_real"], "fake": t[side]["n_fake"],
                                              "eer": t[side]["eer"], "missedFakes": t[side]["missed_fake_rate"],
                                              "falseAlarms": t[side]["false_alarm_rate"],
                                              "unsure": t[side]["unsure_rate"]} for side in ("plain", "defended")}})
    gate = folder / "v3_1" / "gate_v3_1.json"
    if gate.exists():
        found_gate = json.loads(gate.read_text())
        data["gate"] = {"passed": found_gate["passed"],
                        "checks": [{k: c[k] for k in ("check", "name", "old", "new", "passed", "note")}
                                   for c in found_gate["checks"]]}
    # v2 against v3.1 on the same clips: the test sets, then noise and phone conditions (a later, separate
    # run filled in the ones the first ran out of time for).
    data["comparison"] = []
    for path in (folder / "v3_1" / "before_after.json", folder / "v3_1" / "robustness" / "before_after.json"):
        if not path.exists():
            continue
        for r in json.loads(path.read_text())["rows"]:
            if r["variant"] not in ("before", "after"):
                continue
            if any(c["test"] == r["test"] and c["version"] == ("v2" if r["variant"] == "before" else "v3_1")
                   for c in data["comparison"]):
                continue
            data["comparison"].append({
                "test": r["test"], "version": "v2" if r["variant"] == "before" else "v3_1",
                "real": r["n_real"], "fake": r["n_fake"], "eer": r["eer"], "eerLow": r["eer_ci_low"],
                "eerHigh": r["eer_ci_high"], "missedFakes": r["missed_fake_rate"],
                "falseAlarms": r["false_alarm_rate"], "unsure": r["unsure_rate"],
                "change": r.get("eer_change"), "changeLow": r.get("eer_change_ci_low"),
                "changeHigh": r.get("eer_change_ci_high")})
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=Path("results/weakspots"))
    args = parser.parse_args()
    write_json(build(resolve_path(args.results)), resolve_path(OUT))
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
