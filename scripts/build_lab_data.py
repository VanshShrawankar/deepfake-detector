"""Turn the Indian-voices and attack results into web/data/lab.json, for two website sections.

  python -m scripts.build_lab_data --v2 results/main_wav2vec2_v2
  python -m scripts.build_lab_data --v2 results/main_wav2vec2_v2 --v3 results/main_wav2vec2_v3

It also fills the matching tables in README.md and the technical report. Each folder holds indian/indian.json and attack.json. Only totals are written: no clip names, no
speakers and no audio.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from data.adapters import FAKE, REAL
from eval.indian import title_of
from eval.metrics import compute_metrics
from scripts.build_site_data import CONDITIONS
from scripts.update_docs import fill
from utils.config import resolve_path
from utils.runtime import write_json

OUT = "web/data/lab.json"
DOCUMENTS = ("README.md", "docs/TECHNICAL_REPORT.md", "docs/DATASET_CARD_INDIAN.md")
# The collection behind each language, and whether version 3 trained on other speakers from it.
SOURCES = {"openslr": ("OpenSLR (five languages)", True), "arctic": ("CMU ARCTIC (Indian English)", True),
           "fleurs": ("FLEURS (Hindi)", False)}
GATE = {"Indian voices": "EER on Indian Voices: lower",
        "asvspoof2019_la_eval": "EER on ASVspoof 2019: at most 0.5 points higher",
        "in_the_wild_test": "EER on In-the-Wild: at most 0.5 points higher",
        "generated_fakes_test": "EER on my 2026 fakes: at most 0.5 points higher",
        "Attack pgd, fake to real": "Standard attack, fake to real: works less often",
        "Attack pgd, real to fake": "Standard attack, real to fake: works less often",
        "Attack eot, fake to real": "Stronger attack, fake to real: works less often",
        "Attack eot, real to fake": "Stronger attack, real to fake: works less often"}
TOOLS = {"knnvc": "kNN-VC", "openvoice": "OpenVoice V2", "chatterbox": "Chatterbox"}


def indian(rows: list[dict], run: str) -> dict:
    """group -> rates on undamaged clips, and condition -> rates for all clips."""
    keep = {"real": "n_real", "fake": "n_fake", "speakers": "speakers", "eer": "eer", "eerLow": "eer_ci_low",
            "eerHigh": "eer_ci_high", "auc": "auc", "missedFakes": "missed_fake_rate",
            "falseAlarms": "false_alarm_rate", "unsure": "unsure_rate"}
    rows = [r for r in rows if r["run"] == run]
    short = lambda r: {site: r[ours] for site, ours in keep.items()}  # noqa: E731
    return {"groups": {r["group"]: short(r) for r in rows if r["condition"] == "clean"},
            "conditions": {r["condition"]: short(r) for r in rows if r["group"] == "all"}}


def source_of(speaker: str) -> str:
    return "arctic" if speaker.startswith("en_") else "fleurs" if speaker.startswith("hi") else "openslr"


def by_source(scores: Path, calibration: dict) -> list[dict]:
    """Per recording source, with all fakes and with only those of the tool nobody trained on."""
    with open(scores, newline="") as f:
        clips = list(csv.DictReader(f))
    band = (calibration["unsure_low"], calibration["unsure_high"])
    rows = []
    for source, (title, trained) in SOURCES.items():
        for tool in ("all", "chatterbox"):
            here = [c for c in clips if source_of(c["speaker"]) == source
                    and (c["label"] == "REAL" or tool in ("all", c["attack"]))]
            labels = np.array([REAL if c["label"] == "REAL" else FAKE for c in here])
            m = compute_metrics(labels, np.array([float(c["score"]) for c in here]),
                                calibration["threshold"], unsure=band)
            rows.append({"source": source, "title": title, "trainedByV3": trained, "tool": tool,
                         "real": m["n_real"], "fake": m["n_fake"], "eer": m["eer"],
                         "missedFakes": m["missed_fake_rate"], "falseAlarms": m["false_alarm_rate"]})
    return rows


def attack(result: dict) -> dict:
    rows = [{"method": r["method"], "direction": "fakeToReal" if r["direction"] == "fake to real" else "realToFake",
             "snr": r["snr_db"], "after": r["after"], "clips": r["right_before"], "fooled": r["fooled_rate"],
             "low": r["ci_low"], "high": r["ci_high"], "unsure": r["unsure_rate"]} for r in result["rows"]]
    return {"steps": result["steps"], "rows": rows}


def build(folders: dict[str, Path | None]) -> dict:
    versions = {}
    for name, folder in folders.items():
        if folder is None:
            versions[name] = None
            continue
        rows = json.loads((folder / "indian" / "indian.json").read_text())["rows"]
        attacked = json.loads((folder / "attack.json").read_text())
        versions[name] = {"indian": indian(rows, attacked["run"]), "attack": attack(attacked)}
        source = folder / "indian" / "recording_source.json"
        if source.exists():  # scripts.check_recording_source
            versions[name]["recordings"] = json.loads(source.read_text())
    gate = None
    newer = folders.get("v3")
    if newer is not None and (newer / "gate.json").exists():
        gate = json.loads((newer / "gate.json").read_text())
        # Both models scored the same Indian clips in that comparison.
        rules = json.loads((newer / "before_after.json").read_text())["calibration"]
        for name, variant in (("v2", "before"), ("v3", "after")):
            found = sorted((newer / "before_after_scores" / variant).glob("indian_voices_test_*.csv"))
            if found:
                versions[name]["sources"] = by_source(found[-1], rules[variant])
    groups = versions["v2"]["indian"]["groups"]
    return {"gate": gate, "groups": {g: TOOLS.get(g.partition(":")[2], title_of(g)) for g in groups},
            "versions": versions}


def percent(share: float | None) -> str:
    return "n/a" if share is None else f"{100 * share:.1f}%"


def with_range(share: float, low: float | None, high: float | None) -> str:
    return percent(share) if low is None else f"{percent(share)} [{100 * low:.1f}, {100 * high:.1f}]"


def table(head: list[str], rows: list[list[str]]) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|---|" + "--:|" * (len(head) - 1)]
                     + ["| " + " | ".join(row) + " |" for row in rows])


def documents(lab: dict) -> dict[str, str]:
    """marker -> markdown table. Versions without results are left out."""
    done = [v for v, found in lab["versions"].items() if found]
    several = len(done) > 1
    name = lambda v: [v] if several else []  # noqa: E731
    by_group, damaged, attacks = [], [], []
    for group, title in lab["groups"].items():
        if group == "language:en":
            continue  # the same clips as "Indian English"
        for v in done:
            g = lab["versions"][v]["indian"]["groups"][group]
            by_group.append([title, *name(v), f"{g['real']} / {g['fake']}",
                             with_range(g["eer"], g["eerLow"], g["eerHigh"]), f"{g['auc']:.3f}",
                             percent(g["missedFakes"]), percent(g["falseAlarms"]), percent(g["unsure"])])
    for condition in lab["versions"][done[0]]["indian"]["conditions"]:
        for v in done:
            g = lab["versions"][v]["indian"]["conditions"].get(condition)
            if g:  # version 3 was only tested on some of them
                damaged.append([CONDITIONS.get(condition, (condition,))[0], *name(v),
                                with_range(g["eer"], g["eerLow"], g["eerHigh"]), percent(g["missedFakes"]),
                                percent(g["falseAlarms"]), percent(g["unsure"])])
    rows = {v: {(r["method"], r["direction"], r["snr"], r["after"]): r for r in lab["versions"][v]["attack"]["rows"]}
            for v in done}
    settings = {(m, s) for v in done for m, _, s, _ in rows[v] if s is not None}
    for method, snr in sorted(settings, key=lambda k: (k[0] != "pgd", -k[1])):
        for direction, title in (("fakeToReal", "fake to real"), ("realToFake", "real to fake")):
            for v in done:
                plain = rows[v].get((method, direction, snr, "none"))
                if plain:
                    attacks.append([
                        f"{'Standard' if method == 'pgd' else 'Stronger (EOT)'}, {snr} dB", *name(v), title,
                        str(plain["clips"]), with_range(plain["fooled"], plain["low"], plain["high"]),
                        percent(plain["unsure"]),
                        *(percent(rows[v][method, direction, snr, c]["fooled"]) for c in ("mp3", "opus"))])
    version = ["Version"] if several else []
    extra = {}
    for v in done:
        checked = {(r["language"], r["source"], r["processing"]): with_range(r["false_alarm_rate"], r["low"], r["high"])
                   for r in lab["versions"][v].get("recordings", [])}
        if checked:
            extra["recordings" if v == "v2" else f"recordings-{v}"] = table(
                [f"Real voices called fake by {v}", "FLEURS, as recorded", "FLEURS, processed", "OpenSLR, as recorded",
                 "OpenSLR, processed"],
                [[language, *(checked[language, s, p] for s in ("FLEURS", "OpenSLR") for p in ("as recorded", "processed"))]
                 for language in dict.fromkeys(language for language, _, _ in checked)])
    if several and all(lab["versions"][v].get("sources") for v in done):
        pairs = zip(*(lab["versions"][v]["sources"] for v in done))
        extra["sources"] = table(
            ["Recordings from", "In v3's training?", "Fakes", "Real / fake", *(f"EER {v}" for v in done),
             *(f"Missed {v}" for v in done), *(f"False alarms {v}" for v in done)],
            [[p[0]["title"], "other speakers" if p[0]["trainedByV3"] else "**never**",
              "all" if p[0]["tool"] == "all" else "Chatterbox only", f"{p[0]['real']} / {p[0]['fake']}",
              *(percent(r[key]) for key in ("eer", "missedFakes", "falseAlarms") for r in p)] for p in pairs])
    if lab.get("gate"):
        extra["gate"] = table(["Check", "v2", "v3", "Passed?"], [
            [GATE[c["check"].split(":")[0]], percent(c["old"]), percent(c["new"]), "yes" if c["passed"] else "**no**"]
            for c in lab["gate"]["checks"]])
    return extra | {
        "indian": table(["Clips", *version, "Real / fake", "EER [95%]", "AUC", "Missed fakes", "False alarms",
                         "Unsure"], by_group),
        "indian-damage": table(["Sound", *version, "EER [95%]", "Missed fakes", "False alarms", "Unsure"], damaged),
        "attack": table(["Attack", *version, "Direction", "Clips", "Fooled [95%]", "Pushed to unsure", "Fooled after MP3",
                         "Fooled after Opus"], attacks)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--v2", type=Path, required=True)
    parser.add_argument("--v3", type=Path)
    args = parser.parse_args()
    lab = build({"v2": resolve_path(args.v2), "v3": resolve_path(args.v3) if args.v3 else None})
    write_json(lab, resolve_path(OUT))
    for name in DOCUMENTS:
        path = resolve_path(name)
        if path.exists():
            path.write_text(fill(path.read_text(), documents(lab)))
    print("Wrote", OUT, "and the tables in", ", ".join(DOCUMENTS))


if __name__ == "__main__":
    main()
