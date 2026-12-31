"""Turn the Indian-voices and attack results into web/data/lab.json, for two website sections.

  python -m scripts.build_lab_data --v2 results/main_wav2vec2_v2
  python -m scripts.build_lab_data --v2 results/main_wav2vec2_v2 --v3 results/main_wav2vec2_v3

It also fills the matching tables in README.md and the technical report. Each folder holds indian/indian.json and attack.json. Only totals are written: no clip names, no
speakers and no audio.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.indian import title_of
from scripts.build_site_data import CONDITIONS
from scripts.update_docs import fill
from utils.config import resolve_path
from utils.runtime import write_json

OUT = "web/data/lab.json"
DOCUMENTS = ("README.md", "docs/TECHNICAL_REPORT.md", "docs/DATASET_CARD_INDIAN.md")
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
    groups = versions["v2"]["indian"]["groups"]
    return {"groups": {g: TOOLS.get(g.partition(":")[2], title_of(g)) for g in groups},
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
    by_group, damaged, attacks = [], [], []
    for v in done:
        found = lab["versions"][v]
        name = [v] if len(done) > 1 else []
        for group, title in lab["groups"].items():
            if group == "language:en":
                continue  # the same clips as "Indian English"
            g = found["indian"]["groups"][group]
            by_group.append([title, *name, f"{g['real']} / {g['fake']}",
                             with_range(g["eer"], g["eerLow"], g["eerHigh"]), f"{g['auc']:.3f}",
                             percent(g["missedFakes"]), percent(g["falseAlarms"]), percent(g["unsure"])])
        for condition, g in found["indian"]["conditions"].items():
            title = CONDITIONS.get(condition, (condition,))[0]
            damaged.append([title, *name, with_range(g["eer"], g["eerLow"], g["eerHigh"]),
                            percent(g["missedFakes"]), percent(g["falseAlarms"]), percent(g["unsure"])])
        rows = {(r["method"], r["direction"], r["snr"], r["after"]): r for r in found["attack"]["rows"]}
        for method, snr in sorted({(m, s) for m, _, s, _ in rows if s is not None}, key=lambda k: (k[0] != "pgd", -k[1])):
            for direction, title in (("fakeToReal", "fake to real"), ("realToFake", "real to fake")):
                plain = rows[method, direction, snr, "none"]
                attacks.append([f"{'Standard' if method == 'pgd' else 'Stronger (EOT)'}, {snr} dB", *name, title, str(plain["clips"]),
                                with_range(plain["fooled"], plain["low"], plain["high"]), percent(plain["unsure"]),
                                *(percent(rows[method, direction, snr, c]["fooled"]) for c in ("mp3", "opus"))])
    version = ["Version"] if len(done) > 1 else []
    recordings = {(r["language"], r["source"], r["processing"]): with_range(r["false_alarm_rate"], r["low"], r["high"])
                  for r in lab["versions"]["v2"].get("recordings", [])}
    languages = list(dict.fromkeys(language for language, _, _ in recordings))
    extra = {"recordings": table(
        ["Real voices called fake by v2", "FLEURS, as recorded", "FLEURS, processed", "OpenSLR, as recorded",
         "OpenSLR, processed"],
        [[language, *(recordings[language, s, p] for s in ("FLEURS", "OpenSLR") for p in ("as recorded", "processed"))]
         for language in languages])} if recordings else {}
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
