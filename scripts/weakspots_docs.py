"""Fill the weak-spot and version 3.1 tables in the README, the technical report and the cards.

  python -m scripts.weakspots_docs --results results/weakspots

Reads web/data/results.json (v1 to v3), web/data/weakspots.json (scripts.build_weakspots_site) and the clip
list of the second Indian set. Only totals are written: no clip names and no audio.
"""

from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
from pathlib import Path

import numpy as np

from data.adapters import FAKE, REAL
from eval.indian import cluster_interval
from eval.metrics import compute_eer
from scripts.update_docs import fill
from utils.config import resolve_path

DOCUMENTS = ("README.md", "docs/TECHNICAL_REPORT.md", "MODEL_CARD.md", "cards/v2.md", "docs/DATASET_CARD_INDIAN.md")
VERSIONS = ("v1", "v2", "v3", "v3_1")
NAMES = {"v1": "v1", "v2": "v2 (live)", "v3": "v3", "v3_1": "v3.1"}


def pct(x, digits=1) -> str:
    return "n/a" if x is None else f"{100 * x:.{digits}f}%"


def with_range(x, low, high) -> str:
    if x is None:
        return "n/a"
    return pct(x) + (f" [{100 * low:.1f}, {100 * high:.1f}]" if low is not None and high is not None else "")


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def chatterbox_only(folder: Path) -> dict[str, tuple]:
    """EER on the 120 Chatterbox clips of my 2026 fakes against the 360 real ones, with speaker-level ranges."""
    out = {}
    for side, version in (("before", "v2"), ("after", "v3_1")):
        found = glob.glob(str(folder / "v3_1" / "before_after_scores" / side / "generated_fakes_test_*.csv"))
        if not found:
            continue
        rows = [r for r in csv.DictReader(open(found[0])) if r["label"] == "REAL" or r["attack"] == "chatterbox"]
        label = np.array([REAL if r["label"] == "REAL" else FAKE for r in rows])
        score = np.array([float(r["score"]) for r in rows])
        eer = compute_eer(score[label == REAL], score[label == FAKE])[0]
        low, high = cluster_interval(label, score, np.array([r["speaker"] for r in rows]), 1000, 42)
        out[version] = (eer, low, high)
    return out


def blocks(folder: Path) -> dict[str, str]:
    results = json.loads(resolve_path("web/data/results.json").read_text())
    weak = json.loads(resolve_path("web/data/weakspots.json").read_text())
    test = {t["id"]: t for t in results["tests"]}
    comp = {(r["test"], r["version"]): r for r in weak.get("comparison", [])}
    indian = {(r["group"], r["version"]): r for r in weak["indian"]}
    outside = {(r["benchmark"], r["part"], r["version"]): r for r in weak["outside"]}
    attack = {(r["version"], r["defended"], r["direction"], r["after"]): r for r in weak["attacks"]}
    chatter = chatterbox_only(folder)

    def main_row(title, tid, compare_key):
        cells = []
        for v in VERSIONS:
            r = test[tid].get(v) if v != "v3_1" else None
            if v == "v3_1" and (c := comp.get((compare_key, "v3_1"))):
                cells.append(with_range(c["eer"], c["eerLow"], c["eerHigh"]))
            elif r:
                cells.append(with_range(r["eer"], r.get("eerLow"), r.get("eerHigh")))
            else:
                cells.append("n/a")
        first = test[tid]["v2"]
        return [title, f"{first['real']:,} / {first['fake']:,}", *cells]

    def eer_of(row):
        return with_range(row.get("eer"), row.get("eerLow"), row.get("eerHigh")) if row else "n/a"

    rows = [main_row("ASVspoof 2019 LA eval", "asvspoof", "asvspoof2019_la_eval"),
            main_row("In-the-Wild, 16 held-out speakers", "in_the_wild", "in_the_wild_test"),
            main_row("My 2026 fakes (8 speakers)", "my_fakes", "generated_fakes_test")]
    tools = {v: test["my_fakes"][v]["tools"]["chatterbox"] for v in ("v1", "v2", "v3")}
    rows.append(["Chatterbox only, never trained on", "360 / 120",
                 *[with_range(tools[v]["eer"], tools[v]["eerLow"], tools[v]["eerHigh"]) for v in ("v1", "v2", "v3")],
                 with_range(*chatter["v3_1"]) if "v3_1" in chatter else "n/a"])
    g = indian[("Everything (rule a1)", "v2")]
    rows.append([f"Indian voices, both sets ({g['speakers']} speakers)", f"{g['real']:,} / {g['fake']:,}", "not tested",
                 *[eer_of(indian.get(("Everything (rule a1)", v))) for v in ("v2", "v3", "v3_1")]])
    g = indian[("Collection: fleurs", "v2")]
    rows.append(["FLEURS, never trained on (7 languages)", f"{g['real']:,} / {g['fake']:,}", "not tested",
                 *[eer_of(indian.get(("Collection: fleurs", v))) for v in ("v2", "v3", "v3_1")]])
    for bench, part, title in (("mlaad_tiny_en", "all", "MLAAD English (64 tools)"),
                               ("commercial_tts", "all", "Commercial voices (6 services)")):
        g = outside[(bench, part, "v2")]
        rows.append([title, f"{g['real']:,} / {g['fake']:,}", "not tested",
                     *[eer_of(outside.get((bench, part, v))) for v in ("v2", "v3", "v3_1")]])
    g = outside[("indian_lectures", "all", "v2")]
    rows.append(["Indian lecturers, real only: called fake", f"{g['real']:,} / 0", "not tested",
                 *[with_range(outside[("indian_lectures", "all", v)]["falseAlarms"],
                              outside[("indian_lectures", "all", v)]["falseAlarmsLow"],
                              outside[("indian_lectures", "all", v)]["falseAlarmsHigh"]) for v in ("v2", "v3", "v3_1")]])
    for direction, title in (("fakeToReal", "Adaptive attack: fake passes as real"),
                             ("realToFake", "Adaptive attack: real looks fake")):
        cells = []
        for v in ("v2", "v3", "v3_1"):
            a = attack.get((v, False, direction, "none"))
            cells.append("n/a" if not a else pct(a["mean"]) + (" (60-40 dB)" if len(a["levels"]) < 4 else ""))
        rows.append([title, "500 / 500 chosen", "not tested", *cells])
    final = table(["Test (EER unless said, 95% range)", "Real / fake", *[NAMES[v] for v in VERSIONS]], rows)
    final += ("\n\nEER is the error rate where missed fakes and false alarms are equal; lower is better, 50% is "
              "guessing. Ranges redraw whole speakers (FLEURS and MLAAD: see the notes below). Attack rows: share "
              "of correctly judged clips whose verdict flipped, averaged over 60, 50, 40 and 30 dB.")

    groups = [("Everything (rule a1)", "Both sets"), ("Indian English", "Indian English"),
              ("Indian languages", "Indian languages"), ("Fakes by voice conversion", "Voice-conversion fakes"),
              ("Fakes by text-to-speech", "Text-to-speech fakes"), ("Collection: fleurs", "FLEURS (held out)"),
              ("Collection: saa", "Speech Accent Archive"), ("Collection: l2arctic", "L2-ARCTIC (test only)"),
              ("Tool: chatterbox", "Chatterbox (never trained on)"), ("Tool: piper", "Piper (never trained on)"),
              ("Tool: xtts", "XTTS-v2"), ("Tool: mms", "MMS-TTS")]
    irows = []
    for key, title in groups:
        base = indian.get((key, "v2"))
        if not base:
            continue
        cells = []
        for v in ("v2", "v3", "v3_1"):
            r = indian.get((key, v))
            cells.append(f"{eer_of(r)}; {pct(r.get('missedFakes'))} / {pct(r.get('falseAlarms'))}" if r else "n/a")
        irows.append([title, str(base["speakers"]), f"{base['real']:,} / {base['fake']:,}", *cells])
    indian_md = table(["Indian test clips", "Speakers", "Real / fake", "v2: EER; missed / false alarms",
                       "v3", "v3.1"], irows)
    indian_md += ("\n\nA tool's row compares its fakes with every real clip. FLEURS names no speakers: its 7 "
                  "'speakers' are languages, and its ranges treat each clip alone, so they are too narrow.")

    orows = []
    for bench, part, title in (("mlaad_tiny_en", "all", "MLAAD English, all 64 tools"),
                               ("mlaad_tiny_en", "tools no version trained on", "MLAAD English, tools no version trained on"),
                               ("mlaad_tiny_de", "all", "MLAAD German"),
                               ("commercial_tts", "all", "Commercial voices")):
        base = outside[(bench, part, "v2")]
        cells = [f"{eer_of(outside.get((bench, part, v)))}; {pct(outside[(bench, part, v)].get('missedFakes'))} / "
                 f"{pct(outside[(bench, part, v)].get('falseAlarms'))}" for v in ("v2", "v3", "v3_1")]
        orows.append([title, f"{base['real']:,} / {base['fake']:,}", *cells])
    outside_md = table(["Outside benchmark", "Real / fake", "v2: EER; missed / false alarms", "v3", "v3.1"], orows)
    outside_md += ("\n\nMLAAD's real clips come from few audiobook readers (M-AILABS), so its ranges are wide. "
                   "None of these clips was used for training or for a cutoff.")

    arows = []
    for after, title in (("none", "As the attacker made it"), ("mp3", "After MP3"), ("opus", "After Opus (voice note)"),
                         ("gsm", "After GSM (2G call)"), ("g711_alaw", "After G.711 (landline)")):
        cells = []
        for direction in ("fakeToReal", "realToFake"):
            for v in ("v2", "v3", "v3_1"):
                a = attack.get((v, False, direction, after))
                cells.append(pct(a["mean"]) if a else "n/a")
        arows.append([title, *cells])
    d = [attack.get(("v2", True, x, "none")) for x in ("fakeToReal", "realToFake")]
    if all(d):
        arows.append([f"Through the input defence (v2, {d[0]['clips']} + {d[1]['clips']} clips)", pct(d[0]["mean"]),
                      "", "", pct(d[1]["mean"]), "", ""])
    counts = ", ".join(f"{NAMES[v]} {attack[(v, False, 'fakeToReal', 'none')]['clips']} fakes and "
                       f"{attack[(v, False, 'realToFake', 'none')]['clips']} real" for v in ("v2", "v3", "v3_1"))
    attack_md = table(["Attacked clip arrives", "Fake to real: v2", "v3", "v3.1", "Real to fake: v2", "v3", "v3.1"], arows)
    attack_md += (f"\n\nOut of 500 fake and 500 real clips, counting those each version judged right first ({counts}). "
                  "Averaged over 60, 50, 40 and 30 dB; v3 over 60, 50 and 40 dB only, as its 30 dB run ran out of "
                  "time. The attack uses a faster schedule (one transform per step, with momentum), which was slightly "
                  "weaker than the full attack in a check on 24 clips.")

    drows = []
    for r in weak["defence"]:
        if r["version"] == "v2":
            drows.append([r["test"].replace("_", " "), f"{r['plain']['real']} / {r['plain']['fake']}",
                          pct(r["plain"]["eer"]), pct(r["defended"]["eer"]), pct(r["plain"]["falseAlarms"]),
                          pct(r["defended"]["falseAlarms"])])
    defence_md = table(["v2 on clean audio", "Real / fake", "EER plain", "EER defended", "False alarms plain",
                        "defended"], drows)

    gate = weak.get("gate")
    gate_md = ""
    if gate:
        gate_md = table(["Check (RELEASE_RULE_V3_1.md)", "v2", "v3.1", "Result"],
                        [[f"{c['check']} {c['name']}", pct(c["old"], 2), pct(c["new"], 2),
                          "passed" if c["passed"] else "**failed**"] for c in gate["checks"]])
        gate_md += ("\n\n" + ("Version 3.1 passes and replaces version 2." if gate["passed"] else
                              "Version 3.1 fails two of eight checks, so version 2 stays live. The rule was fixed "
                              "before v3.1 was trained and was not changed."))

    meta = list(csv.DictReader(open(resolve_path("build/kaggle/output/job-pipeline/indian_more/meta.csv"))))
    split = {r["speaker"]: r["split"] for r in csv.DictReader(open(resolve_path("splits/indian_more.csv")))}
    c = collections.Counter((m["collection"], split[m["speaker"]], m["label"]) for m in meta)
    speakers = collections.defaultdict(set)
    for m in meta:
        speakers[(m["collection"], split[m["speaker"]])].add(m["speaker"])
    names = {"saa": "Speech Accent Archive (Indian English)", "l2arctic": "L2-ARCTIC (Indian English)",
             "fleurs": "FLEURS (6 languages)", "openslr": "OpenSLR speakers of the first set", "stock": "MMS stock voices"}
    crows = []
    for coll in ("saa", "l2arctic", "fleurs", "openslr", "stock"):
        for sp in ("train", "val", "test"):
            real, fake = c[(coll, sp, "bona-fide")], c[(coll, sp, "spoof")]
            if real or fake:
                n = len(speakers[(coll, sp)])
                crows.append([names[coll], sp, "languages: " + str(n) if coll == "fleurs" else str(n), str(real), str(fake)])
    tools = collections.Counter((m["generator"], split[m["speaker"]]) for m in meta if m["label"] != "bona-fide")
    trows = [[t, *[str(tools[(t, sp)]) for sp in ("train", "val", "test")]]
             for t in ("knnvc", "openvoice", "xtts", "mms", "chatterbox", "piper")]
    more_md = (table(["Collection", "Split", "Speakers", "Real", "Fake"], crows) + "\n\n"
               + table(["Tool", "Train", "Val", "Test"], trows)
               + f"\n\n{len(meta):,} clips from {len(set(m['speaker'] for m in meta))} speakers or voices. "
                 "Chatterbox and Piper fakes, FLEURS and L2-ARCTIC are test only.")
    return {"final-table": final, "weak-indian": indian_md, "weak-outside": outside_md, "weak-attack": attack_md,
            "weak-defence": defence_md, "v31-gate": gate_md, "indian-more": more_md}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=Path("results/weakspots"))
    args = parser.parse_args()
    values = blocks(resolve_path(args.results))
    for name in DOCUMENTS:
        path = resolve_path(name)
        if path.exists():
            path.write_text(fill(path.read_text(), values))
    print("Filled", ", ".join(values))


if __name__ == "__main__":
    main()
