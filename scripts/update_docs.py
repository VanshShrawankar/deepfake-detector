"""Write the newest results into the documents, between their marker comments.

Reads web/data/results.json (scripts/build_site_data.py), so the website, README.md and
docs/REPORT.md always show the same numbers. MODEL_CARD.md is the card of the published model.

Usage:  python -m scripts.update_docs
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from scripts.build_site_data import RESULTS
from scripts.publish_model import model_card
from utils.config import REPO_ROOT

DOCUMENTS = ("README.md", "docs/REPORT.md")
TOOLS = {"chatterbox": "Chatterbox (**never trained on**)", "f5": "F5-TTS", "qwen3": "Qwen3-TTS"}
COLUMNS = (("eer", "EER"), ("missedFakes", "Missed fakes"), ("falseAlarms", "False alarms"))


def rate(found: dict | None, key: str, trained: bool) -> str:
    if found is None:
        return "not tested" if trained else "*training*"
    return "-" if found.get(key) is None else f"{100 * found[key]:.1f}%"


def has_v3(results: dict) -> bool:
    return results["versions"].get("v3", {}).get("status") == "done"


def results_table(results: dict, group: str) -> str:
    """Versions 1 and 2 side by side. Used by the model card, which is about version 2."""
    trained = results["versions"]["v2"]["status"] == "done"
    head = ["Test"] + [f"{title} {v}" for _, title in COLUMNS for v in ("v1", "v2")]
    if trained:
        head.append("Unsure v2")
    lines = ["| " + " | ".join(head) + " |", "|---" + "|--:" * (len(head) - 1) + "|"]
    for test in results[group]:
        lines.append("| " + " | ".join([test["title"]] + [
            rate(test[v], key, trained) for key, _ in COLUMNS for v in ("v1", "v2")]
            + ([rate(test["v2"], "unsure", True)] if trained else [])) + " |")
    return "\n".join(lines)


def three_versions(results: dict, group: str) -> str:
    """One column per measure with v1 / v2 / v3 in it, so the table still fits on a page."""
    lines = ["| Test | EER: v1 / v2 / v3 | Missed fakes: v1 / v2 / v3 | False alarms: v1 / v2 / v3 | Unsure: v2 / v3 |",
             "|---|--:|--:|--:|--:|"]
    for test in results[group]:
        cells = [" / ".join(rate(test.get(v), key, True) for v in versions)
                 for key, versions in [(k, ("v1", "v2", "v3")) for k, _ in COLUMNS] + [("unsure", ("v2", "v3"))]]
        lines.append("| " + " | ".join([test["title"], *cells]) + " |")
    return "\n".join(lines)


def three_versions_tools(results: dict) -> str:
    test = next(t for t in results["tests"] if t["id"] == "my_fakes")
    lines = ["| Cloning tool | Clones | EER: v1 / v2 / v3 | Missed: v1 / v2 / v3 | Unsure: v2 / v3 |",
             "|---|--:|--:|--:|--:|"]
    for key, new in test["v2"]["tools"].items():
        found = [test[v]["tools"][key] for v in ("v1", "v2", "v3")]
        join = lambda k, rows: " / ".join(rate(r, k, True) for r in rows)  # noqa: E731
        lines.append(f"| {TOOLS.get(key, key)} | {new['clips']} | {join('eer', found)} | "
                     f"{join('missedFakes', found)} | {join('unsure', found[1:])} |")
    return "\n".join(lines)


def tools_table(results: dict) -> str:
    """How well each voice-cloning model's fakes are told from the same real clips."""
    test = next((t for t in results["tests"] if t["id"] == "my_fakes"), None)
    if not (test and test["v1"] and test["v2"]):
        return "Filled in when version 2 has been tested."
    old, new = test["v1"].get("tools", {}), test["v2"].get("tools", {})
    lines = ["| Cloning tool | Clones | EER v1 | EER v2 [95% interval] | Missed v1 | Missed v2 | Unsure v2 |",
             "|---|--:|--:|--:|--:|--:|--:|"]
    for key in new:
        a, b = old[key], new[key]
        lines.append(f"| {TOOLS.get(key, key)} | {b['clips']} | {rate(a, 'eer', True)} | "
                     f"{rate(b, 'eer', True)} [{100 * b['eerLow']:.1f}, {100 * b['eerHigh']:.1f}] | "
                     f"{rate(a, 'missedFakes', True)} | {rate(b, 'missedFakes', True)} | "
                     f"{rate(b, 'unsure', True)} |")
    return "\n".join(lines)


def caveats(results: dict) -> str:
    """What to keep in mind when reading version 2's numbers."""
    tests = {t["id"]: t for group in ("tests", "robustness") for t in results[group] if t["v1"] and t["v2"]}
    if not tests:
        return "Filled in when version 2 has been tested."

    def change(key):
        a, b = (100 * tests[key][v]["eer"] for v in ("v1", "v2"))
        return f"{a:.1f}% to {b:.1f}%"

    lines = []
    if "in_the_wild" in tests:
        lines += ["- **In-the-Wild is no longer a new source for version 2.** It trained on 33 other speakers from the "
                  "same collection. The test speakers were held out, but the recordings come from the same "
                  "source, so expect worse results on audio from somewhere else. Version 1 never saw any of it.",
                  "- **The In-the-Wild test has only 16 speakers.** The 95% intervals cover the luck of which clips "
                  "were tested, not which speakers."]
    if "my_fakes" in tests:
        lines.append("- **My 2026 fakes were all made the same way,** in training and in the test. Only the speakers "
                     "are new, and for Chatterbox also the cloning tool.")
    worse = [k for k in ("resample_8k", "g711_alaw_8k") if k in tests
             and tests[k]["v2"]["eer"] > tests[k]["v1"]["eer"]]
    if worse:
        names = {"resample_8k": "with plain 8 kHz sound", "g711_alaw_8k": "after a landline call (G.711)"}
        lines.append("- **About one point worse on clean phone sound.** The EER went from " + ", and from ".join(
            f"{change(k)} {names[k]}" for k in worse) + ".")
    if "noise_0db" in tests:
        lines.append(f"- **Noise as loud as the voice (0 dB) is still hard.** EER {change('noise_0db')}, and "
                     f"version 2 is unsure about {rate(tests['noise_0db']['v2'], 'unsure', True)} of those clips.")
    main = [t["v2"]["missedFakes"] for t in results["tests"] if t["v2"]]
    if min(main) > 0.03:
        lines.append(f"- **The 2% goal for missed fakes was not met on the tests.** The cutoff misses under 2% on "
                     f"validation clips, but {100 * min(main):.0f} to {100 * max(main):.0f}% on the three test "
                     "sets. I did not move it afterwards, because that would be tuning on test data.")
    return "\n".join(lines)


def blocks(results: dict) -> dict[str, str]:
    """The text for each marker."""
    trained = results["versions"]["v2"]["status"] == "done"
    if trained:
        changes = []
        for test in results["tests"]:
            if test["v1"] and test["v2"]:
                a, b = (100 * test[v]["eer"] for v in ("v1", "v2"))
                low, high = test["v2"].get("eerChange") or ((-1, -1) if b < a else (1, 1))
                word = ("too small a change to rule out luck" if low <= 0 <= high
                        else "better" if b < a else "worse")
                changes.append(f"- **{test['title']}:** EER {a:.1f}% to {b:.1f}% ({word}); version 2 is unsure "
                               f"about {rate(test['v2'], 'unsure', True)} of clips.")
        status = ("> **Status:** version 2 is trained and live. Both versions were tested on exactly the same "
                  "clips.")
        summary = "\n".join(changes)
    else:
        status = ("> **Status:** version 1 is live. Version 2 is training; its columns fill in when it is done.")
        summary = ("Version 1 is good on the benchmark it was built for and close to guessing on voices cloned "
                   "with 2026 tools. Version 2 is trained to close that gap.")
    if has_v3(results):
        status = ("> **Status:** version 2 is live. Version 3 is trained and tested, but it failed one check of the "
                  "release rule, so it stays an experiment. All versions were tested on exactly the same clips.")
        return {"status": status, "summary": summary, "tests": three_versions(results, "tests"),
                "robustness": three_versions(results, "robustness"), "tools": three_versions_tools(results),
                "caveats": caveats(results)}
    return {"status": status, "summary": summary, "tests": results_table(results, "tests"),
            "robustness": results_table(results, "robustness"), "tools": tools_table(results),
            "caveats": caveats(results)}


def fill(text: str, values: dict[str, str]) -> str:
    for name, value in values.items():
        pattern = re.compile(rf"(<!-- {name}:start[^\n]*-->\n).*?(<!-- {name}:end -->)", re.S)
        text = pattern.sub(lambda m, v=value: f"{m[1]}{v}\n{m[2]}", text)
    return text


def update_docs(root: Path = REPO_ROOT) -> None:
    values = blocks(json.loads((root / RESULTS).read_text()))
    for name in DOCUMENTS:
        path = root / name
        if path.exists():
            path.write_text(fill(path.read_text(), values))
    version = json.loads((root / "web/lib/model.json").read_text())["version"]
    export = root / "build/web_model" / version
    if (export / "check.json").exists():  # only on the computer that made the export
        (root / "MODEL_CARD.md").write_text(
            model_card((root / "cards" / f"{version}.md").read_text(), export))


if __name__ == "__main__":
    update_docs()
    print("Updated", ", ".join(DOCUMENTS), "and MODEL_CARD.md")
