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
COLUMNS = (("eer", "EER"), ("missedFakes", "Missed fakes"), ("falseAlarms", "False alarms"))


def rate(found: dict | None, key: str, trained: bool) -> str:
    if found is None:
        return "not tested" if trained else "*training*"
    return "-" if found.get(key) is None else f"{100 * found[key]:.1f}%"


def results_table(results: dict, group: str) -> str:
    trained = results["versions"]["v2"]["status"] == "done"
    head = ["Test"] + [f"{title} {v}" for _, title in COLUMNS for v in ("v1", "v2")]
    lines = ["| " + " | ".join(head) + " |", "|---" + "|--:" * (len(head) - 1) + "|"]
    for test in results[group]:
        lines.append("| " + " | ".join([test["title"]] + [
            rate(test[v], key, trained) for key, _ in COLUMNS for v in ("v1", "v2")]) + " |")
    return "\n".join(lines)


def blocks(results: dict) -> dict[str, str]:
    """The text for each marker."""
    trained = results["versions"]["v2"]["status"] == "done"
    if trained:
        changes = []
        for test in results["tests"]:
            if test["v1"] and test["v2"]:
                a, b = (100 * test[v]["eer"] for v in ("v1", "v2"))
                word = "better" if b < a - 0.05 else "worse" if b > a + 0.05 else "unchanged"
                changes.append(f"- **{test['title']}:** EER {a:.1f}% to {b:.1f}% ({word}); version 2 is unsure "
                               f"about {rate(test['v2'], 'unsure', True)} of clips.")
        status = ("> **Status:** version 2 is trained and live. Both versions were tested on exactly the same "
                  "clips.")
        summary = "\n".join(changes)
    else:
        status = ("> **Status:** version 1 is live. Version 2 is training; its columns fill in when it is done.")
        summary = ("Version 1 is good on the benchmark it was built for and close to guessing on voices cloned "
                   "with 2026 tools. Version 2 is trained to close that gap.")
    return {"status": status, "summary": summary, "tests": results_table(results, "tests"),
            "robustness": results_table(results, "robustness")}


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
