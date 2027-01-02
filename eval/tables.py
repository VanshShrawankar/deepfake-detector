"""Write result rows as CSV (raw fractions) and markdown (percentages)."""

from __future__ import annotations

import csv
import math
from pathlib import Path

DUMMY_WARNING = ("> **DUMMY DATA.** Synthetic noise clips from a smoke run. "
                 "These numbers say nothing about deepfake detection.\n\n")


def pct(value: float | None, signed: bool = False) -> str:
    if value is None or not math.isfinite(value):
        return "n/a"
    return f"{100 * value:+.2f}" if signed else f"{100 * value:.2f}"


def num(value: float | None) -> str:
    return "n/a" if value is None or not math.isfinite(value) else f"{value:.4f}"


def eer_with_ci(row: dict) -> str:
    low, high = row.get("eer_ci_low"), row.get("eer_ci_high")
    ci = "" if pct(low) == "n/a" else f" [{pct(low)}, {pct(high)}]"
    return pct(row["eer"]) + ci


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        fields = list(dict.fromkeys(k for row in rows for k in row))  # every column, in first-seen order
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(title: str, header: list[str], rows: list[list[str]], path: Path,
                   notes: str = "", dummy: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    path.write_text(f"# {title}\n\n" + (DUMMY_WARNING if dummy else "")
                    + "\n".join(lines) + "\n" + (f"\n{notes}\n" if notes else ""))
