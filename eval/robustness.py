"""Robustness: does the detector survive a real scam call?

Re-scores the same clips under each degradation listed in ``eval.robustness`` and
reports the change in EER against the clean audio.

Usage:  python -m eval.robustness --runs runs/baseline_lfcc runs/main_wav2vec2
"""

from __future__ import annotations

import argparse
import time

from eval.degradations import build_degradation
from eval.evaluate import add_common_args, evaluate_source, load_run
from eval.tables import eer_with_ci, pct, write_csv, write_markdown
from utils.config import resolve_path
from utils.runtime import get_logger, write_json

log = get_logger()

NOTES = ("Change = EER minus clean EER on the same clips, in percentage points. Missed fakes and "
         "false alarms use the threshold fixed on clean dev audio, so they show what a deployed "
         "detector would do on a degraded call without re-tuning. Unsure clips are close to that "
         "threshold; the other columns count them by the side they lean to.")


def run_robustness(run: str, overrides: list[str] | None = None,
                   deadline: float | None = None) -> tuple[list[dict], dict]:
    """Evaluate one run under every condition, saving results after each.

    With a ``deadline`` (``time.monotonic()`` seconds), a condition only starts if the slowest
    one so far would still fit. Clean audio is always scored.
    """
    model, cfg, calibration, device, run_dir = load_run(run, overrides)
    settings = cfg["eval"]["robustness"]
    rows, slowest = [], 0.0
    for name, steps in {"clean": None, **settings["conditions"]}.items():
        started = time.monotonic()
        if rows and deadline is not None and started + slowest > deadline:
            log.warning("Out of time: %d of %d conditions done, stopping before %s", len(rows),
                        1 + len(settings["conditions"]), name)
            break
        metrics = evaluate_source(model, cfg, settings["source"], calibration, device,
                                  transform=build_degradation(steps) if steps else None,
                                  scores_csv=run_dir / "eval" / f"robustness_{name}_scores.csv")
        slowest = max(slowest, time.monotonic() - started)
        clean_eer = rows[0]["eer"] if rows else metrics["eer"]
        rows.append({"model": run_dir.name, "condition": name,
                     "eer_change": metrics["eer"] - clean_eer,
                     **{k: metrics[k] for k in (
                         "eer", "eer_ci_low", "eer_ci_high", "auc", "balanced_accuracy",
                         "missed_fake_rate", "false_alarm_rate", "unsure_rate",
                         "n_real", "n_fake")}})
        log.info("%s | %-13s EER %6.2f%% (%+.2f pp)", run_dir.name, name,
                 100 * metrics["eer"], 100 * rows[-1]["eer_change"])
        write_json(rows, run_dir / "eval" / "robustness.json")
    return rows, cfg


def robustness_report(runs: list[str], overrides: list[str] | None = None,
                      max_hours: float | None = None) -> list[dict]:
    deadline = time.monotonic() + max_hours * 3600 if max_hours is not None else None
    rows, dummy = [], False
    for run in runs:
        run_rows, cfg = run_robustness(run, overrides, deadline)
        rows += run_rows
        dummy |= cfg["is_dummy"]
    out = resolve_path(cfg["output"]["results_dir"])
    write_csv(rows, out / "robustness.csv")
    write_markdown(
        "Robustness: does it survive a real scam call?",
        ["Model", "Condition", "EER % [95% CI]", "Change (pp)", "Missed fakes %",
         "False alarms %", "Unsure %"],
        [[r["model"], r["condition"], eer_with_ci(r),
          "-" if r["condition"] == "clean" else pct(r["eer_change"], signed=True),
          pct(r["missed_fake_rate"]), pct(r["false_alarm_rate"]), pct(r["unsure_rate"])] for r in rows],
        out / "robustness.md", NOTES, dummy)
    log.info("Wrote %s", out / "robustness.md")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--max-hours", type=float,
                        help="stop between conditions once this much time is used")
    add_common_args(parser)
    args = parser.parse_args()
    robustness_report(args.runs, args.overrides, args.max_hours)


if __name__ == "__main__":
    main()
