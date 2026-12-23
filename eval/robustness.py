"""Robustness: does the detector survive a real scam call?

Re-scores the same clips under each degradation listed in ``eval.robustness`` and
reports the change in EER against the clean audio.

Usage:  python -m eval.robustness --runs runs/baseline_lfcc runs/main_wav2vec2
"""

from __future__ import annotations

import argparse

from eval.degradations import build_degradation
from eval.evaluate import add_common_args, evaluate_source, load_run
from eval.tables import eer_with_ci, pct, write_csv, write_markdown
from utils.config import resolve_path
from utils.runtime import get_logger, write_json

log = get_logger()

NOTES = ("Change = EER minus clean EER on the same clips, in percentage points. Missed fakes and "
         "false alarms use the threshold fixed on clean dev audio, so they show what a deployed "
         "detector would do on a degraded call without re-tuning.")


def run_robustness(run: str, overrides: list[str] | None = None) -> tuple[list[dict], dict]:
    model, cfg, threshold, device, run_dir = load_run(run, overrides)
    settings = cfg["eval"]["robustness"]
    rows = []
    for name, steps in {"clean": None, **settings["conditions"]}.items():
        metrics = evaluate_source(model, cfg, settings["source"], threshold, device,
                                  transform=build_degradation(steps) if steps else None)
        clean_eer = rows[0]["eer"] if rows else metrics["eer"]
        rows.append({"model": run_dir.name, "condition": name,
                     "eer_change": metrics["eer"] - clean_eer,
                     **{k: metrics[k] for k in (
                         "eer", "eer_ci_low", "eer_ci_high", "auc", "balanced_accuracy",
                         "missed_fake_rate", "false_alarm_rate", "n_real", "n_fake")}})
        log.info("%s | %-13s EER %6.2f%% (%+.2f pp)", run_dir.name, name,
                 100 * metrics["eer"], 100 * rows[-1]["eer_change"])
    write_json(rows, run_dir / "eval" / "robustness.json")
    return rows, cfg


def robustness_report(runs: list[str], overrides: list[str] | None = None) -> list[dict]:
    rows, dummy = [], False
    for run in runs:
        run_rows, cfg = run_robustness(run, overrides)
        rows += run_rows
        dummy |= cfg["is_dummy"]
    out = resolve_path(cfg["output"]["results_dir"])
    write_csv(rows, out / "robustness.csv")
    write_markdown(
        "Robustness: does it survive a real scam call?",
        ["Model", "Condition", "EER % [95% CI]", "Change (pp)", "Missed fakes %",
         "False alarms %"],
        [[r["model"], r["condition"], eer_with_ci(r),
          "-" if r["condition"] == "clean" else pct(r["eer_change"], signed=True),
          pct(r["missed_fake_rate"]), pct(r["false_alarm_rate"])] for r in rows],
        out / "robustness.md", NOTES, dummy)
    log.info("Wrote %s", out / "robustness.md")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="+", required=True)
    add_common_args(parser)
    args = parser.parse_args()
    robustness_report(args.runs, args.overrides)


if __name__ == "__main__":
    main()
