"""Cross-dataset generalisation: trained on ASVspoof, tested on unseen corpora.

The generalisation gap is (cross-dataset EER - in-domain EER). The decision
threshold stays the one chosen on ASVspoof dev, because a deployed detector cannot
re-tune itself for each new source of audio.

Usage:  python -m eval.cross_dataset --runs runs/baseline_lfcc runs/main_wav2vec2
"""

from __future__ import annotations

import argparse

from data.adapters import DatasetNotFoundError
from eval.evaluate import add_common_args, evaluate_source, load_run
from eval.tables import eer_with_ci, num, pct, write_csv, write_markdown
from utils.config import resolve_path
from utils.runtime import get_logger, write_json

log = get_logger()

NOTES = ("EER with 95% bootstrap CI. Gap = EER minus in-domain EER, in percentage points; "
         "larger means worse generalisation. Missed fakes, false alarms and balanced accuracy "
         "use the threshold fixed on the training corpus's dev set.")


def run_cross_dataset(run: str, overrides: list[str] | None = None) -> tuple[list[dict], dict]:
    """Evaluate one run in-domain and on every available cross-dataset source."""
    model, cfg, threshold, device, run_dir = load_run(run, overrides)
    trained_on = cfg["data"]["train"]["dataset"]
    rows, in_domain_eer = [], None
    for source in [cfg["eval"]["in_domain"], *cfg["eval"]["cross_dataset"]]:
        name = source["dataset"]
        in_domain = in_domain_eer is None
        try:
            metrics = evaluate_source(model, cfg, source, threshold, device,
                                      scores_csv=run_dir / "eval" / f"cross_{name}_scores.csv")
        except DatasetNotFoundError as err:
            if in_domain:
                raise  # without a reference there is no gap to report
            log.warning("Skipping %s", err)
            continue
        if in_domain:
            in_domain_eer = metrics["eer"]
        rows.append({
            "model": run_dir.name, "trained_on": trained_on, "tested_on": name,
            "in_domain": in_domain, "generalization_gap": metrics["eer"] - in_domain_eer,
            **{k: metrics[k] for k in (
                "eer", "eer_ci_low", "eer_ci_high", "auc", "balanced_accuracy",
                "missed_fake_rate", "false_alarm_rate", "n_real", "n_fake")}})
        log.info("%s on %s: EER %.2f%% (gap %+.2f pp)", run_dir.name, name,
                 100 * metrics["eer"], 100 * rows[-1]["generalization_gap"])
    write_json(rows, run_dir / "eval" / "cross_dataset.json")
    return rows, cfg


def cross_dataset_report(runs: list[str], overrides: list[str] | None = None) -> list[dict]:
    rows, dummy = [], False
    for run in runs:
        run_rows, cfg = run_cross_dataset(run, overrides)
        rows += run_rows
        dummy |= cfg["is_dummy"]
    out = resolve_path(cfg["output"]["results_dir"])
    write_csv(rows, out / "cross_dataset.csv")
    write_markdown(
        "Cross-dataset generalisation",
        ["Model", "Tested on", "EER % [95% CI]", "Gap (pp)", "AUC", "Balanced acc. %",
         "Missed fakes %", "False alarms %"],
        [[r["model"], r["tested_on"] + (" (in-domain)" if r["in_domain"] else ""),
          eer_with_ci(r), "-" if r["in_domain"] else pct(r["generalization_gap"], signed=True),
          num(r["auc"]), pct(r["balanced_accuracy"]), pct(r["missed_fake_rate"]),
          pct(r["false_alarm_rate"])] for r in rows],
        out / "cross_dataset.md", NOTES, dummy)
    log.info("Wrote %s", out / "cross_dataset.md")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="+", required=True)
    add_common_args(parser)
    args = parser.parse_args()
    cross_dataset_report(args.runs, args.overrides)


if __name__ == "__main__":
    main()
