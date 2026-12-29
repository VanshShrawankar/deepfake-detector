"""Evaluate several runs in-domain and write the model comparison table.

Usage:  python -m eval.results_table --runs runs/baseline_lfcc runs/main_wav2vec2
"""

from __future__ import annotations

import argparse
import json

from eval.evaluate import add_common_args, evaluate_in_domain
from eval.tables import eer_with_ci, num, pct, write_csv, write_markdown
from utils.config import apply_overrides, load_config, resolve_path
from utils.runtime import get_logger

log = get_logger()

NOTES = ("FAKE is the positive class. EER, AUC and min t-DCF are threshold-free; accuracy, "
         "precision and recall use the threshold chosen on the dev set. The confusion matrix is "
         "real→real / real→fake / fake→real / fake→fake.")


def results_table(runs: list[str], overrides: list[str] | None = None) -> list[dict]:
    rows, dummy = [], False
    for run in runs:
        run_dir = resolve_path(run)
        metrics = evaluate_in_domain(run_dir, overrides)
        cfg = apply_overrides(load_config(run_dir / "config.yaml"), overrides)
        dummy |= cfg["is_dummy"]
        rows.append({
            "model": run_dir.name, "tested_on": cfg["eval"]["in_domain"]["dataset"],
            **{k: metrics[k] for k in (
                "eer", "eer_ci_low", "eer_ci_high", "min_tdcf", "auc", "accuracy",
                "balanced_accuracy", "precision", "recall", "f1", "unsure_rate", "n_real", "n_fake")},
            "confusion_matrix": json.dumps(metrics["confusion_matrix"])})
    out = resolve_path(cfg["output"]["results_dir"])
    write_csv(rows, out / "comparison.csv")
    write_markdown(
        "Model comparison (in-domain)",
        ["Model", "EER % [95% CI]", "min t-DCF", "AUC", "Accuracy %", "Precision %", "Recall %",
         "Confusion matrix"],
        [[r["model"], eer_with_ci(r), num(r["min_tdcf"]), num(r["auc"]), pct(r["accuracy"]),
          pct(r["precision"]), pct(r["recall"]),
          " / ".join(str(v) for v in json.loads(r["confusion_matrix"]).values())] for r in rows],
        out / "comparison.md", NOTES, dummy)
    log.info("Wrote %s", out / "comparison.md")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="+", required=True)
    add_common_args(parser)
    args = parser.parse_args()
    results_table(args.runs, args.overrides)


if __name__ == "__main__":
    main()
