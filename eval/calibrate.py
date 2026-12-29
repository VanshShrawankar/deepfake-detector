"""Choose a new cutoff and unsure band for a trained run, without training again.

Scores the run's validation data and writes ``calibration.json`` into the run folder. From
then on the evaluations, the demo and the API use it. Delete the file to go back to the
calibration from training.

Usage:  python -m eval.calibrate --run runs/main_wav2vec2_v2 --method missed_fakes --target 0.02
        python -m eval.calibrate --run runs/main_wav2vec2_v2 --method eer
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from data.adapters import load_sources
from data.dataset import build_loader
from eval.evaluate import add_common_args, load_run, score_loader
from eval.held_out import check_held_out
from models.calibration import FILE_NAME, METHODS, Calibration, fit_calibration
from utils.runtime import get_logger, write_json

log = get_logger()


def calibrate(run: str | Path, overrides: list[str] | None = None, **options) -> Calibration:
    """``options`` are those of ``fit_calibration``; missing ones come from the run's config."""
    model, cfg, _, device, run_dir = load_run(run, overrides)
    items = load_sources(cfg, cfg["data"]["dev"])
    check_held_out(run_dir, cfg, items, parts=("train",))
    labels, scores, metadata = score_loader(
        model, build_loader(cfg, items, cfg["eval"]["batch_size"]), device)
    options = cfg.get("calibration", {}) | {k: v for k, v in options.items() if v is not None}
    result = fit_calibration(labels, scores, np.array([m["dataset"] for m in metadata]), **options)
    write_json(result.to_dict(), run_dir / FILE_NAME)
    log.info("Cutoff %.3f (%s): %.2f%% missed fakes, %.2f%% false alarms on validation data",
             result.threshold, result.method, 100 * result.val_missed_fakes,
             100 * result.val_false_alarms)
    log.info("Unsure from %.3f to %.3f: %.1f%% of validation clips | wrote %s", result.unsure_low,
             result.unsure_high, 100 * result.val_unsure, run_dir / FILE_NAME)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--target", type=float, help="highest missed-fake rate, e.g. 0.02")
    parser.add_argument("--unsure-share", type=float,
                        help="share of validation clips that get no verdict, e.g. 0.05")
    add_common_args(parser)
    args = parser.parse_args()
    calibrate(args.run, args.overrides, method=args.method, target=args.target,
              unsure_share=args.unsure_share)


if __name__ == "__main__":
    main()
