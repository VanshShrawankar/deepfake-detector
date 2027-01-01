"""What the input defence costs on clean audio: each test set with and without it.

Both use a cutoff from validation clips only: the model's own, and for the defence one chosen again the same
way. Fewer clips than the full tests (``--per-class`` real and fake per test set), because the defence judges
every clip several times.

Usage:  python -m eval.defence --run runs/main_wav2vec2_v2 --passes 8 --per-class 500
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from data.adapters import DatasetNotFoundError, load_sources
from data.dataset import build_loader
from eval.attack import subsample
from eval.evaluate import add_common_args
from eval.held_out import check_held_out
from eval.metrics import compute_metrics
from eval.tables import eer_with_ci, pct, write_markdown
from models.calibration import fit_calibration
from models.defence import Defended
from models.detector import load_checkpoint, logits_to_score
from utils.config import apply_overrides, resolve_path
from utils.runtime import get_device, get_logger, set_seed, write_json

log = get_logger()
EXTRA = [{"dataset": "indian_voices", "split": "test", "optional": True}]


def measure(run: str | Path, passes: int = 8, per_class: int = 500, overrides=None, out: Path | None = None) -> dict:
    run = resolve_path(run)
    model, cfg, own = load_checkpoint(run / "best.pt")
    cfg = apply_overrides(cfg, overrides)
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    model.to(device).requires_grad_(False)
    size, rate = cfg["eval"]["batch_size"], cfg["data"]["sample_rate"]
    judges = {"plain": model, "defended": Defended(model, passes, rate, seed=cfg["seed"]).eval()}
    out = out or resolve_path(cfg["output"]["results_dir"]) / run.name

    @torch.no_grad()
    def score(items):
        waves = torch.cat([w for w, _, _ in build_loader(cfg, items, size)])
        return {name: np.concatenate([logits_to_score(judge(waves[i:i + size].to(device))).cpu().numpy()
                                      for i in range(0, len(waves), size)]) for name, judge in judges.items()}

    dev = subsample(load_sources(cfg, cfg["data"]["dev"]), 300, cfg["seed"])
    check_held_out(run, cfg, dev, parts=("train",))
    dev_scores = score(dev)
    calibrations = {"plain": own, "defended": fit_calibration(
        np.array([u.label for u in dev]), dev_scores["defended"], np.array([u.metadata["dataset"] for u in dev]),
        **cfg.get("calibration", {}))}
    result = {"run": run.name, "passes": passes, "per_class": per_class,
              "calibration": {k: c.to_dict() for k, c in calibrations.items()}, "tests": []}
    tests = cfg["eval"].get("comparison") or [cfg["eval"]["in_domain"]]
    sources = [s for s in [*tests, *EXTRA] if s["dataset"] in cfg["data"]["datasets"]]
    for source in sources:
        try:
            items = subsample(load_sources(cfg, source), per_class, cfg["seed"])
        except DatasetNotFoundError:
            log.warning("Skipped, not on disk: %s", source["dataset"])
            continue
        if not items:
            continue
        check_held_out(run, cfg, items)
        labels, scores = np.array([u.label for u in items]), score(items)
        row = {"test": f"{source['dataset']}_{source['split']}"}
        for name, cal in calibrations.items():
            m = compute_metrics(labels, scores[name], cal.threshold, bootstrap=cfg["eval"]["bootstrap"],
                                seed=cfg["seed"], unsure=(cal.unsure_low, cal.unsure_high))
            row[name] = {k: m[k] for k in ("n_real", "n_fake", "eer", "eer_ci_low", "eer_ci_high",
                                           "missed_fake_rate", "false_alarm_rate", "unsure_rate")}
        result["tests"].append(row)
        log.info("%s: EER %.2f%% plain, %.2f%% defended", row["test"], 100 * row["plain"]["eer"],
                 100 * row["defended"]["eer"])
        write_json(result, out / "defence.json")
    write_json(result, out / "defence.json")
    write_markdown(
        f"Input defence on clean audio: {run.name}",
        ["Test", "Real / fake", "EER plain", "EER defended", "Missed fakes plain", "defended",
         "False alarms plain", "defended", "Unsure defended"],
        [[r["test"], f"{r['plain']['n_real']} / {r['plain']['n_fake']}", eer_with_ci(r["plain"]),
          eer_with_ci(r["defended"]), pct(r["plain"]["missed_fake_rate"]), pct(r["defended"]["missed_fake_rate"]),
          pct(r["plain"]["false_alarm_rate"]), pct(r["defended"]["false_alarm_rate"]),
          pct(r["defended"]["unsure_rate"])] for r in result["tests"]],
        out / "defence.md",
        f"The defence averages {passes} random copies of each clip (models/defence.py). Its cutoff and unsure band "
        "were chosen again on validation clips, the same way as the model's own. Intervals are clip-level 95% "
        "bootstrap intervals.", bool(cfg["is_dummy"]))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True)
    parser.add_argument("--passes", type=int, default=8)
    parser.add_argument("--per-class", type=int, default=500)
    parser.add_argument("--out", type=Path)
    add_common_args(parser)
    args = parser.parse_args()
    measure(args.run, args.passes, args.per_class, args.overrides, args.out)


if __name__ == "__main__":
    main()
