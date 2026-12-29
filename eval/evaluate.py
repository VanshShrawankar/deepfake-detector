"""Score a trained run on one dataset; also the shared engine for the other harnesses.

Usage:  python -m eval.evaluate --run runs/main_wav2vec2
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn

from data.adapters import FAKE, LABEL_NAMES, REAL, build_adapter, load_utterances
from data.dataset import Transform, build_loader
from eval.metrics import compute_eer, compute_metrics
from models.calibration import Calibration
from models.detector import load_checkpoint, logits_to_score
from utils.config import apply_overrides, resolve_path
from utils.runtime import get_device, get_logger, log_progress, set_seed, write_json

log = get_logger()


@torch.no_grad()
def score_loader(model: nn.Module, loader, device) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Return (labels, scores, metadata) for every clip in the loader."""
    model.eval()
    labels, scores, metadata = [], [], []
    for waves, batch_labels, batch_metadata in log_progress(loader, "scoring"):
        scores.append(logits_to_score(model(waves.to(device))).float().cpu().numpy())
        labels.append(batch_labels.numpy())
        metadata += batch_metadata
    return np.concatenate(labels), np.concatenate(scores), metadata


def per_attack_eer(labels, scores, metadata) -> dict[str, float]:
    """EER of each attack/vocoder against all real clips: shows which fakes get through."""
    attacks = np.array([m["attack"] for m in metadata])
    real = scores[labels == REAL]
    return {str(a): compute_eer(real, scores[(labels == FAKE) & (attacks == a)])[0]
            for a in np.unique(attacks[labels == FAKE])}


def evaluate_source(model: nn.Module, cfg: dict, source: dict, calibration: Calibration, device,
                    transform: Transform | None = None,
                    scores_csv: Path | None = None) -> dict:
    """Evaluate on a config entry ``{dataset, split, max_items}``, optionally degraded."""
    loader = build_loader(cfg, load_utterances(cfg, source), cfg["eval"]["batch_size"],
                          transform=transform)
    labels, scores, metadata = score_loader(model, loader, device)

    # t-DCF is only defined for the full ASVspoof trial list, not for subsets of it
    # or for degraded audio, which the official ASV scores do not cover.
    asv_path = None
    if transform is None and not source.get("max_items"):
        adapter = build_adapter(cfg["data"], source["dataset"])
        if hasattr(adapter, "asv_scores_path"):
            asv_path = adapter.asv_scores_path(source["split"])

    metrics = compute_metrics(labels, scores, calibration.threshold, asv_path,
                              cfg["eval"]["bootstrap"], cfg["seed"],
                              (calibration.unsure_low, calibration.unsure_high))
    metrics["per_attack_eer"] = per_attack_eer(labels, scores, metadata)
    if scores_csv is not None:
        scores_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(scores_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["utt_id", "attack", "label", "score"])
            writer.writerows([m["utt_id"], m["attack"], LABEL_NAMES[int(y)], f"{s:.6f}"]
                             for m, y, s in zip(metadata, labels, scores))
    return metrics


def load_run(run: str | Path, overrides: list[str] | None = None):
    """Load a run folder. Returns (model, cfg, calibration, device, run_dir)."""
    run_dir = resolve_path(run)
    model, cfg, calibration = load_checkpoint(run_dir / "best.pt")
    cfg = apply_overrides(cfg, overrides)
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    return model.to(device), cfg, calibration, device, run_dir


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--set", nargs="*", dest="overrides", default=[], metavar="KEY=VALUE",
                        help="override config values, e.g. device=cpu")


def evaluate_in_domain(run: str | Path, overrides: list[str] | None = None) -> dict:
    model, cfg, calibration, device, run_dir = load_run(run, overrides)
    source = cfg["eval"]["in_domain"]
    log.info("Evaluating %s on %s/%s (%s)", run_dir.name, source["dataset"], source["split"],
             device)
    metrics = evaluate_source(model, cfg, source, calibration, device,
                              scores_csv=run_dir / "eval" / "in_domain_scores.csv")
    write_json({"source": source, "metrics": metrics}, run_dir / "eval" / "in_domain.json")
    log.info("EER %.2f%% | min t-DCF %.4f | AUC %.4f | accuracy %.2f%%", 100 * metrics["eer"],
             metrics["min_tdcf"], metrics["auc"], 100 * metrics["accuracy"])
    log.info("Confusion matrix: %s | unsure: %.2f%% of clips", metrics["confusion_matrix"],
             100 * metrics["unsure_rate"])
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, help="run folder, e.g. runs/main_wav2vec2")
    add_common_args(parser)
    args = parser.parse_args()
    evaluate_in_domain(args.run, args.overrides)


if __name__ == "__main__":
    main()
