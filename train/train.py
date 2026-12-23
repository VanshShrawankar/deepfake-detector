"""Train a detector from a config.

Usage:  python -m train.train --config configs/main_wav2vec2.yaml [--set train.epochs=3]

Writes runs/<run_name>/: config.yaml, environment.json, train.log, metrics.csv, best.pt
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from data.adapters import FAKE, REAL, load_utterances
from data.dataset import build_loader
from eval.evaluate import add_common_args, score_loader
from eval.metrics import compute_eer
from models.detector import build_model, save_checkpoint
from utils.config import load_config, resolve_path, save_config
from utils.runtime import environment_info, get_device, get_logger, set_seed, write_json


def build_optimizer(model: nn.Module, cfg: dict) -> torch.optim.Optimizer:
    """AdamW, with a separate (smaller) learning rate for a fine-tuned front-end."""
    base_lr = cfg["train"]["lr"]
    frontend_lr = cfg["train"].get("frontend_lr", base_lr)
    encoder, rest = [], []
    for name, param in model.named_parameters():
        if param.requires_grad:
            (encoder if name.startswith("frontend.encoder.") else rest).append(param)
    groups = [{"params": rest, "lr": base_lr}]
    if encoder:
        groups.append({"params": encoder, "lr": frontend_lr})
    return torch.optim.AdamW(groups, weight_decay=cfg["train"]["weight_decay"])


def train_one_epoch(model, loader, criterion, optimizer, grad_clip, device) -> float:
    model.train()
    total, count = 0.0, 0
    for waves, labels, _ in loader:
        waves, labels = waves.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(waves), labels)
        if not torch.isfinite(loss):
            raise RuntimeError("Loss is NaN or infinite; try a lower learning rate")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total += loss.item() * len(labels)
        count += len(labels)
    return total / count


def train(cfg: dict) -> Path:
    """Run training and return the run folder."""
    run_dir = resolve_path(cfg["output"]["runs_dir"]) / cfg["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    log = get_logger(run_dir / "train.log")
    save_config(cfg, run_dir / "config.yaml")
    write_json(environment_info(), run_dir / "environment.json")

    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    tcfg = cfg["train"]

    train_items = load_utterances(cfg, cfg["data"]["train"])
    dev_items = load_utterances(cfg, cfg["data"]["dev"])
    train_loader = build_loader(cfg, train_items, tcfg["batch_size"], train=True)
    dev_loader = build_loader(cfg, dev_items, cfg["eval"]["batch_size"])
    counts = np.bincount([u.label for u in train_items], minlength=2)
    if counts.min() == 0:
        raise ValueError("Training data must contain both real and fake clips")

    model = build_model(cfg).to(device)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info("Run %s on %s | %d real, %d fake train clips | %d dev clips | %d trainable params",
             cfg["run_name"], device, counts[REAL], counts[FAKE], len(dev_items), n_trainable)

    weight = None
    if tcfg["class_weighted_loss"]:
        weight = torch.tensor(counts.sum() / (2 * counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = build_optimizer(model, cfg)

    best_eer, stale_epochs = float("inf"), 0
    with open(run_dir / "metrics.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "dev_eer", "dev_threshold", "seconds"])
        for epoch in range(1, tcfg["epochs"] + 1):
            start = time.time()
            train_loader.dataset.set_epoch(epoch)
            loss = train_one_epoch(model, train_loader, criterion, optimizer,
                                   tcfg["grad_clip"], device)
            labels, scores, _ = score_loader(model, dev_loader, device)
            eer, threshold = compute_eer(scores[labels == REAL], scores[labels == FAKE])
            seconds = time.time() - start
            writer.writerow([epoch, f"{loss:.6f}", f"{eer:.6f}", f"{threshold:.6f}",
                             f"{seconds:.1f}"])
            f.flush()
            log.info("Epoch %d/%d | loss %.4f | dev EER %.2f%% | %.1fs",
                     epoch, tcfg["epochs"], loss, 100 * eer, seconds)

            if eer < best_eer:
                best_eer, stale_epochs = eer, 0
                save_checkpoint(run_dir / "best.pt", model, cfg, threshold,
                                {"epoch": epoch, "dev_eer": eer})
            else:
                stale_epochs += 1
                patience = tcfg["early_stop_patience"]
                if patience and stale_epochs >= patience:
                    log.info("Stopping early: no better dev EER for %d epochs", patience)
                    break
    log.info("Best dev EER %.2f%% | saved to %s", 100 * best_eer, run_dir / "best.pt")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    add_common_args(parser)
    args = parser.parse_args()
    train(load_config(args.config, args.overrides))


if __name__ == "__main__":
    main()
