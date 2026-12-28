"""Train a detector from a config.

Usage:  python -m train.train --config configs/main_wav2vec2.yaml [--set train.epochs=3]

Writes runs/<run_name>/: config.yaml, environment.json, train.log, metrics.csv, best.pt, last.pt
An interrupted run continues from its last finished epoch with --resume.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from data.adapters import FAKE, REAL, DatasetNotFoundError, load_utterances
from data.dataset import build_loader
from eval.evaluate import add_common_args, score_loader
from eval.metrics import balanced_log_loss, compute_eer
from models.detector import (atomic_save, build_model, load_state, save_checkpoint,
                             trainable_state)
from utils.config import load_config, resolve_path, save_config
from utils.runtime import (environment_info, get_device, get_logger, log_progress, set_seed,
                           write_json)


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
    for waves, labels, _ in log_progress(loader, "training"):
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


def _comparable(cfg: dict) -> dict:
    """Config without the one setting that may change on resume: the number of epochs."""
    return {**cfg, "train": {k: v for k, v in cfg["train"].items() if k != "epochs"}}


def prepare_run_dir(run_dir: Path, cfg: dict, resume: bool, overwrite: bool) -> dict | None:
    """Protect earlier runs. Returns the saved training state when resuming, else None."""
    if resume and overwrite:
        raise ValueError("Choose either resume or overwrite, not both")
    last, best = run_dir / "last.pt", run_dir / "best.pt"
    if resume and last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        if _comparable(state["config"]) != _comparable(cfg):
            raise ValueError(f"{run_dir} was started with a different config, so it cannot be "
                             "resumed. Use another run_name, or --overwrite to start again.")
        return state
    if overwrite:
        # Old evaluation files would otherwise look like results of the new model.
        for name in ("best.pt", "last.pt", "metrics.csv", "train.log"):
            (run_dir / name).unlink(missing_ok=True)
        shutil.rmtree(run_dir / "eval", ignore_errors=True)
    elif best.exists() or last.exists():
        raise FileExistsError(
            f"{run_dir} already holds a trained model. Use --resume to continue an interrupted "
            "run, --overwrite to replace it, or --set run_name=NEW_NAME to keep both.")
    run_dir.mkdir(parents=True, exist_ok=True)
    return None


def get_rng_states(device: torch.device) -> dict[str, torch.Tensor]:
    states = {"cpu": torch.get_rng_state()}
    if device.type in ("cuda", "mps"):
        states[device.type] = getattr(torch, device.type).get_rng_state()
    return states


def set_rng_states(states: dict[str, torch.Tensor], device: torch.device) -> None:
    torch.set_rng_state(states["cpu"])
    if device.type in states and device.type != "cpu":
        getattr(torch, device.type).set_rng_state(states[device.type])


def write_history(history: list[dict], path: Path) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


def train(cfg: dict, resume: bool = False, overwrite: bool = False) -> Path:
    """Run training and return the run folder.

    ``best.pt`` is the epoch with the lowest dev EER and is what evaluation uses.
    ``last.pt`` holds the full training state after the latest epoch, for ``resume``.
    """
    run_dir = resolve_path(cfg["output"]["runs_dir"]) / cfg["run_name"]
    saved = prepare_run_dir(run_dir, cfg, resume, overwrite)
    log = get_logger(run_dir / "train.log")
    tcfg = cfg["train"]
    patience = tcfg["early_stop_patience"]

    history = saved["history"] if saved else []
    best = tuple(saved["best"]) if saved else (float("inf"), float("inf"))  # (EER, loss)
    stale_epochs = saved["stale_epochs"] if saved else 0
    if len(history) >= tcfg["epochs"] or (patience and stale_epochs >= patience):
        log.info("Run %s is already finished (%d epochs)", cfg["run_name"], len(history))
        return run_dir

    save_config(cfg, run_dir / "config.yaml")
    write_json(environment_info(), run_dir / "environment.json")
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])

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

    if saved:
        load_state(model, saved["state_dict"])
        optimizer.load_state_dict(saved["optimizer"])
        train_loader.generator.set_state(saved["loader_rng"])
        set_rng_states(saved["rng"], device)
        log.info("Resuming after epoch %d", len(history))

    for epoch in range(len(history) + 1, tcfg["epochs"] + 1):
        start = time.time()
        train_loader.dataset.set_epoch(epoch)
        loss = train_one_epoch(model, train_loader, criterion, optimizer,
                               tcfg["grad_clip"], device)
        labels, scores, _ = score_loader(model, dev_loader, device)
        eer, threshold = compute_eer(scores[labels == REAL], scores[labels == FAKE])
        dev_loss = balanced_log_loss(labels, scores)
        seconds = time.time() - start
        history.append({"epoch": epoch, "train_loss": f"{loss:.6f}", "dev_loss": f"{dev_loss:.6f}",
                        "dev_eer": f"{eer:.6f}", "dev_threshold": f"{threshold:.6f}",
                        "seconds": f"{seconds:.1f}"})
        write_history(history, run_dir / "metrics.csv")

        # The loss breaks ties: an easy dev set can reach the same EER, even 0%, many times.
        improved = (eer, dev_loss) < best
        if improved:
            best, stale_epochs = (eer, dev_loss), 0
            save_checkpoint(run_dir / "best.pt", model, cfg, threshold,
                            {"epoch": epoch, "dev_eer": eer})
        else:
            stale_epochs += 1
        log.info("Epoch %d/%d | train loss %.4f | dev loss %.4f | dev EER %.2f%% | %.1fs%s",
                 epoch, tcfg["epochs"], loss, dev_loss, 100 * eer, seconds,
                 " | best so far" if improved else "")
        atomic_save({"state_dict": trainable_state(model), "optimizer": optimizer.state_dict(),
                     "config": cfg, "history": history, "best": list(best),
                     "stale_epochs": stale_epochs, "loader_rng": train_loader.generator.get_state(),
                     "rng": get_rng_states(device)}, run_dir / "last.pt")
        if patience and stale_epochs >= patience:
            log.info("Stopping early: no improvement on dev for %d epochs", patience)
            break
    log.info("Best dev EER %.2f%% | saved to %s", 100 * best[0], run_dir / "best.pt")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    add_common_args(parser)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true",
                      help="continue an interrupted run (starts afresh if there is none)")
    mode.add_argument("--overwrite", action="store_true", help="replace an existing run")
    args = parser.parse_args()
    try:
        train(load_config(args.config, args.overrides), args.resume, args.overwrite)
    except (FileExistsError, DatasetNotFoundError) as err:
        sys.exit(f"Error: {err}")
    except KeyboardInterrupt:
        sys.exit("\nInterrupted. Run the same command with --resume to continue from the last "
                 "finished epoch.")


if __name__ == "__main__":
    main()
