"""Model assembly, scoring convention and checkpoints.

Every model maps waveforms (B, samples) to logits (B, 2) ordered [REAL, FAKE].
The detection score is ``logit_real - logit_fake``: HIGHER MEANS MORE LIKELY REAL,
as in the ASVspoof evaluation scripts. All metrics use this convention.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
from torch import nn

from data.adapters import FAKE, REAL
from models.backends import build_backend
from models.baseline import LFCCCNN
from models.calibration import Calibration, load_calibration
from models.frontend import SSLFrontend


class SSLDetector(nn.Module):
    """Self-supervised front-end plus a swappable back-end."""

    def __init__(self, frontend_cfg: dict, backend_cfg: dict):
        super().__init__()
        self.frontend = SSLFrontend(**frontend_cfg)
        self.backend = build_backend(backend_cfg, self.frontend.output_dim)

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        return self.backend(self.frontend(wave))


def build_model(cfg: dict) -> nn.Module:
    options = dict(cfg["model"])
    kind = options.pop("type")
    if kind == "ssl":
        return SSLDetector(options["frontend"], options["backend"])
    if kind == "lfcc_cnn":
        return LFCCCNN(sample_rate=cfg["data"]["sample_rate"], **options)
    raise KeyError(f"Unknown model type {kind!r}; expected 'ssl' or 'lfcc_cnn'")


def logits_to_score(logits: torch.Tensor) -> torch.Tensor:
    return logits[:, REAL] - logits[:, FAKE]


def _downloadable_keys(model: nn.Module) -> set[str]:
    """Weights identical to the public pretrained model, which need not be saved."""
    frontend = getattr(model, "frontend", None)
    if frontend is None or not frontend.pretrained:
        return set()
    return {f"frontend.{k}" for k in frontend.frozen_keys()}


def trainable_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """Weights on the CPU, without the frozen part of a pretrained encoder."""
    skip = _downloadable_keys(model)
    return {k: v.cpu() for k, v in model.state_dict().items() if k not in skip}


def load_state(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    """Inverse of ``trainable_state``; any other mismatch is an error."""
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = sorted(set(missing) - _downloadable_keys(model))
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch: missing={missing}, unexpected={unexpected}")


def atomic_save(obj, path: str | Path) -> None:
    """Write then rename, so an interruption never leaves a half-written file."""
    tmp = Path(f"{path}.tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_checkpoint(path: str | Path, model: nn.Module, cfg: dict,
                    calibration: Calibration,
                    extra: dict | None = None) -> None:
    """Save weights, config and the decision rule chosen on validation data."""
    atomic_save({"state_dict": trainable_state(model), "config": cfg,
                 "threshold": calibration.threshold, "calibration": calibration.to_dict(),
                 **(extra or {})}, path)


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu",
                    recalibrated: bool = True):
    """Return (model in eval mode, config, calibration).

    A ``calibration.json`` next to the checkpoint replaces the calibration from training,
    unless ``recalibrated`` is False.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No checkpoint at {path}. Train first: "
                                "python -m train.train --config <config>")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(ckpt["config"])
    load_state(model, ckpt["state_dict"])
    return model.to(device).eval(), ckpt["config"], load_calibration(
        path.parent if recalibrated else None, ckpt)
