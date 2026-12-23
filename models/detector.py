"""Model assembly, scoring convention and checkpoints.

Every model maps waveforms (B, samples) to logits (B, 2) ordered [REAL, FAKE].
The detection score is ``logit_real - logit_fake``: HIGHER MEANS MORE LIKELY REAL,
as in the ASVspoof evaluation scripts. All metrics use this convention.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from data.adapters import FAKE, REAL
from models.backends import build_backend
from models.baseline import LFCCCNN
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


def _frozen_prefix(model: nn.Module) -> str | None:
    """Prefix of weights that can be re-downloaded and so need not be saved."""
    frontend = getattr(model, "frontend", None)
    if frontend is not None and frontend.frozen and frontend.pretrained:
        return "frontend.encoder."
    return None


def save_checkpoint(path: str | Path, model: nn.Module, cfg: dict, threshold: float,
                    extra: dict | None = None) -> None:
    """Save weights, config and the decision threshold chosen on the dev set."""
    skip = _frozen_prefix(model)
    state = {k: v.cpu() for k, v in model.state_dict().items()
             if skip is None or not k.startswith(skip)}
    torch.save({"state_dict": state, "config": cfg, "threshold": float(threshold),
                **(extra or {})}, path)


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu"):
    """Return (model in eval mode, config, threshold)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No checkpoint at {path}. Train first: "
                                "python -m train.train --config <config>")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(ckpt["config"])
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
    skip = _frozen_prefix(model)
    missing = [k for k in missing if skip is None or not k.startswith(skip)]
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    return model.to(device).eval(), ckpt["config"], ckpt["threshold"]
