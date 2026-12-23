"""Seeding, device selection, logging and environment capture."""

from __future__ import annotations

import json
import logging
import math
import platform
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from utils.config import REPO_ROOT


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds CUDA and MPS


def get_device(preference: str = "auto") -> torch.device:
    """``auto`` picks CUDA, then MPS, then CPU. Any explicit device name wins.

    A machine never has both CUDA and MPS, so their relative order is moot.
    """
    if preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_logger(log_file: str | Path | None = None) -> logging.Logger:
    """Console logger, plus a file when ``log_file`` is given."""
    logger = logging.getLogger("echo")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")
    if not logger.handlers:
        console = logging.StreamHandler(sys.stdout)
        console.setFormatter(fmt)
        logger.addHandler(console)
    if log_file is not None:
        for handler in [h for h in logger.handlers if isinstance(h, logging.FileHandler)]:
            logger.removeHandler(handler)
            handler.close()
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)
    return logger


def environment_info() -> dict:
    """Versions (and git commit, if any) to store next to each run."""
    import torchaudio
    import transformers

    git = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True
    )
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torchaudio": torchaudio.__version__,
        "transformers": transformers.__version__,
        "git_commit": git.stdout.strip() if git.returncode == 0 else None,
    }


def _json_safe(value):
    """NaN is not valid JSON, so store undefined metrics as null."""
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(obj, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(obj), indent=2) + "\n")
