"""Collect what the API needs into one folder, ready to build with Docker on any host, or
(--free-space) to upload as a free Hugging Face Space. scripts/deploy_space.py does the upload.

Usage:  python -m scripts.build_space --run runs/main_wav2vec2_finetune
        python -m scripts.build_space --mock        # no model; set MOCK_MODE=1 on the host
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from models.calibration import FILE_NAME
from utils.config import REPO_ROOT, resolve_path

PACKAGES = ("api", "data", "explain", "models", "utils")
MARKER = ".deepfake-detector-space"
FREE_SPACE_TORCH = "2.13.0"  # the newest that free GPU Spaces support
SPACE_README = """\
---
title: Deepfake Detector API
emoji: 🎙️
colorFrom: green
colorTo: red
{sdk}
pinned: false
---

API behind the Deepfake Detector website. `POST /predict` takes a voice clip of up to
20 seconds and returns REAL or FAKE. Audio is analysed in memory and never stored.

A research prototype that makes mistakes: do not rely on it alone.
"""
DOCKER_SDK = "sdk: docker\napp_port: 7860"
FREE_SDK = 'sdk: gradio\nsdk_version: 6.34.0\npython_version: "3.12"\napp_file: app.py'


def build_space(out: Path, run: Path | None, free_space: bool = False) -> Path:
    """Write the bundle to ``out``. ``run`` is a run folder, or None for mock mode only."""
    if run is not None and not (run / "best.pt").is_file():
        raise FileNotFoundError(f"No best.pt in {run}. Train first, or use --mock.")
    if out.exists() and any(out.iterdir()):
        if not (out / MARKER).exists():
            raise FileExistsError(f"{out} has files this script didn't make. Pick another --out.")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / MARKER).touch()
    for package in PACKAGES:
        (out / package).mkdir()
        # Top-level modules only: data/ also holds the datasets.
        for source in (REPO_ROOT / package).glob("*.py"):
            shutil.copy2(source, out / package)
    requirements = REPO_ROOT / "api" / "requirements.txt"
    if free_space:
        lines = [f"torch=={FREE_SPACE_TORCH}" if line.startswith("torch==") else line
                 for line in requirements.read_text(encoding="utf-8").splitlines()]
        (out / "requirements.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        shutil.copy2(REPO_ROOT / "api" / "shared_gpu.py", out / "app.py")
    else:
        shutil.copy2(requirements, out / "api")
        shutil.copy2(REPO_ROOT / "api" / "Dockerfile", out / "Dockerfile")
    (out / "README.md").write_text(
        SPACE_README.replace("{sdk}", FREE_SDK if free_space else DOCKER_SDK), encoding="utf-8")
    if run is not None:
        (out / "model").mkdir()
        shutil.copy2(run / "best.pt", out / "model")
        if (run / FILE_NAME).exists():  # a cutoff chosen after training
            shutil.copy2(run / FILE_NAME, out / "model")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", help="run folder with the trained model")
    source.add_argument("--mock", action="store_true", help="leave the model out")
    parser.add_argument("--free-space", action="store_true",
                        help="for a free Hugging Face Space instead of Docker")
    parser.add_argument("--out", default="build/space")
    args = parser.parse_args()
    try:
        out = build_space(resolve_path(args.out), resolve_path(args.run) if args.run else None,
                          args.free_space)
    except (FileNotFoundError, FileExistsError) as err:
        sys.exit(str(err))
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
    print(f"Wrote {out} ({size:.0f} MB)")
    if args.mock:
        print("No model inside: set MOCK_MODE=1 where you run it.")


if __name__ == "__main__":
    main()
