"""Export a trained run for the website and check that it still gives the right answers.

Scores the same fixed clips with PyTorch and with the smaller ONNX files. int8 is used unless it
moves the EER by more than half a percentage point on any dataset; then fp16 is.

Usage:  python -m scripts.export_web_model --run runs/main_wav2vec2_finetune --version v1
        python -m scripts.export_web_model --run runs/main_wav2vec2_v2 --version v2 --publish
        python -m scripts.export_web_model --run ... --version test --test-only --compare-all
Needs:  pip install -r requirements-export.txt, and the In-the-Wild sample from
        python -m scripts.sample_in_the_wild
Writes: build/web_model/<version>/ with the model file, model.json and check.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from data.adapters import FAKE, REAL, load_utterances
from data.audio import fix_length, load_audio
from eval.metrics import compute_eer
from models.detector import load_checkpoint, logits_to_score
from models.export import PRECISIONS, OnnxScorer, convert, export_fp32
from utils.config import resolve_path
from utils.runtime import get_device

MAX_EER_CHANGE = 0.005
SEED = 42
SOURCES = {"ASVspoof 2019 LA eval": ("asvspoof2019_la", "eval", None),
           "In-the-Wild": ("in_the_wild", "all", "data/raw/in_the_wild_sample")}


def fixed_sample(cfg: dict, source: tuple, per_class: int) -> tuple[np.ndarray, np.ndarray]:
    """(first window of each clip, labels). Always the same clips, half real and half fake."""
    dataset, split, root = source
    if root:
        cfg = {**cfg, "data": {**cfg["data"], "datasets": {
            **cfg["data"]["datasets"], dataset: {"adapter": dataset, "root": root}}}}
    items = load_utterances(cfg, {"dataset": dataset, "split": split})
    rng, chosen = np.random.default_rng(SEED), []
    for label in (REAL, FAKE):
        group = sorted((u for u in items if u.label == label), key=lambda u: str(u.path))
        chosen += [group[i] for i in rng.choice(len(group), min(per_class, len(group)), False)]
    rate, length = cfg["data"]["sample_rate"], cfg["data"]["clip_samples"]
    return (np.stack([fix_length(load_audio(u.path, rate), length) for u in chosen]),
            np.array([u.label for u in chosen]))


@torch.no_grad()
def torch_scores(model, windows: np.ndarray, device) -> np.ndarray:
    model = model.to(device)
    return np.concatenate([logits_to_score(model(torch.from_numpy(windows[i:i + 16]).to(device)))
                           .float().cpu().numpy() for i in range(0, len(windows), 16)])


def compare(reference: np.ndarray, scores: np.ndarray, labels: np.ndarray, calibration) -> dict:
    eer = [compute_eer(s[labels == REAL], s[labels == FAKE])[0] for s in (reference, scores)]
    same = [calibration.verdict(a) == calibration.verdict(b) for a, b in zip(reference, scores)]
    return {"clips": len(labels), "eer_pytorch": eer[0], "eer": eer[1],
            "eer_change": eer[1] - eer[0], "largest_score_change":
            float(np.abs(reference - scores).max()), "same_verdict": float(np.mean(same))}


def choose_precision(checks: dict[str, dict[str, dict]]) -> str:
    small = all(abs(c["eer_change"]) <= MAX_EER_CHANGE + 1e-9 for c in checks["int8"].values())
    return "int8" if small else "fp16"


def export_web_model(run: Path, version: str, per_class: int = 500, test_only: bool = False,
                     sources: dict = SOURCES, out: Path | None = None,
                     compare_all: bool = False) -> dict:
    device = get_device("auto")
    model, cfg, calibration = load_checkpoint(run / "best.pt", "cpu")
    out = out or resolve_path("build/web_model") / version
    out.mkdir(parents=True, exist_ok=True)
    samples = {name: fixed_sample(cfg, source, per_class) for name, source in sources.items()}
    checks: dict = {}
    with tempfile.TemporaryDirectory() as tmp:
        fp32 = export_fp32(model, cfg["data"]["clip_samples"], Path(tmp) / "fp32.onnx")
        reference = {name: torch_scores(model, windows, device)
                     for name, (windows, _) in samples.items()}
        files = {}
        for precision in PRECISIONS:
            files[precision] = convert(fp32, precision, Path(tmp) / f"{precision}.onnx")
            scorer = OnnxScorer(files[precision])
            checks[precision] = {
                name: compare(reference[name], scorer(windows), labels, calibration)
                for name, (windows, labels) in samples.items()}
            for name, c in checks[precision].items():
                print(f"{precision}  {name}: EER {c['eer']:.2%} (PyTorch {c['eer_pytorch']:.2%}), "
                      f"same verdict {c['same_verdict']:.1%}, {files[precision].stat().st_size / 1e6:.0f} MB",
                      flush=True)
            if not compare_all and choose_precision(checks) == precision:  # int8 passed, so fp16 isn't needed
                break
        chosen = choose_precision(checks)
        data = files[chosen].read_bytes()
    for old in out.glob("*.onnx"):
        old.unlink()
    (out / f"model.{chosen}.onnx").write_bytes(data)
    info = {"name": f"{cfg['run_name']} ({version})", "file": f"model.{chosen}.onnx",
            "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "precision": chosen,
            "sample_rate": cfg["data"]["sample_rate"], "clip_samples": cfg["data"]["clip_samples"],
            "calibration": calibration.to_dict(), "test_only": test_only or bool(cfg["is_dummy"])}
    (out / "model.json").write_text(json.dumps(info, indent=2) + "\n")
    (out / "check.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(f"Using {chosen}: {len(data) / 1e6:.0f} MB in {out}")
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True)
    parser.add_argument("--version", required=True, help="name for this version, e.g. v1")
    parser.add_argument("--per-class", type=int, default=500, help="real and fake clips to check")
    parser.add_argument("--test-only", action="store_true",
                        help="mark it as unfinished; it then can't be published")
    parser.add_argument("--compare-all", action="store_true",
                        help="check fp16 too, even if int8 is good enough")
    parser.add_argument("--publish", action="store_true",
                        help="then store it in a GitHub Release (scripts/publish_model.py)")
    args = parser.parse_args()
    if args.publish and args.test_only:
        parser.error("--test-only models are never published")
    export_web_model(resolve_path(args.run), args.version, args.per_class, args.test_only,
                     compare_all=args.compare_all)
    if args.publish:
        from scripts.publish_model import publish
        print("Published:", publish(args.version))


if __name__ == "__main__":
    main()
