"""Is a detector wrong about a language, or about the way a collection was recorded?

Compares false alarms on real clips from two collections in the same languages: Google's OpenSLR
recordings, which the Indian Voices set uses, and FLEURS. Each is scored as recorded and after the
set's own processing. Nothing is cloned or trained.

Usage:  python -m scripts.check_recording_source --run runs/main_wav2vec2_v2 \
            --work data/raw/_indian_work --out results/main_wav2vec2_v2/indian
"""

from __future__ import annotations

import argparse
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from data.audio import fix_length, load_audio, resample
from eval.attack import wilson
from fakes.indian import LANGUAGES, RATE, SECONDS, fetch
from fakes.package import finish
from models.detector import load_checkpoint, logits_to_score
from utils.config import resolve_path
from utils.runtime import get_device, write_json

FLEURS = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/{}_in/audio/dev.tar.gz"
CHECKED = ("mr", "ta", "te", "gu", "bn")


def fleurs_clips(archive: Path, n: int) -> list[np.ndarray]:
    clips = []
    with tarfile.open(archive) as tar:
        for item in tar:
            if item.isfile() and item.name.endswith(".wav"):
                wave, rate = sf.read(io.BytesIO(tar.extractfile(item).read()), dtype="float32",
                                     always_2d=True)
                wave = resample(np.ascontiguousarray(wave.mean(axis=1)), rate, RATE)
                if SECONDS[0] <= len(wave) / RATE <= SECONDS[1]:
                    clips.append(wave)
            if len(clips) == n:
                break
    return clips


def openslr_clips(work: Path, language: str, n: int) -> list[np.ndarray]:
    """Real clips of the test speakers, before any processing."""
    plan = json.loads((work / "plan.json").read_text())
    test = [c["path"] for c in plan["real"] if plan["speakers"][c["speaker"]]["language"] == language
            and plan["speakers"][c["speaker"]]["split"] == "test"]
    order = np.random.default_rng(0).permutation(len(test))[:n]
    return [load_audio(work / test[i], RATE) for i in order]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("run", "work", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--clips", type=int, default=60)
    args = parser.parse_args()
    model, cfg, calibration = load_checkpoint(resolve_path(args.run) / "best.pt")
    device = get_device(cfg["device"])
    model.to(device)
    rows = []
    for language in CHECKED:
        archive = fetch(FLEURS.format(language), args.work / "cache" / f"fleurs_{language}_dev.tar.gz")
        for source, clips in (("FLEURS", fleurs_clips(archive, args.clips)),
                              ("OpenSLR", openslr_clips(args.work, language, args.clips))):
            for processing, waves in (("as recorded", clips),
                                      ("processed", [finish(w, was_mp3=False) for w in clips])):
                batch = torch.from_numpy(np.stack([fix_length(w, cfg["data"]["clip_samples"])
                                                   for w in waves])).float()
                with torch.no_grad():
                    scores = np.concatenate([logits_to_score(model(b.to(device))).cpu().numpy()
                                             for b in batch.split(8)])
                wrong = int((scores <= calibration.threshold).sum())
                low, high = wilson(wrong, len(scores))
                rows.append({"language": LANGUAGES[language], "source": source, "processing": processing,
                             "clips": len(scores), "false_alarm_rate": wrong / len(scores),
                             "low": low, "high": high})
                print(f"{LANGUAGES[language]:9} {source:8} {processing:12} {100 * wrong / len(scores):5.1f}% "
                      f"[{100 * low:.0f}, {100 * high:.0f}] of {len(scores)}", flush=True)
    write_json(rows, resolve_path(args.out) / "recording_source.json")


if __name__ == "__main__":
    main()
