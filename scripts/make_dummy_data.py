"""Generate tiny synthetic stand-ins for all datasets.

The files copy the real folder and protocol layouts, so the smoke run exercises
the same adapters as real training. "Real" clips are amplitude-modulated noise;
"fake" clips are the same plus a steady 3 kHz tone, which gives a model something
to learn and the explainability module something known to find.

Metrics on this data say nothing about deepfake detection.

Usage:  python -m scripts.make_dummy_data [--out data/dummy]
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import soundfile as sf

from utils.config import resolve_path

SAMPLE_RATE = 16000
FAKE_TONE_HZ = 3000.0


def synth_clip(rng: np.random.Generator, fake: bool, sr: int = SAMPLE_RATE) -> np.ndarray:
    """One 0.8-1.4 s clip of modulated noise, with an added tone when ``fake``."""
    n = int(sr * rng.uniform(0.8, 1.4))
    t = np.arange(n) / sr
    envelope = 0.6 + 0.4 * np.sin(2 * np.pi * rng.uniform(2, 5) * t + rng.uniform(0, 6))
    wave = 0.1 * rng.standard_normal(n) * envelope
    if fake:
        wave += 0.08 * np.sin(2 * np.pi * FAKE_TONE_HZ * t)
    return wave.astype(np.float32)


def _write(path: Path, wave: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, wave, sr)


def make_asvspoof(root: Path, rng: np.random.Generator) -> None:
    protocols = root / "ASVspoof2019_LA_cm_protocols"
    protocols.mkdir(parents=True, exist_ok=True)
    spec = {
        "train": ("trn", "T", 24, ["A01", "A02"]),
        "dev": ("trl", "D", 16, ["A01", "A02"]),
        "eval": ("trl", "E", 16, ["A07", "A08"]),
    }
    for split, (suffix, letter, count, attacks) in spec.items():
        lines = []
        for i in range(count):
            fake = i % 2 == 1
            utt = f"LA_{letter}_{i:07d}"
            _write(root / f"ASVspoof2019_LA_{split}" / "flac" / f"{utt}.wav",
                   synth_clip(rng, fake))
            attack = attacks[(i // 2) % len(attacks)] if fake else "-"
            lines.append(f"LA_{i % 4:04d} {utt} - {attack} {'spoof' if fake else 'bonafide'}")
        (protocols / f"ASVspoof2019.LA.cm.{split}.{suffix}.txt").write_text(
            "\n".join(lines) + "\n")

    # Synthetic speaker-verification scores, needed for min t-DCF.
    asv_dir = root / "ASVspoof2019_LA_asv_scores"
    asv_dir.mkdir(parents=True, exist_ok=True)
    for split in ("dev", "eval"):
        rows = [f"- target {s:.4f}" for s in rng.normal(4, 1, 200)]
        rows += [f"- nontarget {s:.4f}" for s in rng.normal(-4, 1, 200)]
        rows += [f"A07 spoof {s:.4f}" for s in rng.normal(2, 1.5, 200)]
        (asv_dir / f"ASVspoof2019.LA.asv.{split}.gi.trl.scores.txt").write_text(
            "\n".join(rows) + "\n")


def make_in_the_wild(root: Path, rng: np.random.Generator) -> None:
    root.mkdir(parents=True, exist_ok=True)
    with open(root / "meta.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "speaker", "label"])
        for i in range(12):
            fake = i % 2 == 1
            _write(root / f"{i}.wav", synth_clip(rng, fake))
            writer.writerow([f"{i}.wav", f"Speaker {i % 3}", "spoof" if fake else "bona-fide"])


def make_wavefake(root: Path, real_root: Path, rng: np.random.Generator) -> None:
    sr = 22050  # as in the real corpus, so resampling is exercised too
    for i in range(8):
        _write(real_root / f"LJ001-{i:04d}.wav", synth_clip(rng, False, sr), sr)
    for vocoder in ("ljspeech_melgan", "ljspeech_hifiGAN"):
        for i in range(4):
            _write(root / vocoder / f"LJ001-{i:04d}_gen.wav", synth_clip(rng, True, sr), sr)


def make_generated_fakes(root: Path, rng: np.random.Generator) -> None:
    for speaker in ("alice", "bob", "carol", "dan"):
        for i in range(4):
            fake = i % 2 == 1
            _write(root / ("fake" if fake else "real") / speaker / f"{i}.wav", synth_clip(rng, fake))


def make_all(out: Path, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    make_asvspoof(out / "LA", rng)
    make_in_the_wild(out / "release_in_the_wild", rng)
    make_wavefake(out / "generated_audio", out / "LJSpeech-1.1" / "wavs", rng)
    make_generated_fakes(out / "generated_fakes", rng)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="data/dummy")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    out = resolve_path(args.out)
    make_all(out, args.seed)
    print(f"Wrote {len(list(out.rglob('*.wav')))} dummy clips to {out}")


if __name__ == "__main__":
    main()
