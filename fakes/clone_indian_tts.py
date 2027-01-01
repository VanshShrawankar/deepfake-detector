"""Text-to-speech in the voice of the speakers in ``plan.json``, with XTTS-v2 or Chatterbox.

XTTS-v2 (Coqui, non-commercial licence) may be used for training. Chatterbox (Resemble AI, MIT) watermarks
its output, so it only speaks as test speakers. Runs inside the tool's own Python environment and must not
import the rest of the project. Finished clips are kept, so an interrupted run continues.

Usage:  env_xtts/bin/python fakes/clone_indian_tts.py --model xtts --work work --max-hours 4
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

XTTS_REVISION = "6c2b0d75eae4b7047358e3b6bd9325f857d43f77"


def xtts(device: str):
    from huggingface_hub import snapshot_download
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts
    folder = snapshot_download("coqui/XTTS-v2", allow_patterns=["config.json", "model.pth", "vocab.json", "speakers_xtts.pth"],
                               revision=XTTS_REVISION)
    config = XttsConfig()
    config.load_json(f"{folder}/config.json")
    model = Xtts.init_from_config(config)
    model.load_checkpoint(config, checkpoint_dir=folder, use_deepspeed=False)
    model.to(device).eval()
    voices = {}

    def generate(text, language, refs):
        key = tuple(refs)
        if key not in voices:
            voices[key] = model.get_conditioning_latents(audio_path=list(refs))
        done = model.inference(text, language, *voices[key], enable_text_splitting=False)
        return np.asarray(done["wav"], dtype=np.float32), 24000

    return generate


def chatterbox(device: str):
    from huggingface_hub import snapshot_download
    from clone_indian_chatterbox import FILES, REVISION
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    model = ChatterboxMultilingualTTS.from_local(
        Path(snapshot_download("ResembleAI/chatterbox", revision=REVISION, allow_patterns=FILES)), device)

    def generate(text, language, refs):
        ref = max(refs, key=lambda r: sf.info(r).duration)
        return model.generate(text, language, audio_prompt_path=ref).squeeze(0).float().cpu().numpy(), model.sr

    return generate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=("xtts", "chatterbox"), required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--max-hours", type=float)
    parser.add_argument("--max-clips", type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    plan = json.loads((args.work / "plan.json").read_text())
    out = args.work / "fake" / args.model
    out.mkdir(parents=True, exist_ok=True)
    todo = [f for f in plan["fakes"] if f["model"] == args.model and not (out / f"{f['id']}.wav").exists()]
    if args.model == "chatterbox":
        assert all(plan["speakers"][f["speaker"]]["split"] == "test" for f in todo)
    todo = todo[:args.max_clips]
    print(f"{args.model}: {len(todo)} clips to make on {args.device}", flush=True)
    if not todo:
        return
    generate = {"xtts": xtts, "chatterbox": chatterbox}[args.model](args.device)
    start, slowest, failed = time.monotonic(), 0.0, 0
    for n, fake in enumerate(todo, 1):
        begin = time.monotonic()
        if args.max_hours and begin - start + slowest > args.max_hours * 3600:
            print(f"{args.model}: out of time, {len(todo) - n + 1} clips not made", flush=True)
            break
        torch.manual_seed(plan["seed"] * 100003 + n)
        refs = [str(args.work / r) for r in fake.get("refs") or plan["speakers"][fake["speaker"]]["refs"]]
        try:
            wave, rate = generate(fake["text"], fake["language"], refs)
        except (RuntimeError, ValueError, IndexError, OSError, AssertionError) as err:
            failed += 1
            print(f"{args.model}: gave up on {fake['id']} ({type(err).__name__}: {str(err)[:200]})", flush=True)
            if failed == n >= 5:
                raise SystemExit(f"{args.model}: the first {n} clips all failed") from err
            continue
        words = len(fake["text"].split())
        if np.sqrt(np.mean(wave ** 2)) < 0.003 or not words / 8 <= len(wave) / rate <= 1.5 * words + 4:
            print(f"{args.model}: dropped {fake['id']} ({len(wave) / rate:.1f} s for {words} words)", flush=True)
            continue
        tmp = out / f"{fake['id']}.tmp"
        sf.write(tmp, wave, rate, format="WAV", subtype="PCM_16")
        os.replace(tmp, out / f"{fake['id']}.wav")
        slowest = max(slowest, time.monotonic() - begin)
        if n % 10 == 0 or n == len(todo):
            print(f"{args.model}: {n}/{len(todo)} clips, {(time.monotonic() - start) / n:.1f} s each", flush=True)


if __name__ == "__main__":
    main()
