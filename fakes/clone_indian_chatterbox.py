"""Clone the TEST speakers of the Indian Voices set with Chatterbox (Resemble AI, MIT).

Chatterbox watermarks its output, so its clips are for testing only. Hindi and Indian English use
its zero-shot text-to-speech. It does not speak the other languages, so there it converts the
sentences read by MMS-TTS to the speaker's voice.

Runs inside Chatterbox's own Python environment and must not import the rest of the project.
Finished clips are kept, so an interrupted run continues.

Usage:  env_chatterbox/bin/python fakes/clone_indian_chatterbox.py --work work --max-hours 1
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

MODEL = "chatterbox"
SPOKEN = ("hi", "en")
FILES = ["ve.pt", "ve.safetensors", "s3gen.pt", "s3gen.safetensors", "conds.pt",
         "grapheme_mtl_merged_expanded_v1.json", "Cangjie5_TC.json", "t3_mtl23ls_v2.safetensors"]
REVISION = "5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--max-hours", type=float)
    parser.add_argument("--max-clips", type=int)
    parser.add_argument("--no-speech", action="store_true", help="only convert voices, a smaller download")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    from huggingface_hub import snapshot_download

    plan = json.loads((args.work / "plan.json").read_text())
    out = args.work / "fake" / MODEL
    out.mkdir(parents=True, exist_ok=True)
    todo = [f for f in plan["fakes"] if f["model"] == MODEL and not (out / f"{f['id']}.wav").exists()]
    assert all(plan["speakers"][f["speaker"]]["split"] == "test" for f in todo)
    if args.no_speech:
        todo = [f for f in todo if f["language"] not in SPOKEN]
    todo = todo[:args.max_clips]
    print(f"{MODEL}: {len(todo)} clips to make on {args.device}", flush=True)
    if not todo:
        return
    speaks = any(f["language"] in SPOKEN for f in todo)
    folder = Path(snapshot_download("ResembleAI/chatterbox", revision=REVISION,
                                    allow_patterns=FILES if speaks else ["s3gen.safetensors", "conds.pt"]))
    speaker = converter = None
    if speaks:
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS
        speaker = ChatterboxMultilingualTTS.from_local(folder, args.device)
    if any(f["language"] not in SPOKEN for f in todo):
        from chatterbox.vc import ChatterboxVC
        converter = ChatterboxVC.from_local(folder, args.device)

    start, slowest, failed = time.monotonic(), 0.0, 0
    for n, fake in enumerate(todo, 1):
        begin = time.monotonic()
        if args.max_hours and begin - start + slowest > args.max_hours * 3600:
            print(f"{MODEL}: out of time, {len(todo) - n + 1} clips not made", flush=True)
            break
        torch.manual_seed(plan["seed"] * 100003 + n)
        refs = fake.get("refs") or plan["speakers"][fake["speaker"]]["refs"]
        ref = str(max((args.work / r for r in refs), key=lambda r: sf.info(str(r)).duration))
        try:
            if fake["language"] in SPOKEN:
                wave, rate = speaker.generate(fake["text"], fake["language"],
                                              audio_prompt_path=ref), speaker.sr
            else:
                source = args.work / "spoken" / f"{fake['id']}.wav"
                wave, rate = converter.generate(str(source), target_voice_path=ref), converter.sr
        except torch.cuda.OutOfMemoryError:
            raise
        except (RuntimeError, ValueError, IndexError, OSError) as err:
            failed += 1
            print(f"{MODEL}: gave up on {fake['id']} ({type(err).__name__}: {str(err)[:150]})", flush=True)
            if failed == n >= 10:
                raise SystemExit(f"{MODEL}: the first {n} clips all failed") from err
            continue
        wave = wave.squeeze(0).float().numpy()
        words = len(fake["text"].split())
        if np.sqrt(np.mean(wave ** 2)) < 0.003 or not words / 8 <= len(wave) / rate <= 1.5 * words + 4:
            print(f"{MODEL}: dropped {fake['id']} ({len(wave) / rate:.1f} s for {words} words)", flush=True)
            continue
        tmp = out / f"{fake['id']}.tmp"
        sf.write(tmp, wave, rate, format="WAV", subtype="PCM_16")
        os.replace(tmp, out / f"{fake['id']}.wav")
        slowest = max(slowest, time.monotonic() - begin)
        if n % 20 == 0 or n == len(todo):
            print(f"{MODEL}: {n}/{len(todo)} clips", flush=True)


if __name__ == "__main__":
    main()
