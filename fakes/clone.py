"""Read the planned sentences in the planned voices with one voice-cloning model.

Each model needs its own library versions, so this file runs inside that model's Python
environment and must not import the rest of the project. Finished clips are kept, so an
interrupted run continues.

Usage:  env_f5/bin/python fakes/clone.py --model f5 --work work --max-hours 2
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import random
import time
import zlib
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ATTEMPTS = 3


def snapshot(repo: str, revision: str, patterns: list[str] | None = None) -> str:
    from huggingface_hub import snapshot_download
    return snapshot_download(repo, revision=revision, allow_patterns=patterns)


class Chatterbox:
    """Resemble AI, MIT. A language model writes speech tokens. Adds an inaudible watermark."""

    def __init__(self, device: str):
        from chatterbox.tts import ChatterboxTTS
        folder = snapshot("ResembleAI/chatterbox", "5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18",
                          ["ve.safetensors", "t3_cfg.safetensors", "s3gen.safetensors",
                           "tokenizer.json", "conds.pt"])
        self.model = ChatterboxTTS.from_local(folder, device)
        self.voices: dict[str, object] = {}

    def __call__(self, text, speaker, ref, ref_text, seed):
        if speaker not in self.voices:
            self.model.prepare_conditionals(ref)
            self.voices[speaker] = self.model.conds
        self.model.conds = self.voices[speaker]
        return self.model.generate(text).squeeze(0).numpy(), self.model.sr


class F5:
    """SWivid, weights CC BY-NC 4.0. Flow matching: refines the whole clip out of noise."""

    def __init__(self, device: str):
        from f5_tts.api import F5TTS
        folder = snapshot("SWivid/F5-TTS", "84e5a410d9cead4de2f847e7c9369a6440bdfaca",
                          ["F5TTS_v1_Base/*"])
        vocoder = snapshot("charactr/vocos-mel-24khz", "0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21")
        self.model = F5TTS(ckpt_file=f"{folder}/F5TTS_v1_Base/model_1250000.safetensors",
                           vocab_file=f"{folder}/F5TTS_v1_Base/vocab.txt",
                           vocoder_local_path=vocoder, device=device)

    def __call__(self, text, speaker, ref, ref_text, seed):
        with contextlib.redirect_stdout(None):  # it prints every sentence
            wave, rate, _ = self.model.infer(ref, ref_text, text, seed=seed, progress=None,
                                             show_info=lambda *_: None)
        return wave, rate


class Qwen:
    """Alibaba Qwen3-TTS, Apache-2.0. A language model writes the codes of a neural codec."""

    def __init__(self, device: str):
        from qwen_tts import Qwen3TTSModel
        folder = snapshot("Qwen/Qwen3-TTS-12Hz-0.6B-Base",
                          "5d83992436eae1d760afd27aff78a71d676296fc")
        # A T4 has no fast bfloat16, and float16 can overflow.
        self.model = Qwen3TTSModel.from_pretrained(folder, device_map=device, dtype=torch.float32)
        self.voices: dict[str, object] = {}

    def __call__(self, text, speaker, ref, ref_text, seed):
        if speaker not in self.voices:
            self.voices[speaker] = self.model.create_voice_clone_prompt(ref_audio=ref,
                                                                        ref_text=ref_text)
        # 12.5 codes per second: stop a runaway clip after about 30 seconds.
        waves, rate = self.model.generate_voice_clone(
            text=text, language="English", voice_clone_prompt=self.voices[speaker],
            max_new_tokens=400)
        return waves[0], rate


MODELS = {"chatterbox": Chatterbox, "f5": F5, "qwen3": Qwen}


def find_problem(wave: np.ndarray, rate: int, text: str) -> str | None:
    """A cheap check for the ways these models fail: silence, noise bursts and runaway clips."""
    if wave.ndim != 1 or not len(wave) or not np.isfinite(wave).all():
        return "no usable audio"
    if np.sqrt(np.mean(wave ** 2)) < 0.003:
        return "silent"
    seconds, n_words = len(wave) / rate, len(text.split())
    if not n_words / 6 <= seconds <= n_words + 2:
        return f"{seconds:.1f} s for {n_words} words"
    return None


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds the GPUs


def clone_all(model_name: str, work: Path, max_hours: float | None, device: str) -> None:
    deadline = time.monotonic() + max_hours * 3600 if max_hours is not None else None
    plan = json.loads((work / "plan.json").read_text())
    out = work / "fake" / model_name
    out.mkdir(parents=True, exist_ok=True)
    clips = plan["clips"]
    if model_name in plan["test_only_models"]:
        clips = [c for c in clips if plan["speakers"][c["speaker"]]["split"] == "test"]
        print(f"{model_name}: only clones the test speakers", flush=True)
    todo = [c for c in clips if not (out / f"{c['id']}.wav").exists()]
    print(f"{model_name}: {len(todo)} clips to make on {device}, "
          f"{len(clips) - len(todo)} already done", flush=True)
    if not todo:
        return
    model = MODELS[model_name](device)
    failed, slowest = {}, 0.0
    started = reported = time.monotonic()
    for n, clip in enumerate(todo, 1):
        begin = time.monotonic()
        if deadline is not None and begin + slowest > deadline:
            print(f"{model_name}: out of time, {len(todo) - n + 1} clips not made", flush=True)
            break
        voice = plan["speakers"][clip["speaker"]]
        problem = None
        for attempt in range(ATTEMPTS):
            seed = zlib.crc32(f"{plan['seed']}/{model_name}/{clip['id']}/{attempt}".encode())
            set_seed(seed)
            try:
                wave, rate = model(clip["text"], clip["speaker"], str(work / voice["ref"]),
                                   voice["ref_text"], seed)
            except torch.cuda.OutOfMemoryError:
                raise
            except (RuntimeError, ValueError, IndexError) as err:
                problem = f"{type(err).__name__}: {err}"[:200]
                continue
            wave = np.asarray(wave, dtype=np.float32)
            problem = find_problem(wave, rate, clip["text"])
            if problem is None:
                tmp = out / f"{clip['id']}.tmp"
                sf.write(tmp, wave, rate, format="WAV", subtype="PCM_16")
                os.replace(tmp, out / f"{clip['id']}.wav")
                break
        if problem:
            failed[clip["id"]] = problem
            print(f"{model_name}: gave up on {clip['id']} ({problem})", flush=True)
            if len(failed) >= 10 and len(failed) == n:
                raise SystemExit(f"{model_name}: the first {n} clips all failed")
        now = time.monotonic()
        slowest = max(slowest, now - begin)
        if n == 1 or n == len(todo) or now - reported > 60:
            reported = now
            left = (now - started) / n * (len(todo) - n) / 60
            print(f"{model_name}: {n}/{len(todo)} clips, about {left:.0f} min left", flush=True)
    (out / "failed.json").write_text(json.dumps(failed, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--max-hours", type=float)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    clone_all(args.model, args.work, args.max_hours, args.device)


if __name__ == "__main__":
    main()
