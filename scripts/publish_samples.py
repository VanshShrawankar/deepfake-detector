"""The website's "try a sample" clips: pick, convert and store them in a GitHub Release.

They come from the TEST speakers of the generated-fakes set (notebooks/make_fakes_kaggle.ipynb), so
no version has trained on them. Never F5-TTS (non-commercial) and never In-the-Wild (real public
figures). They were picked by hand to show version 1 both right and wrong, so they are not a score.

Usage:  python -m scripts.publish_samples            # build/samples and web/data/samples.json
        python -m scripts.publish_samples --publish  # and the release that the website reads
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess

import soundfile as sf

from data.splits import read_split_file
from utils.config import resolve_path

RELEASE = "samples-v1"
SOURCE = "data/raw/generated_fakes"
MAKERS = {"chatterbox": "Chatterbox", "qwen3": "Qwen3-TTS"}
CLIPS = ["real/ls3575/ls3575_real_03", "fake/ls84/ls84_03_chatterbox", "fake/ls652/ls652_00_qwen3",
         "real/ls7021/ls7021_real_08", "fake/ls908/ls908_00_qwen3", "fake/ls1580/ls1580_01_chatterbox"]
NOTES = """\
Six short clips for the website's "try a sample" buttons.

**The fake ones are synthetic. The speakers never said those words.**

- Real speech: [LibriSpeech](https://www.openslr.org/12/) (Panayotov et al., 2015),
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: silence trimmed, loudness and
  band limit set, MP3 round trip, converted to WAV.
- Fakes: LibriSpeech voices cloned with [Chatterbox](https://huggingface.co/ResembleAI/chatterbox)
  (MIT) and [Qwen3-TTS](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base) (Apache-2.0).

{table}
"""


def build() -> list[dict]:
    out = resolve_path("build/samples")
    out.mkdir(parents=True, exist_ok=True)
    splits = read_split_file(resolve_path(SOURCE) / "splits.csv")
    clips = []
    for letter, source in zip("abcdef", CLIPS):
        kind, speaker, name = source.split("/")
        if splits[speaker] != "test":
            raise ValueError(f"{speaker} is not a test speaker")
        wave, rate = sf.read(resolve_path(SOURCE) / f"{source}.flac", dtype="int16")
        path = out / f"{letter}.wav"
        sf.write(path, wave, rate, subtype="PCM_16")
        data = path.read_bytes()
        clips.append({"id": letter, "file": path.name, "bytes": len(data),
                      "sha256": hashlib.sha256(data).hexdigest(),
                      "seconds": round(len(wave) / rate, 1), "truth": kind.upper(),
                      "speaker": speaker.removeprefix("ls"),
                      "maker": None if kind == "real" else MAKERS[name.rsplit("_", 1)[1]]})
    manifest = resolve_path("web/data/samples.json")
    manifest.write_text(json.dumps({"release": RELEASE, "clips": clips}, indent=2) + "\n")
    return clips


def publish(clips: list[dict]) -> str:
    repo = json.loads(resolve_path("web/lib/model.json").read_text())["repo"]
    table = "\n".join(["| File | What it is | LibriSpeech speaker |", "|---|---|---|"] + [
        f"| {c['file']} | {'real' if not c['maker'] else 'fake, ' + c['maker']} | {c['speaker']} |"
        for c in clips])
    return subprocess.run(
        ["gh", "release", "create", RELEASE, "--repo", repo, "--title", "Website sample clips",
         "--latest=false", "--notes", NOTES.format(table=table),
         *(str(resolve_path("build/samples") / c["file"]) for c in clips)],
        check=True, text=True, capture_output=True).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    clips = build()
    for clip in clips:
        print(clip["file"], clip["truth"], clip["maker"] or "", f"{clip['seconds']} s")
    if args.publish:
        print("Published:", publish(clips))


if __name__ == "__main__":
    main()
