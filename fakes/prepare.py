"""Choose the real voices and plan which sentence each cloned voice will read.

Real voices come from LibriSpeech (CC BY 4.0), ``test-clean`` and ``dev-clean``. ASVspoof 2019
was made from VCTK, so VCTK speakers could be people the detector already knows. The two
LibriSpeech parts used here are also outside the audio wav2vec 2.0 was pretrained on.

Your own recordings can be added as one more speaker, called ``me``.

Every speaker is put in train, val or test here already, because models that watermark their
output (Chatterbox) may only be used for testing: they only clone the test speakers.

Writes ``real/<speaker>/*.wav``, ``refs/<speaker>.wav``, ``splits.csv`` and ``plan.json`` to the
work folder.
Only speakers in the plan are ever cloned.

Usage:  python -m fakes.prepare --librispeech LibriSpeech --work work --speakers 60
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf

from data.audio import load_audio
from data.splits import TEST_ONLY_GENERATORS, assign_speakers, write_split_file
from utils.runtime import get_logger, write_json

log = get_logger()
SAMPLE_RATE = 16000
PARTS = ("test-clean", "dev-clean")
REAL_SECONDS = (4.0, 12.0)
REF_SECONDS = (6.0, 11.0)      # long enough to copy a voice, short enough for every model
OWN_SPEAKER = "me"
OWN_SUFFIXES = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".webm", ".mp4", ".aac"}
SENTENCES = Path(__file__).with_name("sentences.txt")


def read_sentences() -> list[str]:
    return [line.strip() for line in SENTENCES.read_text().splitlines() if line.strip()]


def as_sentence(transcript: str) -> str:
    """LibriSpeech transcripts are in capitals, which some models would spell out."""
    text = transcript.strip().lower()
    return text[:1].upper() + text[1:] + ("" if text.endswith((".", "?", "!")) else ".")


def librispeech_speakers(root: Path) -> dict[str, dict]:
    """speaker id -> {sex, clips: [(path, transcript)]} for the parts that are on disk."""
    sexes = {}
    for line in (root / "SPEAKERS.TXT").read_text().splitlines():
        if not line.startswith(";"):
            speaker, sex, *_ = (field.strip() for field in line.split("|"))
            sexes[speaker] = sex
    speakers: dict[str, dict] = {}
    for part in PARTS:
        for listing in sorted((root / part).glob("*/*/*.trans.txt")):
            speaker = speakers.setdefault(listing.parts[-3],
                                          {"sex": sexes[listing.parts[-3]], "clips": []})
            for line in listing.read_text().splitlines():
                name, transcript = line.split(" ", 1)
                speaker["clips"].append((listing.parent / f"{name}.flac", transcript))
    if not speakers:
        raise FileNotFoundError(f"No LibriSpeech speech in {root}. Expected {' or '.join(PARTS)}.")
    return speakers


def choose_speakers(speakers: dict[str, dict], n: int, rng: np.random.Generator) -> list[str]:
    """Random speakers, half women and half men as far as possible."""
    by_sex = [[str(s) for s in rng.permutation(sorted(k for k, v in speakers.items()
                                                    if v["sex"] == sex))] for sex in "FM"]
    chosen = []
    while len(chosen) < n and any(by_sex):
        for group in by_sex:
            if group and len(chosen) < n:
                chosen.append(group.pop())
    if len(chosen) < n:
        log.warning("Only %d speakers are available, not %d", len(chosen), n)
    return chosen


def load_any(path: Path) -> np.ndarray:
    """Mono audio at 16 kHz. Phone recordings (M4A and the like) need the ``av`` package."""
    if path.suffix.lower() in {".wav", ".flac", ".mp3", ".ogg"}:
        return load_audio(path, SAMPLE_RATE)
    import av
    resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
    with av.open(str(path)) as container:
        frames = [part.to_ndarray().ravel() for frame in container.decode(audio=0)
                  for part in resampler.resample(frame)]
        frames += [part.to_ndarray().ravel() for part in resampler.resample(None)]
    return np.concatenate(frames).astype(np.float32)


def cut_at_pauses(wave: np.ndarray, shortest: float = 5.0, longest: float = 10.0) -> list[np.ndarray]:
    """Split a long recording at the quietest moment in each 5 to 10 second window."""
    hop = SAMPLE_RATE // 20
    pieces = []
    while len(wave) > longest * SAMPLE_RATE:
        first, last = int(shortest * SAMPLE_RATE), int(longest * SAMPLE_RATE)
        window = wave[first:last]
        frames = window[:len(window) // hop * hop].reshape(-1, hop)
        loudness = np.convolve((frames ** 2).mean(axis=1), np.ones(5) / 5, mode="valid")
        cut = first + (int(loudness.argmin()) + 2) * hop + hop // 2
        pieces.append(wave[:cut])
        wave = wave[cut:]
    if len(wave) >= REAL_SECONDS[0] * SAMPLE_RATE:
        pieces.append(wave)
    return pieces


def own_clips(folder: Path) -> list[np.ndarray]:
    paths = sorted(p for p in folder.rglob("*") if p.is_file()
                   and p.suffix.lower() in OWN_SUFFIXES and not p.name.startswith("."))
    clips = [piece for path in paths for piece in cut_at_pauses(load_any(path))]
    if len(clips) < 2:
        raise ValueError(f"{folder} needs at least 15 seconds of speech, better 2 minutes. "
                         f"Found {len(paths)} audio files with {len(clips)} usable pieces.")
    return clips


def prepare(work: Path, librispeech: Path, n_speakers: int, n_real: int, n_sentences: int,
            own: Path | None = None, seed: int = 42) -> dict:
    """Write the real clips, one reference per speaker and the plan."""
    sentences = read_sentences()
    if n_sentences > len(sentences):
        raise ValueError(f"Only {len(sentences)} sentences are available")
    rng = np.random.default_rng(seed)
    corpus = librispeech_speakers(librispeech)
    voices: dict[str, dict] = {}

    for speaker in choose_speakers(corpus, n_speakers, rng):
        clips = [corpus[speaker]["clips"][i] for i in rng.permutation(len(corpus[speaker]["clips"]))]
        seconds = {path: sf.info(path).duration for path, _ in clips}
        ref = next((c for c in clips if REF_SECONDS[0] <= seconds[c[0]] <= REF_SECONDS[1]), None)
        real = [c for c in clips if c is not ref
                and REAL_SECONDS[0] <= seconds[c[0]] <= REAL_SECONDS[1]][:n_real]
        if ref is None or not real:
            log.warning("Speaker %s has no clips of a suitable length, skipped", speaker)
            continue
        voices[f"ls{speaker}"] = {
            "source": "LibriSpeech", "ref_wave": load_audio(ref[0], SAMPLE_RATE),
            "ref_text": as_sentence(ref[1]),
            "real": [load_audio(path, SAMPLE_RATE) for path, _ in real]}

    if own is not None:
        from fakes.asr import Transcriber
        clips = own_clips(own)
        order = rng.permutation(len(clips))
        # The longest of a few candidates: a very short reference gives a poor clone.
        ref_index = max(order[:5], key=lambda i: len(clips[i]))
        voices[OWN_SPEAKER] = {
            "source": "own recordings", "ref_wave": clips[ref_index],
            "ref_text": Transcriber()(clips[ref_index]),
            "real": [clips[i] for i in order if i != ref_index][:n_real]}

    # Counts are equal on purpose: the split should not depend on how much someone recorded.
    splits = assign_speakers(dict.fromkeys(voices, 1), seed)
    plan = {"seed": seed, "test_only_models": list(TEST_ONLY_GENERATORS), "speakers": {},
            "clips": []}
    for name, voice in voices.items():
        plan["speakers"][name] = {"source": voice["source"], "split": splits[name],
                                  "ref": f"refs/{name}.wav",
                                  "ref_text": voice["ref_text"]}
    # Every speaker's first sentence, then every second one, and so on: if time runs out,
    # all speakers have about the same number of clips.
    picks = {name: rng.permutation(len(sentences))[:n_sentences] for name in voices}
    plan["clips"] = [{"id": f"{name}_{k:02d}", "speaker": name, "text": sentences[picks[name][k]]}
                     for k in range(n_sentences) for name in voices]
    plan_path = work / "plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        log.warning("The settings changed, so the clones made with the old ones are deleted")
        shutil.rmtree(work / "fake", ignore_errors=True)
    for folder in ("real", "refs"):
        shutil.rmtree(work / folder, ignore_errors=True)

    for name, voice in voices.items():
        ref_path = work / "refs" / f"{name}.wav"
        ref_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(ref_path, voice["ref_wave"], SAMPLE_RATE)
        for i, wave in enumerate(voice["real"]):
            path = work / "real" / name / f"{name}_real_{i:02d}.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(path, wave, SAMPLE_RATE)
    write_split_file(work / "splits.csv", splits, TEST_ONLY_GENERATORS)
    write_json(plan, plan_path)
    log.info("%d speakers, %d real clips, %d sentences to clone per model", len(voices),
             sum(len(v["real"]) for v in voices.values()), len(plan["clips"]))
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--librispeech", type=Path, required=True,
                        help="folder with SPEAKERS.TXT, test-clean and/or dev-clean")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--speakers", type=int, default=60)
    parser.add_argument("--real", type=int, default=15, help="real clips per speaker")
    parser.add_argument("--sentences", type=int, default=5, help="fakes per speaker and model")
    parser.add_argument("--own", type=Path, help="recordings of your own voice")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare(args.work, args.librispeech, args.speakers, args.real, args.sentences, args.own, args.seed)


if __name__ == "__main__":
    main()
