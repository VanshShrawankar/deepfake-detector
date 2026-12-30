"""Turn the raw clips into a dataset the project can read, and zip it.

A detector must not be able to tell real from fake by how a file was made. Real and fake clips
go through exactly the same steps: mono, 16 kHz, silence trimmed, same loudness, same band limit,
same MP3 pass, FLAC.

That alone is not enough, because LibriSpeech was itself made from MP3 files. In a test, a simple
classifier still found that earlier MP3 pass 67% of the time after the shared steps (50% is
guessing). So clips that were never an MP3 (the clones and your own recordings) first get a pass
like LibriVox's. Then it found 52%, also when the bitrate was not the original one.

Usage:  python -m fakes.package --work work --out generated-fakes
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from data.audio import load_audio, resample
from fakes.prepare import OWN_SPEAKER, SAMPLE_RATE
from utils.runtime import get_logger, log_progress

log = get_logger()
LOUDNESS = 10 ** (-23 / 20)   # RMS
ORIGINAL_MP3 = (44100, 0.7)   # sample rate and compression level; about 128 kbps, like LibriVox
SHARED_MP3 = (16000, 0.7)     # about 57 kbps
SHARED_BAND = 15000           # sample rate: cuts at 7.5 kHz, below where resamplers differ
MIN_WORD_MATCH = 0.7
CREDITS = {
    "chatterbox": "Chatterbox (Resemble AI), MIT. Every clip carries its inaudible Perth\n"
                  "    watermark, so use these clips for TESTING ONLY, never for training. splits.csv\n"
                  "    says so too, and only test speakers were cloned with it.",
    "f5": "F5-TTS v1 Base (SWivid), weights CC BY-NC 4.0: non-commercial use only.",
    "qwen3": "Qwen3-TTS 12Hz 0.6B Base (Alibaba Qwen), Apache-2.0.",
}


def mp3_pass(wave: np.ndarray, rate: int, level: float) -> np.ndarray:
    """Encode as MP3 at ``rate`` and decode again. Leaves a few ms of padding at the ends."""
    signal = resample(wave, SAMPLE_RATE, rate)
    signal = signal * min(1.0, 0.95 / np.abs(signal).max())
    buffer = io.BytesIO()
    sf.write(buffer, signal, rate, format="MP3", subtype="MPEG_LAYER_III",
             bitrate_mode="CONSTANT", compression_level=level)
    buffer.seek(0)
    return resample(sf.read(buffer, dtype="float32")[0], rate, SAMPLE_RATE)


def finish(wave: np.ndarray, was_mp3: bool) -> np.ndarray:
    """Give every clip the same processing history."""
    if not was_mp3:
        wave = mp3_pass(tidy(wave), *ORIGINAL_MP3)
    wave = resample(resample(tidy(wave), SAMPLE_RATE, SHARED_BAND), SHARED_BAND, SAMPLE_RATE)
    return tidy(mp3_pass(wave, *SHARED_MP3))


def tidy(wave: np.ndarray, keep_seconds: float = 0.1) -> np.ndarray:
    """Trim silence at both ends and set a common loudness, without clipping."""
    hop = SAMPLE_RATE // 100
    frames = wave[:len(wave) // hop * hop].reshape(-1, hop)
    level = np.sqrt((frames ** 2).mean(axis=1))
    loud = np.flatnonzero(level > level.max() * 0.02)  # 34 dB below the loudest moment
    keep = int(keep_seconds * SAMPLE_RATE)
    wave = wave[max(0, loud[0] * hop - keep):(loud[-1] + 1) * hop + keep]
    wave = wave * (LOUDNESS / np.sqrt(np.mean(wave ** 2)))
    return wave * min(1.0, 0.99 / np.abs(wave).max())


def readme(rows: list[dict]) -> str:
    counts = Counter(row["generator"] for row in rows)
    lines = ["Voice deepfake test set for research. Keep it private.", "",
             "The clips in fake/ are SYNTHETIC. The people named by the speaker ids never said them.", "",
             "Real voices", "  LibriSpeech test-clean and dev-clean (Panayotov et al., 2015), CC BY 4.0,",
             "  https://www.openslr.org/12/. Changes: silence trimmed, loudness and band",
             "  limit set, MP3 round trip, converted."]
    if any(row["speaker"] == OWN_SPEAKER for row in rows):
        lines.append(f"  Speaker '{OWN_SPEAKER}': the dataset owner's own recordings.")
    lines += ["", "Fake voices"]
    lines += [f"  {name}: {counts[name]} clips. {text}" for name, text in CREDITS.items() if counts[name]]
    lines += ["", "Because of F5-TTS, use the whole set for non-commercial research only."
              if counts["f5"] else "", ""]
    return "\n".join(lines)


def package(work: Path, out: Path, check_words: bool = True) -> list[dict]:
    """Write ``out`` and ``out.zip``; return the rows of meta.csv."""
    plan = json.loads((work / "plan.json").read_text())
    speakers = plan["speakers"]
    transcribe = None
    if check_words:
        from fakes.asr import Transcriber, word_match
        transcribe = Transcriber()

    clips: dict[str, list] = defaultdict(list)  # speaker -> [(generator, clip id, wave)]
    dropped = Counter()
    made = [(path.parent.name, clip, path) for clip in plan["clips"]
            for path in sorted((work / "fake").glob(f"*/{clip['id']}.wav"))]
    for generator, clip, path in log_progress(made, "checking clones"):
        wave = finish(load_audio(path, SAMPLE_RATE), was_mp3=False)
        if transcribe:
            heard = transcribe(wave)
            if word_match(clip["text"], heard) < MIN_WORD_MATCH:
                dropped[generator] += 1
                log.warning("Dropped %s/%s: should say %r, sounds like %r", generator, clip["id"],
                            clip["text"], heard[:120])
                continue
        clips[clip["speaker"]].append((generator, clip["id"], wave))

    shutil.rmtree(out, ignore_errors=True)
    rows = []

    def add(label: str, speaker: str, name: str, generator: str, wave: np.ndarray) -> None:
        file = Path("fake" if label == "spoof" else "real") / speaker / f"{name}.flac"
        (out / file).parent.mkdir(parents=True, exist_ok=True)
        sf.write(out / file, wave, SAMPLE_RATE, subtype="PCM_16")
        rows.append({"file": str(file), "speaker": speaker, "label": label, "generator": generator})

    for speaker in speakers:
        # As many real clips as fakes, so nobody's voice is itself a hint.
        real = sorted((work / "real" / speaker).glob("*.wav"))[:len(clips[speaker])]
        if not real:
            log.warning("No usable clones of %s, left out", speaker)
            continue
        for path in real:
            add("bona-fide", speaker, path.stem, "none",
                finish(load_audio(path, SAMPLE_RATE),
                       was_mp3=speakers[speaker]["source"] == "LibriSpeech"))
        for generator, name, wave in clips[speaker]:
            add("spoof", speaker, f"{name}_{generator}", generator, wave)
    if not rows:
        raise SystemExit("No usable clones were made, so there is no dataset to save.")

    with open(out / "meta.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, ["file", "speaker", "label", "generator"])
        writer.writeheader()
        writer.writerows(rows)
    shutil.copy2(work / "splits.csv", out)
    (out / "README.txt").write_text(readme(rows))
    archive = out.with_name(out.name + ".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as z:  # FLAC is already compressed
        for path in sorted(p for p in out.rglob("*") if p.is_file()):
            z.write(path, path.relative_to(out))
    if dropped:
        log.info("Dropped for saying the wrong words: %s", dict(dropped))
    log.info("Clips: %s | wrote %s (%.0f MB)", dict(Counter(r["generator"] for r in rows)), archive,
             archive.stat().st_size / 1e6)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-word-check", action="store_true")
    args = parser.parse_args()
    package(args.work, args.out, not args.no_word_check)


if __name__ == "__main__":
    main()
