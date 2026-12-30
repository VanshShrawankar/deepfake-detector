"""Build the Indian Voices set: real and cloned speech in six Indian languages and Indian English.

Every source downloads without a login, and its licence allows research use:

  Marathi, Tamil, Telugu, Gujarati, Bengali   Google's crowdsourced speech on OpenSLR, CC BY-SA 4.0
  Hindi                                       Google FLEURS, CC BY 4.0. It does not say who speaks, so
                                              all of it is for testing.
  Indian English                              the Indian speakers of CMU ARCTIC, free for any use

Only these speakers are cloned. A clone reads a sentence that is not among the real clips of its speaker:

  knnvc, openvoice   MMS-TTS reads the sentence, and the speech is converted to the speaker's voice.
                     For Indian English another Indian speaker's recording is converted instead: an
                     American voice would make the accent a sign of a fake.
  chatterbox         only clones test speakers, because it watermarks its output. Zero-shot
                     text-to-speech for Hindi and English, voice conversion for the rest.

Usage, each step safe to run again:

  python -m fakes.indian prepare --work work
  python -m fakes.indian convert --work work --knnvc KNN_VC_REPO --openvoice OPENVOICE_REPO
  env_chatterbox/bin/python fakes/clone_indian_chatterbox.py --work work
  python -m fakes.indian package --work work --out data/raw/indian_voices
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import shutil
import sys
import tarfile
import threading
import urllib.request
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from data.audio import load_audio, resample
from data.splits import TEST_ONLY_GENERATORS, assign_speakers, write_split_file
from utils.runtime import get_logger, log_progress, write_json

log = get_logger()
RATE = 16000
SLR = "https://openslr.elda.org/resources"
# language -> archives: (zip, the list of sentences, or None if it is inside the zip)
OPENSLR = {
    "mr": [("64/mr_in_female.zip", "64/line_index.tsv")],
    "ta": [("65/ta_in_female.zip", "65/line_index_female.tsv"),
           ("65/ta_in_male.zip", "65/line_index_male.tsv")],
    "te": [("66/te_in_female.zip", "66/line_index_female.tsv"),
           ("66/te_in_male.zip", "66/line_index_male.tsv")],
    "gu": [("78/gu_in_female.zip", "78/line_index_female.tsv"),
           ("78/gu_in_male.zip", "78/line_index_male.tsv")],
    "bn": [("37/bn_in.zip", None)],
}
FLEURS = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/hi_in"
ARCTIC = "http://festvox.org/cmu_arctic/packed/cmu_us_{}_arctic.tar.bz2"
ARCTIC_SPEAKERS = ("aup", "axb", "gka", "ksp", "rxr", "slp")
MMS = {"mr": "mar", "ta": "tam", "te": "tel", "gu": "guj", "bn": "ben", "hi": "hin"}
LANGUAGES = {"mr": "Marathi", "ta": "Tamil", "te": "Telugu", "gu": "Gujarati", "bn": "Bengali",
             "hi": "Hindi", "en": "Indian English"}
CONVERTERS = ("knnvc", "openvoice")
TEST_ONLY = "chatterbox"
assert TEST_ONLY in TEST_ONLY_GENERATORS
SECONDS = (2.5, 14.0)
HINDI = "hi_fleurs"  # stands for all FLEURS voices, which have no names


# Sources -------------------------------------------------------------------------------------------

def fetch(url: str, path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout=60) as reply, open(part, "wb") as f:
                    shutil.copyfileobj(reply, f)
                    size = reply.headers.get("Content-Length")
                if size and part.stat().st_size != int(size):
                    raise OSError(f"{url} was cut off")
                break
            except OSError:
                if attempt == 3:
                    raise
        part.replace(path)
    return path


def usable(text: str) -> bool:
    """Digits and Latin letters would be read wrongly by the text-to-speech models."""
    return 4 <= len(text.split()) <= 18 and not any(c.isdigit() or c.isascii() and c.isalpha()
                                                   for c in text)


def openslr(language: str, cache: Path) -> dict[str, list[dict]]:
    """speaker -> [{text, archive, member}], read from the lists without downloading the audio."""
    from scripts.sample_in_the_wild import RemoteFile
    speakers = defaultdict(list)
    for archive, listing in OPENSLR[language]:
        url = f"{SLR}/{archive}"
        with zipfile.ZipFile(io.BufferedReader(RemoteFile(url), 256 * 1024)) as z:
            members = {Path(n).stem: n for n in z.namelist() if n.endswith(".wav")}
            if listing:
                text = fetch(f"{SLR}/{listing}", cache / listing).read_text(encoding="utf-8")
            else:
                text = z.read(next(n for n in z.namelist() if n.endswith("line_index.tsv"))).decode()
        for line in text.splitlines():
            clip, *_, sentence = (part.strip() for part in line.split("\t"))
            clip = clip.removesuffix(".wav")
            if clip in members and usable(sentence):
                speakers[f"{language}_{clip.split('_')[1]}"].append(
                    {"text": sentence, "archive": url, "member": members[clip]})
    return speakers


def fetch_members(clips: list[dict], workers: int = 8) -> None:
    """Read single WAV files out of the remote zips."""
    from scripts.sample_in_the_wild import RemoteFile
    local = threading.local()

    def one(clip: dict) -> None:
        target = clip["path"]
        if target.exists():
            return
        archives = local.__dict__.setdefault("archives", {})
        if clip["archive"] not in archives:
            archives[clip["archive"]] = zipfile.ZipFile(
                io.BufferedReader(RemoteFile(clip["archive"]), 256 * 1024))
        wave, rate = sf.read(io.BytesIO(archives[clip["archive"]].read(clip["member"])),
                             dtype="float32", always_2d=True)
        save(target, resample(np.ascontiguousarray(wave.mean(axis=1)), rate, RATE))

    with ThreadPoolExecutor(workers) as pool:
        for n, _ in enumerate(pool.map(one, clips), 1):
            if n % 200 == 0 or n == len(clips):
                log.info("downloaded %d/%d clips", n, len(clips))


def save(path: Path, wave: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    sf.write(tmp, wave, RATE, format="WAV", subtype="PCM_16")
    tmp.replace(path)


def arctic(cache: Path) -> dict[str, list[dict]]:
    speakers = {}
    for name in ARCTIC_SPEAKERS:
        clips, texts = [], {}
        with tarfile.open(fetch(ARCTIC.format(name), cache / f"{name}.tar.bz2")) as tar:
            waves = {}
            for item in tar:
                if item.name.endswith("txt.done.data"):
                    for line in tar.extractfile(item).read().decode().splitlines():
                        head, text, _ = line.split('"', 2)
                        texts[head.split()[1]] = text
                elif item.isfile() and "/wav/" in item.name and item.name.endswith(".wav"):
                    waves[Path(item.name).stem] = tar.extractfile(item).read()
        for clip in sorted(set(waves) & set(texts)):
            path = cache / "arctic" / name / f"{clip}.wav"
            if not path.exists():
                wave, rate = sf.read(io.BytesIO(waves[clip]), dtype="float32", always_2d=True)
                save(path, resample(np.ascontiguousarray(wave.mean(axis=1)), rate, RATE))
            clips.append({"text": texts[clip], "path": path, "sentence": clip})
        speakers[f"en_{name}"] = clips
    return speakers


def fleurs(cache: Path) -> list[dict]:
    clips = []
    texts = {}
    with open(fetch(f"{FLEURS}/test.tsv", cache / "hi_test.tsv"), encoding="utf-8", newline="") as f:
        for sentence, file, raw, *_ in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            texts[Path(file).stem] = (sentence, raw)
    with tarfile.open(fetch(f"{FLEURS}/audio/test.tar.gz", cache / "hi_test.tar.gz")) as tar:
        for item in tar:
            stem = Path(item.name).stem
            if item.isfile() and stem in texts:
                path = cache / "fleurs" / f"{stem}.wav"
                if not path.exists():
                    wave, rate = sf.read(io.BytesIO(tar.extractfile(item).read()), dtype="float32",
                                         always_2d=True)
                    save(path, resample(np.ascontiguousarray(wave.mean(axis=1)), rate, RATE))
                sentence, raw = texts[stem]
                clips.append({"text": raw, "path": path, "sentence": sentence})
    return sorted(clips, key=lambda c: c["path"].name)


# Plan ----------------------------------------------------------------------------------------------

def duration(path: Path) -> float:
    return sf.info(path).duration


def prepare(work: Path, per_language: int = 14, per_model: int = 9, hindi: int = 40,
            n_refs: int = 6, languages: tuple[str, ...] = tuple(LANGUAGES), seed: int = 42) -> dict:
    """Choose speakers and sentences, download the real clips and write ``plan.json``."""
    rng = np.random.default_rng(seed)
    cache = work / "cache"
    plan = {"seed": seed, "speakers": {}, "real": [], "fakes": []}
    splits: dict[str, str] = {}

    def add_speaker(name: str, language: str, clips: list[dict], fake_sources) -> None:
        """``fake_sources(k)`` yields k (text, source recording or None) pairs."""
        test = splits[name] == "test"
        models = CONVERTERS + ((TEST_ONLY,) if test else ())
        refs, real = clips[:n_refs], clips[n_refs:n_refs + per_model * len(models)]
        plan["speakers"][name] = {"language": language, "split": splits[name],
                                  "refs": [str(c["path"].relative_to(work)) for c in refs],
                                  "ref_text": refs[0]["text"]}
        plan["real"] += [{"id": f"{name}_real_{i:02d}", "speaker": name,
                          "path": str(c["path"].relative_to(work))} for i, c in enumerate(real)]
        texts = fake_sources(len(models) * per_model)
        for i, (text, source) in enumerate(texts):
            plan["fakes"].append({"id": f"{name}_{i:02d}", "speaker": name, "language": language,
                                  "model": models[i % len(models)], "text": text, "source": source})

    for language in (code for code in languages if code in OPENSLR):
        corpus = openslr(language, cache)
        needed = n_refs + per_model * (len(CONVERTERS) + 1)
        able = sorted(s for s, clips in corpus.items() if len(clips) >= needed + 6)
        chosen = sorted(str(s) for s in rng.permutation(able)[:per_language])
        splits |= assign_speakers(dict.fromkeys(chosen, 1), seed)
        picked = {}
        for name in chosen:  # a few spare clips, because some are too short or too long
            order = rng.permutation(len(corpus[name]))[:needed + 6]
            picked[name] = [dict(corpus[name][i], path=cache / language / name
                                 / f"{Path(corpus[name][i]['member']).stem}.wav") for i in order]
        fetch_members([c for clips in picked.values() for c in clips])
        everything = sorted({c["text"] for clips in corpus.values() for c in clips})
        for name in chosen:
            clips = [c for c in picked[name] if SECONDS[0] <= duration(c["path"]) <= SECONDS[1]]
            own = {c["text"] for c in picked[name]}
            others = [t for t in everything if t not in own]
            add_speaker(name, language, clips, lambda k, others=others: [
                (others[i], None) for i in rng.choice(len(others), k, replace=False)])
        log.info("%s: %d speakers", LANGUAGES[language], len(chosen))

    if "en" in languages:
        corpus = arctic(cache)
        splits |= assign_speakers(dict.fromkeys(corpus, 1), seed)
        for name, clips in corpus.items():
            clips = [clips[i] for i in rng.permutation(len(clips))]
            clips = [c for c in clips if SECONDS[0] <= duration(c["path"]) <= SECONDS[1]]
            mine = {c["sentence"] for c in clips[:n_refs + 3 * per_model]}
            # Only borrow a voice from the same split, so nobody is heard in two of them.
            lenders = [s for s in corpus if s != name and splits[s] == splits[name]] or [name]
            pool = [c for s in lenders for c in corpus[s] if c["sentence"] not in mine
                    and SECONDS[0] <= duration(c["path"]) <= SECONDS[1]]
            add_speaker(name, "en", clips, lambda k, pool=pool: [
                (pool[i]["text"], str(pool[i]["path"].relative_to(work)))
                for i in rng.choice(len(pool), k, replace=False)])

    if "hi" in languages:
        # No names, so nobody can be kept apart: test only, and every clone has its own reference.
        clips = fleurs(cache)
        order = [clips[i] for i in rng.permutation(len(clips))
                 if SECONDS[0] <= duration(clips[i]["path"]) <= SECONDS[1]]
        refs, rest = order[:hindi], order[hindi:]
        splits[HINDI] = "test"
        plan["speakers"][HINDI] = {"language": "hi", "split": "test", "refs": [], "ref_text": ""}
        plan["real"] += [{"id": f"{HINDI}_real_{i:03d}", "speaker": HINDI,
                          "path": str(c["path"].relative_to(work))}
                         for i, c in enumerate(rest[:3 * hindi])]
        spoken = {c["sentence"] for c in rest[:3 * hindi]}
        texts = sorted({c["text"] for c in clips if c["sentence"] not in spoken and usable(c["text"])})
        for i in range(3 * hindi):
            ref = refs[i % hindi]
            choices = [t for t in texts if t != ref["text"]]
            plan["fakes"].append({"id": f"{HINDI}_{i:03d}", "speaker": HINDI, "language": "hi",
                                  "model": (*CONVERTERS, TEST_ONLY)[i // hindi],
                                  "text": choices[int(rng.integers(len(choices)))], "source": None,
                                  "refs": [str(ref["path"].relative_to(work))],
                                  "ref_text": ref["text"]})
    old = work / "plan.json"
    if old.exists() and json.loads(old.read_text()) != plan:
        log.warning("The settings changed, so the clones made with the old ones are deleted")
        for folder in ("fake", "spoken"):
            shutil.rmtree(work / folder, ignore_errors=True)
    write_split_file(work / "splits.csv", splits, [TEST_ONLY])
    write_json(plan, old)
    log.info("%d named speakers, %d real clips, %d fakes to make",
             len(plan["speakers"]) - (HINDI in plan["speakers"]), len(plan["real"]), len(plan["fakes"]))
    return plan


# Clones --------------------------------------------------------------------------------------------

def read_aloud(work: Path, plan: dict) -> None:
    """MMS-TTS (Meta, CC BY-NC 4.0) reads every sentence that has no recording to start from."""
    import torch
    from transformers import AutoTokenizer, VitsModel
    for language, code in MMS.items():
        todo = [f for f in plan["fakes"] if f["language"] == language and not f["source"]
                and not (work / "spoken" / f"{f['id']}.wav").exists()]
        if not todo:
            continue
        name = f"facebook/mms-tts-{code}"
        tokenizer, model = AutoTokenizer.from_pretrained(name), VitsModel.from_pretrained(name).eval()
        for n, fake in enumerate(log_progress(todo, f"reading {LANGUAGES[language]}")):
            torch.manual_seed(plan["seed"] * 100003 + n)
            inputs = tokenizer(fake["text"], return_tensors="pt")
            if inputs["input_ids"].shape[1] < 8:
                log.warning("Nothing readable in %s", fake["id"])
                continue
            with torch.no_grad():
                wave = model(**inputs).waveform[0].numpy()
            save(work / "spoken" / f"{fake['id']}.wav", wave / max(1.0, np.abs(wave).max()))


class KnnVC:
    """kNN-VC (Baas et al., MIT): rebuilds speech from the closest moments of the target's speech."""

    def __init__(self, repo: Path, device: str):
        import torch
        sys.path.insert(0, str(repo))
        import hubconf
        # Its loader insists on CUDA or CPU, so load there and move.
        start = device if device == "cuda" else "cpu"
        self.model = hubconf.knn_vc(pretrained=True, progress=False, prematched=True, device=start)
        if device != start:
            self.model.to(device)
            self.model.weighting = self.model.weighting.float().to(device)
            self.model.device = torch.device(device)
        self.voices: dict[tuple, object] = {}

    def __call__(self, source: Path, refs: list[Path]) -> tuple[np.ndarray, int]:
        import torch
        key = tuple(refs)
        if key not in self.voices:
            self.voices = {key: self.model.get_matching_set(
                [torch.from_numpy(load_audio(r, RATE))[None] for r in refs], vad_trigger_level=0)}
        query = self.model.get_features(torch.from_numpy(load_audio(source, RATE))[None])
        return self.model.match(query, self.voices[key], topk=4).numpy(), RATE


class OpenVoice:
    """OpenVoice V2 tone converter (MyShell, MIT). Used without its optional watermark."""

    def __init__(self, repo: Path, device: str):
        import torch
        from huggingface_hub import hf_hub_download
        sys.path.insert(0, str(repo))
        if not hasattr(torch.jit, "script"):  # gone from new PyTorch; it was only a speed-up
            torch.jit.script = lambda function: function
        from openvoice import utils
        from openvoice.mel_processing import spectrogram_torch
        from openvoice.models import SynthesizerTrn
        files = [hf_hub_download("myshell-ai/OpenVoiceV2", f"converter/{n}")
                 for n in ("config.json", "checkpoint.pth")]
        self.hps = utils.get_hparams_from_file(files[0])
        self.model = SynthesizerTrn(len(getattr(self.hps, "symbols", [])),
                                    self.hps.data.filter_length // 2 + 1,
                                    n_speakers=self.hps.data.n_speakers, **self.hps.model)
        self.model.load_state_dict(torch.load(files[1], map_location="cpu",
                                              weights_only=True)["model"], strict=False)
        self.model.to(device).eval()
        self.device, self.spectrogram = device, spectrogram_torch
        self.voices: dict[tuple, object] = {}

    def _spectrogram(self, path: Path):
        import torch
        d = self.hps.data
        wave = torch.from_numpy(load_audio(path, d.sampling_rate))[None]
        return self.spectrogram(wave, d.filter_length, d.sampling_rate, d.hop_length, d.win_length,
                                center=False).to(self.device)

    def _voice(self, paths: list[Path]):
        import torch
        key = tuple(paths)
        if key not in self.voices:
            self.voices[key] = torch.stack([
                self.model.ref_enc(self._spectrogram(p).transpose(1, 2)).unsqueeze(-1)
                for p in paths]).mean(0)
        return self.voices[key]

    def __call__(self, source: Path, refs: list[Path]) -> tuple[np.ndarray, int]:
        import torch
        with torch.no_grad():
            spec = self._spectrogram(source)
            wave = self.model.voice_conversion(
                spec, torch.tensor([spec.size(-1)], device=self.device),
                sid_src=self._voice([source]), sid_tgt=self._voice(refs), tau=0.3)[0][0, 0]
        return wave.cpu().float().numpy(), self.hps.data.sampling_rate


def convert(work: Path, repos: dict[str, Path], device: str) -> None:
    import torch
    plan = json.loads((work / "plan.json").read_text())
    read_aloud(work, plan)
    for name, build in (("knnvc", KnnVC), ("openvoice", OpenVoice)):
        todo = [f for f in plan["fakes"] if f["model"] == name
                and not (work / "fake" / name / f"{f['id']}.wav").exists()]
        if not todo:
            continue
        model = build(repos[name], device)
        for n, fake in enumerate(log_progress(todo, f"converting with {name}")):
            source = work / (fake["source"] or f"spoken/{fake['id']}.wav")
            if not source.exists():
                continue
            torch.manual_seed(plan["seed"] * 100003 + n)
            refs = fake.get("refs") or plan["speakers"][fake["speaker"]]["refs"]
            wave, rate = model(source, [work / r for r in refs])
            if not np.isfinite(wave).all() or np.sqrt(np.mean(wave ** 2)) < 0.003:
                log.warning("%s: unusable output for %s", name, fake["id"])
                continue
            save(work / "fake" / name / f"{fake['id']}.wav",
                 resample(wave / max(1.0, np.abs(wave).max()), rate, RATE))
        del model


# Package -------------------------------------------------------------------------------------------

README = """Indian Voices: a voice deepfake test set for research. Keep it private.

The clips in fake/ are SYNTHETIC. The people named by the speaker ids never said them.

Real voices (silence trimmed, loudness and band limit set, MP3 round trips, converted)
  mr, ta, te, gu, bn  Google crowdsourced speech, OpenSLR 64, 65, 66, 78 and 37, CC BY-SA 4.0
  hi                  Google FLEURS, CC BY 4.0
  en                  CMU ARCTIC, Indian speakers aup, axb, gka, ksp, rxr and slp, free licence
Fake voices
  knnvc, openvoice    MMS-TTS (Meta, CC BY-NC 4.0) or an ARCTIC recording, converted with kNN-VC (MIT)
                      or OpenVoice V2 (MIT)
  chatterbox          Chatterbox Multilingual (Resemble AI, MIT). Watermarked: for TESTING ONLY.

Because of MMS-TTS, use the whole set for non-commercial research only.
"""


def package(work: Path, out: Path) -> list[dict]:
    """The same processing for real and fake, equal counts per speaker, and a zip for Kaggle."""
    from fakes.package import finish
    plan = json.loads((work / "plan.json").read_text())
    fakes, real = defaultdict(list), defaultdict(list)
    for fake in plan["fakes"]:
        path = work / "fake" / fake["model"] / f"{fake['id']}.wav"
        if path.exists() and SECONDS[0] / 2 <= duration(path) <= 2 * SECONDS[1]:
            fakes[fake["speaker"]].append((fake["model"], fake["id"], path))
    for clip in plan["real"]:
        real[clip["speaker"]].append(("none", clip["id"], work / clip["path"]))
    shutil.rmtree(out, ignore_errors=True)
    rows, jobs = [], []
    for speaker, voice in plan["speakers"].items():
        n = min(len(real[speaker]), len(fakes[speaker]))
        if n < len(fakes[speaker]):
            log.info("%s: %d fakes but only %d real clips", speaker, len(fakes[speaker]), n)
        if n:
            jobs += [("bona-fide", speaker, voice["language"], *c) for c in real[speaker][:n]]
            jobs += [("spoof", speaker, voice["language"], *c) for c in fakes[speaker]]
    for label, speaker, language, generator, name, path in log_progress(jobs, "packaging"):
        folder = "fake" if label == "spoof" else "real"
        file = Path(folder) / speaker / f"{name}{'' if generator == 'none' else '_' + generator}.flac"
        (out / file).parent.mkdir(parents=True, exist_ok=True)
        sf.write(out / file, finish(load_audio(path, RATE), was_mp3=False), RATE, subtype="PCM_16")
        rows.append({"file": str(file), "speaker": speaker, "label": label, "generator": generator,
                     "language": language})
    with open(out / "meta.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    shutil.copy2(work / "splits.csv", out)
    (out / "README.txt").write_text(README)
    with zipfile.ZipFile(out.with_name(out.name + ".zip"), "w", zipfile.ZIP_STORED) as z:
        for path in sorted(p for p in out.rglob("*") if p.is_file()):
            z.write(path, path.relative_to(out))
    log.info("%s", dict(Counter((r["language"], r["generator"]) for r in rows)))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("prepare", "convert", "package"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--knnvc", type=Path)
    parser.add_argument("--openvoice", type=Path)
    parser.add_argument("--per-language", type=int, default=14)
    parser.add_argument("--per-model", type=int, default=9)
    parser.add_argument("--hindi", type=int, default=40)
    parser.add_argument("--languages", default=",".join(LANGUAGES))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.step == "prepare":
        prepare(args.work, args.per_language, args.per_model, args.hindi,
                languages=tuple(args.languages.split(",")))
    elif args.step == "convert":
        from utils.runtime import get_device
        convert(args.work, {"knnvc": args.knnvc.resolve(), "openvoice": args.openvoice.resolve()},
                str(get_device(args.device)))
    else:
        package(args.work, args.out)


if __name__ == "__main__":
    main()
