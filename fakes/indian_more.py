"""More Indian voices: more speakers, a collection nobody trained on, and text-to-speech fakes.

An addition to ``fakes/indian.py``, for what that set lacks. Everything downloads without a login:

  Real  Speech Accent Archive      58 speakers from India, reading the same English paragraph, CC BY-NC-SA
        L2-ARCTIC                  4 Hindi speakers of English, test only, CC BY-NC 4.0
        Google FLEURS              five more languages, test only and never for training, CC BY 4.0
  Fake  knnvc, openvoice           voice conversion, as before
        xtts                       XTTS-v2 reads a text in the speaker's voice (English and Hindi)
        mms                        MMS-TTS reads a text in its own voice: nobody is cloned
        chatterbox, piper          test only. Piper's voices were trained on recordings of the OpenSLR speakers,
                                   and only those of this project's test speakers are used.

Stock voices count as speakers, so an MMS voice is either in training or in the test, never in both.

  python -m fakes.indian_more prepare --work work --saa FOLDER --l2 FOLDER
  python -m fakes.indian_more speak --work work --knnvc KNN_VC_REPO --openvoice OPENVOICE_REPO
  env/bin/python fakes/clone_indian_tts.py --model xtts --work work      (and --model chatterbox)
  python -m fakes.indian_more package --work work --out data/raw/indian_more
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import tarfile
import io
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from data.audio import load_audio, resample
from data.splits import TEST_ONLY_GENERATORS, assign_speakers, read_split_file, write_split_file
from fakes.indian import (MMS, RATE, SECONDS, KnnVC, OpenVoice, arctic, duration, fetch, fetch_members,
                          openslr, save, usable)
from utils.config import resolve_path
from utils.runtime import get_logger, log_progress, write_json

log = get_logger()
FLEURS = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/{}_in"
PIPER = "https://huggingface.co/rhasspy/piper-voices/resolve/main/{0}/{1}/google/medium/{1}-google-medium.onnx"
PIPER_VOICES = {"mr": "mr_IN", "ta": "ta_IN", "te": "te_IN", "gu": "gu_IN", "bn": "bn_BD"}
L2_HINDI = ("ASI", "RRBI", "SVBI", "TNI")
MMS_TRAIN, MMS_TEST = ("ta", "te", "bn"), ("mr", "gu", "hi")
KIND = {"knnvc": "vc", "openvoice": "vc", "xtts": "tts", "mms": "tts", "chatterbox": "tts", "piper": "tts"}
# Written for this project: everyday sentences without names, money or instructions.
HINDI_TEXTS = """आज सुबह से हल्की बारिश हो रही है और हवा ठंडी है।
बगीचे में आम के पेड़ पर नए पत्ते आ गए हैं।
मुझे शाम को नदी के किनारे टहलना अच्छा लगता है।
रसोई में ताज़ी रोटी की खुशबू फैली हुई थी।
बच्चे मैदान में पतंग उड़ा रहे थे और हँस रहे थे।
पुस्तकालय में बहुत पुरानी और सुंदर किताबें रखी हैं।
गर्मी के मौसम में लोग ठंडा पानी ज़्यादा पीते हैं।
पहाड़ों पर सूरज धीरे धीरे निकल रहा था।
उसने खिड़की खोली तो चिड़ियों की आवाज़ सुनाई दी।
रेलगाड़ी समय पर स्टेशन पहुँची और सब लोग उतर गए।
कल रात आसमान में बहुत सारे तारे चमक रहे थे।
खेतों में गेहूँ की फसल पक कर सुनहरी हो गई है।
चाय में थोड़ी अदरक डालने से स्वाद अच्छा हो जाता है।
सड़क के दोनों ओर ऊँचे और घने पेड़ लगे हैं।
संगीत सुनते हुए काम करना उसे बहुत पसंद है।
तालाब का पानी इतना साफ था कि मछलियाँ दिख रही थीं।
सर्दियों में धूप में बैठना सबको अच्छा लगता है।
दीवार पर एक पुरानी घड़ी टिक टिक कर रही थी।
बाज़ार में आज ताज़े फल और सब्ज़ियाँ आई हैं।
वह रोज़ सुबह जल्दी उठकर व्यायाम करता है।
बिल्ली चुपचाप कुर्सी के नीचे सो रही थी।
समुद्र की लहरें किनारे से टकरा कर लौट जाती हैं।
इस कमरे की खिड़की से पूरा गाँव दिखाई देता है।
चित्रकार ने नीले और हरे रंग से सुंदर चित्र बनाया।
बादल घिर आए थे लेकिन बारिश नहीं हुई।
हमने पुराने किले के पास बैठ कर खाना खाया।
फूलों की दुकान के सामने तितलियाँ उड़ रही थीं।
रात को हवा तेज़ चली और दरवाज़ा अपने आप बंद हो गया।
यह रास्ता जंगल से होकर झील तक जाता है।
गाँव के मेले में झूले और मिठाइयों की दुकानें थीं।
शहर की सबसे पुरानी इमारत लाल पत्थर से बनी है।
उसकी साइकिल का रंग गहरा नीला है।
मोर बारिश से पहले पंख फैला कर नाचता है।
कुएँ का पानी गर्मियों में भी ठंडा रहता है।
नाव धीरे धीरे नदी के दूसरे किनारे पर पहुँची।
छत पर बैठ कर हमने डूबते सूरज को देखा।
मिट्टी के बर्तन में रखा दही गाढ़ा और मीठा था।
पतझड़ में पूरा रास्ता सूखे पत्तों से ढक जाता है।
बर्फ गिरने के बाद पहाड़ बिल्कुल सफेद हो गए।
घर के पीछे एक छोटा सा सब्ज़ियों का बगीचा है।""".splitlines()


def fleurs(language: str, part: str, cache: Path) -> list[dict]:
    base, texts, clips = FLEURS.format(language), {}, []
    with open(fetch(f"{base}/{part}.tsv", cache / f"{language}_{part}.tsv"), encoding="utf-8", newline="") as f:
        for sentence, file, raw, *_ in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            texts[Path(file).stem] = (sentence, raw)
    with tarfile.open(fetch(f"{base}/audio/{part}.tar.gz", cache / f"fleurs_{language}_{part}.tar.gz")) as tar:
        for item in tar:
            stem = Path(item.name).stem
            if item.isfile() and stem in texts:
                path = cache / f"fleurs_{language}" / f"{stem}.wav"
                if not path.exists():
                    wave, rate = sf.read(io.BytesIO(tar.extractfile(item).read()), dtype="float32", always_2d=True)
                    save(path, resample(np.ascontiguousarray(wave.mean(axis=1)), rate, RATE))
                clips.append({"text": texts[stem][1], "sentence": texts[stem][0], "path": path})
    return sorted(clips, key=lambda c: c["path"].name)


def cut(wave: np.ndarray, pieces: int = 4, rate: int = RATE) -> list[np.ndarray]:
    """Cut one long recording into ``pieces`` of similar length, at the quietest moment near each cut."""
    hop = rate // 50
    level = np.sqrt((wave[:len(wave) // hop * hop].reshape(-1, hop) ** 2).mean(axis=1))
    level = np.convolve(level, np.ones(7) / 7, mode="same")
    edges = [0]
    for i in range(1, pieces):
        middle = int(len(level) * i / pieces)
        around = slice(max(0, middle - 50), middle + 50)  # a second either way
        edges.append((around.start + int(np.argmin(level[around]))) * hop)
    return [wave[a:b] for a, b in zip(edges, [*edges[1:], len(wave)])]


def accent_archive(folder: Path, cache: Path) -> dict[str, dict]:
    """speaker -> {ref, real}. The longest quarter is the voice sample, the other three are test clips."""
    listing = next(folder.rglob("speakers_all.csv"))
    audio = {p.stem: p for p in folder.rglob("*.mp3")}
    speakers = {}
    with open(listing, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["country"].strip().lower() != "india" or row["filename"] not in audio:
                continue
            pieces = cut(load_audio(audio[row["filename"]], RATE))
            paths = []
            for i, piece in enumerate(pieces):
                paths.append(cache / "saa" / f"{row['filename']}_{i}.wav")
                if not paths[-1].exists():
                    save(paths[-1], piece)
            ref = max(paths, key=duration)
            speakers[f"en_saa_{row['filename']}"] = {"ref": ref, "real": [p for p in paths if p != ref]}
    return speakers


def l2_arctic(folder: Path, cache: Path) -> dict[str, list[Path]]:
    speakers = {}
    for name in L2_HINDI:
        found = sorted(p for p in folder.rglob("arctic_*.wav") if name in p.parts)
        clips = []
        for path in found[::12]:  # about 90 of 1,130
            target = cache / "l2" / f"{name}_{path.stem}.wav"
            if not target.exists():
                save(target, load_audio(path, RATE))
            clips.append(target)
        speakers[f"en_l2_{name.lower()}"] = clips
    return speakers


def prepare(work: Path, saa: Path, l2: Path, quick: bool = False, seed: int = 43) -> dict:
    """Choose the clips and sentences and write ``plan.json``. The same inputs give the same plan."""
    rng, cache = np.random.default_rng(seed), work / "cache"
    plan = {"seed": seed, "speakers": {}, "real": [], "fakes": []}
    old = read_split_file(resolve_path("splits/indian_voices.csv"))
    splits: dict[str, str] = {}

    def add_speaker(name, language, collection, split, refs=()):
        splits[name] = split
        plan["speakers"][name] = {"language": language, "collection": collection, "split": split,
                                  "refs": [str(Path(r).relative_to(work)) for r in refs]}

    def add_real(name, paths):
        plan["real"] += [{"id": f"{name}_real_{i:03d}", "speaker": name, "path": str(p.relative_to(work))}
                         for i, p in enumerate(paths)]

    def add_fake(name, model, text="", source=None, refs=None, language=None):
        number = sum(f["speaker"] == name for f in plan["fakes"])
        plan["fakes"].append({
            "id": f"{name}_{number:03d}", "speaker": name, "model": model, "text": text,
            "language": language or plan["speakers"][name]["language"],
            "source": str(source.relative_to(work)) if source else None,
            **({"refs": [str(r.relative_to(work)) for r in refs]} if refs else {})})

    def pick(items, k):
        return [items[i] for i in rng.choice(len(items), k, replace=k > len(items))]

    english = sorted({c["text"] for c in arctic(cache)["en_aup"] if 6 <= len(c["text"].split()) <= 14})
    # Different sentences in training and test.
    say = {"en": {"train": english[::2], "test": english[1::2]},
           "hi": {"train": HINDI_TEXTS[::2], "test": HINDI_TEXTS[1::2]}}

    # Indian English ---------------------------------------------------------------------------------
    archive = accent_archive(saa, cache)
    groups = assign_speakers({name: 1 for name in archive}, seed)
    # More test speakers than the usual 30%, because too few of them was the problem.
    train = sorted(s for s, g in groups.items() if g == "train")
    for name in pick(train, max(0, 30 - sum(g == "test" for g in groups.values()))):
        groups[name] = "test"
    names = sorted(archive)[:8] if quick else sorted(archive)
    for name in names:
        add_speaker(name, "en", "saa", groups[name], [archive[name]["ref"]])
        add_real(name, [p for p in archive[name]["real"] if SECONDS[0] <= duration(p) <= 2 * SECONDS[1]])
    for name in names:
        split = groups[name]
        lenders = [s for s in names if s != name and groups[s] == split] or [name]
        pool = [p for s in lenders for p in archive[s]["real"]]
        each = {"test": 2, "val": 1, "train": 1}[split]
        for model in ("knnvc", "openvoice"):
            for source in pick(pool, each):
                add_fake(name, model, source=source)
        part = "test" if split == "test" else "train"
        for model in ("xtts", *(("chatterbox",) if split == "test" else ())):
            for text in pick(say["en"][part], 2):
                add_fake(name, model, text)

    hindi = l2_arctic(l2, cache)
    for name, clips in hindi.items():
        order = pick(clips, len(clips))
        order = [c for c in dict.fromkeys(order) if SECONDS[0] <= duration(c) <= SECONDS[1]]
        add_speaker(name, "en", "l2arctic", "test", order[:5])
        add_real(name, order[5:9 if quick else 30])
    for name in hindi:
        pool = [work / r["path"] for r in plan["real"] if r["speaker"] in hindi and r["speaker"] != name]
        for model in ("knnvc", "openvoice"):
            for source in pick(pool, 1 if quick else 8):
                add_fake(name, model, source=source)
        for model in ("xtts", "chatterbox"):
            for text in pick(say["en"]["test"], 1 if quick else 8):
                add_fake(name, model, text)

    # FLEURS, never for training ---------------------------------------------------------------------
    sentences = {}
    for language in ("mr",) if quick else ("mr", "ta", "te", "gu", "bn"):
        clips = fleurs(language, "dev", cache)
        clips = [clips[i] for i in rng.permutation(len(clips)) if SECONDS[0] <= duration(clips[i]["path"]) <= SECONDS[1]]
        name, n = f"{language}_fleurs", 6 if quick else 60
        refs, real = clips[:12], clips[12:12 + n]
        add_speaker(name, language, "fleurs", "test")
        add_real(name, [c["path"] for c in real])
        spoken = {c["sentence"] for c in real}
        sentences[language] = sorted({c["text"] for c in clips if c["sentence"] not in spoken and usable(c["text"])})
        if len(sentences[language]) < 10:
            sentences[language] = sorted({c["text"] for c in clips if usable(c["text"])})
        for model in ("knnvc", "openvoice"):
            for ref, text in zip(pick(refs, 2 if quick else 12), pick(sentences[language], 2 if quick else 12)):
                add_fake(name, model, text, refs=[ref["path"]])
    clips = fleurs("hi", "dev", cache)
    clips = [c for c in clips if SECONDS[0] <= duration(c["path"]) <= SECONDS[1]]
    clips = [clips[i] for i in rng.permutation(len(clips))]
    add_speaker("hi_fleurs_dev", "hi", "fleurs", "test")
    n = 4 if quick else 40
    add_real("hi_fleurs_dev", [c["path"] for c in clips[20:20 + (6 if quick else 60)]])
    sentences["hi"] = HINDI_TEXTS[1::2]
    for ref, text in zip(pick(clips[:20], n), pick(sentences["hi"], n)):
        add_fake("hi_fleurs_dev", "xtts", text, refs=[ref["path"]])

    # Text-to-speech with stock voices -----------------------------------------------------------------
    for language in ("mr",) if quick else (*MMS_TRAIN, *MMS_TEST):
        split = "train" if language in MMS_TRAIN else "test"
        name = f"mms_{MMS[language]}"
        add_speaker(name, language, "stock", split)
        if split == "train":
            texts = sorted({c["text"] for s, found in openslr(language, cache).items()
                            if old.get(s) == "train" for c in found})
        else:
            texts = sentences[language]
        for text in pick(texts, 3 if quick else 60 if split == "train" else 30):
            add_fake(name, "mms", text)

    # The OpenSLR speakers of the first set -------------------------------------------------------------
    for language in ("mr",) if quick else tuple(PIPER_VOICES):
        corpus = openslr(language, cache)
        for name in sorted(s for s, g in old.items() if s in corpus and g in ("train", "test")):
            test = old[name] == "test"
            usual = [c for c in corpus[name]]
            refs = [dict(c, path=cache / language / name / f"{Path(c['member']).stem}.wav") for c in pick(usual, 4)]
            fetch_members(refs)
            add_speaker(name, language, "openslr", old[name], [r["path"] for r in refs])
            for text in pick(say["hi"]["test" if test else "train"], 2):
                add_fake(name, "xtts", text, language="hi")
            if test:
                for text in pick(sentences[language], 2 if quick else 8):
                    add_fake(name, "piper", text)
    write_split_file(work / "splits.csv", splits, list(TEST_ONLY_GENERATORS))
    write_json(plan, work / "plan.json")
    log.info("%d speakers, %d real clips, fakes: %s", len(splits), len(plan["real"]),
             dict(Counter((f["model"], splits[f["speaker"]]) for f in plan["fakes"])))
    return plan


def speak(work: Path, repos: dict[str, Path], device: str) -> None:
    """MMS-TTS, Piper and the two voice converters."""
    import torch
    from transformers import AutoTokenizer, VitsModel
    plan = json.loads((work / "plan.json").read_text())
    reads = [f for f in plan["fakes"] if f["model"] == "mms"
             or f["model"] in ("knnvc", "openvoice") and not f["source"]]
    for language in sorted({f["language"] for f in reads}):
        name = f"facebook/mms-tts-{MMS[language]}"
        tokenizer, model = AutoTokenizer.from_pretrained(name), VitsModel.from_pretrained(name).eval()
        for n, fake in enumerate(log_progress([f for f in reads if f["language"] == language], f"reading {language}")):
            out = work / ("fake/mms" if fake["model"] == "mms" else "spoken") / f"{fake['id']}.wav"
            inputs = tokenizer(fake["text"], return_tensors="pt")
            if out.exists() or inputs["input_ids"].shape[1] < 8:
                continue
            torch.manual_seed(plan["seed"] * 100003 + n)
            with torch.no_grad():
                wave = model(**inputs).waveform[0].numpy()
            save(out, wave / max(1.0, np.abs(wave).max()))
    piper(work, plan)
    for name, build in (("knnvc", KnnVC), ("openvoice", OpenVoice)):
        todo = [f for f in plan["fakes"] if f["model"] == name
                and not (work / "fake" / name / f"{f['id']}.wav").exists()]
        model = build(repos[name], device) if todo else None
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
            save(work / "fake" / name / f"{fake['id']}.wav", resample(wave / max(1.0, np.abs(wave).max()), rate, RATE))


def piper(work: Path, plan: dict) -> None:
    from piper import PiperVoice, SynthesisConfig
    todo = [f for f in plan["fakes"] if f["model"] == "piper"]
    for language in sorted({f["language"] for f in todo}):
        url = PIPER.format(language, PIPER_VOICES[language])
        config = fetch(url + ".json", work / "cache" / "piper" / f"{language}.onnx.json")
        voice = PiperVoice.load(fetch(url, work / "cache" / "piper" / f"{language}.onnx"), config)
        ids = {name.split("_")[-1].lstrip("0"): i for name, i in json.loads(config.read_text())["speaker_id_map"].items()}
        for fake in log_progress([f for f in todo if f["language"] == language], f"piper {language}"):
            out = work / "fake" / "piper" / f"{fake['id']}.wav"
            speaker = ids.get(fake["speaker"].split("_")[1].lstrip("0"))
            if out.exists():
                continue
            if speaker is None:
                log.warning("Piper has no voice for %s", fake["speaker"])
                continue
            chunks = list(voice.synthesize(fake["text"], SynthesisConfig(speaker_id=speaker)))
            wave = np.concatenate([c.audio_float_array for c in chunks]).astype(np.float32)
            save(out, resample(wave, chunks[0].sample_rate, RATE))


README = """More Indian voices: a voice deepfake test and training set for research. Keep it private.

The clips in fake/ are SYNTHETIC. The people named by the speaker ids never said them.

Real voices (silence trimmed, loudness and band limit set, MP3 round trips, converted)
  en_saa_*   Speech Accent Archive (Weinberger, George Mason University), CC BY-NC-SA
  en_l2_*    L2-ARCTIC (Zhao et al., 2018), CC BY-NC 4.0
  *_fleurs*  Google FLEURS, CC BY 4.0. For TESTING ONLY.
  others     the OpenSLR speakers of the Indian Voices set, CC BY-SA 4.0 (only fakes here)
Fake voices
  knnvc, openvoice   voice conversion (both MIT), from MMS-TTS speech or another speaker's recording
  xtts               XTTS-v2, Coqui Public Model License: non-commercial use only. https://coqui.ai/cpml.txt
  mms                MMS-TTS (Meta), CC BY-NC 4.0, in its own voice
  chatterbox         Chatterbox Multilingual (Resemble AI), MIT. Watermarked. For TESTING ONLY.
  piper              Piper voices trained on OpenSLR (CC BY-SA 4.0). For TESTING ONLY.

Use the whole set for non-commercial research only.
"""


def package(work: Path, out: Path) -> list[dict]:
    """The same processing for real and fake, and a zip for Kaggle."""
    from fakes.package import finish
    plan = json.loads((work / "plan.json").read_text())
    jobs = [("bona-fide", c["speaker"], None, c["id"], work / c["path"], "none") for c in plan["real"]]
    jobs += [("spoof", f["speaker"], f["language"], f["id"], work / "fake" / f["model"] / f"{f['id']}.wav", f["model"])
             for f in plan["fakes"]]
    missing = Counter(model for *_, path, model in jobs if not path.exists())
    if missing:
        log.warning("Not made: %s", dict(missing))
    shutil.rmtree(out, ignore_errors=True)
    rows = []
    for label, speaker, language, name, path, model in log_progress(jobs, "packaging"):
        if not path.exists() or not 1.25 <= duration(path) <= 30:
            continue
        voice = plan["speakers"][speaker]
        file = Path("fake" if label == "spoof" else "real") / speaker / f"{name}{'' if model == 'none' else '_' + model}.flac"
        (out / file).parent.mkdir(parents=True, exist_ok=True)
        # The accent archive was recorded to MP3, so its clips already had their first pass.
        was_mp3 = label == "bona-fide" and voice["collection"] == "saa"
        sf.write(out / file, finish(load_audio(path, RATE), was_mp3=was_mp3), RATE, subtype="PCM_16")
        rows.append({"file": str(file), "speaker": speaker, "label": label, "generator": model,
                     "language": language or voice["language"], "collection": voice["collection"],
                     "kind": KIND.get(model, "real")})
    with open(out / "meta.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    shutil.copy2(work / "splits.csv", out)
    (out / "README.txt").write_text(README)
    with zipfile.ZipFile(out.with_name(out.name + ".zip"), "w", zipfile.ZIP_STORED) as z:
        for path in sorted(p for p in out.rglob("*") if p.is_file()):
            z.write(path, path.relative_to(out))
    counts = defaultdict(Counter)
    for r in rows:
        counts[r["collection"], plan["speakers"][r["speaker"]]["split"]][r["generator"]] += 1
    for key in sorted(counts):
        log.info("%s: %s", key, dict(counts[key]))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("prepare", "speak", "package"))
    parser.add_argument("--work", type=Path, required=True)
    for name in ("saa", "l2", "out", "knnvc", "openvoice"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.step == "prepare":
        prepare(args.work, args.saa, args.l2, args.quick)
    elif args.step == "speak":
        from utils.runtime import get_device
        speak(args.work, {"knnvc": args.knnvc.resolve(), "openvoice": args.openvoice.resolve()},
              str(get_device(args.device)))
    else:
        package(args.work, args.out)


if __name__ == "__main__":
    main()
