"""Building the generated-fakes dataset, without the voice-cloning models themselves."""

import csv
import hashlib
import http.server
import json
import re
import threading
import zipfile

import numpy as np
import pytest
import soundfile as sf

from data.adapters import FAKE, REAL, load_utterances
from fakes import clone
from fakes.asr import word_match
from fakes.download import fetch
from data.splits import read_split_file, speaker_split
from fakes.package import finish, package, tidy
from fakes.prepare import as_sentence, cut_at_pauses, prepare, read_sentences
from utils.config import REPO_ROOT, load_config

RATE = 16000


def voice(seconds, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * RATE)) / RATE
    return (0.2 * np.sin(2 * np.pi * 150 * t) + 0.02 * rng.standard_normal(len(t))).astype("float32")


@pytest.fixture
def corpus(tmp_path):
    """A tiny LibriSpeech: 6 speakers with 6 clips of 5 to 10 seconds each."""
    root = tmp_path / "LibriSpeech"
    lines = [";ID |SEX| SUBSET | MINUTES | NAME"]
    for s in range(6):
        folder = root / ("test-clean" if s % 2 else "dev-clean") / str(100 + s) / "7"
        folder.mkdir(parents=True)
        names = [f"{100 + s}-7-{i:04d}" for i in range(6)]
        for i, name in enumerate(names):
            sf.write(folder / f"{name}.flac", voice(5 + i, seed=10 * s + i), RATE)
        (folder / f"{100 + s}-7.trans.txt").write_text("".join(f"{n} HELLO THERE\n" for n in names))
        lines.append(f"{100 + s} | {'FM'[s // 3]} | x | 8 | Someone")
    (root / "SPEAKERS.TXT").write_text("\n".join(lines))
    return root


class FakeModel:
    def __init__(self, device):
        pass

    def __call__(self, text, speaker, ref, ref_text, seed):
        assert sf.info(ref).duration >= 6
        return voice(4, seed % 1000), 24000


def test_sentences_are_neutral():
    sentences = read_sentences()
    assert len(sentences) == len(set(sentences)) >= 50
    risky = re.compile(r"\b(money|pay|bank|cash|account|password|code|call|send|transfer|card|vote|"
                       r"police|doctor|kill|please|must|you|your|i|my|we|our)\b", re.IGNORECASE)
    for sentence in sentences:
        assert not risky.search(sentence), sentence
        assert not re.search(r"\d", sentence) and sentence.endswith(".")
        assert sentence[1:] == sentence[1:].lower(), f"looks like a name: {sentence}"


def test_plan_covers_only_the_chosen_speakers(corpus, tmp_path):
    work = tmp_path / "work"
    plan = prepare(work, corpus, n_speakers=4, n_real=3, n_sentences=2)
    assert len(plan["speakers"]) == 4 and len(plan["clips"]) == 8
    assert sum(int(name[2:]) < 103 for name in plan["speakers"]) == 2  # half women, half men
    assert {c["speaker"] for c in plan["clips"][:4]} == set(plan["speakers"])  # one each first
    assert {c["text"] for c in plan["clips"]} <= set(read_sentences())
    assert plan["speakers"][plan["clips"][0]["speaker"]]["ref_text"] == "Hello there."
    for name, speaker in plan["speakers"].items():
        real = list((work / "real" / name).glob("*.wav"))
        assert len(real) == 3
        ref = sf.read(work / speaker["ref"])[0]  # the reference is never also a real clip
        assert all(not np.array_equal(sf.read(p)[0], ref) for p in real)
    assert prepare(work, corpus, 4, 3, 2) == plan


def test_whole_build_is_readable_by_the_project(corpus, tmp_path, monkeypatch):
    work, out = tmp_path / "work", tmp_path / "generated-fakes"
    prepare(work, corpus, 4, 4, 2)
    monkeypatch.setattr(clone, "MODELS", {"a": FakeModel, "b": FakeModel})
    for name in ("a", "b"):
        clone.clone_all(name, work, None, "cpu")
    rows = package(work, out, check_words=False)
    assert len(rows) == 32 and list(rows[0]) == ["file", "speaker", "label", "generator"]
    assert rows == list(csv.DictReader(open(out / "meta.csv")))

    with zipfile.ZipFile(tmp_path / "generated-fakes.zip") as z:
        names = set(z.namelist())
        assert {"meta.csv", "README.txt", "splits.csv"} | {r["file"] for r in rows} == names
        z.extractall(tmp_path / "unzipped")
    cfg = load_config(REPO_ROOT / "configs" / "main_wav2vec2_v2.yaml", [
        f"data.datasets.generated_fakes.root={tmp_path / 'unzipped'}",
        f"data.datasets.generated_fakes.split_file={tmp_path / 'split.csv'}"])
    items = load_utterances(cfg, {"dataset": "generated_fakes", "split": "all"})
    assert [sum(u.label == label for u in items) for label in (REAL, FAKE)] == [16, 16]
    assert {u.metadata["attack"] for u in items if u.label == FAKE} == {"a", "b"}
    assert {u.metadata["speaker"] for u in items} == {r["speaker"] for r in rows}
    load_utterances(cfg, {"dataset": "generated_fakes", "split": "test"})
    assert read_split_file(tmp_path / "split.csv") == read_split_file(work / "splits.csv")
    for u in items:  # same format and loudness for both classes
        info, wave = sf.info(u.path), sf.read(u.path)[0]
        assert (info.samplerate, info.channels, info.subtype) == (RATE, 1, "PCM_16")
        assert np.sqrt(np.mean(wave ** 2)) == pytest.approx(10 ** (-23 / 20), rel=0.02)


def test_watermarked_fakes_are_never_trained_on(corpus, tmp_path, monkeypatch):
    work, out = tmp_path / "work", tmp_path / "out"
    plan = prepare(work, corpus, 6, 4, 2)
    monkeypatch.setattr(clone, "MODELS", {"chatterbox": FakeModel, "f5": FakeModel})
    for name in ("chatterbox", "f5"):
        clone.clone_all(name, work, None, "cpu")
    rows = package(work, out, check_words=False)
    split_of = {name: s["split"] for name, s in plan["speakers"].items()}
    assert {split_of[r["speaker"]] for r in rows if r["generator"] == "chatterbox"} == {"test"}
    assert {split_of[r["speaker"]] for r in rows if r["generator"] == "f5"} == {"train", "val", "test"}

    # Even if someone adds Chatterbox clips of a training speaker, they stay out of training.
    train_speaker = next(name for name, split in split_of.items() if split == "train")
    text = (out / "meta.csv").read_text()
    (out / "meta.csv").write_text(text.replace(f"{train_speaker}_00_f5.flac,{train_speaker},spoof,f5",
                                               f"{train_speaker}_00_f5.flac,{train_speaker},spoof,"
                                               "Chatterbox-Turbo"))
    split_file = tmp_path / "split.csv"
    cfg = load_config(REPO_ROOT / "configs" / "main_wav2vec2_v2.yaml", [
        f"data.datasets.generated_fakes.root={out}",
        f"data.datasets.generated_fakes.split_file={split_file}"])
    used = {s: load_utterances(cfg, {"dataset": "generated_fakes", "split": s})
            for s in ("train", "val", "test")}
    for split, items in used.items():
        made_by = {u.metadata["attack"].lower()[:10] for u in items if u.label == FAKE}
        assert made_by == ({"chatterbox", "f5"} if split == "test" else {"f5"})
    assert sum(map(len, used.values())) == len(rows) - 1
    assert ",test,chatterbox" in split_file.read_text()

    split_file.write_text(split_file.read_text().replace(",test,chatterbox", ",train,chatterbox"))
    with pytest.raises(ValueError, match="only be used for testing"):
        load_utterances(cfg, {"dataset": "generated_fakes", "split": "train"})


def test_old_split_files_get_the_test_only_rule(tmp_path):
    path = tmp_path / "split.csv"
    path.write_text("speaker,split\na,train\nb,val\nc,test\n")
    clips = dict.fromkeys("abc", 1)
    assert speaker_split(path, clips, 0, generators={"none", "f5"}) == read_split_file(path)
    assert "generator" not in path.read_text()
    assert speaker_split(path, clips, 0, generators={"chatterbox"}) == {"a": "train", "b": "val",
                                                                         "c": "test"}
    assert ",test,chatterbox" in path.read_text()
    speaker_split(path, clips | {"d": 1}, 0)  # adding a speaker keeps the rule
    assert ",test,chatterbox" in path.read_text() and "d" in read_split_file(path)


def test_real_and_fake_get_the_same_history(monkeypatch):
    import fakes.package as module
    passes = []
    original = module.mp3_pass
    monkeypatch.setattr(module, "mp3_pass",
                        lambda w, rate, level: passes.append(rate) or original(w, rate, level))
    noise = 0.1 * np.random.default_rng(0).standard_normal(4 * RATE).astype("float32")
    was_mp3, was_not = finish(noise, was_mp3=True), finish(noise, was_mp3=False)
    # LibriSpeech brings its own first MP3 pass, so in the end both sides had two.
    assert passes == [16000, 44100, 16000]
    for wave in (was_mp3, was_not):
        assert abs(len(wave) / RATE - 4) < 0.2 and np.abs(wave).max() <= 0.99
        power = np.abs(np.fft.rfft(wave)) ** 2
        freqs = np.fft.rfftfreq(len(wave), 1 / RATE)
        assert power[freqs > 7700].mean() < 1e-3 * power[(freqs > 1000) & (freqs < 5000)].mean()


def test_changed_settings_never_keep_clones_of_the_old_plan(corpus, tmp_path, monkeypatch):
    work = tmp_path / "work"
    prepare(work, corpus, 4, 3, 2)
    monkeypatch.setattr(clone, "MODELS", {"a": FakeModel})
    clone.clone_all("a", work, None, "cpu")
    prepare(work, corpus, 4, 3, 2)
    assert len(list((work / "fake").rglob("*.wav"))) == 8  # same plan: continue
    prepare(work, corpus, 4, 3, 2, seed=1)
    assert not (work / "fake").exists()


def test_bad_clones_are_retried_and_reported(corpus, tmp_path, monkeypatch, capsys):
    work = tmp_path / "work"
    plan = prepare(work, corpus, 4, 3, 1)
    calls = []

    class Moody(FakeModel):
        def __call__(self, text, speaker, *rest):
            calls.append(speaker)
            if speaker == plan["clips"][0]["speaker"]:
                return np.zeros(RATE * 4, "float32"), RATE
            return voice(4 if calls.count(speaker) > 1 else 0.3), RATE
    monkeypatch.setattr(clone, "MODELS", {"a": Moody})
    clone.clone_all("a", work, None, "cpu")
    assert len(calls) == 3 + 2 * 3
    assert json.loads((work / "fake/a/failed.json").read_text()) == {plan["clips"][0]["id"]: "silent"}
    assert plan["clips"][0]["speaker"] not in {r["speaker"] for r in
                                               package(work, tmp_path / "out", check_words=False)}

    (work / "fake" / "a" / f"{plan['clips'][1]['id']}.wav").unlink()
    clone.clone_all("a", work, 0, "cpu")
    assert "out of time" in capsys.readouterr().out


def test_long_recordings_are_cut_in_the_pauses():
    wave = np.concatenate([voice(6), np.zeros(RATE // 2, "float32"), voice(7),
                           np.zeros(RATE // 2, "float32"), voice(4.5)])
    pieces = cut_at_pauses(wave)
    assert np.array_equal(np.concatenate(pieces), wave)
    assert [round(len(p) / RATE) for p in pieces] == [6, 8, 5]
    assert cut_at_pauses(voice(2)) == []


def test_tidy_trims_silence_without_clipping():
    quiet = np.zeros(RATE, "float32")
    spiky = voice(3)
    spiky[RATE] = 1.0
    out = tidy(np.concatenate([quiet, spiky * 0.3, quiet]))
    assert len(out) / RATE == pytest.approx(3.2, abs=0.05) and np.abs(out).max() <= 0.99


def test_text_helpers():
    assert as_sentence("HELLO THERE ") == "Hello there."
    assert word_match("The tea is hot.", "the tea is hot") == 1
    assert word_match("The tea is hot.", "completely different words here") < 0.3


def test_download_continues_after_dropped_connections(tmp_path):
    data = np.random.default_rng(0).bytes(300_000)

    class Flaky(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            start = int(self.headers.get("Range", "bytes=0-")[6:-1])
            self.send_response(206 if start else 200)
            self.send_header("Content-Length", str(len(data) - start))
            self.end_headers()
            self.wfile.write(data[start:start + 120_000])  # then hangs up

        def log_message(self, *args):
            pass

    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Flaky) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        mirror = [f"http://127.0.0.1:{server.server_port}/"]
        target = tmp_path / "x"
        fetch("x", target, hashlib.md5(data).hexdigest(), mirror)
        assert target.read_bytes() == data
        target.unlink()
        with pytest.raises(ConnectionError):
            fetch("x", target, "wrong", mirror, attempts=3)
        server.shutdown()
