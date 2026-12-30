"""The Indian Voices evaluation, the plan's promises, and the rule for replacing version 2."""

import csv
import json

import numpy as np
import pytest
import soundfile as sf

from data.adapters import FAKE, REAL
from data.splits import write_split_file
from eval.gate import decide
from eval.indian import cluster_interval, evaluate
from fakes import indian
from train.train import train


@pytest.fixture(scope="module")
def indian_root(tmp_path_factory):
    """Three speakers in two languages, in the layout that fakes.indian writes."""
    root, rng, rows = tmp_path_factory.mktemp("indian"), np.random.default_rng(0), []
    people = {"mr_1": "test", "en_a": "test", "ta_1": "train", "ta_2": "val", "mr_2": "test"}
    for speaker, split in people.items():
        tools = ("knnvc", "openvoice") + (("chatterbox",) if split == "test" else ())
        for label, tool in [("bona-fide", "none")] * 3 + [("spoof", t) for t in tools]:
            file = f"{'fake' if label == 'spoof' else 'real'}/{speaker}/{len(rows):03d}.flac"
            (root / file).parent.mkdir(parents=True, exist_ok=True)
            sf.write(root / file, rng.normal(0, 0.1, 20000), 16000)
            rows.append({"file": file, "speaker": speaker, "label": label, "generator": tool,
                         "language": speaker[:2]})
    with open(root / "meta.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_split_file(root / "splits.csv", people, ["chatterbox"])
    return root


def test_evaluation_breaks_results_down(make_cfg, indian_root, tmp_path):
    data = [f"data.datasets.indian_voices={{adapter: real_fake_folder, root: '{indian_root}', "
            f"split_file: '{tmp_path / 'split.csv'}'}}"]
    run = train(make_cfg("dummy_main", *data, "run_name=indian", "train.epochs=1",
                         f"output.runs_dir={tmp_path / 'runs'}"))
    rows = evaluate([run], tmp_path / "out")
    clean = {r["group"]: r for r in rows if r["condition"] == "clean"}
    assert clean["all"]["n_real"] == 9 and clean["all"]["n_fake"] == 9  # only the test speakers
    assert {"language:mr", "language:en", "tool:chatterbox", "indian_english"} <= set(clean)
    assert "language:ta" not in clean
    assert clean["tool:chatterbox"]["n_real"] == 9 and clean["tool:chatterbox"]["n_fake"] == 3
    assert "Marathi" in (tmp_path / "out" / "indian.md").read_text()


def test_interval_redraws_speakers():
    labels = np.tile([REAL, FAKE], 30)
    scores = np.where(labels == REAL, 1.0, -1.0)
    speakers = np.repeat(np.arange(10), 6)
    scores[speakers == 0] *= -1  # one speaker is always wrong
    low, high = cluster_interval(labels, scores, speakers, 200, 0)
    assert low == 0 and high >= 0.2


def test_plan_keeps_speakers_apart_and_sentences_new(tmp_path, monkeypatch):
    def corpus(language, cache):
        return {f"{language}_{s}": [{"text": f"{s} sentence {i}", "archive": "a", "member": f"{s}_{i}.wav"}
                                     for i in range(60)] for s in "abcdef"}

    def download(clips, workers=8):
        for clip in clips:
            clip["path"].parent.mkdir(parents=True, exist_ok=True)
            sf.write(clip["path"], np.zeros(16000 * 4), 16000)

    monkeypatch.setattr(indian, "openslr", corpus)
    monkeypatch.setattr(indian, "fetch_members", download)
    plan = indian.prepare(tmp_path, per_language=5, per_model=3, languages=("mr", "ta"))
    assert {s["split"] for s in plan["speakers"].values()} == {"train", "val", "test"}
    for name, voice in plan["speakers"].items():
        mine = [f for f in plan["fakes"] if f["speaker"] == name]
        tools = {f["model"] for f in mine}
        assert (indian.TEST_ONLY in tools) == (voice["split"] == "test")
        used = {r["path"] for r in plan["real"] if r["speaker"] == name}
        assert used and not used & set(voice["refs"])
        spoken = {f"{p.split('/')[-1][0]} sentence {p.split('_')[-1][:-4]}" for p in used | set(voice["refs"])}
        assert not spoken & {f["text"] for f in mine}


def attacks(rate):
    return {"rows": [{"snr_db": s, "after": "none", "method": m, "direction": d, "fooled_rate": rate}
                     for s in (60, 40) for m in ("pgd", "eot")
                     for d in ("fake to real", "real to fake")]}


def comparison(**after):
    before = {"indian_voices_test": .2, "asvspoof2019_la_eval": .03, "in_the_wild_test": .05,
              "generated_fakes_test": .06}
    return {"rows": [{"test": t, "variant": v, "eer": e} for v, eers in
                     (("before", before), ("after", before | after)) for t, e in eers.items()]}


def test_gate():
    good = comparison(indian_voices_test=.1, asvspoof2019_la_eval=.034)
    assert decide(good, attacks(.9), attacks(.5))["passed"]
    assert not decide(good, attacks(.5), attacks(.5))["passed"]                      # attacks as good
    assert not decide(comparison(), attacks(.9), attacks(.5))["passed"]               # Indian no better
    assert not decide(comparison(indian_voices_test=.1, in_the_wild_test=.056),
                      attacks(.9), attacks(.5))["passed"]                             # old test too much worse
    no_eot = {"rows": [r for r in attacks(.5)["rows"] if r["method"] == "pgd"]}
    assert not decide(good, attacks(.9), no_eot)["passed"]                           # not measured
    json.dumps(decide(good, attacks(.9), no_eot))
