"""Day 1 of the weak-spot work: v2 and v3 on the new test sets, from score files made on Kaggle.

Reads the scores (eval.outside score), the clip lists of both Indian sets and each version's own cutoff, and
writes tables with speaker and clip counts and 95% intervals that redraw whole speakers.

  python -m eval.weakspots --scores results/weakspots/scores --outside results/weakspots/outside \\
      --attacks results/weakspots/attacks --runs runs/main_wav2vec2_v2 runs/main_wav2vec2_v3 --out results/weakspots
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from data.adapters import FAKE, REAL
from data.splits import read_split_file
from eval.attack import wilson
from eval.indian import cluster_interval
from eval.metrics import compute_eer
from eval.outside import TRAINED_ON
from eval.tables import pct, write_csv, write_markdown
from models.calibration import Calibration
from models.calibration import load_calibration
from utils.config import resolve_path
from utils.runtime import get_logger, write_json

log = get_logger()
VC, TTS = "voice conversion", "text-to-speech"
SPOKEN_BY_CHATTERBOX = ("hi", "en")
# Which versions saw clips of a collection in training: the leave-one-collection-out baseline.
SEEN = {"v2": set(), "v3": {"openslr", "arctic"}, "v3_1": {"openslr", "arctic", "saa"}}
BOOTSTRAP, SEED = 1000, 42


def read(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def calibration_of(run: Path) -> Calibration:
    ckpt = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    return load_calibration(run, ckpt)


def indian_clips(scores: Path, versions=("v2", "v3"), first_meta: Path | None = None) -> list[dict]:
    """Every TEST clip of both Indian sets, with collection, language, kind of fake and speaker cluster.

    The first set's clip list is ``indian_voices_meta.csv`` next to the scores if it is there."""
    first_meta = first_meta or next((p for p in (scores / "indian_voices_meta.csv",
                                                 resolve_path("data/raw/indian_voices/meta.csv")) if p.exists()))
    first = {r["file"]: r for r in read(first_meta)}
    first_split = read_split_file(resolve_path("splits/indian_voices.csv"))
    more = {r["file"]: r for r in read(scores / "indian_more_meta.csv")}
    more_split = read_split_file(scores / "indian_more_splits.csv")
    clips = []
    for name, meta, split in (("indian_voices", first, first_split), ("indian_more", more, more_split)):
        for version in versions:
            path = scores / version / f"{name}_scores.csv"
            if not path.exists():
                continue
            for row in read(path):
                m = meta[row["utt_id"]]
                if split.get(m["speaker"]) != "test":
                    continue
                speaker, tool, language = m["speaker"], m["generator"], m["language"]
                if name == "indian_voices":
                    collection = ("arctic" if speaker.startswith("en_") else
                                  "fleurs" if "fleurs" in speaker else "openslr")
                    kind = "real" if tool == "none" else TTS if tool == "chatterbox" and language in SPOKEN_BY_CHATTERBOX else VC
                else:
                    collection, kind = m["collection"], {"tts": TTS, "vc": VC, "real": "real"}[m["kind"]]
                # FLEURS names nobody, so each clip is its own cluster there.
                cluster = f"{name}:{row['utt_id']}" if collection == "fleurs" else speaker
                clips.append({"set": name, "utt_id": row["utt_id"], "version": version, "score": float(row["score"]),
                              "label": REAL if m["label"] == "bona-fide" else FAKE, "speaker": speaker,
                              "cluster": cluster, "collection": collection, "language": language,
                              "tool": tool, "kind": kind})
    return clips


def metrics(label, score, cluster, rule: Calibration, speakers=None) -> dict:
    """``speakers`` names the people (FLEURS names none, so there each clip is its own cluster)."""
    real, fake = score[label == REAL], score[label == FAKE]
    row = {"n_real": int(len(real)), "n_fake": int(len(fake)),
           "speakers": int(len(set(cluster if speakers is None else speakers)))}
    if len(real) and len(fake):
        row["eer"] = compute_eer(real, fake)[0]
        row["eer_ci_low"], row["eer_ci_high"] = cluster_interval(label, score, cluster, BOOTSTRAP, SEED)
    for name, part, wrong in (("missed_fake", fake, lambda s: s > rule.threshold),
                              ("false_alarm", real, lambda s: s <= rule.threshold)):
        if len(part):
            k = int(wrong(part).sum())
            row[f"{name}_rate"], (row[f"{name}_low"], row[f"{name}_high"]) = k / len(part), wilson(k, len(part))
    row["unsure_rate"] = float(rule.is_unsure(score).mean())
    return row


def groups(clips: list[dict]) -> dict[str, callable]:
    """name -> which clips. Each fake group is judged against every real clip of the same part."""
    tools = sorted({c["tool"] for c in clips if c["label"] == FAKE})
    out = {"Everything (rule a1)": lambda c: True,
           "Indian English": lambda c: c["language"] == "en",
           "Indian languages": lambda c: c["language"] != "en"}
    for collection in ("openslr", "arctic", "saa", "l2arctic", "fleurs"):
        out[f"Collection: {collection}"] = lambda c, k=collection: c["collection"] == k
    out[f"Fakes by {VC}"] = lambda c: c["label"] == REAL or c["kind"] == VC
    out[f"Fakes by {TTS}"] = lambda c: c["label"] == REAL or c["kind"] == TTS
    for tool in tools:
        out[f"Tool: {tool}"] = lambda c, t=tool: c["label"] == REAL or c["tool"] == t
    return out


def indian_table(clips: list[dict], rules: dict[str, Calibration]) -> list[dict]:
    rows = []
    for name, keep in groups(clips).items():
        for version, rule in rules.items():
            here = [c for c in clips if c["version"] == version and keep(c)]
            if not here:
                continue
            label, score = np.array([c["label"] for c in here]), np.array([c["score"] for c in here])
            row = {"group": name, "version": version,
                   **metrics(label, score, np.array([c["cluster"] for c in here]), rule, [c["speaker"] for c in here])}
            if name.startswith("Collection"):
                row["trained_on_it"] = name.split(": ")[1] in SEEN.get(version, set())
            rows.append(row)
    return rows


def outside_table(folder: Path, rules: dict[str, Calibration]) -> list[dict]:
    rows = []
    for version, rule in rules.items():
        for path in sorted((folder / version).glob("*_scores.csv")):
            name, data = path.name.removesuffix("_scores.csv"), read(path)
            label = np.array([REAL if r["label"] == "bona-fide" else FAKE for r in data])
            score = np.array([float(r["score"]) for r in data])
            speaker, tool = np.array([r["speaker"] for r in data]), np.array([r["generator"] for r in data])
            parts = {"all": np.ones(len(data), bool)}
            if name.startswith("mlaad"):
                parts["tools no version trained on"] = (label == REAL) | ~np.isin(tool, list(TRAINED_ON))
                parts |= {f"tool: {t}": (label == REAL) | (tool == t) for t in sorted(set(tool[label == FAKE]))}
            elif name == "commercial_tts":
                parts |= {f"tool: {t}": (label == REAL) | (tool == t) for t in sorted(set(tool[label == FAKE]))}
            for part, here in parts.items():
                rows.append({"benchmark": name, "part": part, "version": version,
                             **metrics(label[here], score[here], speaker[here], rule)})
    return rows


def attack_table(folder: Path) -> list[dict]:
    """The rule's attack number: the share fooled (as is), averaged over the four loudness limits."""
    rows = []
    for path in sorted(folder.glob("*/*/attack.json")):
        result = json.loads(path.read_text())
        version, kind = path.parts[-3], path.parts[-2]
        for direction in ("fake to real", "real to fake"):
            for after in sorted({r["after"] for r in result["rows"]}):
                found = [r for r in result["rows"] if r["method"] == "eot" and r["direction"] == direction
                         and r["after"] == after]
                if found:
                    rows.append({"version": version, "attack": kind, "direction": direction, "after": after,
                                 "levels": ",".join(str(r["snr_db"]) for r in found),
                                 "mean_fooled": float(np.mean([r["fooled_rate"] for r in found])),
                                 "mean_unsure": float(np.mean([r["unsure_rate"] for r in found])),
                                 "clips": found[0]["right_before"],
                                 **{f"fooled_{r['snr_db']}": r["fooled_rate"] for r in found}})
    return rows


def number(r: dict, key: str) -> str:
    if key not in r and f"{key}_rate" not in r:
        return "n/a"
    low, high = (r.get(f"{key}_low"), r.get(f"{key}_high")) if key != "eer" else (r.get("eer_ci_low"), r.get("eer_ci_high"))
    return pct(r[key] if key == "eer" else r[f"{key}_rate"] if f"{key}_rate" in r else r[key]) + (
        f" [{pct(low)}, {pct(high)}]" if low is not None and low == low else "")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--outside", type=Path)
    parser.add_argument("--attacks", type=Path)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rules = {resolve_path(r).name.removeprefix("main_wav2vec2_"): calibration_of(resolve_path(r)) for r in args.runs}
    result = {"cutoffs": {v: r.to_dict() for v, r in rules.items()}}
    result["indian"] = indian_table(indian_clips(args.scores, tuple(rules)), rules)
    if args.outside:
        result["outside"] = outside_table(args.outside, rules)
    if args.attacks:
        result["attacks"] = attack_table(args.attacks)
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(result, args.out / "weakspots.json")
    for key in ("indian", "outside", "attacks"):
        if result.get(key):
            write_csv(result[key], args.out / f"{key}.csv")
    rows = [[r["group"], r["version"], str(r["speakers"]), f"{r['n_real']} / {r['n_fake']}", number(r, "eer"),
             number(r, "missed_fake"), number(r, "false_alarm"), pct(r["unsure_rate"])] for r in result["indian"]]
    write_markdown("Indian voices, both sets, test speakers only",
                   ["Clips", "Version", "Speakers", "Real / fake", "EER %", "Missed fakes %", "False alarms %", "Unsure %"],
                   rows, args.out / "indian.md",
                   "Intervals: EER redraws whole speakers (FLEURS: single clips, as it names no speakers); the rates "
                   "use Wilson intervals. Missed fakes and false alarms use each version's own cutoff.")
    if result.get("outside"):
        rows = [[r["benchmark"], r["part"], r["version"], str(r["speakers"]), f"{r['n_real']} / {r['n_fake']}",
                 number(r, "eer"), number(r, "missed_fake"), number(r, "false_alarm"), pct(r["unsure_rate"])]
                for r in result["outside"] if not r["part"].startswith("tool:")]
        write_markdown("Outside benchmarks", ["Benchmark", "Part", "Version", "Speakers / tools", "Real / fake",
                                              "EER %", "Missed fakes %", "False alarms %", "Unsure %"],
                       rows, args.out / "outside.md", "Nothing here was used for training or for any cutoff.")
    log.info("Wrote %s", args.out)


if __name__ == "__main__":
    main()
