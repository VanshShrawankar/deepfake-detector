"""How well do one or more models work on Indian languages and Indian English?

Scores the test speakers of the Indian Voices set and breaks the result down by language and by
the tool that made the fakes, first undamaged and then under the usual phone and noise damage.
Nothing is trained or tuned here: every model keeps the cutoff it already has.

Usage:  python -m eval.indian --runs runs/main_wav2vec2_v2 [runs/main_wav2vec2_v3] --out results/indian
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from data.adapters import FAKE, REAL, load_utterances
from eval.attack import wilson
from eval.compare import Scorer
from eval.evaluate import add_common_args
from eval.held_out import check_held_out
from eval.metrics import compute_eer, compute_metrics
from eval.tables import eer_with_ci, pct, write_csv, write_markdown
from fakes.indian import HINDI, LANGUAGES
from models.detector import load_checkpoint
from utils.config import apply_overrides, resolve_path
from utils.runtime import get_device, get_logger, set_seed, write_json

log = get_logger()
SOURCE = {"dataset": "indian_voices", "split": "test"}
NOTES = """- No speaker here was used to train or tune any of the models.
- EER intervals (95%) redraw whole speakers, because clips of one person are alike. Hindi has no
  speaker names, so there single clips are redrawn. The other intervals are Wilson intervals.
- Each tool's fakes are compared with all real test clips. `chatterbox` was never used in training,
  and it watermarks its output.
- Missed fakes and false alarms count every clip by the side it leans to; **unsure** is the share
  that would get no verdict."""


def cluster_interval(labels, scores, speakers, n_resamples: int, seed: int) -> tuple[float, float]:
    """95% interval of the EER, redrawing speakers with all their clips."""
    groups = [np.flatnonzero(speakers == s) for s in np.unique(speakers)]
    if not n_resamples or len(groups) < 3:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    eers = []
    while len(eers) < n_resamples:
        drawn = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        y, s = labels[drawn], scores[drawn]
        if len(np.unique(y)) == 2:
            eers.append(compute_eer(s[y == REAL], s[y == FAKE])[0])
    low, high = np.percentile(eers, [2.5, 97.5])
    return float(low), float(high)


def groups_of(items) -> dict[str, np.ndarray]:
    """name -> which clips belong to it."""
    language = np.array([u.metadata["language"] for u in items])
    tool = np.array([u.metadata["attack"] for u in items])
    labels = np.array([u.label for u in items])
    groups = {"all": np.ones(len(items), bool), "indian_languages": language != "en",
              "indian_english": language == "en"}
    groups |= {f"language:{code}": language == code for code in LANGUAGES}
    groups |= {f"tool:{t}": (labels == REAL) | (tool == t) for t in sorted(set(tool[labels == FAKE]))}
    return {name: here for name, here in groups.items()
            if (here & (labels == REAL)).any() and (here & (labels == FAKE)).any()}


def title_of(group: str) -> str:
    kind, _, name = group.partition(":")
    if kind == "language":
        return LANGUAGES[name]
    return f"Fakes by {name}" if kind == "tool" else {
        "all": "Everything", "indian_languages": "Indian languages",
        "indian_english": "Indian English"}[group]


def evaluate(runs: list[str | Path], out: Path, overrides: list[str] | None = None) -> list[dict]:
    runs = [resolve_path(run) for run in runs]
    models, calibrations = {}, {}
    for run in runs:
        models[run.name], cfg, calibrations[run.name] = load_checkpoint(run / "best.pt")
    cfg = apply_overrides(cfg, overrides)
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    items = load_utterances(cfg, SOURCE)
    for run in runs:
        check_held_out(run, cfg, items)
    scorer = Scorer({n: m.to(device) for n, m in models.items()},
                    {run.name: run / "best.pt" for run in runs}, cfg, device, out / "scores")
    labels = np.array([u.label for u in items])
    speakers = np.array([u.metadata["utt_id"] if u.metadata["speaker"] == HINDI
                         else u.metadata["speaker"] for u in items])
    groups, rows = groups_of(items), []
    for condition, steps in {"clean": None, **cfg["eval"]["robustness"]["conditions"]}.items():
        scores = scorer(f"indian_{condition}", items, steps, tuple(models))
        for name in models:
            rule = calibrations[name]
            for group, here in groups.items():
                if condition != "clean" and group not in ("all", "indian_languages", "indian_english"):
                    continue
                y, s = labels[here], scores[name][here]
                m = compute_metrics(y, s, rule.threshold, unsure=(rule.unsure_low, rule.unsure_high))
                low, high = cluster_interval(y, s, speakers[here], cfg["eval"]["bootstrap"], cfg["seed"])
                missed = wilson(round(m["missed_fake_rate"] * m["n_fake"]), m["n_fake"])
                alarms = wilson(round(m["false_alarm_rate"] * m["n_real"]), m["n_real"])
                rows.append({
                    "run": name, "condition": condition, "group": group, "n_real": m["n_real"],
                    "n_fake": m["n_fake"], "speakers": len(set(speakers[here])),
                    "eer": m["eer"], "eer_ci_low": low, "eer_ci_high": high, "auc": m["auc"],
                    "missed_fake_rate": m["missed_fake_rate"], "missed_low": missed[0],
                    "missed_high": missed[1], "false_alarm_rate": m["false_alarm_rate"],
                    "false_alarm_low": alarms[0], "false_alarm_high": alarms[1],
                    "unsure_rate": m["unsure_rate"]})
        log.info("%s: %s", condition, ", ".join(
            f"{r['run']} EER {100 * r['eer']:.2f}%" for r in rows
            if r["condition"] == condition and r["group"] == "all"))
    write_csv(rows, out / "indian.csv")
    write_json({"rows": rows}, out / "indian.json")

    def rate(r, key, short):
        return f"{pct(r[key])} [{pct(r[short + '_low'])}, {pct(r[short + '_high'])}]"

    write_markdown(
        "Indian voices", ["Model", "Clips", "Sound", "Real / fake", "EER %", "AUC", "Missed fakes %",
                          "False alarms %", "Unsure %"],
        [[r["run"], title_of(r["group"]), r["condition"], f"{r['n_real']} / {r['n_fake']}",
          eer_with_ci(r), f"{r['auc']:.4f}", rate(r, "missed_fake_rate", "missed"),
          rate(r, "false_alarm_rate", "false_alarm"), pct(r["unsure_rate"])] for r in rows],
        out / "indian.md", NOTES, bool(cfg["is_dummy"]))
    log.info("Wrote %s", out / "indian.md")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--out", type=Path, default=Path("results/indian"))
    add_common_args(parser)
    args = parser.parse_args()
    evaluate(args.runs, resolve_path(args.out), args.overrides)


if __name__ == "__main__":
    main()
