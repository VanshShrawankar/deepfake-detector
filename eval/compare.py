"""Before and after: two models on exactly the same held-out clips, in one table.

Each clip is loaded, and damaged where the test asks for it, once and then scored by both
models. The test sets and conditions come from the new run's config.

The old model appears twice: with the cutoff it was trained with, and with one chosen on the
same validation data and by the same rule as the new model's. The second is the fair
comparison of the models; the gap between the two is what the new cutoff alone does.

Finished tests are kept in ``<results_dir>/before_after_scores``, so an interrupted comparison
continues where it stopped.

Usage:  python -m eval.compare --before runs/main_wav2vec2_finetune --after runs/main_wav2vec2_v2
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from data.adapters import FAKE, LABEL_NAMES, REAL, Utterance, load_sources, load_utterances
from data.dataset import build_loader
from eval.degradations import build_degradation
from eval.evaluate import add_common_args
from eval.held_out import check_held_out
from eval.metrics import compute_eer, compute_metrics
from eval.tables import eer_with_ci, pct, write_csv, write_markdown
from models.calibration import Calibration, fit_calibration
from models.detector import load_checkpoint, logits_to_score
from utils.config import apply_overrides, resolve_path
from utils.runtime import get_device, get_logger, log_progress, set_seed, write_json

log = get_logger()

BEFORE, RETUNED, AFTER = "before", "before, new cutoff", "after"
NOTES = """\
- **Every row uses the same clips for both models.** No speaker in the In-the-Wild and
  generated-fakes rows was used to train either model or to choose a cutoff.
- **Change** is the EER after minus before, in percentage points, with a 95% interval from
  resampling the clips. Negative is better; an interval that includes 0 may be luck. It does not
  cover the luck of which speakers were held out.
- **\\*** is the old model with its cutoff chosen again, the same way as the new model's. EER does
  not depend on the cutoff, so it is the same as before.
- Missed fakes and false alarms count every clip by the side it leans to. **Unsure** is the share
  of clips the new model would give no verdict on.
- Rows starting with "Damaged" use one fixed sample of ASVspoof eval clips. The new model trained on
  similar damage, except for the white noise row."""


class Scorer:
    """Scores clip lists with both models at once, reusing finished tests from disk."""

    def __init__(self, models: dict[str, torch.nn.Module], checkpoints: dict[str, Path],
                 cfg: dict, device: torch.device, folder: Path):
        self.models, self.cfg, self.device, self.folder = models, cfg, device, folder
        self.fingerprints = {name: hashlib.sha256(path.read_bytes()).hexdigest()
                             for name, path in checkpoints.items()}

    def _path(self, model: str, test: str, items: list[Utterance], steps) -> Path:
        # Any change to the model, the clips or the damage gives another file name.
        key = json.dumps([self.fingerprints[model], steps, self.cfg["seed"],
                          self.cfg["data"]["sample_rate"], self.cfg["data"]["clip_samples"],
                          [[u.metadata["dataset"], u.metadata["utt_id"], u.label] for u in items]])
        return self.folder / model / f"{test}_{hashlib.sha256(key.encode()).hexdigest()[:10]}.csv"

    @torch.no_grad()
    def __call__(self, test: str, items: list[Utterance], steps: list | None = None,
                 names: tuple[str, ...] = (BEFORE, AFTER)) -> dict[str, np.ndarray]:
        paths = {name: self._path(name, test, items, steps) for name in names}
        missing = [name for name in names if not paths[name].exists()]
        if missing:
            loader = build_loader(self.cfg, items, self.cfg["eval"]["batch_size"],
                                  transform=build_degradation(steps) if steps else None)
            scores: dict[str, list] = {name: [] for name in missing}
            for waves, _, _ in log_progress(loader, f"scoring {test}"):
                waves = waves.to(self.device)
                for name in missing:
                    scores[name].append(
                        logits_to_score(self.models[name](waves)).float().cpu().numpy())
            for name in missing:
                self._write(paths[name], items, np.concatenate(scores[name]))
        return {name: self._read(path) for name, path in paths.items()}

    @staticmethod
    def _write(path: Path, items: list[Utterance], scores: np.ndarray) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["utt_id", "speaker", "attack", "label", "score"])
            writer.writerows([u.metadata["utt_id"], u.metadata["speaker"], u.metadata["attack"],
                              LABEL_NAMES[u.label], repr(float(s))] for u, s in zip(items, scores))
        tmp.replace(path)

    @staticmethod
    def _read(path: Path) -> np.ndarray:
        with open(path, newline="") as f:
            return np.array([float(row["score"]) for row in csv.DictReader(f)])


def eer_change_ci(labels, before, after, n_resamples: int, seed: int) -> tuple[float, float]:
    """95% interval of the EER difference, drawing the same clips for both models."""
    if not n_resamples:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    real, fake = np.flatnonzero(labels == REAL), np.flatnonzero(labels == FAKE)
    changes = []
    for _ in range(n_resamples):
        r, f = rng.choice(real, len(real)), rng.choice(fake, len(fake))
        changes.append(compute_eer(after[r], after[f])[0] - compute_eer(before[r], before[f])[0])
    low, high = np.percentile(changes, [2.5, 97.5])
    return float(low), float(high)


def planned_tests(cfg: dict) -> list[tuple[str, str, list[Utterance], list | None]]:
    """(key, title, clips, damage) for every test, most important first."""
    tests = []
    for source in cfg["eval"]["comparison"]:
        if items := load_sources(cfg, source):
            tests.append((f"{source['dataset']}_{source['split']}",
                          f"{source['dataset']} ({source['split']})", items, None))
    settings = cfg["eval"]["robustness"]
    items = load_utterances(cfg, settings["source"])
    for name, steps in {"clean": None, **settings["conditions"]}.items():
        title = "Undamaged sample" if steps is None else f"Damaged: {name}"
        tests.append((f"robustness_{name}", title, items, steps))
    return tests


def compare(before: str | Path, after: str | Path, overrides: list[str] | None = None,
            max_hours: float | None = None) -> list[dict]:
    """Write ``before_after.{csv,md,json}`` and return one row per test and variant."""
    deadline = time.monotonic() + max_hours * 3600 if max_hours is not None else None
    runs = {BEFORE: resolve_path(before), AFTER: resolve_path(after)}
    old, old_cfg, old_calibration = load_checkpoint(runs[BEFORE] / "best.pt", recalibrated=False)
    new, cfg, new_calibration = load_checkpoint(runs[AFTER] / "best.pt")
    cfg = apply_overrides(cfg, overrides)
    for key in ("sample_rate", "clip_samples"):
        if old_cfg["data"][key] != cfg["data"][key]:
            raise ValueError(f"The two models need different audio ({key}), so they can't be "
                             "given the same clips")
    if "comparison" not in cfg["eval"]:
        raise ValueError(f"{runs[AFTER].name} has no eval.comparison in its config, which lists the "
                         "test sets. See configs/main_wav2vec2_v2.yaml.")
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    out = resolve_path(cfg["output"]["results_dir"])

    tests = planned_tests(cfg)
    for _, _, items, _ in tests:
        for run_dir in runs.values():
            check_held_out(run_dir, cfg, items)
    scorer = Scorer({BEFORE: old.to(device), AFTER: new.to(device)},
                    {name: run / "best.pt" for name, run in runs.items()}, cfg, device,
                    out / "before_after_scores")

    log.info("Choosing the old model's new cutoff on validation data")
    dev = load_sources(cfg, cfg["data"]["dev"])
    check_held_out(runs[BEFORE], cfg, dev, parts=("train",))
    retuned = fit_calibration(
        np.array([u.label for u in dev]), scorer("validation", dev, names=(BEFORE,))[BEFORE],
        np.array([u.metadata["dataset"] for u in dev]), **cfg.get("calibration", {}))

    variants: dict[str, tuple[str, Calibration]] = {
        BEFORE: (BEFORE, old_calibration), RETUNED: (BEFORE, retuned),
        AFTER: (AFTER, new_calibration)}
    rows, table, skipped, slowest = [], [], [], 0.0  # slowest: seconds per clip

    def save_json():
        write_json({"before": runs[BEFORE].name, "after": runs[AFTER].name, "skipped": skipped,
                    "calibration": {v: cal.to_dict() for v, (_, cal) in variants.items()},
                    "rows": rows}, out / "before_after.json")

    for key, title, items, steps in tests:
        started = time.monotonic()
        if rows and deadline is not None and started + slowest * len(items) > deadline:
            log.warning("Out of time, skipping: %s", title)
            skipped.append(title)
            continue
        scores = scorer(key, items, steps)
        slowest = max(slowest, (time.monotonic() - started) / len(items))
        labels = np.array([u.label for u in items])
        metrics = {}
        for variant, (model, calibration) in variants.items():
            m = compute_metrics(labels, scores[model], calibration.threshold,
                                bootstrap=0 if variant == RETUNED else cfg["eval"]["bootstrap"],
                                seed=cfg["seed"],
                                unsure=(calibration.unsure_low, calibration.unsure_high))
            if variant == RETUNED:
                m |= {k: metrics[BEFORE][k] for k in ("eer_ci_low", "eer_ci_high")}
            metrics[variant] = m
            rows.append({"test": key, "variant": variant, "model": runs[model].name,
                         **{k: m[k] for k in (
                             "n_real", "n_fake", "eer", "eer_ci_low", "eer_ci_high", "auc",
                             "accuracy", "balanced_accuracy", "missed_fake_rate",
                             "false_alarm_rate", "unsure_rate", "confident_missed_fake_rate",
                             "confident_false_alarm_rate", "threshold", "unsure_low",
                             "unsure_high")}})
        a, b, c = (metrics[v] for v in (BEFORE, RETUNED, AFTER))
        low, high = eer_change_ci(labels, scores[BEFORE], scores[AFTER], cfg["eval"]["bootstrap"],
                                  cfg["seed"])
        rows[-1] |= {"eer_change": c["eer"] - a["eer"], "eer_change_ci_low": low,
                     "eer_change_ci_high": high}
        for row in rows[-3:-1]:
            row |= {"eer_change": None, "eer_change_ci_low": None, "eer_change_ci_high": None}
        interval = "" if pct(low) == "n/a" else f" [{pct(low, True)}, {pct(high, True)}]"
        table.append([title, f"{a['n_real']} / {a['n_fake']}", eer_with_ci(a), eer_with_ci(c),
                      pct(c["eer"] - a["eer"], True) + interval,
                      *(pct(m["missed_fake_rate"]) for m in (a, b, c)),
                      *(pct(m["false_alarm_rate"]) for m in (a, b, c)), pct(c["unsure_rate"])])
        log.info("%s: EER %.2f%% -> %.2f%%", title, 100 * a["eer"], 100 * c["eer"])

        # Written after every test, so a cut-off session keeps what is finished.
        write_csv(rows, out / "before_after.csv")
        save_json()
    save_json()
    notes = f"Before: `{runs[BEFORE].name}`. After: `{runs[AFTER].name}`.\n\n{NOTES}"
    if skipped:
        notes += "\n- **Not tested, out of time:** " + ", ".join(skipped) + "."
    write_markdown(
        "Before and after",
        ["Test", "Real / fake clips", "EER % before", "EER % after", "Change", "Missed fakes % before",
         "before*", "after", "False alarms % before", "before*", "after", "Unsure % after"],
        table, out / "before_after.md", notes, bool(cfg["is_dummy"] or old_cfg["is_dummy"]))
    log.info("Wrote %s", out / "before_after.md")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--before", required=True, help="run folder of the old model")
    parser.add_argument("--after", required=True, help="run folder of the new model")
    parser.add_argument("--max-hours", type=float,
                        help="skip tests that would not finish within this time")
    add_common_args(parser)
    args = parser.parse_args()
    compare(args.before, args.after, args.overrides, args.max_hours)


if __name__ == "__main__":
    main()
