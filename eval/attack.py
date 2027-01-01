"""Attack lab: how easily can someone who has the model fool it on purpose?

White-box PGD on the waveform, in both directions: a fake that should pass as real, and a real
recording that should look fake. Each attack is limited to a loudness (SNR) and judged by the
model's own cutoff, with "unsure" counted separately. Attacked clips are rounded to 16 bits, like
a file someone would send, and tested again after MP3 and Opus.

The ``eot`` attack is stronger: every step averages the gradient over the plain clip, both codecs
and added noise, so that the change survives them. ``--fast`` makes it cheap enough for large tests
(one transform per step, in turn, and clips that are fooled through all of them are left alone).
``--defence`` attacks the model behind the input defence (``models.defence``), through its randomness too.

Usage:  python -m eval.attack --run runs/main_wav2vec2_v2 --per-class 500
"""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from data.adapters import FAKE, REAL, DatasetNotFoundError, describe_items, load_sources, load_utterances
from data.dataset import build_loader
from eval.degradations import Codec, Noise
from eval.evaluate import add_common_args
from eval.held_out import check_held_out
from eval.tables import pct, write_csv, write_markdown
from models.adversarial import adaptive_pgd, pgd, snr
from models.calibration import fit_calibration
from models.defence import Defended, Randomise
from models.detector import load_checkpoint, logits_to_score
from utils.config import apply_overrides, resolve_path
from utils.runtime import get_device, get_logger, set_seed, write_json

log = get_logger()
SNRS = (60, 50, 40, 30)
CODECS = ("mp3", "opus")
CHANNELS = ("mp3", "opus", "gsm", "g711_alaw")  # tested after the attack: phone calls too
SOURCES = (("asvspoof2019_la", "eval"), ("in_the_wild", "test"), ("generated_fakes", "test"),
           ("indian_voices", "test"))
DIRECTIONS = {FAKE: "fake to real", REAL: "real to fake"}
NOTES = """- **Fooled** is the share of clips that got the right, firm verdict before the attack and the
  opposite firm verdict after it. **Unsure** is the share pushed into the unsure band instead.
  "No attack" rows show what 16 bits, MP3 or Opus do on their own.
- **SNR** is how much louder the speech is than the change. At 60 dB the change has a millionth of the
  speech's energy, at 30 dB a thousandth. Whether people hear it was not tested.
- `pgd` attacks the plain clip. `eot` averages over the plain clip, MP3, Opus and added noise.
- White-box means the attacker has the model file. It is public, so that is realistic here.
- Intervals are 95% Wilson intervals."""


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p, d = k / n, 1 + z * z / n
    centre, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (centre - half) / d), min(1.0, (centre + half) / d)


def quantize(waves: torch.Tensor) -> torch.Tensor:
    return (waves * 32767).round() / 32767


_POOL = ThreadPoolExecutor(8)


def encode(waves: torch.Tensor, codec: str, sample_rate: int) -> torch.Tensor:
    """Each clip through the codec and back, several at once (the codecs let other threads run)."""
    step = Codec(codec)
    done = list(_POOL.map(lambda w: step(w, sample_rate, np.random.default_rng(0)), waves.detach().cpu().numpy()))
    return torch.from_numpy(np.stack(done)).to(waves)


def _smooth(x: torch.Tensor, width: int = 257) -> torch.Tensor:
    """Moving average over frequencies."""
    return torch.nn.functional.avg_pool1d(x[:, None], width, stride=1, padding=width // 2)[:, 0]


def eot_transforms(sample_rate: int, seed: int) -> list:
    """Codecs have no gradient, so a filter that keeps what the codec keeps stands in for them (BPDA).

    Passing the gradient straight through instead makes the attack look weak: most of it lands on
    frequencies that the codec removes.
    """
    rng = np.random.default_rng(seed)

    def through(codec):
        def transform(x):
            done = encode(x, codec, sample_rate)
            before, after = (torch.fft.rfft(w.detach().cpu()) for w in (x, done))
            shared = _smooth((after * before.conj()).real) / _smooth(before.abs() ** 2).clamp_min(1e-9)
            kept = torch.fft.irfft(torch.fft.rfft(x) * shared.clamp(0, 1).to(x), n=x.shape[1])
            return done + (kept - kept.detach())
        return transform

    def noisy(x):
        step = Noise(snr_db=float(rng.uniform(20, 40)))
        done = np.stack([step(w, sample_rate, rng) for w in x.detach().cpu().numpy()])
        return x + (torch.from_numpy(done).to(x) - x).detach()

    return [lambda x: x, *(through(c) for c in CODECS), noisy]


def choose_clips(cfg: dict, per_class: int) -> list:
    """The same number of real and fake clips from every test set that is on disk."""
    found = {}
    for dataset, split in SOURCES:
        if dataset not in cfg["data"]["datasets"]:
            continue
        if split == "test" and not cfg["data"]["datasets"][dataset].get("split_file"):
            split = "all"  # this run never trained on it
        try:
            found[dataset] = load_utterances(cfg, {"dataset": dataset, "split": split})
        except DatasetNotFoundError:
            log.warning("NOT USED: %s is not on disk", dataset)
    rng = np.random.default_rng(cfg["seed"])
    chosen = []
    for label in (REAL, FAKE):
        left, names = per_class, sorted(found, key=lambda d: sum(u.label == label for u in found[d]))
        for i, name in enumerate(names):  # smallest first, so others can fill its gap
            pool = [u for u in found[name] if u.label == label]
            n = min(len(pool), math.ceil(left / (len(names) - i)))
            chosen += [pool[k] for k in sorted(rng.choice(len(pool), n, replace=False))]
            left -= n
    return chosen


def write_results(result: dict, out: Path, is_dummy: bool = False) -> None:
    write_csv(result["rows"], out / "attack.csv")
    write_json(result, out / "attack.json")
    write_markdown(
        f"Attack lab: {result['run']}",
        ["Attack", "SNR limit", "Direction", "Then", "Fooled %", "Unsure %", "Clips"],
        [[r["method"], "" if r["snr_db"] is None else f"{r['snr_db']} dB", r["direction"],
          "as is" if r["after"] == "none" else r["after"].upper(),
          f"{pct(r['fooled_rate'])} [{pct(r['ci_low'])}, {pct(r['ci_high'])}]",
          pct(r["unsure_rate"]), str(r["right_before"])] for r in result["rows"]],
        out / "attack.md",
        f"Steps per clip: {', '.join(f'{m} {n}' for m, n in result['steps'].items())}.\n\n{NOTES}", is_dummy)


def join(standard: Path, stronger: Path, out: Path) -> dict:
    """One result from two attack.json files of the same model: ``pgd`` from the first, ``eot`` from the second."""
    first, second = (json.loads(Path(p).read_text()) for p in (standard, stronger))
    if first["run"] != second["run"] or first["calibration"] != second["calibration"]:
        raise ValueError("These attacks were not made on the same model")
    result = {"run": first["run"], "calibration": first["calibration"],
              **{key: {"pgd": first[key]["pgd"], "eot": second[key]["eot"]} for key in ("steps", "clips")},
              "rows": [r for r in first["rows"] if r["method"] != "eot"]
              + [r for r in second["rows"] if r["method"] == "eot"]}
    write_results(result, Path(out))
    return result


def subsample(items: list, per_class: int, seed: int) -> list:
    """At most ``per_class`` real and as many fake clips from every dataset, the same each time."""
    rng, chosen, groups = np.random.default_rng(seed), [], {}
    for u in items:
        groups.setdefault((u.metadata["dataset"], u.label), []).append(u)
    for key in sorted(groups):
        pool = groups[key]
        chosen += [pool[k] for k in sorted(rng.choice(len(pool), min(per_class, len(pool)), replace=False))]
    return chosen


def attack(run: str | Path, per_class: int = 500, steps: int = 20, snrs=SNRS,
           methods=("pgd",), overrides: list[str] | None = None, max_hours: float | None = None,
           out: Path | None = None, eot_per_class: int | None = None,
           eot_steps: int | None = None, fast: bool = False, defence: int = 0,
           channels=CODECS) -> list[dict]:
    """``eot`` costs four times as much per step, so it may use fewer clips and its own step count.

    ``defence`` > 0 puts the input defence with that many passes in front of the model, with a cutoff
    chosen again on validation clips. ``channels`` are tested after the attack.
    """
    started = time.monotonic()
    run = resolve_path(run)
    model, cfg, calibration = load_checkpoint(run / "best.pt")
    cfg = apply_overrides(cfg, overrides)
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    model.to(device).requires_grad_(False)
    rate = cfg["data"]["sample_rate"]
    size = cfg["eval"]["batch_size"]
    out = out or resolve_path(cfg["output"]["results_dir"]) / run.name
    judge = Defended(model, defence, rate, seed=cfg["seed"]).eval() if defence else model

    @torch.no_grad()
    def scores_of(x):
        return np.concatenate([logits_to_score(judge(x[i:i + size].to(device))).cpu().numpy()
                               for i in range(0, len(x), size)])

    if defence:
        dev = subsample(load_sources(cfg, cfg["data"]["dev"]), 300, cfg["seed"])
        check_held_out(run, cfg, dev, parts=("train",))
        dev_waves = torch.cat([w for w, _, _ in build_loader(cfg, dev, size)])
        calibration = fit_calibration(np.array([u.label for u in dev]), scores_of(dev_waves),
                                      np.array([u.metadata["dataset"] for u in dev]), **cfg.get("calibration", {}))
        log.info("Cutoff behind the defence, from %d validation clips: %s", len(dev), calibration)

    def verdicts(x):
        return np.array([calibration.verdict(float(s)) for s in scores_of(x)])

    rows, used = [], {}

    def report(method, level, changed, waves, labels, right):
        heard = quantize(changed)
        loudness = snr(waves, heard).numpy() if level is not None else None
        for codec in (None, *channels):
            now = verdicts(heard if codec is None else encode(heard, codec, rate))
            for label, name in DIRECTIONS.items():
                here = labels.numpy() == label
                able = here & right
                opposite = "REAL" if label == FAKE else "FAKE"
                fooled, unsure = int((now[able] == opposite).sum()), int((now[able] == "UNSURE").sum())
                low, high = wilson(fooled, int(able.sum()))
                rows.append({
                    "run": run.name, "direction": name, "method": method, "snr_db": level,
                    "after": codec or "none", "clips": int(here.sum()), "right_before": int(able.sum()),
                    "fooled": fooled, "fooled_rate": fooled / max(1, int(able.sum())),
                    "ci_low": low, "ci_high": high, "unsure_rate": unsure / max(1, int(able.sum())),
                    "wrong_rate_all": float((now[here] == opposite).mean()),
                    "median_snr": float(np.median(loudness[able])) if level is not None and able.any()
                    else None})

    def save():
        write_results({"run": run.name, "steps": plan, "calibration": calibration.to_dict(),
                       "clips": used, "clip_ids": ids, "defence_passes": defence,
                       "fast": fast, "rows": rows}, out, bool(cfg["is_dummy"]))

    plan = {m: (eot_steps or steps) if m == "eot" else steps for m in methods}
    ids = {}
    for method in methods:
        items = choose_clips(cfg, (eot_per_class or per_class) if method == "eot" else per_class)
        check_held_out(run, cfg, items)
        used[method] = {name: {"real": n["real"], "fake": n["fake"]}
                        for name, n in describe_items(items).items()}
        ids[method] = [u.metadata["utt_id"] for u in items]
        waves = torch.cat([w for w, _, _ in build_loader(cfg, items, size)]).clamp(-1, 1)
        labels = torch.tensor([u.label for u in items])
        log.info("%s, %s: %d real and %d fake clips, %d steps", run.name, method,
                 int((labels == REAL).sum()), int((labels == FAKE).sum()), plan[method])
        right = verdicts(waves) == np.where(labels.numpy() == REAL, "REAL", "FAKE")
        if method == methods[0]:
            report("no attack", None, waves, waves, labels, right)
            save()
        slowest = 0.0
        for level in snrs:
            begin = time.monotonic()
            if max_hours and begin - started + slowest > max_hours * 3600:
                log.warning("Out of time, skipping %s at %s dB", method, level)
                continue
            transforms = eot_transforms(rate, cfg["seed"]) if method == "eot" else [lambda x: x]
            if defence:  # the channel first, then the defence at the receiving end
                transforms = [lambda x, t=t, r=Randomise(rate, cfg["seed"] + 1 + i): r(t(x))
                              for i, t in enumerate(transforms)]
            parts = []
            for i in range(0, len(waves), size):
                batch, batch_labels = waves[i:i + size].to(device), labels[i:i + size].to(device)
                if fast:
                    # Done once firmly on the other side of the unsure band, by one logit.
                    stop = torch.where(batch_labels == FAKE, calibration.unsure_high + 1.0,
                                       -calibration.unsure_low + 1.0).to(batch)
                    parts.append(adaptive_pgd(model, batch, batch_labels, level, plan[method], transforms,
                                              stop_gain=stop).cpu())
                else:
                    parts.append(pgd(model, batch, batch_labels, level, plan[method],
                                     transforms=None if method == "pgd" and not defence else transforms).cpu())
            report(method, level, torch.cat(parts), waves, labels, right)
            save()
            slowest = max(slowest, time.monotonic() - begin)
            plain = {r["direction"]: r for r in rows[-2 * (1 + len(channels)):] if r["after"] == "none"}
            log.info("%s at %d dB: %s (%.0f s)", method, level, ", ".join(
                f"{name} {100 * r['fooled_rate']:.1f}%" for name, r in plain.items()),
                time.monotonic() - begin)
    log.info("Wrote %s", out / "attack.md")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True)
    parser.add_argument("--per-class", type=int, default=500)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--snr", type=float, nargs="+", default=list(SNRS))
    parser.add_argument("--method", nargs="+", choices=("pgd", "eot"), default=["pgd"])
    parser.add_argument("--eot-per-class", type=int)
    parser.add_argument("--eot-steps", type=int)
    parser.add_argument("--max-hours", type=float)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--fast", action="store_true", help="one transform per step, stop when fooled")
    parser.add_argument("--defence", type=int, default=0, help="passes of the input defence; 0 = none")
    parser.add_argument("--channels", nargs="+", choices=CHANNELS, default=list(CODECS))
    add_common_args(parser)
    args = parser.parse_args()
    attack(args.run, args.per_class, args.steps, [int(s) for s in args.snr], args.method,
           args.overrides, args.max_hours, args.out, args.eot_per_class, args.eot_steps, args.fast,
           args.defence, args.channels)


if __name__ == "__main__":
    main()
