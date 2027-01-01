"""Outside benchmarks: download exactly the pinned clips, score them with a version, and compare versions.

The clip lists were committed in splits/outside_benchmarks.json before any version was scored on them, and the
download stops if the list at the pinned revision does not match. No login is needed.

  python -m eval.outside download --out data/raw/outside
  python -m eval.outside score --run runs/main_wav2vec2_v2 --data data/raw/outside --out results/outside/v2
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from data.adapters import FAKE, load_utterances
from data.dataset import build_loader
from eval.evaluate import add_common_args
from models.detector import load_checkpoint, logits_to_score
from utils.config import apply_overrides, resolve_path
from utils.runtime import get_device, get_logger, log_progress, set_seed

log = get_logger()
PINS = "splits/outside_benchmarks.json"
HF = "https://huggingface.co"
COMMERCIAL = {"po": "amazon_polly", "el": "elevenlabs", "hg": "kokoro", "hu": "hume_ai", "lv": "luvvoice",
              "sp": "speechify"}
# Fakes from tools that one of the versions trained on: Chatterbox is test-only, but MMS, OpenVoice and F5-TTS
# clips were in some training data, so the "never trained on" rows leave them out.
TRAINED_ON = {"f5_tts", "openvoicev2", "facebook_mms_tts_eng", "chatterbox"}


def pins() -> dict:
    return json.loads(resolve_path(PINS).read_text())


def get(url: str, attempts: int = 8) -> bytes:
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-download"}),
                                        timeout=120) as reply:
                return reply.read()
        except OSError as err:  # includes HTTP 429: wait longer each time
            if attempt == attempts - 1:
                raise
            wait = 2 ** attempt * (10 if "429" in str(err) else 1)
            log.warning("retrying %s in %d s (%s)", url.rsplit("/", 1)[-1], wait, err)
            time.sleep(wait)


def listing(repo: str, revision: str) -> list[str]:
    info = json.loads(get(f"{HF}/api/datasets/{repo}/revision/{revision}"))
    return sorted(s["rfilename"] for s in info["siblings"])


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def rows_for(name: str, pin: dict, files: list[str]) -> list[dict]:
    """meta.csv rows: where each clip goes, who speaks, real or fake, and which tool made it."""
    rows = []
    if name.startswith("mlaad"):
        for f in files:
            kind, language, *rest = f.split("/")
            if kind == "original":
                book = re.sub(r"_\d+_f\d+$", "", Path(f).stem)
                rows.append({"source": f, "file": f"real/{book}/{Path(f).name}", "speaker": book,
                             "label": "bona-fide", "generator": "none", "language": language})
            else:
                tool = slug(rest[0])
                rows.append({"source": f, "file": f"fake/{tool}/{tool}__{Path(f).name}", "speaker": tool,
                             "label": "spoof", "generator": tool, "language": language})
    elif name == "commercial_tts":
        for f in files:
            stem = Path(f).stem
            if f.startswith("real/"):
                video = re.sub(r"_p2$", "", stem.split("_part")[0])
                rows.append({"source": f, "file": f"real/{video}/{Path(f).name}", "speaker": video,
                             "label": "bona-fide", "generator": "none", "language": "en"})
            else:
                tool = COMMERCIAL[stem.split("_")[0]]
                rows.append({"source": f, "file": f"fake/{tool}/{Path(f).name}", "speaker": tool,
                             "label": "spoof", "generator": tool, "language": "en"})
    else:
        for clip in pin["clips"]:
            rows.append({"source": clip["file"], "file": f"real/tie_{clip['speaker']}/{Path(clip['file']).name}",
                         "speaker": f"tie_{clip['speaker']}", "label": "bona-fide", "generator": "none",
                         "language": "en"})
    return rows


def download(out: Path, names: list[str] | None = None) -> None:
    for name, pin in pins().items():
        if not isinstance(pin, dict) or names and name not in names:
            continue
        if "clips" in pin:
            files = [c["file"] for c in pin["clips"]]
        else:
            files = [f for f in listing(pin["repo"], pin["revision"])
                     if any(f.startswith(folder + "/") for folder in pin["folders"])
                     and f.endswith((".wav", ".flac", ".mp3"))]
            digest = hashlib.sha256("\n".join(files).encode()).hexdigest()
            if digest != pin["sha256_of_sorted_list"] or len(files) != pin["files"]:
                raise SystemExit(f"{name}: the clip list at {pin['revision']} is not the pinned one")
        rows, folder = rows_for(name, pin, files), out / name

        def fetch(row):
            target = folder / row["file"]
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                url = f"{HF}/datasets/{pin['repo']}/resolve/{pin['revision']}/{urllib.parse.quote(row['source'])}"
                tmp = target.with_suffix(target.suffix + ".part")
                tmp.write_bytes(get(url))
                tmp.replace(target)

        with ThreadPoolExecutor(8) as pool:
            list(pool.map(fetch, rows))
        for kind in ("real", "fake"):  # a set of real voices only still needs both folders
            (folder / kind).mkdir(parents=True, exist_ok=True)
        with open(folder / "meta.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, ["file", "speaker", "label", "generator", "language"])
            writer.writeheader()
            writer.writerows({k: r[k] for k in writer.fieldnames} for r in rows)
        log.info("%s: %d clips in %s", name, len(rows), folder)


def score(run: str | Path, data: Path, out: Path, overrides=None, names: list[str] | None = None) -> None:
    """One CSV of scores per benchmark: utt_id, speaker, label, generator, score."""
    run = resolve_path(run)
    model, cfg, _ = load_checkpoint(run / "best.pt")
    found = sorted(p.parent.name for p in Path(data).glob("*/meta.csv") if not names or p.parent.name in names)
    cfg = apply_overrides(cfg, overrides)
    for name in found:
        cfg["data"]["datasets"][name] = {"adapter": "real_fake_folder", "root": str(Path(data) / name)}
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    model.to(device)
    size = cfg["eval"]["batch_size"]
    out.mkdir(parents=True, exist_ok=True)
    for name in found:
        target = out / f"{name}_scores.csv"
        if target.exists():
            continue
        items = load_utterances(cfg, {"dataset": name, "split": "all"})
        scores = []
        with torch.no_grad():
            for waves, _, _ in log_progress(build_loader(cfg, items, size), f"{run.name} on {name}"):
                scores.append(logits_to_score(model(waves.to(device))).cpu().numpy())
        scores = np.concatenate(scores)
        with open(target.with_suffix(".tmp"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["utt_id", "speaker", "label", "generator", "score"])
            writer.writerows([u.metadata["utt_id"], u.metadata["speaker"], "spoof" if u.label == FAKE else "bona-fide",
                              u.metadata["attack"], repr(float(s))] for u, s in zip(items, scores))
        target.with_suffix(".tmp").replace(target)
        log.info("%s: %d clips scored", name, len(items))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("download", "score"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--only", nargs="+", help="some of the benchmarks")
    add_common_args(parser)
    args = parser.parse_args()
    if args.step == "download":
        download(args.out, args.only)
    else:
        score(args.run, args.data, args.out, args.overrides, args.only)


if __name__ == "__main__":
    main()
