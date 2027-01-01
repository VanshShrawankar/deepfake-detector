"""Find this project's inputs under /kaggle/input and put them where the configs expect them.

  python -m scripts.kaggle_inputs saa      print the folder of the Speech Accent Archive
  python -m scripts.kaggle_inputs l2       print the folder of L2-ARCTIC
  python -m scripts.kaggle_inputs link     link the datasets and the trained versions into data/raw and runs
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
from pathlib import Path

from utils.config import resolve_path

INPUT = Path("/kaggle/input")
ASV = ("ASVspoof2019_LA_train", "ASVspoof2019_LA_dev", "ASVspoof2019_LA_eval", "ASVspoof2019_LA_cm_protocols")


def walk(root: Path):
    for parent, folders, files in os.walk(root, followlinks=True):
        folders[:] = [f for f in folders if f not in ("flac", "wav", "recordings")]
        yield Path(parent), folders, files


def find(what: str, root: Path = INPUT) -> Path:
    for parent, folders, files in walk(root):
        if what == "saa" and "speakers_all.csv" in files:
            return parent
        if what == "l2" and {"ASI", "RRBI", "SVBI", "TNI"} <= set(folders):
            return parent
    raise SystemExit(f"{what} is not attached")


def columns(path: Path) -> set[str]:
    with open(path, newline="") as f:
        return set(csv.DictReader(f).fieldnames or [])


def put(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        target.unlink()
    target.symlink_to(source)
    print(f"{target.name} -> {source}")


def link(root: Path = INPUT) -> None:
    raw, runs, wild, copies = resolve_path("data/raw"), {}, None, {}
    for parent, folders, files in walk(root):
        for name in set(folders) & set(ASV):
            copies.setdefault(name, parent / name)
        if "best.pt" in files and parent.name in ("main_wav2vec2_v2", "main_wav2vec2_v3", "main_wav2vec2_v3_1"):
            runs.setdefault(parent.name, parent)
        if "meta.csv" in files and {"file", "label"} <= columns(parent / "meta.csv"):
            found = columns(parent / "meta.csv")
            if "wild" in str(parent).lower():
                wild = wild or parent / "meta.csv"
            elif {"real", "fake"} <= set(folders):
                name = ("indian_more" if "collection" in found else "indian_voices" if "language" in found
                        else "generated_fakes")
                if "quick" not in str(parent) or not (raw / name).exists():
                    put(parent, raw / name)
    for name, path in copies.items():
        put(path, raw / "LA" / name)
    for name, path in runs.items():
        target = resolve_path("runs") / name
        shutil.copytree(path, target, dirs_exist_ok=True, ignore=shutil.ignore_patterns("last.pt", "eval"))
        print(f"run {name} <- {path}")
    if wild:
        link_wild(wild, raw / "release_in_the_wild")


def link_wild(meta: Path, target: Path) -> None:
    """This copy keeps its clips in real/ and fake/; the project expects them next to meta.csv."""
    audio = {(p.parent.name.lower(), p.name): p for p in meta.parent.rglob("*.wav")}
    target.mkdir(parents=True, exist_ok=True)
    with open(meta, newline="") as f:
        rows = list(csv.DictReader(f))
    kept = []
    for row in rows:
        fake = row["label"].strip().lower() in ("spoof", "fake")
        name = Path(row["file"]).name
        path = next((audio[k, name] for k in (("fake",) if fake else ("real",)) + ("release_in_the_wild", meta.parent.name.lower())
                     if (k, name) in audio), None)
        if path:
            if not (target / name).exists():
                (target / name).symlink_to(path)
            kept.append({**row, "file": name})
    if len(kept) < 0.98 * len(rows):
        raise SystemExit(f"Only {len(kept)} of {len(rows)} In-the-Wild clips found")
    with open(target / "meta.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(kept)
    print(f"In-the-Wild: {len(kept)} clips")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=("saa", "l2", "link"))
    args = parser.parse_args()
    link() if args.what == "link" else print(find(args.what))
