"""Download a fixed random sample of In-the-Wild instead of the whole 8 GB.

Reads single files out of the official zip on Hugging Face. The result has the usual layout
(meta.csv next to the clips), so the ``in_the_wild`` adapter reads it. Safe to run again: clips
that are already there are kept.

Usage:  python -m scripts.sample_in_the_wild --per-class 500
"""

from __future__ import annotations

import argparse
import csv
import io
import threading
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from utils.config import resolve_path

URL = "https://huggingface.co/datasets/mueller91/In-The-Wild/resolve/main/release_in_the_wild.zip"
REAL = "bona-fide"


class RemoteFile(io.RawIOBase):
    """A file on a web server that supports range requests, read piece by piece."""

    def __init__(self, url: str):
        self.url, self.position = url, 0
        with self._open("bytes=0-0") as reply:
            self.size = int(reply.headers["Content-Range"].rsplit("/", 1)[1])

    def _open(self, byte_range: str):
        for attempt in range(5):
            try:
                return urllib.request.urlopen(
                    urllib.request.Request(self.url, headers={"Range": byte_range}), timeout=60)
            except OSError:
                if attempt == 4:
                    raise

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        self.position = offset + (0, self.position, self.size)[whence]
        return self.position

    def readinto(self, buffer) -> int:
        end = min(self.position + len(buffer), self.size)
        if end <= self.position:
            return 0
        for attempt in range(5):
            try:
                with self._open(f"bytes={self.position}-{end - 1}") as reply:
                    data = reply.read()
                break
            except OSError:
                if attempt == 4:
                    raise
        buffer[:len(data)] = data
        self.position += len(data)
        return len(data)


def open_zip() -> zipfile.ZipFile:
    # Buffered, because zipfile reads headers a few bytes at a time.
    return zipfile.ZipFile(io.BufferedReader(RemoteFile(URL), 256 * 1024))


def sample(out: Path, per_class: int, seed: int = 42, workers: int = 8, speakers=None) -> int:
    """``speakers`` limits the sample to these people. Small groups are taken whole."""
    archive = open_zip()
    names = {Path(n).name: n for n in archive.namelist() if not n.startswith("__MACOSX")}
    rows = list(csv.DictReader(io.StringIO(archive.read(names["meta.csv"]).decode("utf-8-sig"))))
    if speakers is not None:
        rows = [r for r in rows if r["speaker"] in speakers]
    rng = np.random.default_rng(seed)
    chosen = []
    for real in (True, False):
        group = sorted((r for r in rows if (r["label"] == REAL) == real), key=lambda r: r["file"])
        chosen += [group[i] for i in sorted(rng.choice(len(group), min(per_class, len(group)),
                                                         replace=False))]
    out.mkdir(parents=True, exist_ok=True)
    local = threading.local()

    def fetch(row: dict) -> None:
        target = out / row["file"]
        if target.exists():
            return
        if not hasattr(local, "archive"):
            local.archive = open_zip()
        part = target.with_suffix(".part")
        part.write_bytes(local.archive.read(names[row["file"]]))  # zipfile checks the CRC
        part.replace(target)

    with ThreadPoolExecutor(workers) as pool:
        for done, _ in enumerate(pool.map(fetch, chosen), 1):
            if done % 100 == 0:
                print(f"{done}/{len(chosen)} clips", flush=True)
    with open(out / "meta.csv", "w", newline="", encoding="utf-8") as f:  # last: marks it complete
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(chosen)
    return len(chosen)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-class", type=int, default=500)
    parser.add_argument("--out", default="data/raw/in_the_wild_sample")
    args = parser.parse_args()
    print(f"{sample(resolve_path(args.out), args.per_class)} clips in {args.out}")


if __name__ == "__main__":
    main()
