"""Download the LibriSpeech parts with the real voices (about 340 MB each).

The server sometimes drops long downloads, so they are continued where they stopped, and
checked against the official checksums before unpacking.

Usage:  python -m fakes.download --out data/raw
"""

from __future__ import annotations

import argparse
import hashlib
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from utils.runtime import get_logger

log = get_logger()
MIRRORS = ("https://www.openslr.org/resources/12/", "https://openslr.trmal.net/resources/12/",
           "https://openslr.elda.org/resources/12/")
MD5 = {"test-clean": "32fa31d27d2e1cad72775fee3f4849a9",  # openslr.org/resources/12/md5sum.txt
       "dev-clean": "42e2234ba48799c1f50f24a7926300a1"}


def fetch(name: str, target: Path, md5: str, mirrors=MIRRORS, attempts: int = 30) -> None:
    """Download ``name``, continuing a partial file, until its checksum is right."""
    for attempt in range(attempts):
        have = target.stat().st_size if target.exists() else 0
        request = urllib.request.Request(mirrors[attempt % len(mirrors)] + name,
                                         headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(request, timeout=30) as reply:
                # 206 = the server continues the file; otherwise it starts from the beginning.
                with open(target, "ab" if reply.status == 206 else "wb") as f:
                    while chunk := reply.read(1 << 20):
                        f.write(chunk)
        except urllib.error.HTTPError as err:
            if err.code != 416:  # 416 = nothing left to send
                log.warning("%s: %s", request.full_url, err)
        except OSError as err:  # includes time-outs and dropped connections
            log.warning("%s: %s", request.full_url, err)
        if target.exists() and target.stat().st_size > have:
            with open(target, "rb") as f:
                if hashlib.file_digest(f, "md5").hexdigest() == md5:
                    return
            log.info("%s: %.0f MB so far, continuing", name, target.stat().st_size / 1e6)
        elif have and attempt % len(mirrors) == len(mirrors) - 1:
            log.warning("%s: no mirror could add anything, starting again", name)
            target.unlink()
        time.sleep(min(attempt, 5))
    raise ConnectionError(f"Could not download {name}. Check that Internet is on, then try again.")


def download(out: Path, parts: list[str]) -> Path:
    """Return the ``LibriSpeech`` folder that holds the unpacked parts."""
    root = out / "LibriSpeech"
    out.mkdir(parents=True, exist_ok=True)
    for part in parts:
        done = root / f".{part}.done"
        if done.exists():
            continue
        archive = out / f"{part}.tar.gz"
        fetch(archive.name, archive, MD5[part])
        with tarfile.open(archive) as tar:
            tar.extractall(out, filter="data")
        done.touch()
        archive.unlink()
        log.info("%s is ready", part)
    return root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parts", nargs="+", choices=MD5, default=list(MD5))
    args = parser.parse_args()
    download(args.out, args.parts)


if __name__ == "__main__":
    main()
