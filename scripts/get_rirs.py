"""Download recorded room impulse responses for the room-echo augmentation: OpenSLR 28 (Apache 2.0).

Reads only the recorded responses out of the 1.3 GB zip (not the simulated ones or the noise files).
No login is needed.

Usage:  python -m scripts.get_rirs --out data/raw/rirs
"""

from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

from scripts.sample_in_the_wild import RemoteFile

URL = "https://www.openslr.org/resources/28/rirs_noises.zip"
FOLDER = "RIRS_NOISES/real_rirs_isotropic_noises/"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("data/raw/rirs"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BufferedReader(RemoteFile(URL), 1 << 20)) as z:
        names = [n for n in z.namelist() if n.startswith(FOLDER) and n.endswith(".wav") and "noise" not in Path(n).name.lower()]
        for name in names:
            target = args.out / Path(name).name
            if not target.exists():
                target.write_bytes(z.read(name))
    print(f"{len(names)} room impulse responses in {args.out}")


if __name__ == "__main__":
    main()
