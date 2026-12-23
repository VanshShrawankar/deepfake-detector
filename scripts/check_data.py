"""Report which configured datasets are on disk, with class counts per split."""

from __future__ import annotations

import argparse

import soundfile as sf

from data.adapters import FAKE, REAL, DatasetNotFoundError, build_adapter
from utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--set", nargs="*", dest="overrides", default=[])
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)

    for name in cfg["data"]["datasets"]:
        adapter = build_adapter(cfg["data"], name)
        for split in adapter.splits:
            try:
                utts = adapter.load(split)
                sf.info(str(utts[0].path))  # the first listed file really opens
            except DatasetNotFoundError as err:
                print(f"MISSING  {name}/{split}: {err}")
                continue
            labels = [u.label for u in utts]
            print(f"OK       {name}/{split}: {labels.count(REAL)} real, {labels.count(FAKE)} fake")


if __name__ == "__main__":
    main()
