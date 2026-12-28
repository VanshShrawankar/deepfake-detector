"""Report which configured datasets are on disk, with class counts per split.

A corpus that is absent is only reported, since the cross-dataset ones are optional.
A corpus that is present but has files missing makes the command fail.
"""

from __future__ import annotations

import argparse
import sys

import soundfile as sf

from data.adapters import FAKE, REAL, DatasetNotFoundError, build_adapter
from utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--set", nargs="*", dest="overrides", default=[])
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)

    incomplete = False
    for name in cfg["data"]["datasets"]:
        adapter = build_adapter(cfg["data"], name)
        for split in adapter.splits:
            try:
                utts = adapter.load(split)
            except DatasetNotFoundError as err:
                print(f"MISSING  {name}/{split}: {err}")
                continue
            absent = [u.path for u in utts if not u.path.exists()]
            if absent:
                incomplete = True
                print(f"BROKEN   {name}/{split}: {len(absent)} of {len(utts)} files are missing, "
                      f"e.g. {absent[0]}")
                continue
            sf.info(str(utts[0].path))  # the first listed file really opens
            labels = [u.label for u in utts]
            print(f"OK       {name}/{split}: {labels.count(REAL)} real, {labels.count(FAKE)} fake")
    if incomplete:
        sys.exit("Some datasets are incomplete; extract their archives again.")


if __name__ == "__main__":
    main()
