"""Turn the Indian-voices and attack results into web/data/lab.json, for two website sections.

  python -m scripts.build_lab_data --v2 results/main_wav2vec2_v2
  python -m scripts.build_lab_data --v2 results/main_wav2vec2_v2 --v3 results/main_wav2vec2_v3

Each folder holds indian/indian.json and attack.json. Only totals are written: no clip names, no
speakers and no audio.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.indian import title_of
from utils.config import resolve_path
from utils.runtime import write_json

OUT = "web/data/lab.json"
TOOLS = {"knnvc": "kNN-VC", "openvoice": "OpenVoice V2", "chatterbox": "Chatterbox"}


def indian(rows: list[dict], run: str) -> dict:
    """group -> rates on undamaged clips, and condition -> rates for all clips."""
    keep = {"real": "n_real", "fake": "n_fake", "speakers": "speakers", "eer": "eer", "eerLow": "eer_ci_low",
            "eerHigh": "eer_ci_high", "auc": "auc", "missedFakes": "missed_fake_rate",
            "falseAlarms": "false_alarm_rate", "unsure": "unsure_rate"}
    rows = [r for r in rows if r["run"] == run]
    short = lambda r: {site: r[ours] for site, ours in keep.items()}  # noqa: E731
    return {"groups": {r["group"]: short(r) for r in rows if r["condition"] == "clean"},
            "conditions": {r["condition"]: short(r) for r in rows if r["group"] == "all"}}


def attack(result: dict) -> dict:
    rows = [{"method": r["method"], "direction": "fakeToReal" if r["direction"] == "fake to real" else "realToFake",
             "snr": r["snr_db"], "after": r["after"], "clips": r["right_before"], "fooled": r["fooled_rate"],
             "low": r["ci_low"], "high": r["ci_high"], "unsure": r["unsure_rate"]} for r in result["rows"]]
    return {"steps": result["steps"], "rows": rows}


def build(folders: dict[str, Path | None]) -> dict:
    versions = {}
    for name, folder in folders.items():
        if folder is None:
            versions[name] = None
            continue
        rows = json.loads((folder / "indian" / "indian.json").read_text())["rows"]
        attacked = json.loads((folder / "attack.json").read_text())
        versions[name] = {"indian": indian(rows, attacked["run"]), "attack": attack(attacked)}
    groups = versions["v2"]["indian"]["groups"]
    return {"groups": {g: TOOLS.get(g.partition(":")[2], title_of(g)) for g in groups},
            "versions": versions}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--v2", type=Path, required=True)
    parser.add_argument("--v3", type=Path)
    args = parser.parse_args()
    write_json(build({"v2": resolve_path(args.v2), "v3": resolve_path(args.v3) if args.v3 else None}),
               resolve_path(OUT))
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
