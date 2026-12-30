"""Store an exported model in a GitHub Release, where the website's build picks it up.

Usage:  gh auth login                                  # once
        python -m scripts.publish_model --version v1

Each version is its own release, model-<version>, with its model card as the description. To switch
the site to another one, change "version" in web/lib/model.json, commit and push.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from utils.config import resolve_path


def check_table(checks: dict, precision: str) -> str:
    rows = ["| Checked on | Clips | EER, original | EER, this file | Same verdict |",
            "|---|---|---|---|---|"]
    rows += [f"| {name} | {c['clips']:,} | {c['eer_pytorch']:.2%} | {c['eer']:.2%} | "
             f"{c['same_verdict']:.1%} |" for name, c in checks[precision].items()]
    return "\n".join(rows)


def model_card(card: str, folder: Path) -> str:
    info = json.loads((folder / "model.json").read_text())
    checks = json.loads((folder / "check.json").read_text())
    values = {"FILE": info["file"], "SIZE": f"{info['bytes'] / 1e6:.0f} MB",
              "PRECISION": info["precision"], "CHECK": check_table(checks, info["precision"]),
              "THRESHOLD": f"{info['calibration']['threshold']:.4f}"}
    for key, value in values.items():
        card = card.replace("{{" + key + "}}", value)
    return card


def gh(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["gh", *args], check=check, text=True, capture_output=True)


def publish(version: str, folder: Path | None = None, repo: str | None = None, run=gh) -> str:
    folder = folder or resolve_path("build/web_model") / version
    repo = repo or json.loads(resolve_path("web/lib/model.json").read_text())["repo"]
    card = resolve_path(f"cards/{version}.md")
    for needed in (folder / "model.json", card):
        if not needed.exists():
            raise FileNotFoundError(f"{needed} is missing")
    info = json.loads((folder / "model.json").read_text())
    if info["test_only"]:
        raise ValueError("This export is marked as test-only, so it isn't published.")
    tag = f"model-{version}"
    if run("release", "view", tag, "--repo", repo, check=False).returncode == 0:
        # The site's address for a version must keep meaning the same model.
        raise ValueError(f"{tag} already exists. Export under a new version name instead.")
    with tempfile.TemporaryDirectory() as tmp:
        notes = Path(tmp) / "card.md"
        notes.write_text(model_card(card.read_text(), folder))
        done = run("release", "create", tag, "--repo", repo, "--title", f"Model {version}",
                   "--notes-file", str(notes), *(str(folder / name) for name in
                                                 (info["file"], "model.json", "check.json")))
    return done.stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", required=True)
    args = parser.parse_args()
    try:
        print("Published:", publish(args.version))
    except subprocess.CalledProcessError as err:
        sys.exit(err.stderr)
    except (FileNotFoundError, ValueError) as err:
        sys.exit(str(err))


if __name__ == "__main__":
    main()
