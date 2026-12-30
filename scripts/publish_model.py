"""Put an exported model in a free public Hugging Face model repo, for the website to download.

Usage:  hf auth login                                  # once, with a write token
        python -m scripts.publish_model --version v1

Each version has its own folder there, so publishing v2 doesn't change a site that uses v1.
To switch the site, change "version" in web/lib/model.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError, LocalTokenNotFoundError

from utils.config import resolve_path

SITE_CONFIG = "web/lib/model.json"


def check_table(checks: dict, precision: str) -> str:
    rows = ["| Checked on | Clips | EER, original | EER, this file | Same verdict |",
            "|---|---|---|---|---|"]
    rows += [f"| {name} | {c['clips']:,} | {c['eer_pytorch']:.2%} | {c['eer']:.2%} | "
             f"{c['same_verdict']:.1%} |" for name, c in checks[precision].items()]
    return "\n".join(rows)


def model_card(card: str, folder: Path) -> str:
    info = json.loads((folder / "model.json").read_text())
    checks = json.loads((folder / "check.json").read_text())
    values = {"FILE": f"{folder.name}/{info['file']}", "SIZE": f"{info['bytes'] / 1e6:.0f} MB",
              "PRECISION": info["precision"], "CHECK": check_table(checks, info["precision"]),
              "THRESHOLD": f"{info['calibration']['threshold']:.4f}"}
    for key, value in values.items():
        card = card.replace("{{" + key + "}}", value)
    return card


def publish(version: str, name: str, api: HfApi | None = None, folder: Path | None = None,
            site_config: Path | None = None) -> str:
    folder = folder or resolve_path("build/web_model") / version
    site_config = site_config or resolve_path(SITE_CONFIG)
    card = resolve_path(f"cards/{version}.md")
    for needed in (folder / "model.json", card):
        if not needed.exists():
            raise FileNotFoundError(f"{needed} is missing")
    if json.loads((folder / "model.json").read_text())["test_only"]:
        raise ValueError("This export is marked as test-only, so it isn't published.")
    api = api or HfApi()
    repo = f"{api.whoami()['name']}/{name}"
    api.create_repo(repo, repo_type="model", private=False, exist_ok=True)
    api.upload_folder(repo_id=repo, folder_path=folder, path_in_repo=version,
                      commit_message=f"Add {version}")
    api.upload_file(repo_id=repo, path_in_repo="README.md",
                    path_or_fileobj=model_card(card.read_text(), folder).encode(),
                    commit_message=f"Model card for {version}")
    site = json.loads(site_config.read_text())
    if site["repo"] != repo:
        site_config.write_text(json.dumps({**site, "repo": repo}, indent=2) + "\n")
    return f"https://huggingface.co/{repo}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", required=True)
    parser.add_argument("--name", default="deepfake-detector", help="name of the model repo")
    args = parser.parse_args()
    try:
        print("Published:", publish(args.version, args.name))
    except LocalTokenNotFoundError:
        sys.exit("Log in first: hf auth login")
    except (HfHubHTTPError, FileNotFoundError, ValueError) as err:
        sys.exit(str(err))


if __name__ == "__main__":
    main()
