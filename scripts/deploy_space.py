"""Build the API bundle and put it in a free public Hugging Face Space.

Log in first with ``hf auth login`` (a token with write access).

Usage:  python -m scripts.deploy_space
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
import uuid

from huggingface_hub import HfApi, SpaceHardware, get_token
from huggingface_hub.errors import HfHubHTTPError

from scripts.build_space import build_space
from utils.config import resolve_path

# ================= THE MODEL THAT IS LIVE =================
MODEL_RUN = "runs/main_wav2vec2_finetune"   # version 2: "runs/main_wav2vec2_v2"
# ==========================================================
SPACE = "deepfake-detector-api"
FREE_RULE = ("Free accounts may have 2 ZeroGPU Spaces, once the email address is verified and the "
             "account is over 30 days old.")


def health(url: str, token: str) -> dict | None:
    request = urllib.request.Request(f"{url}/health", headers={"Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(request, timeout=20) as reply:
            return json.load(reply)
    except (OSError, ValueError):
        return None


def deploy(run: str, space: str, wait_minutes: float = 25, api: HfApi | None = None) -> str:
    """Upload the bundle, wait until the new version answers and return its address."""
    folder = build_space(resolve_path("build/space"), resolve_path(run),
                         free_space=True)
    version = uuid.uuid4().hex[:12]  # /health reports it, so we know when the new one is running
    (folder / "VERSION").write_text(version)
    api = api or HfApi()
    repo = f"{api.whoami()['name']}/{space}"
    if not api.repo_exists(repo, repo_type="space"):
        api.create_repo(repo, repo_type="space", space_sdk="gradio", private=False,
                        space_hardware=SpaceHardware.ZERO_A10G)
    print(f"Uploading to {repo}")
    # A pattern for deletions, so files from an older version don't stay behind.
    api.upload_folder(repo_id=repo, repo_type="space", folder_path=folder,
                      delete_patterns="*", commit_message=f"Deploy {run}")
    print("Building. This takes 5 to 15 minutes the first time.")
    deadline, last = time.monotonic() + wait_minutes * 60, None
    while time.monotonic() < deadline:
        stage = str(api.get_space_runtime(repo).stage)
        if stage != last:
            last = stage
            print(f"  {last}")
        if "ERROR" in last:
            raise RuntimeError(f"The Space failed ({last}). See the logs at "
                               f"https://huggingface.co/spaces/{repo}")
        if last == "RUNNING":
            info = api.space_info(repo)
            status = health(info.host, get_token() or "")
            if status and status["version"] == version:
                print(f"Live: {info.host} | model {status['model']} | "
                      f"{'private' if info.private else 'PUBLIC'}")
                return info.host
        time.sleep(10)
    raise TimeoutError(f"Not ready after {wait_minutes:.0f} minutes. Check "
                       f"https://huggingface.co/spaces/{repo}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default=MODEL_RUN, help=f"run folder (default {MODEL_RUN})")
    parser.add_argument("--space", default=SPACE)
    args = parser.parse_args()
    try:
        deploy(args.run, args.space)
    except HfHubHTTPError as err:
        code = err.response.status_code if err.response is not None else None
        hint = {401: "Log in first: hf auth login",
                402: "Hugging Face refused a free Space. " + FREE_RULE,
                403: "Your token needs write access. If it has that: " + FREE_RULE}
        sys.exit(f"{err}\n\n{hint.get(code, '')}".strip())
    except (FileNotFoundError, RuntimeError, TimeoutError) as err:
        sys.exit(str(err))


if __name__ == "__main__":
    main()
