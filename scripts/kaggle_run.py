"""Run the version 3 notebooks on Kaggle from the terminal, privately and on a T4.

Needs ``pip install kaggle`` and your API token: kaggle.com > Settings > API > Create New Token.
A kaggle.json in ~/Downloads is moved to ~/.kaggle/ for you. It is never printed or uploaded.

  python -m scripts.kaggle_run upload            the Indian set built on this computer, as a private dataset
  python -m scripts.kaggle_run make [--quick]    or build that set on Kaggle instead
  python -m scripts.kaggle_run test              version 2 on Indian voices, and the attack lab
  python -m scripts.kaggle_run train             version 3
  python -m scripts.kaggle_run status make       is it done?
  python -m scripts.kaggle_run download train    fetch the results to build/kaggle/output/

``test`` and ``train`` need the earlier outputs. They look for your version 2 notebook by name; if that
guess is wrong, name it with --v2 USER/NOTEBOOK. The uploaded Indian set is used if there is one, else
the output of ``make``; --indian USER/DATASET names another.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

from utils.config import resolve_path

T4 = "NvidiaTeslaT4"
SLUGS = {"make": "make-indian-voices", "test": "attack-and-indian-test", "train": "train-deepfake-v3"}
NOTEBOOKS = {"make": "make_indian_voices_kaggle", "test": "attack_and_indian_test_kaggle",
             "train": "train_v3_kaggle"}
PUBLIC_DATA = ["awsaf/asvpoof-2019-dataset", "abdallamohamed312/in-the-wild-audio-deepfake"]
INDIAN = "indian-voices"
FOLDER = Path.home() / ".kaggle"


def username() -> str:
    token = FOLDER / "kaggle.json"
    download = Path.home() / "Downloads" / "kaggle.json"
    if not token.exists() and download.exists():
        FOLDER.mkdir(exist_ok=True)
        shutil.move(download, token)
    if not token.exists():
        sys.exit("No Kaggle token. On kaggle.com open Settings > API > Create New Token, leave kaggle.json "
                 "in Downloads, and run this again.")
    token.chmod(0o600)
    return json.loads(token.read_text())["username"]


def kaggle(*arguments, capture: bool = False) -> str:
    command = [str(Path(sys.executable).with_name("kaggle")), *map(str, arguments)]
    done = subprocess.run(command, text=True, capture_output=capture)
    if done.returncode:
        sys.exit((done.stderr or done.stdout or "") if capture else f"kaggle {arguments[0]} failed")
    return done.stdout or ""


def mine(kind: str) -> list[str]:
    rows = csv.DictReader(io.StringIO(kaggle(kind, "list", "--mine", "--csv", capture=True)))
    return [row["ref"] for row in rows if row.get("ref")]


def metadata(step: str, user: str, slug: str, v2: str | None, indian: str | None,
             datasets: list[str], kernels: list[str]) -> dict:
    """The kernel-metadata.json for one step, always private."""
    data, outputs = [], []
    if step != "make":
        data = PUBLIC_DATA + [d for d in datasets if d.endswith("/generated-fakes")]
        found = v2 or next((k for k in kernels if "v2" in k and "train" in k), None)
        if not found:
            sys.exit("Which notebook trained version 2? Name it with --v2. Yours are:\n  "
                     + "\n  ".join(kernels))
        outputs = [found]
        indian = indian or next((d for d in datasets if d == f"{user}/{INDIAN}"), None)
        if indian:
            data.append(indian)
        else:
            outputs.append(f"{user}/{SLUGS['make']}")
        if step == "train" and f"{user}/{SLUGS['test']}" in kernels:
            outputs.append(f"{user}/{SLUGS['test']}")
    return {"id": f"{user}/{slug}", "title": slug, "code_file": "notebook.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": data, "kernel_sources": outputs, "competition_sources": []}


def notebook(step: str, quick: bool) -> str:
    text = resolve_path(f"notebooks/{NOTEBOOKS[step]}.ipynb").read_text()
    if text.count("QUICK_TEST = True\\n") != 1:
        raise ValueError("The notebook should set QUICK_TEST = True exactly once")
    return text if quick else text.replace("QUICK_TEST = True\\n", "QUICK_TEST = False\\n")


def upload(user: str) -> None:
    """Put the locally built Indian set into a private Kaggle dataset."""
    archive = resolve_path("data/raw/indian_voices.zip")
    if not archive.exists():
        sys.exit(f"{archive} is missing. Build it with fakes/indian.py, or on Kaggle with 'make'.")
    folder = resolve_path(f"build/kaggle/{INDIAN}")
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(archive, folder / archive.name)
    (folder / "dataset-metadata.json").write_text(json.dumps(
        {"title": "Indian Voices", "id": f"{user}/{INDIAN}", "licenses": [{"name": "other"}]}))
    kaggle("datasets", "create", "-p", folder)  # private unless --public is given
    print("Kaggle needs a few minutes to unpack it before you start the next step.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("action", choices=(*SLUGS, "upload", "status", "download"))
    parser.add_argument("step", nargs="?", choices=tuple(SLUGS))
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--v2")
    parser.add_argument("--indian")
    args = parser.parse_args()
    user = username()
    if args.action == "upload":
        upload(user)
        return
    step = args.step if args.action in ("status", "download") else args.action
    if step is None:
        parser.error(f"{args.action} needs a step: {', '.join(SLUGS)}")
    slug = SLUGS[step] + ("-quick" if args.quick else "")
    if args.action == "status":
        kaggle("kernels", "status", f"{user}/{slug}")
        return
    if args.action == "download":
        out = resolve_path(f"build/kaggle/output/{slug}")
        out.mkdir(parents=True, exist_ok=True)
        kaggle("kernels", "output", f"{user}/{slug}", "-p", out)
        return
    folder = resolve_path(f"build/kaggle/{slug}")
    folder.mkdir(parents=True, exist_ok=True)
    needs = step != "make"
    info = metadata(step, user, slug, args.v2, args.indian, mine("datasets") if needs else [],
                    mine("kernels") if needs else [])
    (folder / "notebook.ipynb").write_text(notebook(step, args.quick))
    (folder / "kernel-metadata.json").write_text(json.dumps(info, indent=2))
    print("Attaching:", ", ".join(info["dataset_sources"] + info["kernel_sources"]) or "nothing")
    kaggle("kernels", "push", "-p", folder, "--accelerator", T4)
    print(f"Check on it: python -m scripts.kaggle_run status {step}{' --quick' if args.quick else ''}")


if __name__ == "__main__":
    main()
