"""Write notebooks/train_v3_1_kaggle.ipynb from the same commands that ``scripts.kaggle_job train-v3-1`` runs.

So the notebook and the one-command job can never drift apart.

Usage:  python -m scripts.make_v3_1_notebook
"""

from __future__ import annotations

import json

from scripts.kaggle_job import LINK, training
from utils.config import resolve_path

INTRO = """# Version 3.1: train, compare with version 2, attack

Version 3.1 starts from version 2 and trains further on more Indian voices (new Indian English speakers and
text-to-speech fakes), with room echo, other microphones, volume changes and phone channels, and a light dose of
adversarial training. Real-world internet audio (In-the-Wild) counts double, because version 3 lost ground there.

Its release rule, `RELEASE_RULE_V3_1.md`, was fixed before it was trained. FLEURS is held out completely.

**Before you run it:** Accelerator *GPU T4 x2*, Internet on, and attach: ASVspoof 2019 (awsaf49), In-the-Wild
(abdallamohamed312), your `generated-fakes` dataset, and the outputs of `trainv2`, `make-indian-voices` and
`job-indian`. The quickest way is one command on your computer: `python -m scripts.kaggle_job push train-v3-1`.
Set `QUICK_TEST = False` for the real run."""

STEPS = {
    "GPU check": "It must be a T4: the P100 does not work with current PyTorch.",
    "Inputs": "Puts the attached datasets and versions where the project expects them.",
    "Room echoes": "325 recorded room impulse responses from OpenSLR 28 (Apache 2.0), for the echo augmentation.",
    "Training": "At most 6.5 hours. The best epoch is saved after every epoch, so a stop loses little.",
    "Tests": "On GPU 0, version 2 and 3.1 on the same test clips; at the same time on GPU 1, the adaptive attack "
             "on version 3.1 with the same clips and steps as version 2's.",
}


def cell(kind: str, text: str) -> dict:
    base = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
    return base | ({"outputs": [], "execution_count": None} if kind == "code" else {})


def shell(commands) -> str:
    lines = []
    for c in commands:
        if isinstance(c, list):  # at the same time
            lines.append("!(" + " & ".join(f"({x})" for x in c) + " ; wait)")
        else:
            lines.append("!" + c)
    return "\n".join(lines)


def main() -> None:
    quick, full = training(True), training(False)
    cells = [cell("markdown", INTRO),
             cell("markdown", f"## {list(STEPS)[0]}\n{STEPS['GPU check']}"),
             cell("code", "import subprocess\nfound = subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout\n"
                          "print(found)\nassert 'T4' in found, 'Not a T4: set the accelerator to GPU T4 x2.'"),
             cell("code", "QUICK_TEST = True  # False for the real run\n"
                          "!git clone -q https://github.com/VanshShrawankar/deepfake-detector.git /tmp/repo\n"
                          "%cd /tmp/repo\n!pip install -q -r requirements.txt"),
             cell("markdown", f"## Inputs\n{STEPS['Inputs']}"), cell("code", "!" + LINK),
             cell("markdown", f"## Room echoes\n{STEPS['Room echoes']}"),
             cell("code", "!python -m scripts.get_rirs --out data/raw/rirs"),
             cell("markdown", f"## Training\n{STEPS['Training']}"),
             cell("code", "if QUICK_TEST:\n" + "\n".join("    " + x for x in shell(quick[:2]).splitlines())
                  + "\nelse:\n" + "\n".join("    " + x for x in shell(full[:2]).splitlines())),
             cell("markdown", f"## Tests\n{STEPS['Tests']}"),
             cell("code", "if QUICK_TEST:\n    " + shell(quick[2:]) + "\nelse:\n    " + shell(full[2:]))]
    notebook = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                            "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    path = resolve_path("notebooks/train_v3_1_kaggle.ipynb")
    path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n")
    print("Wrote", path)


if __name__ == "__main__":
    main()
