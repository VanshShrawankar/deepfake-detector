"""Everything that turns a finished version 2 training run into the live site, in one command.

Download deepfake_detector_main_wav2vec2_v2.zip from the Kaggle notebook's output to ~/Downloads, then:

    make finalize                       # or: python -m scripts.finalize

 1. unpack the run and its before/after results
 2. check them; if something looks wrong, STOP, and suggest cutoffs from validation clips
 3. update the website's charts, README.md, docs/REPORT.md and the model card
 4. export the model for the browser and compare it with the original
 5. switch the site to it, build the site and run every test
 6. publish the model, commit, push and wait until the site is live

Nothing leaves this computer before step 6. After a stop in step 2, decide yourself:

    make finalize ARGS="--cutoff trained"     keep the cutoff from training
    make finalize ARGS="--cutoff eer"         equal errors on validation clips
    make finalize ARGS="--cutoff 0.05"        at most 5% missed fakes on validation clips

--no-publish stops after step 5, so that you can look first.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np

from data.adapters import FAKE, REAL
from eval.metrics import compute_metrics
from models.calibration import FILE_NAME, Calibration, fit_calibration
from scripts import build_site_data
from scripts.update_docs import caveats, results_table, tools_table, update_docs
from utils.config import REPO_ROOT

RUN, OLD_RUN = "main_wav2vec2_v2", "main_wav2vec2_finetune"
SITE = "https://deepfake-detector-blond.vercel.app"
SWITCH = "web/lib/model.json"
CHANGED = (build_site_data.RESULTS, build_site_data.SCORES, SWITCH, "README.md", "docs/REPORT.md",
           "MODEL_CARD.md")
# Above these, an ordinary user would notice. They only decide when to stop and ask.
MAX_FALSE_ALARMS, MAX_MISSED, MAX_EER_RISE, MAX_UNSURE = 0.10, 0.10, 0.01, 0.20
VALIDATION_CLIPS = 400  # per dataset and class


class Stop(Exception):
    """Ends the command with a message for the person who ran it."""


def say(text: str) -> None:
    print(f"\n==> {text}", flush=True)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# 1. Unpack -----------------------------------------------------------------------------------------

def find_download(downloads: Path) -> Path:
    """The newest output of the full training: the zip, or the folder that Safari makes of it."""
    needed = {f"runs/{RUN}/best.pt", f"results/{RUN}/before_after.json"}
    problems = []
    for path in sorted(downloads.glob(f"deepfake_detector_{RUN}*"),
                       key=lambda p: p.stat().st_mtime, reverse=True):
        if path.is_dir():
            missing = {n for n in needed if not (path / n).exists()}
        elif not zipfile.is_zipfile(path):
            problems.append(f"{path.name} is not a zip file ({path.stat().st_size:,} bytes). Kaggle's "
                            "download links expire: reload the page and download it again.")
            continue
        else:
            with zipfile.ZipFile(path) as archive:
                missing = needed - set(archive.namelist())
        if not missing:
            return path
        problems.append(f"{path.name} has no {', '.join(sorted(missing))}. Did the notebook finish?")
    raise Stop("\n".join(problems) or
               f"No deepfake_detector_{RUN}.zip in {downloads}. Download it from the Output panel of the "
               "Kaggle notebook. (quick_test_v2 is only the quick test.)")


def unpack(source: Path, root: Path) -> tuple[Path, Path]:
    run, results = root / "runs" / RUN, root / "results" / RUN
    tmp = root / "build" / "v2_download"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    if source.is_dir():
        shutil.copytree(source, tmp, dirs_exist_ok=True)
    else:
        with zipfile.ZipFile(source) as archive:
            archive.extractall(tmp)
    new = tmp / "runs" / RUN
    if (run / "best.pt").exists() and digest(run / "best.pt") != digest(new / "best.pt"):
        kept = run.with_name(f"{RUN}_before_{datetime.now():%Y%m%d_%H%M%S}")
        run.rename(kept)
        print(f"Another version 2 was here already. It is kept in {kept.name}.")
    shutil.copytree(new, run, dirs_exist_ok=True)
    shutil.rmtree(results, ignore_errors=True)
    shutil.copytree(tmp / "results" / RUN, results)
    if (tmp / "splits").exists():
        shutil.copytree(tmp / "splits", run / "splits", dirs_exist_ok=True)
    shutil.rmtree(tmp)
    report = json.loads((results / "before_after.json").read_text())
    if (report["before"], report["after"]) != (OLD_RUN, RUN):
        raise Stop(f"This compares {report['before']} with {report['after']}, not {OLD_RUN} with {RUN}.")
    return run, results


# 2. Check ------------------------------------------------------------------------------------------

def find_problems(results: dict, skipped: list[str]) -> tuple[list[str], list[str]]:
    """(reasons to stop, things worth knowing), from the website's results."""
    problems, notes = [], []
    done = {t["id"] for t in results["tests"]}
    for key, (_, title, _) in build_site_data.TESTS.items():
        if key not in done:
            problems.append(f"{title} was not tested. If the notebook ran out of time, attach its output to a "
                            "new session and run it again to finish.")
    for test in results["tests"]:
        old, new = test["v1"], test["v2"]
        if new["falseAlarms"] > MAX_FALSE_ALARMS:
            problems.append(f"{test['title']}: {new['falseAlarms']:.0%} of real voices are called fake "
                            f"(version 1: {old['falseAlarms']:.0%}).")
        if new["missedFakes"] > MAX_MISSED:
            problems.append(f"{test['title']}: {new['missedFakes']:.0%} of fakes are missed "
                            f"(version 1: {old['missedFakes']:.0%}).")
        if new["eer"] > old["eer"] + MAX_EER_RISE:
            problems.append(f"{test['title']}: the EER got worse, from {old['eer']:.1%} to {new['eer']:.1%}.")
        if (new["unsure"] or 0) > MAX_UNSURE:
            problems.append(f"{test['title']}: {new['unsure']:.0%} of clips get no verdict.")
    for test in results["robustness"]:
        new = test["v2"]
        for key, what in (("falseAlarms", "real voices called fake"), ("missedFakes", "fakes missed")):
            if new[key] > 0.25:
                notes.append(f"{test['title']}: {new[key]:.0%} of {what}.")
    if skipped:
        notes.append("Not tested, out of time: " + ", ".join(skipped))
    return problems, notes


def check_training_data(run: Path) -> list[str]:
    """The model card and the website say what version 2 trained on, so it has to be true."""
    path = run / "data.json"
    used = json.loads(path.read_text())["train"] if path.exists() else {}
    names = {"in_the_wild": "In-the-Wild", "generated_fakes": "your own 2026 fakes"}
    return [f"Version 2 did not train on {title}, but cards/v2.template.md, README.md, docs/REPORT.md and "
            "web/app/research/page.tsx say that it did. Correct them, or train it again with that dataset."
            for key, title in names.items() if key not in used]


def validation_scores(run: Path, root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(labels, scores, datasets) of version 2 on a fixed sample of its own validation clips."""
    import torch

    from data.adapters import DatasetNotFoundError, load_utterances
    from data.dataset import build_loader
    from data.splits import read_split_file
    from eval.evaluate import score_loader
    from eval.held_out import DATA_FILE, check_held_out
    from models.detector import load_checkpoint
    from scripts.sample_in_the_wild import sample
    from utils.runtime import get_device

    cached = run / "validation_sample.csv"
    if not cached.exists():
        device = get_device("auto")
        model, cfg, _ = load_checkpoint(run / "best.pt", device, recalibrated=False)
        used = json.loads((run / DATA_FILE).read_text())["dev"]
        cfg["data"]["num_workers"] = 0
        datasets = cfg["data"]["datasets"]
        for name, at in (("asvspoof2019_la", "LA"), ("generated_fakes", "generated_fakes")):
            if name in datasets:
                datasets[name]["root"] = str(root / "data/raw" / at)
        if "generated_fakes" in used:
            datasets["generated_fakes"]["split_file"] = str(run / "splits/generated_fakes.csv")
            datasets["generated_fakes"].pop("align_with", None)
        sources = {name: "dev" if name == "asvspoof2019_la" else "val" for name in used}
        if "in_the_wild" in used:
            people = {s for s, part in read_split_file(root / "splits/in_the_wild.csv").items()
                      if part == "val"}
            folder = root / "data/raw/in_the_wild_val"
            if not (folder / "meta.csv").exists():
                print("Downloading a sample of In-the-Wild's validation clips (once)")
                sample(folder, VALIDATION_CLIPS, speakers=people)
            datasets["in_the_wild"] = {"adapter": "in_the_wild", "root": str(folder)}
            sources["in_the_wild"] = "all"
        rng, items = np.random.default_rng(cfg["seed"]), []
        for name, split in sources.items():
            try:
                found = load_utterances(cfg, {"dataset": name, "split": split})
            except DatasetNotFoundError:
                print(f"NOT USED for the suggestion: {name} is not on this computer")
                continue
            for label in (REAL, FAKE):
                group = [u for u in found if u.label == label]
                picks = rng.choice(len(group), min(VALIDATION_CLIPS, len(group)), replace=False)
                items += [group[i] for i in sorted(picks)]
        check_held_out(run, cfg, items, parts=("train",))
        labels, scores, metadata = score_loader(model, build_loader(cfg, items, 16), device)
        del model
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        with open(cached, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["dataset", "label", "score"])
            writer.writerows([m["dataset"], int(y), repr(float(s))]
                             for m, y, s in zip(metadata, labels, scores))
    with open(cached, newline="") as f:
        rows = list(csv.DictReader(f))
    return (np.array([int(r["label"]) for r in rows]), np.array([float(r["score"]) for r in rows]),
            np.array([r["dataset"] for r in rows]))


def choose_cutoff(choice: str, validation, unsure_share: float) -> Calibration:
    if choice == "eer":
        return fit_calibration(*validation, method="eer", unsure_share=unsure_share)
    try:
        target = float(choice)
    except ValueError:
        raise Stop('--cutoff must be "trained", "eer" or a share of missed fakes such as 0.05') from None
    return fit_calibration(*validation, method="missed_fakes", target=target, unsure_share=unsure_share)


def suggest(validation, trained: Calibration, unsure_share: float) -> str:
    labels, scores, datasets = validation
    names = np.unique(datasets)

    def average(label, threshold):
        parts = [scores[(datasets == n) & (labels == label)] for n in names]
        return np.mean([(p <= threshold).mean() if label == REAL else (p > threshold).mean()
                        for p in parts if len(p)])

    lines = ["On validation clips (never the test clips), averaged over " + ", ".join(names) + ":", "",
             f"  {'--cutoff':<10}{'score':>8}{'fakes missed':>15}{'false alarms':>15}"]
    options = {"trained": trained} | {c: choose_cutoff(c, validation, unsure_share)
                                      for c in ("0.05", "eer")}
    for name, cal in options.items():
        lines.append(f"  {name:<10}{cal.threshold:>8.2f}{average(FAKE, cal.threshold):>14.1%} "
                     f"{average(REAL, cal.threshold):>14.1%}")
    lines += ["", "SUGGESTED: --cutoff eer, the point where validation clips have equally many errors of "
              "both kinds.", f"This uses a sample of up to {VALIDATION_CLIPS} clips per class and dataset, so "
              "expect the rates to be off by a point or two."]
    return "\n".join(lines)


def apply_cutoff(results: Path, calibration: Calibration) -> Path:
    """A copy of the comparison with version 2 judged at another cutoff. Its EERs don't change."""
    out = results.with_name(f"{results.name}_new_cutoff")
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(results, out)
    report = json.loads((out / "before_after.json").read_text())
    band = (calibration.unsure_low, calibration.unsure_high)
    for row in report["rows"]:
        if row["variant"] != "after":
            continue
        for path in sorted((out / "before_after_scores/after").glob(f"{row['test']}_*.csv")):
            labels, scores, _ = build_site_data.read_scores(path)
            m = compute_metrics(labels, scores, calibration.threshold, unsure=band)
            if abs(m["eer"] - row["eer"]) < 1e-6 and len(labels) == row["n_real"] + row["n_fake"]:
                row |= {k: m[k] for k in row if k in m and not k.startswith("eer")}
                break
        else:
            raise Stop(f"No score file matches {row['test']}")
    report["calibration"]["after"] = calibration.to_dict()
    (out / "before_after.json").write_text(json.dumps(report, indent=2))
    return out


# 3 to 6 --------------------------------------------------------------------------------------------

def write_card(root: Path, version: str, results: dict) -> Path:
    template = (root / "cards/v2.template.md").read_text()
    cutoff = results["versions"]["v2"]["cutoff"]
    for key, value in {"VERSION": version, "TESTS": results_table(results, "tests"),
                       "ROBUSTNESS": results_table(results, "robustness"),
                       "TOOLS": tools_table(results), "CAVEATS": caveats(results),
                       "CUTOFF": f"{cutoff:.2f}"}.items():
        template = template.replace(f"[[{key}]]", value)
    path = root / "cards" / f"{version}.md"
    path.write_text(template)
    return path


def shell(*command: str, cwd: Path, env: dict | None = None) -> None:
    print("$", " ".join(command), flush=True)
    if subprocess.run(command, cwd=cwd, env={**os.environ, **(env or {})}).returncode:
        raise Stop(f"This step failed: {' '.join(command)}\nThe reason is above. Nothing was published.")


def git(*args: str, root: Path) -> str:
    return subprocess.run(["git", *args], cwd=root, check=True, text=True, capture_output=True).stdout.strip()


def check_ready(root: Path, publishing: bool) -> None:
    # This command writes the CHANGED files itself, so they may be left over from an earlier try.
    dirty = "\n".join(line for line in git("status", "--porcelain", "--untracked-files=no",
                                           root=root).splitlines() if line.split()[-1] not in CHANGED)
    if dirty:
        raise Stop(f"There are changes that aren't committed:\n{dirty}\nCommit them, or undo them with "
                   "'git restore', then run this again.")
    if not publishing:
        return
    if git("branch", "--show-current", root=root) != "main":
        raise Stop("Switch to the main branch first: git switch main")
    git("fetch", "origin", "main", root=root)
    if git("rev-list", "HEAD..origin/main", root=root):
        raise Stop("GitHub has newer commits. Get them first: git pull")
    if subprocess.run(["gh", "auth", "status"], capture_output=True).returncode:
        raise Stop("GitHub's command line tool isn't logged in. Run: gh auth login")


def publish_once(root: Path, version: str) -> None:
    """Publishes, or carries on if an earlier attempt already published exactly this file."""
    from scripts.publish_model import publish

    repo = json.loads((root / SWITCH).read_text())["repo"]
    local = json.loads((root / "build/web_model" / version / "model.json").read_text())
    url = f"https://github.com/{repo}/releases/download/model-{version}/model.json"
    try:
        with urllib.request.urlopen(url, timeout=60) as reply:
            remote = json.load(reply)
    except OSError:
        print("Published:", publish(version))
        return
    same = all(remote[k] == local[k] for k in ("sha256", "calibration"))
    if not same:
        raise Stop(f"Another model is already published as {version}. Use a new name, for example: "
                   f'make finalize ARGS="--version {version}.1"')
    print(f"{version} is already published")


def wait_until_live(name: str, minutes: int = 8) -> bool:
    for _ in range(minutes * 6):
        try:
            request = urllib.request.Request(f"{SITE}/model/model.json?{time.time():.0f}")
            with urllib.request.urlopen(request, timeout=30) as reply:
                if json.load(reply)["name"] == name:
                    return True
        except (OSError, ValueError):
            pass
        time.sleep(10)
    return False


def finalize(downloads: Path, cutoff: str | None = None, version: str = "v2", publishing: bool = True,
             per_class: int = 500, root: Path = REPO_ROOT) -> None:
    check_ready(root, publishing)

    say("1/6 Unpacking version 2")
    source = find_download(downloads)
    print("Found", source)
    run, folder = unpack(source, root)

    say("2/6 Checking the results")
    report = json.loads((folder / "before_after.json").read_text())
    trained = Calibration.from_dict(report["calibration"]["after"])
    share = 0.05 if trained.unsure_high > trained.unsure_low else 0.0
    (run / FILE_NAME).unlink(missing_ok=True)
    if cutoff not in (None, "trained"):
        calibration = choose_cutoff(cutoff, validation_scores(run, root), share)
        (run / FILE_NAME).write_text(json.dumps(calibration.to_dict(), indent=2) + "\n")
        folder = apply_cutoff(folder, calibration)
        print(f"Using a cutoff of {calibration.threshold:.2f}, chosen on validation clips ({cutoff})")
    results, scores = build_site_data.from_comparison(folder)
    print(results_table(results, "tests"), results_table(results, "robustness"), sep="\n\n")
    problems, notes = find_problems(results, report["skipped"])
    problems += check_training_data(run)
    for note in notes:
        print("Note:", note)
    if problems:
        print("\n" + "!" * 72 + "\nWARNING: version 2 needs a closer look\n" +
              "\n".join(f"  - {p}" for p in problems) + "\n" + "!" * 72)
        if cutoff is None:
            print("\n" + suggest(validation_scores(run, root), trained, share))
            raise Stop("Stopped. Nothing was changed on the site or published.\n"
                       'Choose a cutoff and run it again, for example: make finalize ARGS="--cutoff eer"\n'
                       'To go on with the trained cutoff:                make finalize ARGS="--cutoff trained"')
        print(f"Going on, because you chose --cutoff {cutoff}.")
    else:
        print("Nothing looks wrong.")

    say("3/6 Exporting the model for the browser")
    from scripts.export_web_model import export_web_model
    info = export_web_model(run, version, per_class)

    say("4/6 Updating the website's charts and the documents")
    build_site_data.keep_untested(results, scores, root)
    build_site_data.write(results, scores, root)
    card = write_card(root, version, results)
    switch = json.loads((root / SWITCH).read_text()) | {"version": version}
    (root / SWITCH).write_text(json.dumps(switch, indent=2) + "\n")
    update_docs(root)

    say("5/6 Building the site and running the tests")
    web = root / "web"
    if not (web / "node_modules").exists():
        shell("npm", "ci", cwd=web)
    shell("npm", "run", "build", cwd=web, env={"MODEL_DIR": str(root / "build/web_model" / version)})
    shell(sys.executable, "-m", "pytest", "-q", cwd=root)

    if not publishing:
        print("\nReady, but not published. Look at it: cd web && npm run preview\n"
              "To publish, run this again without --no-publish. To undo the changes: git restore .")
        return

    say("6/6 Publishing")
    publish_once(root, version)
    git("add", *CHANGED, str(card.relative_to(root)), root=root)
    if git("diff", "--cached", "--name-only", root=root):
        git("commit", "-m", f"Switch to version 2 of the model ({version}) with its results", root=root)
    shell("git", "push", "origin", "main", cwd=root)
    print("Waiting for Vercel to update the site...")
    if not wait_until_live(info["name"]):
        raise Stop(f"Everything is published, but {SITE} doesn't show the new model yet. Look at the newest "
                   "deployment on vercel.com.")
    print(f"\nDone. Version 2 is live: {SITE}\nIt is still hidden from search engines. To go public, set "
          "launched: true in web/lib/site.ts, commit and push.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--downloads", type=Path, default=Path.home() / "Downloads")
    parser.add_argument("--cutoff", help='"trained", "eer" or a share of missed fakes such as 0.05')
    parser.add_argument("--version", default="v2", help="name of the published model")
    parser.add_argument("--per-class", type=int, default=500, help="clips to check the export on")
    parser.add_argument("--no-publish", action="store_true", help="stop before anything is public")
    args = parser.parse_args()
    try:
        finalize(args.downloads, args.cutoff, args.version, not args.no_publish, args.per_class)
    except Stop as stop:
        sys.exit(f"\n{stop}")
    except subprocess.CalledProcessError as err:
        sys.exit(f"\nThis step failed: {' '.join(map(str, err.cmd))}\n{err.stderr}")


if __name__ == "__main__":
    main()
