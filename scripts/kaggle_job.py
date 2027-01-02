"""Run a list of this project's commands on Kaggle as a private script, on a free CPU or on a T4.

For steps that need no notebook to read along. The job clones the public repo at the commit you are on, so
push first. CPU jobs use none of the weekly GPU hours.

  python -m scripts.kaggle_job push voices --quick      start it
  python -m scripts.kaggle_job status voices --quick
  python -m scripts.kaggle_job download voices          results go to build/kaggle/output/<job>/
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

from scripts.kaggle_run import PUBLIC_DATA, T4, kaggle, username
from utils.config import resolve_path

KNN = "git clone -q https://github.com/bshall/knn-vc.git /tmp/knn-vc && git -C /tmp/knn-vc checkout -q c616845c4e309e24d5927f15adbdf277a3d65358"
OPENVOICE = ("git clone -q https://github.com/myshell-ai/OpenVoice.git /tmp/OpenVoice && "
             "git -C /tmp/OpenVoice checkout -q 74a1d147b17a8c3092dd5430504bd83ef6c7eb23")
VOICES = ["rtatman/speech-accent-archive", "omzack/l2arctic-speech-corpus"]
PREPARE = ("python -m fakes.indian_more prepare --work /tmp/work {quick} --saa $(python -m scripts.kaggle_inputs saa) "
           "--l2 $(python -m scripts.kaggle_inputs l2) && mkdir -p /kaggle/working/work && "
           "cp /tmp/work/plan.json /tmp/work/splits.csv /kaggle/working/work/")
VENV = "pip install -q uv && uv venv -q --python 3.11 /tmp/env && uv pip install -q --python /tmp/env/bin/python {} "
SPEAK = ("env -u PYTHONPATH MPLBACKEND=Agg /tmp/env/bin/python fakes/clone_indian_tts.py --model {} --work /tmp/work "
         "--max-hours {{hours}} ; mkdir -p /kaggle/working/work/fake && cp -r /tmp/work/fake/{} /kaggle/working/work/fake/")
RUNS = ["{user}/trainv2", "{user}/train-deepfake-v3"]
ATTACK_DATA = ["awsaf49/asvpoof-2019-dataset", "abdallamohamed312/in-the-wild-audio-deepfake", "{user}/generated-fakes"]
LINK = "python -m scripts.kaggle_inputs link"
# The same data, clips and seed for both versions.
DATA = ("--set data.datasets.generated_fakes.split_file=runs/main_wav2vec2_v2/splits/generated_fakes.csv "
        "data.datasets.indian_voices.split_file=splits/indian_voices.csv data.datasets.indian_voices.adapter=real_fake_folder "
        "data.datasets.indian_voices.root=data/raw/indian_voices data.num_workers=4 seed=42")
V31 = ("--set data.datasets.generated_fakes.split_file=runs/main_wav2vec2_v2/splits/generated_fakes.csv "
       "data.datasets.indian_voices.split_file=splits/indian_voices.csv data.num_workers=4")
CHANNELS = "--channels mp3 opus gsm g711_alaw"
# The full adaptive attack: 500 real and 500 fake clips in all, shared out over the four test sets
# (--per-class counts all sets together). Version 3.1 is attacked with exactly these settings, on the same
# clips, for the release rule.
FULL_ATTACK = "--per-class 500 --eot-steps 30"


def attacks(gpu: int, version: str, quick: bool) -> str:
    """Everything for one version on one GPU, one step after the other. Finished parts are kept."""
    run, out = f"runs/main_wav2vec2_{version}", f"/kaggle/working/results/{version}"
    env = f"CUDA_VISIBLE_DEVICES={gpu} python -m"
    if quick:
        steps = [f"eval.defence --run {run} --passes 2 --per-class 6 --out {out}",
                 f"eval.attack --run {run} --method eot --fast --per-class 8 --eot-steps 4 --snr 50 {CHANNELS} --out {out}/eot",
                 f"eval.attack --run {run} --method eot --fast --defence 2 --per-class 4 --eot-steps 3 --snr 50 --out {out}/eot_defended"]
        if version == "v2":  # is the fast attack as strong as the full one?
            steps += [f"eval.attack --run {run} --method eot --per-class 16 --eot-steps 20 --snr 50 --out {out}/check_full",
                      f"eval.attack --run {run} --method eot --fast --per-class 16 --eot-steps 20 --snr 50 --out {out}/check_fast"]
    else:
        steps = [f"eval.defence --run {run} --passes 8 --per-class 500 --out {out}",
                 f"eval.attack --run {run} --method eot --fast {FULL_ATTACK} {CHANNELS} --max-hours 1.7 --out {out}/eot",
                 f"eval.attack --run {run} --method eot --fast --defence 8 --per-class 60 --eot-steps 30 --max-hours 0.45 --out {out}/eot_defended"]
    return " ; ".join(f"{env} {step} {DATA}" for step in steps)

# commands run one after the other; a list inside runs at the same time. {quick} is --quick or nothing.
JOBS = {
    "voices": {"data": VOICES, "hours": 6, "commands": [
        "pip install -q librosa piper-tts", KNN, OPENVOICE, PREPARE,
        "python -m fakes.indian_more speak --work /tmp/work --knnvc /tmp/knn-vc --openvoice /tmp/OpenVoice --device cpu",
        "python - <<'X'\nimport json, shutil, pathlib\nw = pathlib.Path('/tmp/work'); o = pathlib.Path('/kaggle/working/work')\n"
        "for c in json.loads((w / 'plan.json').read_text())['real']:\n"
        "    (o / c['path']).parent.mkdir(parents=True, exist_ok=True); shutil.copy(w / c['path'], o / c['path'])\nX",
        "cp -r /tmp/work/fake /kaggle/working/work/"]},
    "attack": {"gpu": True, "hours": 2.6, "quick_hours": 0.5, "kernels": [*RUNS, "{user}/make-indian-voices"],
               "data": ATTACK_DATA, "commands": [LINK, ["ATTACK 0 v2", "ATTACK 1 v3"]]},
    # On a free CPU: is the fast attack as strong as the full one on the same clips?
    "attack-check": {"hours": 3, "kernels": [*RUNS, "{user}/make-indian-voices"], "data": ATTACK_DATA, "commands": [
        LINK, *[f"python -m eval.attack --run runs/main_wav2vec2_v2 --method eot {extra} --per-class 12 --snr 50 "
                f"--out /kaggle/working/check/{name} {DATA} device=cpu"
                for name, extra in (("full_20", "--eot-steps 20"), ("fast_20", "--fast --eot-steps 20"),
                                    ("fast_30", "--fast --eot-steps 30"))]]},
    **{f"outside-{v}": {"hours": 8, "kernels": RUNS, "commands": [
        LINK, "python -m eval.outside download --out /tmp/outside {only}",
        f"python -m eval.outside score --run runs/main_wav2vec2_{v} --data /tmp/outside "
        f"--out /kaggle/working/outside/{v} {{only}} --set device=cpu data.num_workers=3"]} for v in ("v2", "v3")},
    # Packs the clips of the three jobs above into the set, then scores both versions on it and on the first set.
    "indian": {"hours": 4, "kernels": ["{user}/job-voices{q}", "{user}/job-xtts{q}", "{user}/job-chatterbox{q}", *RUNS,
                                     "{user}/make-indian-voices"], "commands": [
        "mkdir -p /tmp/work && for d in $(find /kaggle/input -maxdepth 6 -type d -name work); do cp -rsf $d/. /tmp/work/; done",
        "python -m fakes.indian_more package --work /tmp/work --out /kaggle/working/indian_more",
        LINK, "mkdir -p /tmp/sets && ln -s /kaggle/working/indian_more /tmp/sets/indian_more && "
              "ln -s $(readlink -f data/raw/indian_voices) /tmp/sets/indian_voices",
        *[f"python -m eval.outside score --run runs/main_wav2vec2_{v} --data /tmp/sets --out /kaggle/working/scores/{v} "
          "--set device=cpu data.num_workers=3" for v in ("v2", "v3")],
        "cp /kaggle/working/indian_more/meta.csv /kaggle/working/scores/indian_more_meta.csv && "
        "cp /kaggle/working/indian_more/splits.csv /kaggle/working/scores/indian_more_splits.csv"]},
    # Day 2, everything left in one GPU session: see pipeline().
    "pipeline": {"gpu": True, "hours": 11, "quick_hours": 0.34,
                 "kernels": [*RUNS, "{user}/make-indian-voices", "{user}/job-voices{q}", "{user}/job-xtts{q}",
                             "{user}/job-chatterbox{q}"],
                 "data": ATTACK_DATA, "commands": ["PIPELINE"]},
    # What the pipeline ran out of time for: the noise and phone conditions of v2 against v3.1 (GPU 0),
    # and v3's attack at 30 dB (GPU 1). About an hour.
    "finish": {"gpu": True, "hours": 1.6, "quick_hours": 0.3,
               "kernels": [*RUNS, "{user}/make-indian-voices", "{user}/job-pipeline"], "data": ATTACK_DATA,
               "commands": [LINK, "python -m scripts.get_rirs --out data/raw/rirs", [
                   "CUDA_VISIBLE_DEVICES=0 python -m eval.compare --before runs/main_wav2vec2_v2 "
                   "--after runs/main_wav2vec2_v3_1 --max-hours 1.35 " + V31 + " output.results_dir=/kaggle/working/robustness "
                   "'eval.comparison=[{\"dataset\": \"asvspoof2019_la\", \"split\": \"eval\", \"max_items\": 20}]'",
                   "CUDA_VISIBLE_DEVICES=1 python -m eval.attack --run runs/main_wav2vec2_v3 --method eot --fast "
                   "{FULL} --snr 30 " + CHANNELS + " --max-hours 1.35 --out /kaggle/working/results/v3/eot_30 " + DATA]]},
    # Day 2. Trains v3.1 on GPU 0, then tests it against v2 there and attacks it on GPU 1.
    "train-v3-1": {"gpu": True, "hours": 9, "quick_hours": 0.75,
                   "kernels": [*RUNS, "{user}/make-indian-voices", "{user}/job-indian{q}"], "data": ATTACK_DATA,
                   "commands": [LINK, "python -m scripts.get_rirs --out data/raw/rirs", "TRAIN"]},
    # Day 2, after training, on a free CPU: v3.1 on the outside benchmarks and both Indian sets.
    "score-v3-1": {"hours": 8, "kernels": ["{user}/job-train-v3-1", "{user}/make-indian-voices", "{user}/job-indian"],
                   "commands": [
        LINK, "python -m eval.outside download --out /tmp/outside {only}",
        "mkdir -p /tmp/sets && ln -s $(readlink -f data/raw/indian_more) /tmp/sets/indian_more && "
        "ln -s $(readlink -f data/raw/indian_voices) /tmp/sets/indian_voices",
        "python -m eval.outside score --run runs/main_wav2vec2_v3_1 --data /tmp/outside --out /kaggle/working/outside/v3_1 "
        "{only} --set device=cpu data.num_workers=3",
        "python -m eval.outside score --run runs/main_wav2vec2_v3_1 --data /tmp/sets --out /kaggle/working/scores/v3_1 "
        "--set device=cpu data.num_workers=3"]},
    "xtts": {"data": VOICES, "hours": 9, "commands": [
        PREPARE, VENV.format("'coqui-tts==0.27.2' 'transformers<4.56' 'torch==2.6.0' 'torchaudio==2.6.0' "
                             "--extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match"),
        SPEAK.format("xtts", "xtts")]},
    "chatterbox": {"data": VOICES, "hours": 10, "commands": [
        PREPARE, VENV.format("--exclude-newer 2026-12-28 'chatterbox-tts==0.1.7' 'setuptools<81'"),
        SPEAK.format("chatterbox", "chatterbox")]},
}

BOOT = '''# Made by scripts/kaggle_job.py
import os, subprocess, sys, time
start = time.time()
def sh(command, check=True):
    print("\\n$", command[:400], flush=True)
    code = subprocess.run(["bash", "-c", command], env={{**os.environ, "PYTHONUNBUFFERED": "1", "HOURS_START": str(start)}}).returncode
    print(f"[exit {{code}} after {{(time.time() - start) / 60:.1f}} min]", flush=True)
    if code and check:
        raise SystemExit(f"Command failed: {{command[:200]}}")
if {gpu}:
    found = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
    print(found)
    if "T4" not in found:
        raise SystemExit("Not a T4, stopping to save GPU hours")
sh("git clone -q https://github.com/{repo}.git /tmp/repo && git -C /tmp/repo checkout -q {commit}")
os.chdir("/tmp/repo")
sh("pip install -q -r requirements.txt")
for command in {commands!r}:
    if isinstance(command, str):
        sh(command)
    else:
        running = [subprocess.Popen(["bash", "-c", c], env={{**os.environ, "PYTHONUNBUFFERED": "1"}}) for c in command]
        print("exit codes:", [p.wait() for p in running], flush=True)
print(f"ALL DONE in {{(time.time() - start) / 3600:.2f}} hours")
'''



def training(quick: bool) -> list:
    """Train v3.1 (at most 6.5 hours), then on two GPUs at once: the comparison with v2, and the attack lab."""
    run, out = "/kaggle/working/runs/main_wav2vec2_v3_1", "/kaggle/working/results/v3_1"
    few = []
    if quick:
        def sources(parts, n):
            return json.dumps([{"dataset": d, "split": s, "max_items": n, "optional": d != "asvspoof2019_la"}
                               for d, s in parts])
        sets = ("asvspoof2019_la", "in_the_wild", "generated_fakes", "indian_voices", "indian_more")
        few = ["train.epochs=1", "eval.robustness.source.max_items=60",
               "'data.train=" + sources(zip(sets, ("train",) * 5), 300) + "'",
               "'data.dev=" + sources(zip(sets, ("dev", "val", "val", "val", "val")), 100) + "'",
               "'eval.comparison=" + sources(zip(sets[::-1], ("test", "test", "test", "test", "eval")), 60) + "'"]
    settings = f"{V31} output.runs_dir=/kaggle/working/runs output.results_dir={out} " + " ".join(few)
    size = "--per-class 8 --eot-steps 4 --snr 50" if quick else FULL_ATTACK
    return [
        f"timeout {'0.4h' if quick else '6.5h'} python -m train.train --config configs/main_wav2vec2_v3_1.yaml --resume "
        f"{settings} || echo 'Stopped at the time limit: the best epoch so far is kept.'",
        f"test -f {run}/best.pt",
        [f"CUDA_VISIBLE_DEVICES=0 python -m eval.compare --before runs/main_wav2vec2_v2 --after {run} --max-hours 1.2 "
         f"{settings}",
         f"CUDA_VISIBLE_DEVICES=1 python -m eval.attack --run {run} --method eot --fast {size} {CHANNELS} --max-hours 1.7 "
         f"--out {out}/eot {DATA}"]]


def pipeline(quick: bool) -> list:
    """Everything left, in one T4 x2 session of at most 11 hours. Every stage writes to /kaggle/working.

    Before the split: pack the second Indian set, check its held-out parts, fetch room echoes.
    Then at the same time:
      GPU 0: train v3.1 from v2 (cut short by time, never the tests), compare it with v2, score it on both
             Indian sets and the outside benchmarks, then the adaptive attack on it.
      GPU 1: v2 and v3 on both Indian sets, then the adaptive attack on v2 (the rule needs it on the same
             clips as v3.1's), on v3, and the attack through the input defence on v2.
      CPU:   download the outside benchmarks for v3.1's scoring.
    """
    run, out = "/kaggle/working/runs/main_wav2vec2_v3_1", "/kaggle/working/results/v3_1"
    few = []
    if quick:
        def sources(parts, n):
            return json.dumps([{"dataset": d, "split": s, "max_items": n, "optional": d != "asvspoof2019_la"}
                               for d, s in parts])
        sets = ("asvspoof2019_la", "in_the_wild", "generated_fakes", "indian_voices", "indian_more")
        few = ["train.epochs=1", "eval.robustness.source.max_items=60",
               "'data.train=" + sources(zip(sets, ("train",) * 5), 300) + "'",
               "'data.dev=" + sources(zip(sets, ("dev", "val", "val", "val", "val")), 100) + "'",
               "'eval.comparison=" + sources(zip(sets[::-1], ("test", "test", "test", "test", "eval")), 60) + "'"]
    settings = f"{V31} output.runs_dir=/kaggle/working/runs output.results_dir={out} " + " ".join(few)
    hours = (lambda q, f: q if quick else f)
    size = "--per-class 8 --eot-steps 4 --snr 50" if quick else FULL_ATTACK
    attack = (lambda gpu, version, where, extra, limit:
              f"CUDA_VISIBLE_DEVICES={gpu} python -m eval.attack --run {where} --method eot --fast {extra} {CHANNELS} "
              f"--max-hours {limit} --out /kaggle/working/results/{version}/eot {DATA}")
    score = (lambda gpu, where, version, data, only="":
             f"CUDA_VISIBLE_DEVICES={gpu} python -m eval.outside score --run {where} --data {data} {only} "
             f"--out /kaggle/working/{'scores' if data == '/tmp/sets' else 'outside'}/{version} --set data.num_workers=3")
    wait = ("while [ ! -f /tmp/outside.done ] && [ ! -f /tmp/outside.failed ]; do sleep 30; done; "
            "test -f /tmp/outside.done")
    only = "--only indian_lectures" if quick else ""
    check = ("python - <<'X'\nimport csv\nrows = list(csv.DictReader(open('splits/indian_more.csv')))\n"
             "meta = list(csv.DictReader(open('data/raw/indian_more/meta.csv')))\n"
             "split = {r['speaker']: r['split'] for r in rows}\n"
             "bad = [m['file'] for m in meta if split.get(m['speaker']) != 'test' and "
             "(m['collection'] in ('fleurs', 'l2arctic') or m['generator'] in ('piper', 'chatterbox'))]\n"
             "assert not bad, f'held-out clips outside the test split: {bad[:5]}'\n"
             "print('Held out: FLEURS, L2-ARCTIC, Piper and Chatterbox are only in the test split,', len(meta), 'clips')\nX")
    gpu0 = [f"CUDA_VISIBLE_DEVICES=0 timeout {hours('0.15h', '4.3h')} python -m train.train --config configs/main_wav2vec2_v3_1.yaml "
            f"--resume {settings} || echo 'Stopped at the time limit: the best epoch so far is kept.'",
            f"test -f {run}/best.pt",
            f"CUDA_VISIBLE_DEVICES=0 python -m eval.compare --before runs/main_wav2vec2_v2 --after {run} "
            f"--max-hours {hours(0.1, 1.6)} {settings}",
            score(0, run, "v3_1", "/tmp/sets"),
            f"{wait} && {score(0, run, 'v3_1', '/tmp/outside', only)}",
            attack(0, "v3_1", run, size, hours(0.1, 4.3))]
    gpu1 = [score(1, "runs/main_wav2vec2_v2", "v2", "/tmp/sets"), score(1, "runs/main_wav2vec2_v3", "v3", "/tmp/sets"),
            attack(1, "v2", "runs/main_wav2vec2_v2", size, hours(0.1, 4.3)),
            attack(1, "v3", "runs/main_wav2vec2_v3", size, hours(0.05, 3.3)),
            f"CUDA_VISIBLE_DEVICES=1 python -m eval.attack --run runs/main_wav2vec2_v2 --method eot --fast --defence 8 "
            f"{'--per-class 4 --eot-steps 3 --snr 50' if quick else '--per-class 120 --eot-steps 30'} "
            f"--max-hours {hours(0.05, 1.1)} --out /kaggle/working/results/v2/eot_defended {DATA}"]
    cpu = [f"python -m eval.outside download --out /tmp/outside {only} && touch /tmp/outside.done "
           "|| touch /tmp/outside.failed"]
    # A failed step does not stop the ones after it on the same GPU, so one failure loses as little as possible.
    chain = lambda steps: " ; ".join(f"({c})" for c in steps)  # noqa: E731
    return [
        LINK,
        "mkdir -p /tmp/work && for d in $(find /kaggle/input -maxdepth 6 -type d -name work); do cp -rsf $d/. /tmp/work/; done",
        "python -m fakes.indian_more package --work /tmp/work --out /kaggle/working/indian_more",
        "cp /kaggle/working/indian_more/splits.csv splits/indian_more.csv && "
        "ln -sfn /kaggle/working/indian_more data/raw/indian_more && mkdir -p /kaggle/working/scores && "
        "cp /kaggle/working/indian_more/meta.csv /kaggle/working/scores/indian_more_meta.csv && "
        "cp /kaggle/working/indian_more/splits.csv /kaggle/working/scores/indian_more_splits.csv",
        check,
        "mkdir -p /tmp/sets && ln -s /kaggle/working/indian_more /tmp/sets/indian_more && "
        "ln -s $(readlink -f data/raw/indian_voices) /tmp/sets/indian_voices",
        "python -m scripts.get_rirs --out data/raw/rirs",
        [chain(gpu0), chain(gpu1), chain(cpu)],
    ]


def script(job: dict, quick: bool, commit: str, repo: str) -> str:
    def fill(command: str) -> str:
        if command.startswith("ATTACK"):
            _, gpu, version = command.split()
            return attacks(int(gpu), version, quick)
        return command.replace("{only}", "--only indian_lectures" if quick else "").replace(
            "{quick}", "--quick" if quick else "").replace(
            "{hours}", "0.3" if quick else str(job["hours"] - 1)).replace(
            "{FULL}", "--per-class 8 --eot-steps 4" if quick else FULL_ATTACK)

    commands = []
    for c in job["commands"]:
        if c == "PIPELINE":
            commands += pipeline(quick)
            continue
        commands += training(quick) if c == "TRAIN" else [fill(c) if isinstance(c, str) else [fill(x) for x in c]]
    return BOOT.format(gpu=bool(job.get("gpu")), repo=repo, commit=commit, commands=commands)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("action", choices=("push", "status", "download"))
    parser.add_argument("job", choices=tuple(JOBS))
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--pattern", help="download only the files that match this regex")
    args = parser.parse_args()
    user, job = username(), JOBS[args.job]
    slug = f"job-{args.job}" + ("-quick" if args.quick else "")
    if args.action == "status":
        kaggle("kernels", "status", f"{user}/{slug}")
        return
    if args.action == "download":
        out = resolve_path(f"build/kaggle/output/{slug}")
        out.mkdir(parents=True, exist_ok=True)
        kaggle("kernels", "output", f"{user}/{slug}", "-p", out, "-o",
               *(("--file-pattern", args.pattern) if args.pattern else ()))
        return
    git = lambda *a: subprocess.run(["git", *a], check=True, text=True, capture_output=True).stdout.strip()  # noqa: E731
    commit = git("rev-parse", "HEAD")
    if git("status", "--porcelain", "--untracked-files=no") or commit not in git("ls-remote", "origin", "main"):
        sys.exit("Commit and push first: the job downloads the code from GitHub.")
    folder = resolve_path(f"build/kaggle/{slug}")
    folder.mkdir(parents=True, exist_ok=True)
    repo = json.loads(resolve_path("web/lib/model.json").read_text())["repo"]
    (folder / "job.py").write_text(script(job, args.quick, commit, repo))
    (folder / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{user}/{slug}", "title": slug, "code_file": "job.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": bool(job.get("gpu")), "enable_internet": True,
        "dataset_sources": [d.format(user=user) for d in job.get("data", [])],
        "kernel_sources": [k.format(user=user, q="-quick" if args.quick else "") for k in job.get("kernels", [])], "competition_sources": []}, indent=2))
    hours = job.get("quick_hours", 1) if args.quick else job["hours"]
    kaggle("kernels", "push", "-p", folder, *(("--accelerator", T4) if job.get("gpu") else ()), "--timeout", int(3600 * hours))


if __name__ == "__main__":
    main()
