#!/usr/bin/env bash
# Full experiment on the real corpora (see scripts/download_instructions.md).
# Safe to run again after an interruption: training continues from the last finished epoch.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
RUNS=(runs/baseline_lfcc runs/main_wav2vec2)

# Keep a Mac awake while this script runs (closing the lid still puts it to sleep).
if command -v caffeinate >/dev/null; then caffeinate -i -w $$ & fi

"$PY" -m scripts.check_data
"$PY" -m train.train --config configs/baseline_lfcc.yaml --resume
"$PY" -m train.train --config configs/main_wav2vec2.yaml --resume
"$PY" -m eval.results_table --runs "${RUNS[@]}"
"$PY" -m eval.cross_dataset --runs "${RUNS[@]}"
"$PY" -m eval.robustness --runs "${RUNS[@]}"
