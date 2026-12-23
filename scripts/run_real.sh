#!/usr/bin/env bash
# Full experiment on the real corpora (see scripts/download_instructions.md).
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
RUNS=(runs/baseline_lfcc runs/main_wav2vec2)

"$PY" -m scripts.check_data
"$PY" -m train.train --config configs/baseline_lfcc.yaml
"$PY" -m train.train --config configs/main_wav2vec2.yaml
"$PY" -m eval.results_table --runs "${RUNS[@]}"
"$PY" -m eval.cross_dataset --runs "${RUNS[@]}"
"$PY" -m eval.robustness --runs "${RUNS[@]}"
