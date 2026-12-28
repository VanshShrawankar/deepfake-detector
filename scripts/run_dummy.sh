#!/usr/bin/env bash
# Whole pipeline on synthetic data: no downloads. Finish with `python demo/app.py --run runs/dummy_main`.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
RUNS=(runs/dummy_baseline runs/dummy_main)

"$PY" -m scripts.make_dummy_data
"$PY" -m train.train --config configs/dummy_baseline.yaml --overwrite
"$PY" -m train.train --config configs/dummy_main.yaml --overwrite
"$PY" -m eval.results_table --runs "${RUNS[@]}"
"$PY" -m eval.cross_dataset --runs "${RUNS[@]}"
"$PY" -m eval.robustness --runs "${RUNS[@]}"
"$PY" -m explain.saliency --run runs/dummy_main \
  --audio data/dummy/release_in_the_wild/1.wav --out results/dummy/explanation.png
