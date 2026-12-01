#!/usr/bin/env bash
# Train the Keras ResNet-18 with the PyTorch scratch recipe, seeds 0-2. Logs to docs/training/.
#   RUNS=~/vtts_data/runs PY=python scripts/train_keras_all.sh       (TF environment)
set -euo pipefail
cd "$(dirname "$0")/.."
RUNS=${RUNS:-$HOME/vtts_data/runs}
PY=${PY:-python}
for s in ${SEEDS:-0 1 2}; do
  TF_CPP_MIN_LOG_LEVEL=2 $PY -m vtts.train_keras --seed "$s" --epochs 60 --out "$RUNS/keras_scratch_s$s" 2>&1 \
    | grep --line-buffered -E '^\{|^SUMMARY|^keras=|Error|Traceback' | tee "docs/training/keras_scratch_s$s.txt"
done
