#!/usr/bin/env bash
# Train the source models: ResNet-18 from scratch and from ImageNet weights, seeds 0-4,
# one process through torchrun (DDP + fp16 autocast). Logs go to docs/training/.
#
#   RUNS=~/vtts_data/runs SEEDS="0 1 2 3 4" scripts/train_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
RUNS=${RUNS:-$HOME/vtts_data/runs}
SEEDS=${SEEDS:-0 1 2 3 4}
TORCHRUN=${TORCHRUN:-torchrun}
LOGS=${LOGS:-docs/training}
mkdir -p "$LOGS"
for s in $SEEDS; do
  $TORCHRUN --standalone --nproc_per_node=1 -m vtts.train_torch --seed "$s" --epochs 60 \
    --out "$RUNS/scratch_s$s" 2>&1 | grep --line-buffered -v -i warning | tee "$LOGS/torch_scratch_s$s.txt"
  $TORCHRUN --standalone --nproc_per_node=1 -m vtts.train_torch --seed "$s" --pretrained --epochs 15 \
    --lr 0.01 --wd 1e-4 --warmup-epochs 1 --out "$RUNS/pretrained_s$s" 2>&1 | grep --line-buffered -v -i warning \
    | tee "$LOGS/torch_pretrained_s$s.txt"
done
