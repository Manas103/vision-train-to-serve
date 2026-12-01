#!/usr/bin/env bash
# Regenerate the results into $OUT (default repro_out/), never over docs/. Compare, then copy
# deliberately. Needs a CUDA GPU, and two Python environments (requirements-torch.txt and
# requirements-tf.txt; see README): PY_TORCH, TORCHRUN and PY_TF name their interpreters.
#
#   scripts/reproduce.sh            data, corruptions (checked against the committed manifest),
#                                   tests, training, robustness + ablations, export parity
#   BENCH=1 scripts/reproduce.sh    also the timing benchmarks (machine-dependent)
#
# Deterministic: the decoded cache hashes, the corruption manifest (byte for byte), and, for
# a given checkpoint, the export parity counts. Not bit-reproducible: training (cuDNN picks
# nondeterministic kernels), hence every model-dependent number is reported over seeds.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
OUT=${OUT:-repro_out}
DATA=${VTTS_DATA:-$HOME/vtts_data}
PY_TORCH=${PY_TORCH:-python3}
PY_TF=${PY_TF:-python3}
TORCHRUN=${TORCHRUN:-torchrun}
export VTTS_DATA=$DATA PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUT/docs"/{data,corruptions,training,robustness,serving,perf} "$DATA"

if [ ! -d "$DATA/imagenette2-320" ]; then
  curl -fsSL -o "$DATA/imagenette2-320.tgz" https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz
  echo "569b4497c98db6dd29f335d1f109cf315fe127053cedf69010d047f0188e158c  $DATA/imagenette2-320.tgz" | sha256sum -c
  tar xzf "$DATA/imagenette2-320.tgz" -C "$DATA"
fi
$PY_TORCH -m scripts.prepare_data --raw "$DATA/imagenette2-320" --out "$DATA/cache" | tee "$OUT/docs/data/prepare_data.txt"
$PY_TORCH -m scripts.make_corruptions --cache "$DATA/cache" --out "$DATA/corrupt" > "$OUT/docs/corruptions/manifest.txt"
diff <(grep sha256 docs/corruptions/manifest.txt | sed 's/ (timing)//') <(grep sha256 "$OUT/docs/corruptions/manifest.txt") \
  && echo "corruption manifest: identical to the committed one"

$PY_TORCH -m pytest tests -q
CUDA_VISIBLE_DEVICES= $PY_TF -m pytest tests/test_keras_parity.py tests/test_export.py -q

RUNS="$DATA/runs" LOGS="$OUT/docs/training" TORCHRUN=$TORCHRUN scripts/train_all.sh
RUNS="$DATA/runs" PY=$PY_TF scripts/train_keras_all.sh
cp docs/training/keras_scratch_s*.txt "$OUT/docs/training/" 2>/dev/null || true

R="--runs $DATA/runs --corrupt $DATA/corrupt"
$PY_TORCH -m scripts.run_robustness $R --out "$OUT/docs/robustness/main.jsonl"
$PY_TORCH -m scripts.run_robustness $R --suite ablations --models scratch --seeds 0,1,2 --severities 5 \
  --out "$OUT/docs/robustness/ablations.jsonl"
$PY_TORCH -m scripts.summarize_robustness --main "$OUT/docs/robustness/main.jsonl" \
  --ablations "$OUT/docs/robustness/ablations.jsonl" > "$OUT/docs/robustness/summary.txt"

CK="$DATA/runs/pretrained_s0/model.pt"
$PY_TORCH -m scripts.export_models onnx --ckpt "$CK" --out artifacts
CUDA_VISIBLE_DEVICES= $PY_TF -m scripts.export_models tflite --ckpt "$CK" --out artifacts
CUDA_VISIBLE_DEVICES= $PY_TF -m scripts.export_models verify --ckpt "$CK" --out artifacts > "$OUT/docs/serving/export_parity.txt"

if [ "${BENCH:-0}" = 1 ]; then
  $PY_TORCH -m scripts.bench_dataloader > "$OUT/docs/perf/dataloader.txt"
  $PY_TORCH -m scripts.bench_compute torch > "$OUT/docs/perf/compute.txt"
  $PY_TF -m scripts.bench_compute keras >> "$OUT/docs/perf/compute.txt"
  $PY_TF -m scripts.bench_compute keras --xla >> "$OUT/docs/perf/compute.txt"
  CUDA_VISIBLE_DEVICES= $PY_TF -m scripts.bench_runtimes --ckpt "$CK" --artifacts artifacts --data "$DATA" \
    > "$OUT/docs/serving/runtime_latency.txt"
fi
echo "done: outputs in $OUT/"
