#!/usr/bin/env bash
# Download the published model files (GitHub release v1) into artifacts/.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p artifacts
base=https://github.com/Manas103/vision-train-to-serve/releases/download/v1
for f in model.onnx model_int8.onnx model.tflite model_int8.tflite SHA256SUMS; do
  curl -fsSL -o "artifacts/$f" "$base/$f"
done
(cd artifacts && sha256sum -c SHA256SUMS)
