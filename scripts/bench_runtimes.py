"""CPU latency per runtime for the served model: batch 1, and throughput at batch 32.

    CUDA_VISIBLE_DEVICES= python -m scripts.bench_runtimes --ckpt runs/pretrained_s0/model.pt \
        --artifacts artifacts --data ~/vtts_data > docs/serving/runtime_latency.txt     (TF env)

For each runtime and thread count: 50 warm-up calls, then 500 timed single-image calls on
real test images (p50/p90/p99), then 20 timed batches of 32. Timing, on a shared desktop
CPU (AMD Ryzen 7 7800X3D under WSL2); the order of runtimes is fixed, and each runs alone.
"""
import argparse
import os
import platform
import time
from pathlib import Path

import numpy as np

from vtts import export


def bench(runner, x, n=500, warm=50):
    for i in range(warm):
        runner.logits(x[i % len(x)][None])
    ts = []
    for i in range(n):
        xi = x[i % len(x)][None]
        t0 = time.perf_counter()
        runner.logits(xi)
        ts.append(time.perf_counter() - t0)
    ms = np.array(ts) * 1000
    b = x[:32]
    runner.logits(b)
    t0 = time.perf_counter()
    for _ in range(20):
        runner.logits(b)
    bt = (time.perf_counter() - t0) / 20
    return np.percentile(ms, 50), np.percentile(ms, 90), np.percentile(ms, 99), 32 / bt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--threads", default="1,4")
    a = ap.parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    from vtts.models_torch import load_checkpoint

    x = np.load(Path(a.data) / "corrupt" / "clean_test.npy")[:500]
    art = Path(a.artifacts)
    import onnxruntime
    import tensorflow as tf
    import torch

    print(f"CPU: {platform.processor() or platform.machine()}, {os.cpu_count()} logical CPUs visible; "
          f"torch {torch.__version__}, onnxruntime {onnxruntime.__version__}, tensorflow {tf.__version__}")
    print(f"{'runtime':<22}{'threads':>8}{'p50 ms':>9}{'p90 ms':>9}{'p99 ms':>9}{'batch-32 img/s':>16}")
    for th in [int(t) for t in a.threads.split(",")]:
        runners = {
            "pytorch eager fp32": lambda: export.TorchRunner(load_checkpoint(a.ckpt), threads=th),
            "onnxruntime fp32": lambda: export.OnnxRunner(art / "model.onnx", threads=th),
            "onnxruntime int8": lambda: export.OnnxRunner(art / "model_int8.onnx", threads=th),
            "tflite fp32": lambda: export.TfliteRunner(art / "model.tflite", threads=th),
            "tflite int8": lambda: export.TfliteRunner(art / "model_int8.tflite", threads=th),
        }
        for name, make in runners.items():
            p50, p90, p99, tput = bench(make(), x)
            print(f"{name:<22}{th:>8}{p50:>9.2f}{p90:>9.2f}{p99:>9.2f}{tput:>16.0f}", flush=True)


if __name__ == "__main__":
    main()
