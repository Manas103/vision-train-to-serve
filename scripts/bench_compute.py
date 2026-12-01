"""GPU training-step throughput with no input pipeline, PyTorch vs Keras, same model and batch.

    python -m scripts.bench_compute torch      (PyTorch env)
    python -m scripts.bench_compute keras      (TF env; runs without and with XLA)

A device-resident uint8 batch of 128 at 128 px, fp16 mixed precision, SGD with Nesterov
momentum; 20 warm-up steps, then 5 repeats of 50 timed steps (median reported). Separates
framework compute from the data pipelines, which differ. Timing, shared desktop GPU.
"""
import os
import sys
import time

import numpy as np

BS, WARM, STEPS, REPEATS = 128, 20, 50, 5


def bench_torch():
    import torch
    import torch.nn as nn

    from vtts import models_torch

    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    m = models_torch.build(False).to(dev).to(memory_format=torch.channels_last).train()
    opt = torch.optim.SGD(m.parameters(), lr=0.01, momentum=0.9, nesterov=True, weight_decay=5e-4)
    scaler = torch.amp.GradScaler("cuda")
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    xb = torch.randint(0, 256, (BS, 3, 128, 128), dtype=torch.uint8, device=dev)
    yb = torch.randint(0, 10, (BS,), device=dev)

    def step():
        x = (xb.float() / 255).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = loss_fn(m(x), yb)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

    def timed():
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(STEPS):
            step()
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    for _ in range(WARM):
        step()
    ts = [timed() for _ in range(REPEATS)]
    print(f"pytorch {torch.__version__} eager, channels_last: {BS * STEPS / np.median(ts):.0f} images/s "
          f"(repeats: {', '.join(f'{BS * STEPS / t:.0f}' for t in ts)}); "
          f"peak memory {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")


def bench_keras(xla: bool):
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    import keras
    from vtts import models_keras
    from vtts.train_keras import limit_gpu_memory

    limit_gpu_memory()
    keras.mixed_precision.set_global_policy("mixed_float16")
    m = models_keras.build()
    opt = keras.mixed_precision.LossScaleOptimizer(keras.optimizers.SGD(0.01, momentum=0.9, nesterov=True))
    loss_fn = keras.losses.CategoricalCrossentropy(from_logits=True, label_smoothing=0.1)
    xb = tf.random.uniform((BS, 128, 128, 3), 0, 256, dtype=tf.int32)
    xb = tf.cast(xb, tf.uint8)
    yb = tf.random.uniform((BS,), 0, 10, dtype=tf.int32)
    wv = m.trainable_variables

    @tf.function(jit_compile=xla)
    def step():
        with tf.GradientTape() as tape:
            loss = loss_fn(tf.one_hot(yb, 10), m(tf.cast(xb, tf.float32) / 255.0, training=True))
            scaled = opt.scale_loss(loss)
        g = tape.gradient(scaled, wv)
        g = [gi + 5e-4 * tf.cast(v, gi.dtype) for gi, v in zip(g, wv)]
        opt.apply(g, wv)
        return loss

    def timed():
        float(step())
        t0 = time.perf_counter()
        for _ in range(STEPS):
            out = step()
        float(out)
        return time.perf_counter() - t0

    for _ in range(WARM):
        step()
    ts = [timed() for _ in range(REPEATS)]
    print(f"keras {keras.__version__} / tensorflow {tf.__version__}, tf.function{' + XLA' if xla else ''}: "
          f"{BS * STEPS / np.median(ts):.0f} images/s (repeats: {', '.join(f'{BS * STEPS / t:.0f}' for t in ts)})")


if __name__ == "__main__":
    if sys.argv[1] == "torch":
        bench_torch()
    else:
        bench_keras(xla="--xla" in sys.argv)
