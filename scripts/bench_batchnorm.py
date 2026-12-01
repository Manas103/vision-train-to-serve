"""Why Keras trains this model slowly without XLA: one BatchNorm layer, Keras 3 vs TensorFlow's fused kernel.

    python -m scripts.bench_batchnorm        (TF env)

Keras 3's BatchNormalization on the TensorFlow backend computes moments in float32 and
normalizes with separate elementwise ops (keras/src/backend/tensorflow/nn.py), where Keras 2
called the fused cuDNN kernel. This times training-mode forward + backward of one layer on
an fp16 activation the size of ResNet-18's first stage at batch 128 (128 x 32 x 32 x 64) and
the third stage (128 x 8 x 8 x 256): Keras eager-graph (tf.function), Keras under XLA, and
tf.compat.v1's fused_batch_norm. Timing, shared desktop GPU.
"""
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

import keras  # noqa: E402
from vtts.train_keras import limit_gpu_memory  # noqa: E402

REPS, ITERS = 5, 100


def timeit(fn, x):
    float(tf.reduce_sum(tf.cast(fn(x), tf.float32)))
    ts = []
    for _ in range(REPS):
        t0 = time.perf_counter()
        for _ in range(ITERS):
            out = fn(x)
        float(tf.reduce_sum(tf.cast(out, tf.float32)))
        ts.append((time.perf_counter() - t0) / ITERS * 1e3)
    return float(np.median(ts))


def main():
    limit_gpu_memory()
    for shape in [(128, 32, 32, 64), (128, 8, 8, 256)]:
        x = tf.random.normal(shape, dtype=tf.float16)
        layer = keras.layers.BatchNormalization(epsilon=1e-5, momentum=0.9, dtype="mixed_float16")
        layer.build(shape)
        gamma = tf.Variable(tf.ones(shape[-1]))
        beta = tf.Variable(tf.zeros(shape[-1]))

        # gradients with respect to the input (a variable, as in a network) and the affine weights
        xv = tf.Variable(x)

        def keras_step(_):
            with tf.GradientTape() as t:
                y = layer(xv, training=True)
                loss = tf.reduce_sum(tf.cast(y, tf.float32) ** 2)
            g = t.gradient(loss, [xv] + layer.trainable_variables)
            return g[0]

        def fused_step(_):
            with tf.GradientTape() as t:
                y, _, _ = tf.compat.v1.nn.fused_batch_norm(xv, gamma, beta, epsilon=1e-5, is_training=True)
                loss = tf.reduce_sum(tf.cast(y, tf.float32) ** 2)
            g = t.gradient(loss, [xv, gamma, beta])
            return g[0]

        k = timeit(tf.function(keras_step), x)
        kx = timeit(tf.function(keras_step, jit_compile=True), x)
        f = timeit(tf.function(fused_step), x)
        print(f"BatchNorm forward+backward, fp16 {shape}: keras 3 layer {k:.3f} ms, keras 3 layer + XLA {kx:.3f} ms, "
              f"fused_batch_norm {f:.3f} ms  (keras / fused = {k / f:.1f}x)")


if __name__ == "__main__":
    main()
