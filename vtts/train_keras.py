"""Train the Keras ResNet-18 with the PyTorch recipe, for a measured framework comparison.

    python -m vtts.train_keras --seed 0 --out runs/keras_scratch_s0

Matched to vtts/train_torch.py: same architecture and initialization (models_keras.py),
same crop sampler (data.sample_crop) and flips, batch 128, SGD with Nesterov momentum 0.9,
the same per-step warmup + cosine schedule, label smoothing 0.1, fp16 mixed precision with
loss scaling, and L2 weight decay added to the gradient (PyTorch's coupled form, applied to
every parameter as torch.optim.SGD does; Keras's own weight_decay is the decoupled form).
Remaining differences are listed in DESIGN.md.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf  # noqa: E402

import keras  # noqa: E402

from . import data, models_keras  # noqa: E402
from .schedule import lr_at  # noqa: E402


def limit_gpu_memory(mib: int | None = None):
    """Cap TensorFlow's GPU memory (by default it reserves nearly all of it); VTTS_TF_MEM_MIB."""
    mib = mib or int(os.environ.get("VTTS_TF_MEM_MIB", "6144"))
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.set_logical_device_configuration(gpu, [tf.config.LogicalDeviceConfiguration(memory_limit=mib)])


def epoch_plan(n: int, size: int, seed: int, epoch: int):
    """Order, crop boxes and flips for one epoch, from the same sampler PyTorch uses."""
    order = np.random.default_rng((seed, epoch, 2**40)).permutation(n)
    boxes = np.empty((n, 4), np.int32)
    flips = np.empty(n, bool)
    for i in range(n):
        rng = np.random.default_rng((seed, epoch, i))
        boxes[i] = data.sample_crop(rng, size, size)
        flips[i] = rng.random() < 0.5
    return order, boxes, flips


def make_dataset(images: tf.Tensor, labels: np.ndarray, plan, batch_size: int):
    order, boxes, flips = plan

    def aug(i, box, flip):
        img = tf.gather(images, i)
        crop = tf.image.crop_to_bounding_box(img, box[0], box[1], box[2], box[3])
        out = tf.image.resize(tf.cast(crop, tf.float32), (data.IMAGE_SIZE, data.IMAGE_SIZE),
                              method="bilinear", antialias=True)
        out = tf.cond(flip, lambda: tf.image.flip_left_right(out), lambda: out)
        return tf.cast(tf.clip_by_value(tf.round(out), 0, 255), tf.uint8), tf.gather(labels, i)

    ds = tf.data.Dataset.from_tensor_slices((order, boxes[order], flips[order]))
    return ds.map(aug, num_parallel_calls=4).batch(batch_size, drop_remainder=True).prefetch(4)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(data.default_data_dir() / "cache"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--warmup-epochs", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--xla", action="store_true", help="compile the train step with XLA")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--train-limit", type=int, default=0)
    a = ap.parse_args(argv)

    limit_gpu_memory()
    keras.utils.set_random_seed(a.seed)
    amp = not a.no_amp and bool(tf.config.list_physical_devices("GPU"))
    keras.mixed_precision.set_global_policy("mixed_float16" if amp else "float32")

    cache = data.load_cache(a.data)
    tx, ty = np.asarray(cache.train_x), cache.train_y
    if a.train_limit:
        tx, ty = tx[:a.train_limit], ty[:a.train_limit]
    _, test_idx = data.target_split(cache.val_y)
    test_x = data.center_crop(np.asarray(cache.val_x[test_idx]))
    test_y = cache.val_y[test_idx]
    with tf.device("/CPU:0"):
        images = tf.convert_to_tensor(tx)
    cache_size = tx.shape[1]
    del tx  # the tensor holds its own copy; keep host memory to one
    labels = ty.astype(np.int32)

    model = models_keras.build()
    opt = keras.optimizers.SGD(learning_rate=a.lr, momentum=0.9, nesterov=True)
    if amp:
        opt = keras.mixed_precision.LossScaleOptimizer(opt)
    loss_fn = keras.losses.CategoricalCrossentropy(from_logits=True, label_smoothing=0.1)
    wvars = model.trainable_variables

    @tf.function(jit_compile=a.xla)
    def train_step(xb, yb):
        x = tf.cast(xb, tf.float32) / 255.0
        with tf.GradientTape() as tape:
            logits = model(x, training=True)
            loss = loss_fn(tf.one_hot(yb, data.NUM_CLASSES), logits)
            scaled = opt.scale_loss(loss) if amp else loss
        grads = tape.gradient(scaled, wvars)
        grads = [g + a.wd * tf.cast(v, g.dtype) for g, v in zip(grads, wvars)]
        opt.apply(grads, wvars)  # LossScaleOptimizer unscales, and skips the step on inf/nan
        return loss

    @tf.function
    def infer(xb):
        return model(tf.cast(xb, tf.float32) / 255.0, training=False)

    def evaluate():
        logits = np.concatenate([infer(test_x[i:i + 250]).numpy() for i in range(0, len(test_x), 250)])
        return float((logits.argmax(1) == test_y).mean())

    steps_per_epoch = len(labels) // a.batch_size
    total = steps_per_epoch * a.epochs
    warmup = int(a.warmup_epochs * steps_per_epoch)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"keras={keras.__version__} tf={tf.__version__} amp={amp} xla={a.xla} seed={a.seed} "
          f"train={len(labels)} test={len(test_y)} steps/epoch={steps_per_epoch}", flush=True)
    log, step, t_train = [], 0, 0.0
    lr_var = opt.inner_optimizer.learning_rate if amp else opt.learning_rate
    for epoch in range(a.epochs):
        ds = make_dataset(images, labels, epoch_plan(len(labels), cache_size, a.seed, epoch), a.batch_size)
        t0, seen, loss_sum = time.perf_counter(), 0, tf.zeros(())
        for xb, yb in ds:
            lr_var.assign(lr_at(step, total, warmup, a.lr))
            loss_sum = loss_sum + train_step(xb, yb)  # a device tensor: no host sync per step
            seen += int(xb.shape[0])
            step += 1
            if a.max_steps and step >= a.max_steps:
                break
        float(loss_sum)  # wait for the last step before stopping the clock
        dt = time.perf_counter() - t0
        t_train += dt
        rec = {"epoch": epoch, "loss": float(loss_sum) / max(1, seen // a.batch_size), "seconds": dt,
               "images_per_s": seen / dt}
        if epoch == a.epochs - 1 or epoch % 5 == 4 or a.max_steps:
            rec["test_acc"] = evaluate()
        log.append(rec)
        print(json.dumps(rec), flush=True)
        if a.max_steps and step >= a.max_steps:
            break

    acc = evaluate()
    summary = {"framework": "keras", "seed": a.seed, "epochs": a.epochs, "xla": a.xla, "amp": amp,
               "test_acc": acc, "test_n": int(len(test_y)), "train_seconds": t_train,
               "steady_images_per_s": float(np.median([r["images_per_s"] for r in log[1:]] or [log[0]["images_per_s"]])),
               "tensorflow": tf.__version__, "keras": keras.__version__}
    model.save_weights(out / "model.weights.h5")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("SUMMARY " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
