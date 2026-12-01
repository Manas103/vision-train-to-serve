"""Export the served model to every format and check each against PyTorch on the full test set.

    python -m scripts.export_models onnx   --ckpt runs/pretrained_s0/model.pt --out artifacts   (torch env)
    python -m scripts.export_models tflite --ckpt runs/pretrained_s0/model.pt --out artifacts   (TF env)
    python -m scripts.export_models verify --ckpt runs/pretrained_s0/model.pt --out artifacts   (TF env, CPU)

`verify` runs PyTorch eager (fp32, CPU), the Keras model holding the same weights, ONNX
Runtime fp32 and INT8, TFLite fp32 and INT8 over the 3,625 test images and the 12
corruptions at severity 3, and prints, per format: the largest absolute logit difference
from PyTorch, how many top-1 predictions agree with PyTorch, and accuracy.
"""
import argparse
import os
from pathlib import Path

import numpy as np

from vtts import data, export

CALIB_N = 500


def calibration_images(cache):
    idx = np.sort(np.random.default_rng(0).choice(len(cache.train_y), CALIB_N, replace=False))
    return data.center_crop(np.asarray(cache.train_x[idx]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["onnx", "tflite", "verify"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=str(data.default_data_dir()))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = data.load_cache(Path(a.data) / "cache")

    if a.stage == "onnx":
        from vtts.models_torch import load_checkpoint

        model = load_checkpoint(a.ckpt)
        export.export_onnx(model, out / "model.onnx")
        export.quantize_onnx_int8(out / "model.onnx", out / "model_int8.onnx", calibration_images(cache))
    elif a.stage == "tflite":
        km = export.keras_from_torch_state(export.torch_state_numpy(a.ckpt))
        export.to_tflite(km, out / "model.tflite")
        export.to_tflite(km, out / "model_int8.tflite", int8_calib_uint8=calibration_images(cache))
    else:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
        from vtts.models_torch import load_checkpoint

        _, test_idx = data.target_split(cache.val_y)
        y = cache.val_y[test_idx]
        sets = {"clean": np.load(Path(a.data) / "corrupt" / "clean_test.npy")}
        from vtts.corruptions import CORRUPTIONS
        sets["12 corruptions, severity 3"] = np.concatenate(
            [np.load(Path(a.data) / "corrupt" / f"{c}_s3_test.npy") for c in CORRUPTIONS])
        ys = {"clean": y, "12 corruptions, severity 3": np.tile(y, len(CORRUPTIONS))}

        torch_runner = export.TorchRunner(load_checkpoint(a.ckpt))
        km = export.keras_from_torch_state(export.torch_state_numpy(a.ckpt))

        import tensorflow as tf

        keras_fn = tf.function(lambda t: km(t, training=False))

        class KerasRunner:  # a tf.function, not model.predict: predict builds a new input
            def logits(self, x):  # pipeline per call, and its memory grew past 7 GB here
                return keras_fn(export.nhwc(x)).numpy()

        runners = {
            "keras (same weights)": KerasRunner(),
            "onnxruntime fp32": export.OnnxRunner(out / "model.onnx"),
            "onnxruntime int8": export.OnnxRunner(out / "model_int8.onnx"),
            "tflite fp32": export.TfliteRunner(out / "model.tflite"),
            "tflite int8": export.TfliteRunner(out / "model_int8.tflite"),
        }
        for f in ("model.onnx", "model_int8.onnx", "model.tflite", "model_int8.tflite"):
            print(f"artifact {f}: {(out / f).stat().st_size / 2**20:.1f} MiB")
        for set_name, x in sets.items():
            ref = export.batched_logits(torch_runner, x)
            yy = ys[set_name]
            print(f"\n== {set_name}: {len(x)} images; reference PyTorch eager fp32 accuracy "
                  f"{(ref.argmax(1) == yy).mean() * 100:.2f}%")
            for name, r in runners.items():
                c = export.compare(ref, export.batched_logits(r, x), yy)
                print(f"{name:<22} max_abs_logit_diff={c['max_abs_diff']:.2e}  top1_agree={c['top1_agreement']}/{c['n']}"
                      f"  accuracy={c['acc'] * 100:.2f}%  (delta {100 * (c['acc'] - c['acc_ref']):+.2f} points)")


if __name__ == "__main__":
    main()
