"""Export a trained ResNet-18 to ONNX and TFLite (fp32 and INT8), and run each format.

Every runtime takes the same input, a float32 batch in [0, 1] (NCHW for PyTorch and ONNX,
NHWC for Keras and TFLite); normalization is inside the model. `Runner.predict` takes the
NHWC uint8 images the rest of the code uses and does the layout conversion.

Imports of torch, onnx, onnxruntime and tensorflow are local to the functions that need
them, so the serving image only needs onnxruntime.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np


# ---------- ONNX ----------

def export_onnx(model, path: str | Path, image_size: int = 128, opset: int = 17) -> Path:
    import torch

    model = model.eval().cpu()
    dummy = torch.rand(1, 3, image_size, image_size)
    torch.onnx.export(model, (dummy,), str(path), input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, opset_version=opset,
                      dynamo=False)
    import onnx

    onnx.checker.check_model(onnx.load(str(path)))
    return Path(path)


def quantize_onnx_int8(fp32_path: str | Path, out_path: str | Path, calib_nhwc_uint8: np.ndarray) -> Path:
    """Static INT8 quantization (QDQ, per-channel weights), activations calibrated on the given
    images (training images, never test)."""
    from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType,
                                          quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self, x):
            self.batches = iter([{"image": nchw(x[i:i + 32])} for i in range(0, len(x), 32)])

        def get_next(self):
            return next(self.batches, None)

    pre = Path(out_path).with_suffix(".pre.onnx")
    quant_pre_process(str(fp32_path), str(pre))
    quantize_static(str(pre), str(out_path), Reader(calib_nhwc_uint8), quant_format=QuantFormat.QDQ,
                    per_channel=True, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8)
    pre.unlink()
    return Path(out_path)


def nchw(x_uint8: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x_uint8.transpose(0, 3, 1, 2), dtype=np.float32) / 255.0


def nhwc(x_uint8: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x_uint8, dtype=np.float32) / 255.0


class OnnxRunner:
    name = "onnxruntime"

    def __init__(self, path, threads: int = 0):
        import onnxruntime as ort

        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
            so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])

    def logits(self, x_uint8: np.ndarray) -> np.ndarray:
        return self.sess.run(["logits"], {"image": nchw(x_uint8)})[0]


# ---------- Keras / TFLite ----------

def keras_from_torch_state(state: dict):
    """A Keras ResNet-18 holding the given PyTorch weights (state: name -> numpy array)."""
    from . import models_keras

    km = models_keras.build()
    models_keras.load_torch_state(km, state)
    return km


def torch_state_numpy(checkpoint_path) -> dict:
    import torch

    ck = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    return {k: v.numpy() for k, v in ck["model"].items()}


def to_tflite(keras_model, path: str | Path, int8_calib_uint8: np.ndarray | None = None) -> Path:
    """fp32 TFLite, or with int8_calib full-integer INT8 kernels (float input and output kept,
    so callers feed the same tensor either way)."""
    import tempfile

    import tensorflow as tf

    with tempfile.TemporaryDirectory() as d:
        keras_model.export(d, verbose=False)  # SavedModel; the Keras 3 path TFLite supports
        conv = tf.lite.TFLiteConverter.from_saved_model(d)
        if int8_calib_uint8 is not None:
            conv.optimizations = [tf.lite.Optimize.DEFAULT]
            calib = int8_calib_uint8

            def rep():
                for i in range(len(calib)):
                    yield [nhwc(calib[i:i + 1])]

            conv.representative_dataset = rep
            conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        Path(path).write_bytes(conv.convert())
    return Path(path)


class TfliteRunner:
    name = "tflite"

    def __init__(self, path, threads: int = 0):
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            from tensorflow.lite.python.interpreter import Interpreter
        self.it = Interpreter(model_path=str(path), num_threads=threads or os.cpu_count())
        self.inp = self.it.get_input_details()[0]
        self.out = self.it.get_output_details()[0]
        self.batch = None

    def logits(self, x_uint8: np.ndarray) -> np.ndarray:
        x = nhwc(x_uint8)
        if self.batch != len(x):
            self.it.resize_tensor_input(self.inp["index"], list(x.shape))
            self.it.allocate_tensors()
            self.batch = len(x)
        self.it.set_tensor(self.inp["index"], x)
        self.it.invoke()
        return self.it.get_tensor(self.out["index"]).copy()


class TorchRunner:
    name = "pytorch"

    def __init__(self, model, threads: int = 0):
        import torch

        if threads:
            torch.set_num_threads(threads)
        self.torch, self.model = torch, model.eval().cpu()

    def logits(self, x_uint8: np.ndarray) -> np.ndarray:
        with self.torch.inference_mode():
            return self.model(self.torch.from_numpy(nchw(x_uint8))).numpy()


def batched_logits(runner, x_uint8: np.ndarray, batch_size: int = 125) -> np.ndarray:
    return np.concatenate([runner.logits(x_uint8[i:i + batch_size]) for i in range(0, len(x_uint8), batch_size)])


def compare(ref: np.ndarray, out: np.ndarray, y: np.ndarray) -> dict:
    return {"max_abs_diff": float(np.abs(ref - out).max()),
            "top1_agreement": int((ref.argmax(1) == out.argmax(1)).sum()), "n": int(len(y)),
            "acc_ref": float((ref.argmax(1) == y).mean()), "acc": float((out.argmax(1) == y).mean())}
