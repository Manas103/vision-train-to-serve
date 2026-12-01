"""The same ResNet-18 in Keras 3 (TensorFlow backend), layer for layer with models_torch.py.

Two things make it the same function, not just the same idea, and tests/test_keras_parity.py
checks both by loading PyTorch weights and comparing outputs:

- Padding. Keras "same" padding on a stride-2 convolution pads only bottom and right, while
  PyTorch pads symmetrically; every padded convolution and the max-pool here use explicit
  ZeroPadding2D with "valid", as PyTorch does. (Zero padding before the max-pool equals
  PyTorch's -inf padding because its input is post-ReLU, so never negative.)
- BatchNorm. epsilon 1e-5 (the Keras default is 1e-3) and momentum 0.9 (PyTorch's 0.1 is
  the weight of the new batch; Keras's is the weight of the old average).

Initialization also mirrors PyTorch: Kaiming normal (fan_out) convolutions, PyTorch's
uniform(+-1/sqrt(fan_in)) linear layer, and zero-initialized last BatchNorm scale per block.
Layer names are the PyTorch parameter paths with dots replaced by underscores.
"""
from __future__ import annotations

import numpy as np

import keras
from keras import layers

from .data import IMAGE_SIZE, MEAN, NUM_CLASSES, STD

BN_EPS = 1e-5
BN_MOMENTUM = 0.9
CONV_INIT = keras.initializers.VarianceScaling(2.0, "fan_out", "untruncated_normal")


def _conv(x, filters, k, stride, pad, name):
    if pad:
        x = layers.ZeroPadding2D(pad, name=f"{name}_pad")(x)
    return layers.Conv2D(filters, k, strides=stride, padding="valid", use_bias=False,
                         kernel_initializer=CONV_INIT, name=name)(x)


def _bn(x, name, zero_gamma=False):
    return layers.BatchNormalization(epsilon=BN_EPS, momentum=BN_MOMENTUM, name=name,
                                     gamma_initializer="zeros" if zero_gamma else "ones")(x)


def _block(x, filters, stride, name):
    idt = x
    if stride != 1 or x.shape[-1] != filters:
        idt = _conv(x, filters, 1, stride, 0, f"{name}_downsample_0")
        idt = _bn(idt, f"{name}_downsample_1")
    out = _conv(x, filters, 3, stride, 1, f"{name}_conv1")
    out = layers.ReLU()(_bn(out, f"{name}_bn1"))
    out = _conv(out, filters, 3, 1, 1, f"{name}_conv2")
    out = _bn(out, f"{name}_bn2", zero_gamma=True)
    return layers.ReLU()(layers.Add()([out, idt]))


def build(num_classes: int = NUM_CLASSES, image_size: int = IMAGE_SIZE) -> keras.Model:
    """Input: float32 NHWC in [0, 1]. Output: float32 logits."""
    inp = keras.Input((image_size, image_size, 3), name="image")
    x = layers.Normalization(mean=list(MEAN), variance=[s * s for s in STD], name="normalize")(inp)
    x = _conv(x, 64, 7, 2, 3, "conv1")
    x = layers.ReLU()(_bn(x, "bn1"))
    x = layers.ZeroPadding2D(1, name="maxpool_pad")(x)
    x = layers.MaxPooling2D(3, 2, name="maxpool")(x)
    for i, w in enumerate((64, 128, 256, 512)):
        x = _block(x, w, 1 if i == 0 else 2, f"layer{i + 1}_0")
        x = _block(x, w, 1, f"layer{i + 1}_1")
    x = layers.GlobalAveragePooling2D(name="avgpool")(x)
    lim = 1 / np.sqrt(512)
    out = layers.Dense(num_classes, name="fc", dtype="float32",
                       kernel_initializer=keras.initializers.VarianceScaling(1 / 3, "fan_in", "uniform"),
                       bias_initializer=keras.initializers.RandomUniform(-lim, lim))(x)
    return keras.Model(inp, out, name="resnet18")


def load_torch_state(model: keras.Model, state: dict) -> int:
    """Copy a PyTorch ResNet18 state dict (name -> numpy array) into the Keras model.
    Returns the number of tensors copied; raises if any Keras weight is left unset."""
    n = 0
    for layer in model.layers:
        tname = layer.name.replace("_", ".")
        if isinstance(layer, layers.Conv2D):
            layer.set_weights([state[f"{tname}.weight"].transpose(2, 3, 1, 0)])
            n += 1
        elif isinstance(layer, layers.BatchNormalization):
            layer.set_weights([state[f"{tname}.{k}"] for k in ("weight", "bias", "running_mean", "running_var")])
            n += 4
        elif isinstance(layer, layers.Dense):
            layer.set_weights([state[f"{tname}.weight"].T, state[f"{tname}.bias"]])
            n += 2
    expected = sum(1 for k in state if not k.endswith("num_batches_tracked"))
    if n != expected:
        raise ValueError(f"copied {n} tensors, the state dict has {expected}")
    return n
