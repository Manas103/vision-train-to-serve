"""The Keras ResNet-18 computes the same function as the PyTorch one on the same weights."""
import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")
torch = pytest.importorskip("torch")

from vtts import models_keras, models_torch  # noqa: E402


def _torch_model():
    torch.manual_seed(0)
    m = models_torch.ResNet18(10)
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.weight.data.uniform_(0.5, 1.5)
            mod.bias.data.uniform_(-0.2, 0.2)
            mod.running_mean.uniform_(-0.3, 0.3)
            mod.running_var.uniform_(0.5, 1.5)
    return m.eval()


def test_same_weights_same_logits():
    tm = _torch_model()
    km = models_keras.build()
    n = models_keras.load_torch_state(km, {k: v.numpy() for k, v in tm.state_dict().items()})
    assert n == 102  # 20 convolutions, 20 BatchNorms x 4 tensors, the linear layer's 2
    x = np.random.default_rng(0).random((4, 128, 128, 3), dtype=np.float32)
    with torch.no_grad():
        ref = tm(torch.from_numpy(x).permute(0, 3, 1, 2)).numpy()
    out = km(x, training=False).numpy()
    np.testing.assert_allclose(out, ref, rtol=1e-4, atol=1e-4)


def test_parameter_counts_match():
    km = models_keras.build()
    trainable = sum(int(np.prod(v.shape)) for v in km.trainable_weights)
    assert trainable == sum(p.numel() for p in models_torch.ResNet18(10).parameters()) == 11_181_642
