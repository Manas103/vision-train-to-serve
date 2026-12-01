"""Export parity on a small randomly initialized model: ONNX and TFLite against PyTorch."""
import numpy as np
import pytest
import torch

from vtts import export, models_torch


@pytest.fixture(scope="module")
def torch_model():
    torch.manual_seed(0)
    m = models_torch.ResNet18(10)
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.weight.data.uniform_(0.5, 1.5)
            mod.running_mean.uniform_(-0.3, 0.3)
            mod.running_var.uniform_(0.5, 1.5)
    return m.eval()


@pytest.fixture(scope="module")
def images():
    return np.random.default_rng(0).integers(0, 256, (16, 128, 128, 3), dtype=np.uint8)


def test_onnx_matches_pytorch(torch_model, images, tmp_path):
    pytest.importorskip("onnx")
    path = export.export_onnx(torch_model, tmp_path / "m.onnx")
    ref = export.TorchRunner(torch_model).logits(images)
    out = export.OnnxRunner(path).logits(images)
    assert out.shape == (16, 10)
    np.testing.assert_allclose(out, ref, rtol=1e-4, atol=1e-4)
    assert (out.argmax(1) == ref.argmax(1)).all()
    # the batch axis is dynamic
    assert export.OnnxRunner(path).logits(images[:3]).shape == (3, 10)


def test_onnx_int8_runs_and_is_smaller(torch_model, images, tmp_path):
    pytest.importorskip("onnx")
    fp32 = export.export_onnx(torch_model, tmp_path / "m.onnx")
    q = export.quantize_onnx_int8(fp32, tmp_path / "m_int8.onnx", images)
    assert q.stat().st_size < fp32.stat().st_size / 3
    out = export.OnnxRunner(q).logits(images)
    assert out.shape == (16, 10) and np.isfinite(out).all()


def test_tflite_matches_pytorch(torch_model, images, tmp_path):
    pytest.importorskip("tensorflow")
    km = export.keras_from_torch_state({k: v.numpy() for k, v in torch_model.state_dict().items()})
    path = export.to_tflite(km, tmp_path / "m.tflite")
    ref = export.TorchRunner(torch_model).logits(images)
    out = export.TfliteRunner(path).logits(images)
    np.testing.assert_allclose(out, ref, rtol=1e-3, atol=1e-3)
    assert (out.argmax(1) == ref.argmax(1)).all()
