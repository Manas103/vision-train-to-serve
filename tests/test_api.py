"""The FastAPI service, in process, against a small exported model."""
import io

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("fastapi")
pytest.importorskip("onnx")


@pytest.fixture(scope="module")
def client(tmp_path_factory, monkeypatch_module):
    import torch
    from fastapi.testclient import TestClient

    from vtts import export, models_torch

    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("model") / "model.onnx"
    export.export_onnx(models_torch.ResNet18(10).eval(), path)
    monkeypatch_module.setenv("MODEL_PATH", str(path))
    from serve import app as appmod

    appmod._model = None
    with TestClient(appmod.app) as c:
        yield c, appmod


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def _jpeg(seed=0, size=(300, 200)):
    arr = np.random.default_rng(seed).integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "JPEG", quality=90)
    return buf.getvalue()


def test_health(client):
    c, _ = client
    r = c.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["classes"] == 10 and len(body["sha256"]) == 64


def test_predict_multipart_and_raw_body_agree_with_the_offline_path(client):
    from vtts import data

    c, appmod = client
    raw = _jpeg(1)
    a = c.post("/predict", files={"image": ("x.jpg", raw, "image/jpeg")}).json()
    b = c.post("/predict", content=raw, headers={"content-type": "image/jpeg"}).json()
    assert [t["class_id"] for t in a["top"]] == [t["class_id"] for t in b["top"]]
    assert len(a["top"]) == 5 and abs(sum(t["prob"] for t in a["top"]) - 1) < 0.5
    img = data.center_crop(data.load_image(io.BytesIO(raw)))
    offline = appmod.model().runner.logits(img[None])[0]
    assert a["top"][0]["class_id"] == int(offline.argmax())


def test_rejects_garbage_and_empty(client):
    c, _ = client
    assert c.post("/predict", content=b"not an image").status_code == 400
    assert c.post("/predict", content=b"").status_code == 400


def test_form_encoded_garbage_is_a_400_not_a_validation_error(client):
    c, _ = client
    r = c.post("/predict", content=b"nope", headers={"content-type": "application/x-www-form-urlencoded"})
    assert r.status_code == 400
    r = c.post("/predict", files={"other": ("x.jpg", b"abc", "image/jpeg")})
    assert r.status_code == 400
