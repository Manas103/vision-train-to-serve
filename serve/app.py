"""FastAPI inference service: GET /health, POST /predict (an image in, top-5 classes out).

The model is an ONNX file run by ONNX Runtime on CPU. MODEL_PATH points at it; when
MODEL_S3_URI is set instead (the AWS Lambda deployment), the file is downloaded from S3 to
/tmp once at start-up. Preprocessing is the same function the evaluation uses
(vtts.data.load_image, then the 128 px center crop), so the service sees exactly what the
offline accuracy numbers saw.
"""
from __future__ import annotations

import hashlib
import io
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import anyio
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from starlette.datastructures import UploadFile
from PIL import UnidentifiedImageError

from vtts import data
from vtts.export import OnnxRunner

MAX_BYTES = 10 * 2**20


def _model_file() -> Path:
    uri = os.environ.get("MODEL_S3_URI")
    if uri:
        import boto3

        bucket, key = uri.removeprefix("s3://").split("/", 1)
        dst = Path("/tmp") / Path(key).name
        if not dst.exists():
            boto3.client("s3").download_file(bucket, key, str(dst))
        return dst
    return Path(os.environ.get("MODEL_PATH", "/models/model.onnx"))


class Model:
    def __init__(self):
        t0 = time.perf_counter()
        self.path = _model_file()
        self.sha256 = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.runner = OnnxRunner(self.path, threads=int(os.environ.get("ORT_THREADS", "0")))
        self.runner.logits(np.zeros((1, data.IMAGE_SIZE, data.IMAGE_SIZE, 3), np.uint8))  # warm up
        self.load_seconds = time.perf_counter() - t0

    def predict(self, raw: bytes, k: int = 5) -> dict:
        t0 = time.perf_counter()
        try:
            img = data.center_crop(data.load_image(io.BytesIO(raw)))
        except (UnidentifiedImageError, OSError, ValueError) as e:
            raise HTTPException(400, f"not a decodable image: {type(e).__name__}") from None
        logits = self.runner.logits(img[None])[0].astype(np.float64)
        p = np.exp(logits - logits.max())
        p /= p.sum()
        top = np.argsort(-p)[:k]
        return {"top": [{"class_id": int(i), "wnid": data.CLASSES[i][0], "label": data.CLASSES[i][1],
                         "prob": round(float(p[i]), 6)} for i in top],
                "server_ms": round((time.perf_counter() - t0) * 1000, 3)}


_model: Model | None = None
_slots: anyio.CapacityLimiter | None = None


def _limiter() -> anyio.CapacityLimiter:
    global _slots
    if _slots is None:
        _slots = anyio.CapacityLimiter(int(os.environ.get("INFER_SLOTS", "2")))
    return _slots


def model() -> Model:
    global _model
    if _model is None:
        _model = Model()
    return _model


@asynccontextmanager
async def lifespan(_app):
    model()  # load at start-up, so the first request does not pay for it
    yield


app = FastAPI(title="vision-train-to-serve", lifespan=lifespan)


@app.get("/health")
def health():
    m = model()
    return {"status": "ok", "model": m.path.name, "sha256": m.sha256, "classes": data.NUM_CLASSES,
            "input": [data.IMAGE_SIZE, data.IMAGE_SIZE, 3], "load_seconds": round(m.load_seconds, 3)}


@app.post("/predict")
async def predict(request: Request):
    """Accepts multipart form data with an `image` file, or the raw image bytes as the body
    (any other content type is treated as raw bytes)."""
    if request.headers.get("content-type", "").startswith("multipart/form-data"):
        part = (await request.form()).get("image")
        raw = await part.read() if isinstance(part, UploadFile) else b""
    else:
        raw = await request.body()
    if not raw:
        raise HTTPException(400, "send an image as multipart field 'image' or as the request body")
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "image larger than 10 MiB")
    # ONNX Runtime releases the GIL, so inference in worker threads lets one process serve
    # requests in parallel without blocking the event loop. The limiter caps how many run at
    # once (INFER_SLOTS x ORT_THREADS should match the CPUs); unbounded, 16 concurrent
    # requests oversubscribed 4 CPUs and throughput halved (docs/findings/).
    return await anyio.to_thread.run_sync(model().predict, raw, limiter=_limiter())
