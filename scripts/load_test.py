"""Load test the HTTP service with real test-set JPEGs, checking every answer.

    python scripts/load_test.py http://localhost:8080 --raw ~/vtts_data/imagenette2-320 \
        --requests 2000 --concurrency 8

Sends each image as the raw request body. Reports throughput, client-side latency
percentiles, errors, and top-1 accuracy of the answers against the true labels.
"""
import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import httpx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vtts import data  # noqa: E402


async def run(url, payloads, labels, n, conc):
    lat, errors, correct = [], 0, 0
    sem = asyncio.Semaphore(conc)
    async with httpx.AsyncClient(timeout=60) as client:
        h = (await client.get(f"{url}/health")).json()

        async def one(i):
            nonlocal errors, correct
            j = i % len(payloads)
            async with sem:
                t0 = time.perf_counter()
                try:
                    r = await client.post(f"{url}/predict", content=payloads[j],
                                          headers={"content-type": "image/jpeg"})
                    ok = r.status_code == 200
                except httpx.HTTPError:
                    ok = False
                lat.append(time.perf_counter() - t0)
            if not ok:
                errors += 1
            elif r.json()["top"][0]["class_id"] == labels[j]:
                correct += 1

        await asyncio.gather(*(one(i) for i in range(min(conc * 2, n))))  # warm-up, not counted
        lat.clear()
        errors = correct = 0
        t0 = time.perf_counter()
        await asyncio.gather(*(one(i) for i in range(n)))
        wall = time.perf_counter() - t0
    ms = np.array(lat) * 1000
    return {"health": h, "requests": n, "concurrency": conc, "seconds": round(wall, 2),
            "throughput_rps": round(n / wall, 1), "p50_ms": round(float(np.percentile(ms, 50)), 1),
            "p95_ms": round(float(np.percentile(ms, 95)), 1), "p99_ms": round(float(np.percentile(ms, 99)), 1),
            "errors": errors, "top1_correct": correct, "top1_accuracy": round(correct / max(1, n - errors), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--raw", required=True, help="Imagenette root (JPEGs)")
    ap.add_argument("--requests", type=int, default=2000)
    ap.add_argument("--concurrency", type=int, default=8)
    a = ap.parse_args()
    items = data.list_split(a.raw, "val")
    y = np.array([lab for _, lab in items])
    _, test_idx = data.target_split(y)
    pick = test_idx[:: max(1, len(test_idx) // 500)][:500]  # 500 test images, spread over classes
    payloads = [(Path(a.raw) / items[i][0]).read_bytes() for i in pick]
    res = asyncio.run(run(a.url.rstrip("/"), payloads, [int(y[i]) for i in pick], a.requests, a.concurrency))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
