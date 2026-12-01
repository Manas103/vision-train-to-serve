"""Load test the HTTP service with real test-set JPEGs, checking every answer.

    python scripts/load_test.py http://localhost:8080 --raw ~/vtts_data/imagenette2-320 \
        --requests 2000 --concurrency 8

Sends each image as the raw request body. Reports throughput, client-side latency
percentiles, errors, and top-1 accuracy of the answers against the true labels.

--procs splits the load over several client processes: one asyncio client process saturates
at about 85 requests/s on this machine (two processes at concurrency 8 each got twice what
one process got at 16), so a single process would measure the client, not the server.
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
    return {"health": h, "lat": lat, "wall": wall, "errors": errors, "correct": correct, "n": n}


def _proc(args):
    url, payloads, labels, n, conc = args
    return asyncio.run(run(url, payloads, labels, n, conc))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--raw", required=True, help="Imagenette root (JPEGs)")
    ap.add_argument("--requests", type=int, default=2000)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--procs", type=int, default=1, help="client processes (concurrency is split among them)")
    a = ap.parse_args()
    items = data.list_split(a.raw, "val")
    y = np.array([lab for _, lab in items])
    _, test_idx = data.target_split(y)
    pick = test_idx[:: max(1, len(test_idx) // 500)][:500]  # 500 test images, spread over classes
    payloads = [(Path(a.raw) / items[i][0]).read_bytes() for i in pick]
    labels = [int(y[i]) for i in pick]
    procs = max(1, min(a.procs, a.concurrency))
    jobs = [(a.url.rstrip("/"), payloads[k::procs], labels[k::procs], a.requests // procs, a.concurrency // procs)
            for k in range(procs)]
    if procs == 1:
        parts = [_proc(jobs[0])]
    else:
        from multiprocessing import Pool
        with Pool(procs) as pool:
            parts = pool.map(_proc, jobs)
    ms = np.concatenate([p["lat"] for p in parts]) * 1000
    n = sum(p["n"] for p in parts)
    errors = sum(p["errors"] for p in parts)
    correct = sum(p["correct"] for p in parts)
    wall = max(p["wall"] for p in parts)
    print(json.dumps({"health": parts[0]["health"], "requests": n, "concurrency": a.concurrency,
                      "client_processes": procs, "seconds": round(wall, 2), "throughput_rps": round(n / wall, 1),
                      "p50_ms": round(float(np.percentile(ms, 50)), 1), "p95_ms": round(float(np.percentile(ms, 95)), 1),
                      "p99_ms": round(float(np.percentile(ms, 99)), 1), "errors": errors, "top1_correct": correct,
                      "top1_accuracy": round(correct / max(1, n - errors), 4)}, indent=2))


if __name__ == "__main__":
    main()
