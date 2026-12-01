"""Check a deployed service over HTTP: health, cold and warm latency, correctness on real images.

    python scripts/remote_check.py URL --raw ~/vtts_data/imagenette2-320 [--sigv4 us-east-1] [--n 200]

With --sigv4 every request is signed with the caller's AWS credentials (botocore), as a
Lambda function URL with AWS_IAM auth requires. Sends test-split JPEGs sequentially, then 4
at a time, and reports latency percentiles, errors and top-1 accuracy of the answers.
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vtts import data  # noqa: E402


class Client:
    def __init__(self, url, region=None):
        self.url, self.region = url.rstrip("/"), region
        if region:
            import botocore.session
            from botocore.auth import SigV4Auth
            from botocore.awsrequest import AWSRequest

            self._creds = botocore.session.get_session().get_credentials().get_frozen_credentials()
            self._auth, self._req = SigV4Auth, AWSRequest

    def call(self, method, path, body=None, ctype=None):
        url = self.url + path
        headers = {"content-type": ctype} if ctype else {}
        if self.region:
            req = self._req(method=method, url=url, data=body, headers=headers)
            self._auth(self._creds, "lambda", self.region).add_auth(req)
            headers = dict(req.headers.items())
        r = urllib.request.Request(url, data=body, headers=headers, method=method)
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(r, timeout=60) as resp:
                out = resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as e:
            out = e.code, {"error": e.read()[:200].decode(errors="replace")}
        return out[0], out[1], (time.perf_counter() - t0) * 1000


def pct(ms):
    ms = np.asarray(ms)
    return {"p50_ms": round(float(np.percentile(ms, 50)), 1), "p90_ms": round(float(np.percentile(ms, 90)), 1),
            "p99_ms": round(float(np.percentile(ms, 99)), 1), "max_ms": round(float(ms.max()), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--raw", required=True)
    ap.add_argument("--sigv4", default=None, help="AWS region; sign requests for an AWS_IAM function URL")
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    c = Client(a.url, a.sigv4)
    items = data.list_split(a.raw, "val")
    y = np.array([lab for _, lab in items])
    _, test_idx = data.target_split(y)
    pick = test_idx[:: max(1, len(test_idx) // a.n)][:a.n]
    payloads = [((Path(a.raw) / items[i][0]).read_bytes(), int(y[i])) for i in pick]

    status, body, ms = c.call("GET", "/health")
    print(f"first request (/health, includes any cold start): status {status}, {ms:.0f} ms client-side")
    print("health:", json.dumps(body))
    if status != 200:
        sys.exit(1)

    def predict(p):
        s, b, t = c.call("POST", "/predict", p[0], "image/jpeg")
        return s, (s == 200 and b["top"][0]["class_id"] == p[1]), t, b.get("server_ms")

    for label, workers in (("sequential", 1), ("4 concurrent", 4)):
        t0 = time.perf_counter()
        with ThreadPoolExecutor(workers) as ex:
            res = list(ex.map(predict, payloads))
        wall = time.perf_counter() - t0
        ok = [r for r in res if r[0] == 200]
        print(f"{label}: {len(res)} requests in {wall:.1f} s, errors {len(res) - len(ok)}, "
              f"top-1 correct {sum(r[1] for r in ok)}/{len(ok)}; client {json.dumps(pct([r[2] for r in ok]))}; "
              f"server-side inference {json.dumps(pct([r[3] for r in ok]))}")
    sys.exit(0 if all(r[0] == 200 for r in res) else 1)


if __name__ == "__main__":
    main()
