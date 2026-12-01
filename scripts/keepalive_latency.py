"""Round-trip time of GET /health and POST /predict on one keep-alive connection vs a new
connection per request, for each URL given. Isolates transport stalls from model time.

    python scripts/keepalive_latency.py http://localhost:8081 http://localhost:8082 --jpeg some.JPEG
"""
import argparse
import http.client
import json
import statistics
import time
from urllib.parse import urlparse


def rtt(host, port, method, body, keep):
    conn = http.client.HTTPConnection(host, port)
    xs, server = [], []
    for _ in range(40):
        if not keep:
            conn = http.client.HTTPConnection(host, port)
        t = time.perf_counter()
        conn.request(method, "/health" if method == "GET" else "/predict", body=body,
                     headers={"content-type": "image/jpeg"} if body else {})
        r = conn.getresponse()
        d = json.loads(r.read())
        xs.append((time.perf_counter() - t) * 1000)
        if "server_ms" in d:
            server.append(d["server_ms"])
        if not keep:
            conn.close()
    return statistics.median(xs[5:]), (statistics.median(server[5:]) if server else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("urls", nargs="+")
    ap.add_argument("--jpeg", required=True)
    a = ap.parse_args()
    body = open(a.jpeg, "rb").read()
    for url in a.urls:
        u = urlparse(url)
        for method, b in (("GET", None), ("POST", body)):
            for keep in (True, False):
                c, s = rtt(u.hostname, u.port, method, b, keep)
                extra = f", server-side inference p50 {s:.1f} ms" if s is not None else ""
                print(f"{url} {method:<4} {'keep-alive    ' if keep else 'new connection'} p50 {c:6.1f} ms{extra}")


if __name__ == "__main__":
    main()
