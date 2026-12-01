"""Evaluate every (model, seed, method) on clean and on every corrupted test set.

    python -m scripts.run_robustness --runs ~/vtts_data/runs --corrupt ~/vtts_data/corrupt \
        --out docs/robustness/main.jsonl                       # the pre-registered comparison
    python -m scripts.run_robustness ... --suite ablations --out docs/robustness/ablations.jsonl

One JSON line per (model, seed, method, corruption, severity) with the count of correct
predictions; the file is appended to and finished keys are skipped, so a killed run resumes.
Summaries and confidence intervals come from scripts/summarize_robustness.py.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from vtts import adapt, data
from vtts import corruptions as C
from vtts.models_torch import load_checkpoint

K_DEFAULT = 10


def method_specs(suite: str):
    """name -> function(model, x, y, pool_x, pool_y, seed, device) -> predictions."""
    def bn(bs=64, stream="shuffled"):
        return lambda m, x, y, px, py, s, d: adapt.predict_bn(m, x, d, adapt.stream_order(y, stream, s), bs)

    def tent(lr=1e-3, bs=64, stream="shuffled"):
        return lambda m, x, y, px, py, s, d: adapt.predict_tent(m, x, d, adapt.stream_order(y, stream, s), bs, lr)

    def fewshot(k=K_DEFAULT, params="all"):
        def f(m, x, y, px, py, s, d):
            sub = data.subset_per_class(py, np.arange(len(py)), k, seed=1000 + s)
            return adapt.predict_fewshot(m, px[sub], py[sub], x, d, seed=s, params=params)
        return f

    if suite == "main":
        return {"none": lambda m, x, y, px, py, s, d: adapt.predict_none(m, x, d),
                "bn": bn(), "tent": tent(), "fewshot": fewshot()}
    if suite == "ablations":
        specs = {}
        for bs in (8, 16, 256):
            specs[f"bn[bs={bs}]"] = bn(bs=bs)
        for lr in (1e-4, 1e-2):
            specs[f"tent[lr={lr:g}]"] = tent(lr=lr)
        specs["bn[sorted]"] = bn(stream="sorted")
        specs["tent[sorted]"] = tent(stream="sorted")
        for k in (1, 5, 20):
            specs[f"fewshot[k={k}]"] = fewshot(k=k)
        for k in (1, 5, 10, 20):
            specs[f"fewshot[k={k},head]"] = fewshot(k=k, params="head")
        return specs
    raise ValueError(suite)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--corrupt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--suite", default="main", choices=["main", "ablations"])
    ap.add_argument("--models", default="scratch,pretrained")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--severities", default="1,2,3,4,5")
    ap.add_argument("--no-clean", action="store_true")
    a = ap.parse_args()

    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    cd = Path(a.corrupt)
    cache = data.load_cache(Path(a.corrupt).parent / "cache")
    pool_idx, test_idx = data.target_split(cache.val_y)
    y, py = cache.val_y[test_idx], cache.val_y[pool_idx]
    seeds = [int(s) for s in a.seeds.split(",")]
    models = {(m, s): load_checkpoint(Path(a.runs) / f"{m}_s{s}" / "model.pt", device)
              for m in a.models.split(",") for s in seeds}
    specs = method_specs(a.suite)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["model"], r["seed"], r["method"], r["corruption"], r["severity"]))

    sets = [] if a.no_clean else [("clean", 0)]
    sets += [(c, int(s)) for c in C.CORRUPTIONS for s in a.severities.split(",")]
    t0 = time.time()
    with out.open("a") as f:
        for corr, sev in sets:
            stem = "clean" if corr == "clean" else f"{corr}_s{sev}"
            x = np.load(cd / f"{stem}_test.npy")
            px = np.load(cd / f"{stem}_pool.npy")
            for (mname, seed), model in models.items():
                for meth, fn in specs.items():
                    key = (mname, seed, meth, corr, sev)
                    if key in done:
                        continue
                    pred = fn(model, x, y, px, py, seed, device)
                    rec = {"model": mname, "seed": seed, "method": meth, "corruption": corr, "severity": sev,
                           "correct": int((pred == y).sum()), "n": int(len(y))}
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
            print(f"{stem} done at {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
