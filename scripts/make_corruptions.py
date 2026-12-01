"""Write the corrupted test sets (and the labeled target pool) for every corruption and severity.

    python -m scripts.make_corruptions --cache ~/vtts_data/cache --out ~/vtts_data/corrupt

Each set is <out>/<corruption>_s<severity>_<test|pool>.npy, uint8 (N, 128, 128, 3). The
SHA-256 of every array goes to stdout (committed as docs/corruptions/manifest.txt), with the
mean absolute pixel change from the clean image, which should grow with severity.
"""
import argparse
import hashlib
import time
from pathlib import Path

import numpy as np

from vtts import corruptions as C
from vtts import data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    c = data.load_cache(a.cache)
    pool_idx, test_idx = data.target_split(c.val_y)
    sets = {"test": test_idx, "pool": pool_idx}
    clean = {k: data.center_crop(np.asarray(c.val_x[v])) for k, v in sets.items()}
    for k, v in clean.items():
        np.save(out / f"clean_{k}.npy", v)
        print(f"clean {k} n={len(v)} sha256={hashlib.sha256(v.tobytes()).hexdigest()}")
    names = a.only.split(",") if a.only else C.CORRUPTIONS
    t0 = time.time()
    for name in names:
        for s in C.SEVERITIES:
            for k, idx in sets.items():
                arr = C.corrupt_array(clean[k], name, s, indices=idx, workers=a.workers)
                np.save(out / f"{name}_s{s}_{k}.npy", arr)
                mad = np.abs(arr.astype(np.int16) - clean[k]).mean()
                print(f"{name} s{s} {k} n={len(arr)} mean_abs_change={mad:.2f} "
                      f"sha256={hashlib.sha256(arr.tobytes()).hexdigest()}", flush=True)
    print(f"generated in {time.time() - t0:.0f} s (timing)")


if __name__ == "__main__":
    main()
