"""Decode Imagenette once into uint8 arrays and write the split summary.

    python -m scripts.prepare_data --raw ~/vtts_data/imagenette2-320 --out ~/vtts_data/cache
"""
import argparse
import hashlib
import time

import numpy as np

from vtts import data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    counts = data.build_cache(a.raw, a.out, a.workers)
    c = data.load_cache(a.out)
    pool, test = data.target_split(c.val_y)
    print(f"decoded in {time.time() - t0:.1f} s (timing)")
    print(f"train images: {counts['train']}  val images: {counts['val']}")
    print(f"train per class: {np.bincount(c.train_y).tolist()}")
    print(f"val per class:   {np.bincount(c.val_y).tolist()}")
    print(f"val split (seed {data.SPLIT_SEED}): target pool {len(pool)} ({data.POOL_PER_CLASS} per class), test {len(test)}")
    print(f"test per class:  {np.bincount(c.val_y[test]).tolist()}")
    print(f"cache shapes: train {c.train_x.shape} val {c.val_x.shape} dtype {c.train_x.dtype}")
    for name in ("train_x", "val_x"):
        h = hashlib.sha256(np.ascontiguousarray(getattr(c, name)).tobytes()).hexdigest()
        print(f"sha256 {name}: {h}")


if __name__ == "__main__":
    main()
