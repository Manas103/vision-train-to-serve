"""One test image under every corruption and severity, as a PNG grid (docs/corruptions/grid.png)."""
import argparse

import numpy as np
from PIL import Image

from vtts import corruptions as C
from vtts import data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--index", type=int, default=1234)
    a = ap.parse_args()
    c = data.load_cache(a.cache)
    x = data.center_crop(np.asarray(c.val_x[a.index]))
    rows = []
    for name in C.CORRUPTIONS:
        rows.append(np.concatenate([x] + [C.corrupt_one(x, name, s, a.index) for s in C.SEVERITIES], 1))
    Image.fromarray(np.concatenate(rows, 0)).save(a.out)
    print("rows:", ", ".join(C.CORRUPTIONS), "| columns: clean, severity 1..5")


if __name__ == "__main__":
    main()
