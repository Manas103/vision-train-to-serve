"""CI fixtures without the dataset: a small random-JPEG Imagenette-shaped cache, and a
randomly initialized ResNet-18 exported to ONNX for the Docker build.

    python -m scripts.make_ci_fixtures --cache /tmp/fake_cache --onnx artifacts/model.onnx
"""
import argparse
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from vtts import data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache")
    ap.add_argument("--onnx")
    ap.add_argument("--jpeg", help="also write one test JPEG here")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    if a.cache:
        with tempfile.TemporaryDirectory() as raw:
            for split, n in (("train", 16), ("val", 40)):
                for wnid, _ in data.CLASSES:
                    d = Path(raw) / split / wnid
                    d.mkdir(parents=True)
                    for i in range(n):
                        arr = rng.integers(0, 256, (180, 240, 3), dtype=np.uint8)
                        Image.fromarray(arr).save(d / f"{i}.JPEG")
            print(data.build_cache(raw, a.cache, workers=2))
    if a.onnx:
        import torch

        from vtts import export, models_torch

        torch.manual_seed(0)
        Path(a.onnx).parent.mkdir(parents=True, exist_ok=True)
        export.export_onnx(models_torch.ResNet18().eval(), a.onnx)
        print("wrote", a.onnx)
    if a.jpeg:
        Image.fromarray(rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)).save(a.jpeg, quality=90)


if __name__ == "__main__":
    main()
