import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vtts import data  # noqa: E402


@pytest.fixture(scope="session")
def fake_imagenette(tmp_path_factory):
    """A tiny Imagenette-shaped folder of random JPEGs: 12 train and 40 val images per class."""
    root = tmp_path_factory.mktemp("imagenette")
    rng = np.random.default_rng(0)
    for split, n in (("train", 12), ("val", 40)):
        for wnid, _ in data.CLASSES:
            d = root / split / wnid
            d.mkdir(parents=True)
            for i in range(n):
                h, w = rng.integers(150, 260, size=2)
                arr = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
                Image.fromarray(arr).save(d / f"{wnid}_{i}.JPEG", quality=90)
    return root


@pytest.fixture(scope="session")
def fake_cache(fake_imagenette, tmp_path_factory):
    out = tmp_path_factory.mktemp("cache")
    data.build_cache(fake_imagenette, out, workers=2)
    return out
