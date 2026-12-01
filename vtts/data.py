"""Imagenette data: decode once into a uint8 cache, split, and augment.

Imagenette (fast.ai) is a 10-class subset of ImageNet: 9,469 train and 3,925 val JPEGs.
Decoding and resizing a JPEG costs far more CPU than a training step costs GPU at 128 px,
so `build_cache` does it once (shorter side to 144, center crop 144x144) and training reads
uint8 arrays. The JPEG path is kept (`JpegDataset`) for the data-loader benchmark.

Evaluation images are the 128x128 center crop of the 144 cache. The val set is split once,
by a fixed seed, into a labeled target pool (30 per class, used only by few-shot
adaptation) and the test set every reported accuracy is measured on.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

# ImageNet ids of the 10 Imagenette classes, in label order
CLASSES = [
    ("n01440764", "tench"),
    ("n02102040", "English springer"),
    ("n02979186", "cassette player"),
    ("n03000684", "chain saw"),
    ("n03028079", "church"),
    ("n03394916", "French horn"),
    ("n03417042", "garbage truck"),
    ("n03425413", "gas pump"),
    ("n03445777", "golf ball"),
    ("n03888257", "parachute"),
]
NUM_CLASSES = len(CLASSES)
CACHE_SIZE = 144
IMAGE_SIZE = 128
POOL_PER_CLASS = 30
SPLIT_SEED = 0
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def list_split(root: str | Path, split: str) -> list[tuple[str, int]]:
    """(relative path, label) for every JPEG of a split, sorted for a stable order."""
    root = Path(root)
    out = []
    for label, (wnid, _) in enumerate(CLASSES):
        for p in sorted((root / split / wnid).glob("*.JPEG")):
            out.append((f"{split}/{wnid}/{p.name}", label))
    return out


def load_image(path, size: int = CACHE_SIZE) -> np.ndarray:
    """Decode (a path or a file object), resize the shorter side to `size` (antialiased bilinear), center crop."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        s = size / min(w, h)
        nw, nh = max(size, round(w * s)), max(size, round(h * s))
        im = im.resize((nw, nh), Image.BILINEAR)
        left, top = (nw - size) // 2, (nh - size) // 2
        im = im.crop((left, top, left + size, top + size))
        return np.asarray(im, dtype=np.uint8)


def _load(args):
    root, rel = args
    return load_image(Path(root) / rel)


def build_cache(root: str | Path, out_dir: str | Path, workers: int = 4) -> dict:
    """Decode both splits into <out_dir>/{train,val}_{x,y}.npy plus the file lists."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split in ("train", "val"):
        items = list_split(root, split)
        with Pool(workers) as pool:
            imgs = pool.map(_load, [(str(root), rel) for rel, _ in items], chunksize=64)
        x = np.stack(imgs)
        y = np.array([lab for _, lab in items], dtype=np.int64)
        np.save(out_dir / f"{split}_x.npy", x)
        np.save(out_dir / f"{split}_y.npy", y)
        (out_dir / f"{split}_files.txt").write_text("\n".join(rel for rel, _ in items) + "\n")
        counts[split] = len(items)
    return counts


@dataclass
class Cache:
    train_x: np.ndarray
    train_y: np.ndarray
    val_x: np.ndarray
    val_y: np.ndarray


def load_cache(cache_dir: str | Path, mmap: bool = True) -> Cache:
    d = Path(cache_dir)
    mode = "r" if mmap else None
    return Cache(
        np.load(d / "train_x.npy", mmap_mode=mode), np.load(d / "train_y.npy"),
        np.load(d / "val_x.npy", mmap_mode=mode), np.load(d / "val_y.npy"),
    )


def target_split(val_y: np.ndarray, per_class: int = POOL_PER_CLASS, seed: int = SPLIT_SEED):
    """Indices of (labeled target pool, test set). Fixed by `seed`; disjoint; stratified."""
    rng = np.random.default_rng(seed)
    pool = []
    for c in range(NUM_CLASSES):
        idx = np.flatnonzero(val_y == c)
        pool.extend(rng.choice(idx, size=per_class, replace=False).tolist())
    pool = np.sort(np.array(pool, dtype=np.int64))
    test = np.setdiff1d(np.arange(len(val_y)), pool)
    return pool, test


def center_crop(x: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
    """Center crop the last-but-one two axes of (..., H, W, C)."""
    h, w = x.shape[-3], x.shape[-2]
    t, l = (h - size) // 2, (w - size) // 2
    return x[..., t:t + size, l:l + size, :]


def sample_crop(rng: np.random.Generator, h: int, w: int, scale=(0.35, 1.0), ratio=(3 / 4, 4 / 3)):
    """Random-resized-crop box (top, left, height, width), the Inception-style sampler.

    Shared by the PyTorch and Keras pipelines so both draw boxes the same way."""
    area = h * w
    log_r = (np.log(ratio[0]), np.log(ratio[1]))
    for _ in range(10):
        target = area * rng.uniform(*scale)
        ar = np.exp(rng.uniform(*log_r))
        cw = int(round(np.sqrt(target * ar)))
        ch = int(round(np.sqrt(target / ar)))
        if 0 < cw <= w and 0 < ch <= h:
            return int(rng.integers(0, h - ch + 1)), int(rng.integers(0, w - cw + 1)), ch, cw
    s = min(h, w)
    return (h - s) // 2, (w - s) // 2, s, s


def subset_per_class(y: np.ndarray, idx: np.ndarray, k: int, seed: int) -> np.ndarray:
    """k indices per class drawn from `idx` (used for the few-shot labeled target set)."""
    rng = np.random.default_rng(seed)
    out = []
    for c in range(NUM_CLASSES):
        cand = idx[y[idx] == c]
        out.extend(rng.choice(cand, size=k, replace=False).tolist())
    return np.array(sorted(out), dtype=np.int64)


def default_data_dir() -> Path:
    return Path(os.environ.get("VTTS_DATA", Path.home() / "vtts_data"))
