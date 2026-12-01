"""Image corruptions in the style of ImageNet-C (Hendrycks and Dietterich, 2019).

Twelve corruptions in four families, five severities each, applied to 128x128 uint8 test
images. The severity parameters follow the published ImageNet-C code where the operation
is size-free (noise levels, contrast, JPEG quality, fog strength) and are scaled by
128/224 where they are in pixels (blur radii, motion length). Snow is a simplified
procedural version. This is a corruption benchmark built the same way, not a reproduction
of ImageNet-C: its numbers are not comparable to published ImageNet-C results.

Determinism: every random draw comes from a generator seeded by (base seed, corruption,
severity, image index), so the output for an image does not depend on batching, worker
count or order. tests/test_corruptions.py checks that.
"""
from __future__ import annotations

from io import BytesIO
from multiprocessing import Pool

import numpy as np
from PIL import Image
from scipy import ndimage

BASE_SEED = 20261201
FAMILIES = {
    "noise": ["gaussian_noise", "shot_noise", "impulse_noise"],
    "blur": ["defocus_blur", "motion_blur", "zoom_blur"],
    "weather": ["snow", "fog", "brightness"],
    "digital": ["contrast", "pixelate", "jpeg"],
}
CORRUPTIONS = [c for fam in FAMILIES.values() for c in fam]
SEVERITIES = (1, 2, 3, 4, 5)
_S = 128 / 224  # pixel-size parameters were published for 224 px images


def _f(x):
    return x.astype(np.float32) / 255.0


def _u8(x):
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def gaussian_noise(x, s, rng):
    c = [0.08, 0.12, 0.18, 0.26, 0.38][s - 1]
    return _u8(_f(x) + rng.normal(0, c, x.shape))


def shot_noise(x, s, rng):
    c = [60, 25, 12, 5, 3][s - 1]
    return _u8(rng.poisson(_f(x) * c) / c)


def impulse_noise(x, s, rng):
    amount = [0.03, 0.06, 0.09, 0.17, 0.27][s - 1]
    out = _f(x)
    u = rng.random(x.shape)
    out[u < amount / 2] = 0.0
    out[(u >= amount / 2) & (u < amount)] = 1.0
    return _u8(out)


def _disk(radius, alias_sigma):
    r = int(np.ceil(radius))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    k = ((xx ** 2 + yy ** 2) <= radius ** 2).astype(np.float32)
    k /= k.sum()
    return ndimage.gaussian_filter(k, alias_sigma)


def _conv_rgb(x, k):
    return np.stack([ndimage.convolve(x[..., i], k, mode="reflect") for i in range(3)], -1)


def defocus_blur(x, s, rng):
    r, a = [(3, 0.1), (4, 0.5), (6, 0.5), (8, 0.5), (10, 0.5)][s - 1]
    return _u8(_conv_rgb(_f(x), _disk(max(1.0, r * _S), a)))


def _line_kernel(length, angle_deg):
    n = int(np.ceil(length)) | 1
    k = np.zeros((n, n), np.float32)
    k[n // 2, n // 2:] = 1.0  # one-sided streak, as a moving camera makes
    k = ndimage.rotate(k, angle_deg, reshape=False, order=1)
    return k / k.sum()


def motion_blur(x, s, rng):
    length = [10, 15, 15, 15, 20][s - 1] * _S * [1.0, 1.0, 1.3, 1.7, 1.9][s - 1]
    return _u8(_conv_rgb(_f(x), _line_kernel(length, rng.uniform(-45, 45))))


def _center_zoom(x, z):
    h = x.shape[0]
    ch = int(np.ceil(h / z))
    t = (h - ch) // 2
    crop = Image.fromarray(_u8(x[t:t + ch, t:t + ch]))
    return _f(np.asarray(crop.resize((h, h), Image.BILINEAR)))


def zoom_blur(x, s, rng):
    zs = [np.arange(1, 1.11, 0.01), np.arange(1, 1.16, 0.01), np.arange(1, 1.21, 0.02),
          np.arange(1, 1.26, 0.02), np.arange(1, 1.31, 0.03)][s - 1]
    xf = _f(x)
    acc = xf.copy()
    for z in zs:
        acc += _center_zoom(xf, z)
    return _u8(acc / (len(zs) + 1))


def _plasma(rng, size=256, wibble=3.0):
    """Diamond-square fractal noise in [0, 1], as used by ImageNet-C's fog."""
    m = np.zeros((size, size), np.float64)
    step = size
    scale = 1.0
    while step >= 2:
        half = step // 2
        # squares
        tl = m[0:size:step, 0:size:step]
        ss = tl + np.roll(tl, -1, 0) + np.roll(tl, -1, 1) + np.roll(np.roll(tl, -1, 0), -1, 1)
        m[half:size:step, half:size:step] = ss / 4 + rng.uniform(-scale, scale, tl.shape)
        # diamonds
        corner = m[0:size:step, 0:size:step]
        center = m[half:size:step, half:size:step]
        lu = corner + np.roll(corner, -1, 1)
        ld = corner + np.roll(corner, -1, 0)
        m[0:size:step, half:size:step] = (lu + center + np.roll(center, 1, 0)) / 4 + rng.uniform(-scale, scale, tl.shape)
        m[half:size:step, 0:size:step] = (ld + center + np.roll(center, 1, 1)) / 4 + rng.uniform(-scale, scale, tl.shape)
        step //= 2
        scale /= wibble
    m -= m.min()
    return m / m.max()


def fog(x, s, rng):
    a, w = [(1.5, 2.0), (2.0, 2.0), (2.5, 1.7), (2.5, 1.5), (3.0, 1.4)][s - 1]
    xf = _f(x)
    mx = xf.max()
    h = x.shape[0]
    xf = xf + a * _plasma(rng, 256, w)[:h, :h, None]
    return _u8(xf * mx / (mx + a))


def snow(x, s, rng):
    # (flake density loc, scale, zoom, threshold, streak length, gray mix)
    loc, sc, zoom, thr, length, mix = [
        (0.10, 0.30, 3.0, 0.50, 10, 0.80), (0.20, 0.30, 2.0, 0.50, 12, 0.70),
        (0.55, 0.30, 4.0, 0.90, 12, 0.70), (0.55, 0.30, 4.5, 0.85, 12, 0.65),
        (0.55, 0.30, 2.5, 0.85, 12, 0.55)][s - 1]
    h = x.shape[0]
    n = int(np.ceil(h / zoom))
    layer = rng.normal(loc, sc, (n, n))
    layer = ndimage.zoom(layer, h / n, order=1)[:h, :h]
    layer[layer < thr] = 0
    streak = ndimage.convolve(layer, _line_kernel(length * _S, rng.uniform(-135, -45)), mode="reflect")
    xf = _f(x)
    gray = xf.mean(-1, keepdims=True) * 1.5 + 0.5
    xf = mix * xf + (1 - mix) * np.maximum(xf, gray)
    return _u8(xf + streak[..., None] + np.rot90(streak, 2)[..., None])


def _hsv_v_shift(x, delta):
    im = Image.fromarray(x).convert("HSV")
    hsv = np.asarray(im).astype(np.float32)
    hsv[..., 2] = np.clip(hsv[..., 2] + delta * 255, 0, 255)
    return np.asarray(Image.fromarray(hsv.astype(np.uint8), "HSV").convert("RGB"))


def brightness(x, s, rng):
    return _hsv_v_shift(x, [0.1, 0.2, 0.3, 0.4, 0.5][s - 1])


def contrast(x, s, rng):
    c = [0.4, 0.3, 0.2, 0.1, 0.05][s - 1]
    xf = _f(x)
    m = xf.mean(axis=(0, 1), keepdims=True)
    return _u8((xf - m) * c + m)


def pixelate(x, s, rng):
    c = [0.6, 0.5, 0.4, 0.3, 0.25][s - 1]
    h = x.shape[0]
    small = Image.fromarray(x).resize((int(h * c), int(h * c)), Image.BOX)
    return np.asarray(small.resize((h, h), Image.NEAREST))


def jpeg(x, s, rng):
    q = [25, 18, 15, 10, 7][s - 1]
    buf = BytesIO()
    Image.fromarray(x).save(buf, "JPEG", quality=q)
    buf.seek(0)
    with Image.open(buf) as im:
        return np.asarray(im.convert("RGB"))


FUNCS = {name: globals()[name] for name in CORRUPTIONS}


def rng_for(name: str, severity: int, index: int, base_seed: int = BASE_SEED) -> np.random.Generator:
    return np.random.default_rng((base_seed, CORRUPTIONS.index(name), severity, index))


def corrupt_one(x: np.ndarray, name: str, severity: int, index: int, base_seed: int = BASE_SEED) -> np.ndarray:
    out = FUNCS[name](x, severity, rng_for(name, severity, index, base_seed))
    assert out.shape == x.shape and out.dtype == np.uint8, (name, out.shape, out.dtype)
    return out


def _work(args):
    xs, name, severity, idx, base_seed = args
    return np.stack([corrupt_one(x, name, severity, int(j), base_seed) for x, j in zip(xs, idx)])


def corrupt_array(x: np.ndarray, name: str, severity: int, indices=None, workers: int = 1,
                  chunk: int = 256, base_seed: int = BASE_SEED) -> np.ndarray:
    """Corrupt every image of an (N, H, W, 3) uint8 array. `indices` (default 0..N-1) are the
    images' ids in their source set; each image's randomness is seeded by its id."""
    idx = np.arange(len(x)) if indices is None else np.asarray(indices)
    assert len(idx) == len(x)
    jobs = [(x[i:i + chunk], name, severity, idx[i:i + chunk], base_seed) for i in range(0, len(x), chunk)]
    if workers <= 1:
        parts = [_work(j) for j in jobs]
    else:
        with Pool(workers) as pool:
            parts = pool.map(_work, jobs)
    return np.concatenate(parts) if parts else x[:0].copy()
