import numpy as np
import pytest

from vtts import corruptions as C


@pytest.fixture(scope="module")
def imgs():
    """Smooth synthetic images (gradients plus shapes), so blur and noise have something to act on."""
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[0:128, 0:128] / 127.0
    out = []
    for i in range(6):
        a, b, c = rng.uniform(0.2, 0.8, 3)
        img = np.stack([a * xx + 0.1, b * yy + 0.1, c * (1 - xx) + 0.1], -1)
        cy, cx = rng.integers(30, 98, 2)
        img[cy - 15:cy + 15, cx - 15:cx + 15] = rng.uniform(0, 1, 3)
        out.append((img * 255).astype(np.uint8))
    return np.stack(out)


def test_twelve_corruptions_in_four_families():
    assert len(C.CORRUPTIONS) == 12 and len(set(C.CORRUPTIONS)) == 12
    assert sorted(C.FAMILIES) == ["blur", "digital", "noise", "weather"]


@pytest.mark.parametrize("name", C.CORRUPTIONS)
def test_deterministic_and_independent_of_batching(imgs, name):
    idx = np.array([7, 3, 11, 40, 2, 9])
    a = C.corrupt_array(imgs, name, 3, indices=idx, workers=1, chunk=6)
    b = C.corrupt_array(imgs, name, 3, indices=idx, workers=2, chunk=2)
    assert a.dtype == np.uint8 and a.shape == imgs.shape
    np.testing.assert_array_equal(a, b)
    # reversing the order changes nothing per image: each image is seeded by its own id
    c = C.corrupt_array(imgs[::-1], name, 3, indices=idx[::-1], workers=1)
    np.testing.assert_array_equal(a, c[::-1])


@pytest.mark.parametrize("name", C.CORRUPTIONS)
def test_change_grows_with_severity(imgs, name):
    mad = []
    for s in C.SEVERITIES:
        out = C.corrupt_array(imgs, name, s)
        mad.append(np.abs(out.astype(np.int16) - imgs).mean())
    assert mad[0] > 0.2, (name, mad)
    assert mad[4] > mad[0] * 1.15, (name, mad)
    # snow and fog are defined by their generator parameters (flake density and size, fog
    # weight against fractal roughness), as in ImageNet-C, so mean pixel change is not
    # monotone in severity for them; for the other ten it is
    if name not in ("snow", "fog"):
        assert all(b >= a for a, b in zip(mad, mad[1:])), (name, mad)


@pytest.mark.parametrize("name", ["gaussian_noise", "impulse_noise", "motion_blur", "snow", "fog"])
def test_random_corruptions_differ_by_image_id(imgs, name):
    a = C.corrupt_one(imgs[0], name, 3, index=1)
    b = C.corrupt_one(imgs[0], name, 3, index=2)
    assert not np.array_equal(a, b)
