"""PyTorch datasets over the uint8 cache (and over raw JPEGs, for the loader benchmark)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, Sampler

from . import data


def augment(img: np.ndarray, rng: np.random.Generator, size: int = data.IMAGE_SIZE) -> torch.Tensor:
    """Random resized crop + horizontal flip of one HWC uint8 image -> CHW uint8 tensor."""
    t, l, h, w = data.sample_crop(rng, img.shape[0], img.shape[1])
    crop = torch.from_numpy(np.array(img[t:t + h, l:l + w])).permute(2, 0, 1)
    out = F.interpolate(crop[None].float(), size=(size, size), mode="bilinear",
                        antialias=True, align_corners=False)[0]
    if rng.random() < 0.5:
        out = out.flip(-1)
    return out.round_().clamp_(0, 255).to(torch.uint8)


class CachedTrain(Dataset):
    """Training images from the decoded cache.

    Augmentation randomness is a function of (seed, epoch, index) only, so a run is repeatable
    regardless of worker count. The epoch reaches the workers inside the index itself
    (EpochSampler): persistent DataLoader workers hold their own copy of the dataset, so an
    attribute set on the main process's copy after they start is never seen by them."""

    def __init__(self, x: np.ndarray, y: np.ndarray, seed: int):
        self.x, self.y, self.seed = x, y, seed

    def __len__(self):
        return len(self.y)

    def _split(self, key):
        epoch, i = divmod(int(key), len(self.y))
        return np.random.default_rng((self.seed, epoch, i)), i

    def __getitem__(self, key):
        rng, i = self._split(key)
        return augment(self.x[i], rng), int(self.y[i])


class JpegTrain(CachedTrain):
    """Same augmentation, but decoding and resizing the JPEG on every access."""

    def __init__(self, root: str | Path, items: list[tuple[str, int]], seed: int):
        super().__init__(None, np.array([lab for _, lab in items]), seed)
        self.root, self.items = Path(root), items

    def __getitem__(self, key):
        rng, i = self._split(key)
        img = data.load_image(self.root / self.items[i][0])
        return augment(img, rng), int(self.y[i])


class EpochSampler(Sampler):
    """Wraps a sampler and adds epoch * len(dataset) to every index it yields."""

    def __init__(self, inner, n: int):
        self.inner, self.n, self.epoch = inner, n, 0

    def set_epoch(self, epoch: int):
        self.epoch = epoch
        if hasattr(self.inner, "set_epoch"):
            self.inner.set_epoch(epoch)

    def __iter__(self):
        off = self.epoch * self.n
        return (off + int(i) for i in self.inner)

    def __len__(self):
        return len(self.inner)


def to_input(xb_uint8: torch.Tensor, device, channels_last: bool = True) -> torch.Tensor:
    """NCHW uint8 batch -> float [0, 1] on the device (the model normalizes internally)."""
    x = xb_uint8.to(device, non_blocking=True).float().div_(255.0)
    return x.contiguous(memory_format=torch.channels_last) if channels_last else x


def nhwc_to_input(x_uint8: np.ndarray, device) -> torch.Tensor:
    return to_input(torch.from_numpy(np.ascontiguousarray(x_uint8)).permute(0, 3, 1, 2), device)


@torch.no_grad()
def predict_logits(model: torch.nn.Module, x_nhwc: np.ndarray, device, batch_size: int = 500,
                   amp: bool = False) -> np.ndarray:
    """Logits for an (N, H, W, 3) uint8 array, in order, with the model in eval mode."""
    model.eval()
    outs = []
    for s in range(0, len(x_nhwc), batch_size):
        xb = nhwc_to_input(x_nhwc[s:s + batch_size], device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            outs.append(model(xb).float().cpu())
    return torch.cat(outs).numpy()
