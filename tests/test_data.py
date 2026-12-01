import numpy as np
import torch
from torch.utils.data import DataLoader

from vtts import data, torch_data


def test_cache_shapes_labels_and_order(fake_imagenette, fake_cache):
    c = data.load_cache(fake_cache)
    assert c.train_x.shape == (120, data.CACHE_SIZE, data.CACHE_SIZE, 3) and c.train_x.dtype == np.uint8
    assert c.val_x.shape[0] == 400
    assert np.bincount(c.train_y).tolist() == [12] * 10
    files = (fake_cache / "val_files.txt").read_text().split()
    assert files == [rel for rel, _ in data.list_split(fake_imagenette, "val")]
    # the cached image is exactly what load_image gives for that file
    np.testing.assert_array_equal(c.val_x[17], data.load_image(fake_imagenette / files[17]))


def test_load_image_center_crops_after_shorter_side_resize(tmp_path):
    from PIL import Image
    arr = np.zeros((200, 400, 3), np.uint8)
    arr[:, 190:210] = 255  # a white bar in the middle survives the center crop
    Image.fromarray(arr).save(tmp_path / "a.png")
    out = data.load_image(tmp_path / "a.png")
    assert out.shape == (144, 144, 3)
    assert out[:, 72].min() > 200 and out[:, 0].max() < 10


def test_target_split_disjoint_stratified_and_fixed():
    y = np.repeat(np.arange(10), 50)
    pool, test = data.target_split(y, per_class=5)
    assert len(np.intersect1d(pool, test)) == 0 and len(pool) + len(test) == len(y)
    assert np.bincount(y[pool]).tolist() == [5] * 10
    pool2, _ = data.target_split(y, per_class=5)
    np.testing.assert_array_equal(pool, pool2)


def test_few_shot_subset_comes_from_the_given_indices():
    y = np.repeat(np.arange(10), 50)
    idx = np.arange(0, 500, 2)
    sub = data.subset_per_class(y, idx, k=3, seed=4)
    assert set(sub) <= set(idx) and np.bincount(y[sub]).tolist() == [3] * 10


def test_augmentation_differs_by_epoch_and_is_worker_independent(fake_cache):
    c = data.load_cache(fake_cache)
    ds = torch_data.CachedTrain(c.train_x, c.train_y, seed=3)
    n = len(ds)

    def epoch_batch(epoch, workers):
        s = torch_data.EpochSampler(range(8), n)
        s.set_epoch(epoch)
        dl = DataLoader(ds, batch_size=8, sampler=s, num_workers=workers, persistent_workers=workers > 0)
        return next(iter(dl))[0]

    e0, e0w = epoch_batch(0, 0), epoch_batch(0, 2)
    assert e0.shape == (8, 3, data.IMAGE_SIZE, data.IMAGE_SIZE) and e0.dtype == torch.uint8
    assert torch.equal(e0, e0w)
    assert not torch.equal(e0, epoch_batch(1, 0))


def test_persistent_workers_see_new_epochs(fake_cache):
    """The bug this sampler fixes: with persistent workers, epochs must still differ."""
    c = data.load_cache(fake_cache)
    ds = torch_data.CachedTrain(c.train_x, c.train_y, seed=3)
    s = torch_data.EpochSampler(range(4), len(ds))
    dl = DataLoader(ds, batch_size=4, sampler=s, num_workers=2, persistent_workers=True)
    s.set_epoch(0)
    a = next(iter(dl))[0]
    s.set_epoch(1)
    b = next(iter(dl))[0]
    assert not torch.equal(a, b)
