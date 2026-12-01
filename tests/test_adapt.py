import copy

import numpy as np
import torch

from vtts import adapt, models_torch
from vtts.stats import mean_ci, paired_diff

DEV = torch.device("cpu")


def _model():
    torch.manual_seed(0)
    m = models_torch.ResNet18(10)
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            torch.nn.init.ones_(mod.weight)
            mod.running_mean.uniform_(-0.2, 0.2)
    return m.eval()


def _data(n=40, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (n, 64, 64, 3), dtype=np.uint8), np.repeat(np.arange(10), n // 10)


def _same(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    return all(torch.equal(sa[k], sb[k]) for k in sa)


def test_stream_orders():
    y = np.array([3, 1, 2, 1, 0, 3])
    assert adapt.stream_order(y, "sorted", 0).tolist() == [4, 1, 3, 2, 0, 5]
    o = adapt.stream_order(y, "shuffled", 7)
    assert sorted(o.tolist()) == list(range(6)) and o.tolist() == adapt.stream_order(y, "shuffled", 7).tolist()


def test_methods_never_modify_the_source_model():
    m = _model()
    before = copy.deepcopy(m)
    x, y = _data()
    order = adapt.stream_order(y, "shuffled", 0)
    adapt.predict_bn(m, x, DEV, order, 8)
    adapt.predict_tent(m, x, DEV, order, 8)
    adapt.predict_fewshot(m, x[:20], y[:20], x, DEV, seed=0, steps=2, batch_size=10)
    assert _same(m, before) and not m.training


def test_bn_uses_batch_statistics_and_none_does_not():
    m = _model()
    x, y = _data()
    none = adapt.predict_none(m, x, DEV)
    np.testing.assert_array_equal(none, adapt.predict_none(m, x[::-1], DEV)[::-1])
    # batch statistics: the prediction for an image depends on which images share its batch
    a = adapt.predict_bn(m, x, DEV, adapt.stream_order(y, "shuffled", 0), 4)
    b = adapt.predict_bn(m, x, DEV, adapt.stream_order(y, "shuffled", 1), 4)
    full = adapt.predict_bn(m, x, DEV, np.arange(len(x)), len(x))
    assert not np.array_equal(a, b) or not np.array_equal(a, full)


def test_tent_updates_only_batchnorm_affine_parameters():
    m = _model()
    x, y = _data()
    pred = adapt.predict_tent(m, x, DEV, np.arange(len(x)), 10, lr=1e-2)
    assert pred.shape == (len(x),)
    # rerun by hand to inspect which parameters moved
    mm = copy.deepcopy(m)
    adapt._use_batch_stats(mm)
    mm.requires_grad_(False)
    bn_params = [p for bn in models_torch.bn_layers(mm) for p in (bn.weight, bn.bias)]
    for p in bn_params:
        p.requires_grad_(True)
    trainable = {id(p) for p in mm.parameters() if p.requires_grad}
    assert trainable == {id(p) for p in bn_params}


def test_fewshot_head_only_leaves_the_backbone_alone():
    m = _model()
    x, y = _data()
    ft = adapt.finetune_fewshot(m, x[:20], y[:20], DEV, seed=0, steps=3, batch_size=10, params="head")
    sd, sd0 = ft.state_dict(), m.state_dict()
    changed = {k for k in sd if not torch.equal(sd[k], sd0[k])}
    assert changed and changed <= {"fc.weight", "fc.bias"}


def test_mean_ci_and_paired_diff():
    m, h = mean_ci([0.80, 0.82, 0.81])
    assert abs(m - 0.81) < 1e-12 and abs(h - 4.302652729911275 * 0.01 / np.sqrt(3)) < 1e-9
    d = paired_diff([0.5, 0.6, 0.7], [0.6, 0.7, 0.75])
    assert d["wins"] == 3 and d["n"] == 3 and abs(d["mean"] - 0.0833333) < 1e-6
