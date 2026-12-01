"""DistributedDataParallel correctness on CPU with two gloo processes.

There is one GPU on the development machine, so these tests are what shows the gradient
synchronization is right: two ranks, each on its own half of a batch, must end with the
gradient of the full batch, and identical parameters after a step."""
import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from vtts import models_torch


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _batch():
    g = torch.Generator().manual_seed(0)
    return torch.rand(8, 3, 64, 64, generator=g), torch.randint(0, 10, (8,), generator=g)


def _model():
    torch.manual_seed(0)
    m = models_torch.ResNet18(10)
    for mod in m.modules():  # non-zero residual branches, so every layer gets a gradient
        if isinstance(mod, nn.BatchNorm2d):
            nn.init.ones_(mod.weight)
    # eval mode: BatchNorm uses running statistics, so a half batch and the full batch
    # compute the same function and only the gradient averaging is under test
    return m.eval()


def _worker(rank, world, port, out_dir):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    x, y = _batch()
    shard = slice(rank * 4, rank * 4 + 4)
    model = DDP(_model())
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    nn.functional.cross_entropy(model(x[shard]), y[shard]).backward()
    grads = [p.grad.clone() for p in model.parameters()]
    opt.step()
    torch.save({"grads": grads, "params": [p.detach().clone() for p in model.parameters()]},
               os.path.join(out_dir, f"rank{rank}.pt"))
    dist.destroy_process_group()


def test_two_rank_gradients_equal_full_batch(tmp_path):
    mp.spawn(_worker, args=(2, _free_port(), str(tmp_path)), nprocs=2, join=True)
    r0 = torch.load(tmp_path / "rank0.pt")
    r1 = torch.load(tmp_path / "rank1.pt")
    ref = _model()
    x, y = _batch()
    nn.functional.cross_entropy(ref(x), y).backward()
    for g0, g1, p in zip(r0["grads"], r1["grads"], ref.parameters()):
        assert torch.equal(g0, g1)  # all-reduce leaves both ranks with the same gradient
        torch.testing.assert_close(g0, p.grad, rtol=1e-4, atol=1e-6)  # and it is the full-batch one
    for a, b in zip(r0["params"], r1["params"]):
        assert torch.equal(a, b)


def test_cpu_smoke_training_runs_through_the_ddp_path(fake_cache, tmp_path, monkeypatch):
    from vtts import train_torch

    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
    out = tmp_path / "run"
    train_torch.main(["--data", str(fake_cache), "--out", str(out), "--cpu", "--epochs", "1",
                      "--batch-size", "16", "--workers", "0", "--max-steps", "3"])
    import json
    s = json.loads((out / "summary.json").read_text())
    assert s["world_size"] == 1 and s["amp"] is False and 0.0 <= s["test_acc_fp32"] <= 1.0
    model = models_torch.load_checkpoint(out / "model.pt")
    assert isinstance(model, models_torch.ResNet18)
