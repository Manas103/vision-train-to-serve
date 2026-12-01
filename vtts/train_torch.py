"""Train ResNet-18 on Imagenette with DistributedDataParallel and mixed precision.

Always launched through torchrun, so the single-GPU runs use the same code path as a
multi-GPU job (process group, DistributedSampler, DDP gradient all-reduce):

    torchrun --standalone --nproc_per_node=1 -m vtts.train_torch --seed 0 --out runs/scratch_s0
    torchrun --standalone --nproc_per_node=1 -m vtts.train_torch --pretrained --epochs 15 --lr 0.01 ...

On one GPU this proves the distributed code runs, not that it scales; the gradient sync
itself is checked on CPU with two gloo processes in tests/test_ddp.py.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from . import data, models_torch, torch_data


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(data.default_data_dir() / "cache"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--pretrained", action="store_true")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=128, help="per process")
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--warmup-epochs", type=float, default=2.0)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--max-steps", type=int, default=0, help="stop early (smoke tests)")
    ap.add_argument("--train-limit", type=int, default=0, help="use only the first N training images")
    return ap.parse_args(argv)


def lr_at(step: int, total: int, warmup: int, peak: float) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return peak * 0.5 * (1 + math.cos(math.pi * p))


def setup_dist(cpu: bool):
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29511")
    use_cuda = torch.cuda.is_available() and not cpu
    dist.init_process_group("nccl" if use_cuda else "gloo")
    local = int(os.environ["LOCAL_RANK"])
    if use_cuda:
        torch.cuda.set_device(local)
        return torch.device("cuda", local)
    return torch.device("cpu")


def main(argv=None):
    a = parse_args(argv)
    device = setup_dist(a.cpu)
    rank, world = dist.get_rank(), dist.get_world_size()
    amp = device.type == "cuda" and not a.no_amp
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = True

    cache = data.load_cache(a.data)
    tx, ty = cache.train_x, cache.train_y
    if a.train_limit:
        tx, ty = tx[:a.train_limit], ty[:a.train_limit]
    _, test_idx = data.target_split(cache.val_y)
    test_x = data.center_crop(np.asarray(cache.val_x[test_idx]))
    test_y = cache.val_y[test_idx]

    ds = torch_data.CachedTrain(tx, ty, a.seed)
    sampler = torch_data.EpochSampler(
        DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True, seed=a.seed, drop_last=True), len(ds))
    loader = DataLoader(ds, batch_size=a.batch_size, sampler=sampler, num_workers=a.workers,
                        pin_memory=device.type == "cuda", persistent_workers=a.workers > 0, drop_last=True)

    model = models_torch.build(a.pretrained).to(device).to(memory_format=torch.channels_last)
    ddp = DDP(model, device_ids=[device.index] if device.type == "cuda" else None)
    opt = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=0.9, nesterov=True, weight_decay=a.wd)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=a.label_smoothing)

    steps_per_epoch = len(loader)
    total = steps_per_epoch * a.epochs
    warmup = int(a.warmup_epochs * steps_per_epoch)
    out = Path(a.out)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        print(f"world_size={world} device={device} amp={amp} pretrained={a.pretrained} seed={a.seed} "
              f"train={len(ds)} test={len(test_y)} steps/epoch={steps_per_epoch}", flush=True)
    log, step, t_train = [], 0, 0.0
    for epoch in range(a.epochs):
        sampler.set_epoch(epoch)
        ddp.train()
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0, seen, loss_sum = time.perf_counter(), 0, torch.zeros((), device=device)
        for xb, yb in loader:
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total, warmup, a.lr)
            x = torch_data.to_input(xb, device)
            y = yb.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                loss = loss_fn(ddp(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            loss_sum += loss.detach()
            seen += len(yb)
            step += 1
            if a.max_steps and step >= a.max_steps:
                break
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        t_train += dt
        n_batches = max(1, seen // a.batch_size)
        rec = {"epoch": epoch, "loss": float(loss_sum) / n_batches, "seconds": dt,
               "images_per_s": seen * world / dt}
        if rank == 0 and (epoch == a.epochs - 1 or epoch % 5 == 4 or a.max_steps):
            logits = torch_data.predict_logits(model, test_x, device, amp=amp)
            rec["test_acc"] = float((logits.argmax(1) == test_y).mean())
        log.append(rec)
        if rank == 0:
            print(json.dumps(rec), flush=True)
        if a.max_steps and step >= a.max_steps:
            break

    if rank == 0:
        logits = torch_data.predict_logits(model, test_x, device, amp=False)
        acc = float((logits.argmax(1) == test_y).mean())
        peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0.0
        summary = {"seed": a.seed, "pretrained": a.pretrained, "epochs": a.epochs, "lr": a.lr, "wd": a.wd,
                   "batch_size": a.batch_size, "world_size": world, "amp": amp,
                   "test_acc_fp32": acc, "test_n": int(len(test_y)), "train_seconds": t_train,
                   "steady_images_per_s": float(np.median([r["images_per_s"] for r in log[1:]] or [log[0]["images_per_s"]])),
                   "peak_gpu_mem_mib": peak, "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                   "torch": torch.__version__}
        torch.save({"model": model.state_dict(), "num_classes": data.NUM_CLASSES, "args": vars(a)}, out / "model.pt")
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        (out / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in log))
        print("SUMMARY " + json.dumps(summary), flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
