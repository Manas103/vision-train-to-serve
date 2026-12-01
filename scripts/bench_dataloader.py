"""Where a training step's time goes: decoding JPEGs vs reading the uint8 cache, by worker count.

    python -m scripts.bench_dataloader --data ~/vtts_data > docs/perf/dataloader.txt

Same model, AMP step and augmentation in every configuration; only the input path changes.
Also a ceiling with the batch already on the GPU (no input pipeline at all), and a
torch.profiler table for the slowest configuration showing where its CPU time goes.
Timings: shared desktop (Ryzen 7 7800X3D, RTX 4070 SUPER), not a quiet benchmark machine.
"""
import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.profiler import ProfilerActivity, profile
from torch.utils.data import DataLoader, RandomSampler

from vtts import data, models_torch, torch_data

STEPS, WARMUP, BS = 40, 5, 128


def make_step(model, opt, scaler, device):
    loss_fn = nn.CrossEntropyLoss()

    def step(xb, yb):
        x = torch_data.to_input(xb, device)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = loss_fn(model(x), yb.to(device, non_blocking=True))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    return step


def run(name, loader, step, prof=False):
    it = iter(loader)
    for _ in range(WARMUP):
        step(*next(it))
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    p = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) if prof else None
    if p:
        p.__enter__()
    for _ in range(STEPS):
        step(*next(it))
    torch.cuda.synchronize()
    if p:
        p.__exit__(None, None, None)
    dt = time.perf_counter() - t0
    print(f"{name:<44} {STEPS * BS / dt:8.0f} images/s   ({dt / STEPS * 1000:6.1f} ms/step)", flush=True)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(data.default_data_dir()))
    a = ap.parse_args()
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(0)
    model = models_torch.build(False).to(device).to(memory_format=torch.channels_last).train()
    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    step = make_step(model, opt, torch.amp.GradScaler("cuda"), device)
    root = Path(a.data)
    items = data.list_split(root / "imagenette2-320", "train")
    cache = data.load_cache(root / "cache")
    print(f"ResNet-18, 128 px, batch {BS}, fp16 autocast, {STEPS} timed steps after {WARMUP} warm-up; "
          f"{torch.cuda.get_device_name()}, torch {torch.__version__}")

    xb = torch.randint(0, 256, (BS, 3, 128, 128), dtype=torch.uint8, device=device)
    yb = torch.randint(0, 10, (BS,), device=device)
    run("ceiling: batch already on the GPU", iter(lambda: (xb, yb), None), step)

    configs = []
    for src in ("jpeg", "cache"):
        for workers in (0, 2):  # at most 2 worker processes (shared machine, short on memory)
            configs.append((src, workers))
    tables = {}
    for src, workers in configs:
        ds = torch_data.JpegTrain(root / "imagenette2-320", items, 0) if src == "jpeg" else \
            torch_data.CachedTrain(cache.train_x, cache.train_y, 0)
        loader = DataLoader(ds, batch_size=BS, sampler=RandomSampler(ds, generator=torch.Generator().manual_seed(0)),
                            num_workers=workers, pin_memory=workers > 0, drop_last=True,
                            persistent_workers=workers > 0)
        label = f"{'decode JPEG each time' if src == 'jpeg' else 'uint8 cache'}, workers={workers}"
        p = run(label, loader, step, prof=(src, workers) in (("jpeg", 0), ("cache", 4)))
        if p:
            tables[label] = p.key_averages().table(sort_by="cpu_time_total", row_limit=8)
        del loader
    for label, t in tables.items():
        print(f"\n== torch.profiler, {label} (sorted by CPU time)\n{t}")


if __name__ == "__main__":
    main()
