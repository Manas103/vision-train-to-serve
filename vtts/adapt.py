"""Test-time adaptation methods compared under distribution shift.

Every method starts from a fresh copy of the source model for each (corruption, severity)
set, so nothing carries over between sets.

  none     the source model in eval mode (BatchNorm uses its training-set running statistics)
  bn       BatchNorm normalizes with the statistics of the current test batch; no parameter
           changes (Schneider et al. 2020, Nado et al. 2020)
  tent     bn, plus one Adam step per test batch on the BatchNorm scale and shift, minimizing
           the entropy of the batch's predictions (Wang et al., ICLR 2021). Online, a single
           pass; each batch is predicted by the forward pass that computes its update
  fewshot  fine-tune on k labeled target images per class (from the held-out target pool,
           corrupted the same way), then predict in eval mode

`bn` and `tent` see the test set as a stream of batches in a given order; the order matters
(a class-sorted stream gives batch statistics of one class), so it is an explicit argument.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import torch_data
from .models_torch import bn_layers

METHODS = ("none", "bn", "tent", "fewshot")


def stream_order(y: np.ndarray, kind: str, seed: int) -> np.ndarray:
    if kind == "shuffled":
        return np.random.default_rng(seed).permutation(len(y))
    if kind == "sorted":
        return np.argsort(y, kind="stable")
    raise ValueError(kind)


def _use_batch_stats(model: nn.Module):
    model.eval()
    for m in bn_layers(model):
        m.train()  # normalize with batch statistics (the running buffers also update; copies are discarded)


@torch.no_grad()
def predict_none(model, x, device, batch_size=500):
    return torch_data.predict_logits(model, x, device, batch_size).argmax(1)


@torch.no_grad()
def predict_bn(model, x, device, order, batch_size=64):
    m = copy.deepcopy(model)
    _use_batch_stats(m)
    pred = np.empty(len(x), np.int64)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        pred[idx] = m(torch_data.nhwc_to_input(x[idx], device)).argmax(1).cpu().numpy()
    return pred


def predict_tent(model, x, device, order, batch_size=64, lr=1e-3):
    m = copy.deepcopy(model)
    _use_batch_stats(m)
    m.requires_grad_(False)
    params = []
    for bn in bn_layers(m):
        bn.weight.requires_grad_(True)
        bn.bias.requires_grad_(True)
        params += [bn.weight, bn.bias]
    opt = torch.optim.Adam(params, lr=lr, betas=(0.9, 0.999))
    pred = np.empty(len(x), np.int64)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        logits = m(torch_data.nhwc_to_input(x[idx], device))
        pred[idx] = logits.argmax(1).detach().cpu().numpy()
        loss = -(logits.softmax(1) * logits.log_softmax(1)).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return pred


def finetune_fewshot(model, xs, ys, device, seed, steps=30, batch_size=50, lr=0.01, params="all",
                     wd=5e-4):
    """Fine-tune a copy on (xs, ys), k labeled target images per class.

    params: "all" (every weight; BatchNorm in train mode, so its running statistics also move
    toward the target), or "head" (only the final linear layer; the backbone, BatchNorm
    statistics included, stays frozen in eval mode)."""
    m = copy.deepcopy(model)
    g = torch.Generator().manual_seed(seed)
    if params == "all":
        m.train()
        trainable = list(m.parameters())
    elif params == "head":
        m.eval()
        m.requires_grad_(False)
        m.fc.requires_grad_(True)
        trainable = list(m.fc.parameters())
    else:
        raise ValueError(params)
    opt = torch.optim.SGD(trainable, lr=lr, momentum=0.9, weight_decay=wd)
    xt = torch.from_numpy(np.ascontiguousarray(xs)).permute(0, 3, 1, 2)
    yt = torch.from_numpy(np.asarray(ys)).long()
    bs = min(batch_size, len(yt))
    for step in range(steps):
        idx = torch.randperm(len(yt), generator=g)[:bs]
        xb = xt[idx]
        flip = torch.rand(len(idx), generator=g) < 0.5
        xb[flip] = xb[flip].flip(-1)
        for gr in opt.param_groups:
            gr["lr"] = lr * 0.5 * (1 + np.cos(np.pi * step / steps))
        loss = F.cross_entropy(m(torch_data.to_input(xb, device)), yt[idx].to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return m.eval()


def predict_fewshot(model, xs, ys, x, device, seed, **kw):
    m = finetune_fewshot(model, xs, ys, device, seed, **kw)
    return predict_none(m, x, device)
