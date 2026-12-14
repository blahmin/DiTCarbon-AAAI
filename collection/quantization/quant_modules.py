from __future__ import annotations

import collections

import numpy as np
import torch

# Diffusers nn.Linear target suffixes (attention projections and MLP) for DiT, PixArt, and CogVideoX.
TARGETS_DIFFUSERS = ["to_q", "to_k", "to_v", "to_out.0",
                     "ff.net.0.proj", "ff.net.2"]
# local LatteModel (ditcarbon.training.model_builder) naming
TARGETS_LATTE = ["qkv", "proj", "fc1", "fc2"]


class W8A8Linear(torch.nn.Module):
    def __init__(self, lin: torch.nn.Linear):
        super().__init__()
        w = lin.weight.data.float()
        s = (w.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-8)
        self.register_buffer(
            "wq", (w / s).round().clamp(-127, 127).to(torch.int8).contiguous())
        self.register_buffer("ws", s.to(torch.float32).squeeze(1))
        self.bias = (torch.nn.Parameter(lin.bias.data.to(lin.weight.dtype))
                     if lin.bias is not None else None)
        self.out_features = lin.out_features
        self.in_features = lin.in_features
        self._out_dtype = lin.weight.dtype

    def forward(self, x):
        orig = x.shape
        xf = x.reshape(-1, orig[-1])
        xs = (xf.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-8)
        xq = (xf / xs).round().clamp(-127, 127).to(torch.int8)
        acc = torch._int_mm(xq, self.wq.t())
        out = ((acc.float() * xs) * self.ws).to(self._out_dtype)
        if self.bias is not None:
            out = out + self.bias
        return out.reshape(*orig[:-1], self.out_features)


class W8A16Linear(torch.nn.Module):
    def __init__(self, lin: torch.nn.Linear):
        super().__init__()
        w = lin.weight.data.float()
        s = (w.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-8)
        self.register_buffer("wq", (w / s).round().clamp(-127, 127).to(torch.int8))
        self.register_buffer("ws", s.to(lin.weight.dtype))
        self.bias = (torch.nn.Parameter(lin.bias.data.to(lin.weight.dtype))
                     if lin.bias is not None else None)
        self.out_features = lin.out_features
        self._w_dtype = lin.weight.dtype

    def forward(self, x):
        w = self.wq.to(self._w_dtype) * self.ws
        return torch.nn.functional.linear(x, w, self.bias)


def _swap(module, targets, cls, prefix="", swapped=None):
    if swapped is None:
        swapped = []
    for name, child in list(module.named_children()):
        qn = f"{prefix}.{name}" if prefix else name
        if isinstance(child, torch.nn.Linear) and any(qn.endswith(t) for t in targets):
            setattr(module, name, cls(child).to(child.weight.device))
            swapped.append(qn)
        else:
            _swap(child, targets, cls, qn, swapped)
    return swapped


def swap_linears_w8a8(module, targets, **kw):
    return _swap(module, targets, W8A8Linear, **kw)


def swap_linears_w8a16(module, targets, **kw):
    return _swap(module, targets, W8A16Linear, **kw)


class TimedTransformer:
    def __init__(self, module):
        self.module = module
        self.orig = module.forward
        self.times = []

    def __enter__(self):
        def wrapped(*a, **k):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            out = self.orig(*a, **k)
            e.record()
            torch.cuda.synchronize()
            self.times.append(s.elapsed_time(e) / 1000.0)
            return out
        self.module.forward = wrapped
        return self

    def __exit__(self, *x):
        self.module.forward = self.orig

    def reset(self):
        self.times = []

    def total(self):
        return float(np.sum(self.times)) if self.times else 0.0


class OpCounter:
    def __init__(self):
        self.c = collections.Counter()

    def __enter__(self):
        from torch.utils._python_dispatch import TorchDispatchMode
        outer = self

        class _M(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                outer.c[str(func)] += 1
                return func(*args, **(kwargs or {}))
        self._m = _M()
        self._m.__enter__()
        return self

    def __exit__(self, *x):
        self._m.__exit__(*x)

    def fingerprint(self) -> dict:
        c = self.c
        def has(s):
            return sum(v for k, v in c.items() if s in k)
        return {"n_int_mm": has("_int_mm"),
                "n_mm": c.get("aten.mm.default", 0),
                "n_addmm": c.get("aten.addmm.default", 0),
                "n_scaled_mm": has("_scaled_mm"),
                "n_linear": has("aten.linear")}
