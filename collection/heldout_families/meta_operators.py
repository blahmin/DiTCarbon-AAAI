"""Meta-tensor operator ledger using DiTCarbon's F, Q, launch, and GEMM fields.

SDPA is counted as fused Q, K, V, O traffic rather than materialized attention scores.
"""
from __future__ import annotations

import contextlib
from collections import Counter
import math
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten, tree_map


def tensor_bytes(value):
    return sum(
        t.numel() * t.element_size()
        for t in tree_flatten(value)[0]
        if isinstance(t, torch.Tensor)
    )


VIEWS = {
    "view", "_unsafe_view", "reshape", "transpose", "t", "permute", "expand",
    "slice", "select", "unsqueeze", "squeeze", "split", "split_with_sizes",
    "unbind", "detach", "alias", "as_strided",
}
FACTORIES = {
    "empty", "empty_like", "empty_strided", "zeros", "zeros_like", "ones",
    "ones_like", "new_empty", "new_empty_strided", "new_zeros", "new_ones",
    "full", "full_like", "arange", "lift_fresh", "lift_fresh_copy", "scalar_tensor",
}


class OperatorLedger(TorchDispatchMode):
    def __init__(self):
        self.ops = []
        self.ignored = Counter()
        self.suspended = False

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        result = func(*args, **kwargs)
        if self.suspended:
            return result
        name = func._schema.name.split("::")[-1]
        tensors = [t for t in tree_flatten((args, kwargs))[0] if isinstance(t, torch.Tensor)]
        if not any(t.device.type == "meta" for t in tensors):
            return result
        if name in VIEWS or name in FACTORIES or name.startswith("_assert") or name in {"_local_scalar_dense", "is_same_size"}:
            self.ignored[name] += 1
            return result
        op = dict(name=name, F=0, Q=tensor_bytes(tensors) + tensor_bytes(result), count=1)
        if name in {"mm", "addmm", "bmm", "baddbmm"}:
            left, right = args[1:3] if name in {"addmm", "baddbmm"} else args[:2]
            batch = math.prod(left.shape[:-2])
            m, k, n = left.shape[-2], left.shape[-1], right.shape[-1]
            op.update(F=2 * batch * m * k * n, M=batch * m, N=n)
        elif name == "convolution":
            _x, weight = args[:2]
            op["F"] = 2 * result.numel() * math.prod(weight.shape[1:])
        elif name.startswith("_scaled_dot_product"):
            raise RuntimeError("SDPA bypassed the fused-attention counting wrapper")
        self.ops.append(op)
        return result

    def attention(self, query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False, **kwargs):
        if dropout_p:
            raise ValueError("Training attention is not an inference prediction")
        batch_heads = math.prod(query.shape[:-2])
        nq, nk, hd = query.shape[-2], key.shape[-2], query.shape[-1]
        out_shape = (*query.shape[:-1], value.shape[-1])
        self.suspended = True
        try:
            out = torch.empty(out_shape, device=query.device, dtype=query.dtype)
        finally:
            self.suspended = False
        self.ops.append(
            dict(
                name="attention_fused",
                F=2 * batch_heads * nq * nk * (hd + value.shape[-1]),
                Q=tensor_bytes((query, key, value, out)),
                count=1,
            )
        )
        return out


def meta_inputs(values):
    preserve = {"encoder_attention_mask", "img_ids", "txt_ids", "visual_rope_pos", "text_rope_pos"}
    return {
        k: (v if k in preserve else tree_map(lambda x: x.to("meta") if isinstance(x, torch.Tensor) else x, v))
        for k, v in values.items()
    }


def trace_transformer(transformer, calls):
    ledger = OperatorLedger()
    original_autocast = torch.autocast

    def meta_autocast(device_type, *args, **kwargs):
        if device_type == "meta" and kwargs.get("enabled") is False:
            return contextlib.nullcontext()
        return original_autocast(device_type, *args, **kwargs)

    with (
        torch.no_grad(),
        patch.object(F, "scaled_dot_product_attention", ledger.attention),
        patch.object(torch, "autocast", meta_autocast),
        ledger,
    ):
        for call in calls:
            transformer(**meta_inputs(call))
    if not any(op["name"] == "attention_fused" for op in ledger.ops):
        raise ValueError("No attention counted in transformer")
    grouped = {}
    for op in ledger.ops:
        key = tuple((k, v) for k, v in op.items() if k != "count")
        if key not in grouped:
            grouped[key] = dict(op)
        else:
            grouped[key]["count"] += 1
    return list(grouped.values()), dict(ledger.ignored)
