from __future__ import annotations
import collections
import datetime as dt
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import torch

QROOT = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(QROOT))
import operator_model as op_model

# NVIDIA A10G (GA102, Ampere sm_86, 24 GB GDDR6, 300 W).
#   FP16/BF16 dense tensor peak = 70 TF (A10G datasheet)
#   INT8  dense tensor peak     = 140 TOPS  (2x FP16 -> INT8_THETA_RATIO 2.0)
#   GDDR6 bandwidth             = 600 GB/s
THETA_FP16 = 70e12           # FLOP/s   (A10G BF16/FP16 tensor-core dense peak)
BETA_PEAK  = 600e9           # B/s      (600 GB/s GDDR6)
TDP_WATTS  = 300             # board TDP (A10G datasheet)
MEM_GB     = 24

# These are per-generation priors for Ampere tensor cores, not per-device fits.
EPS_FP16   = (0.45, 0.75)    # FP16 tensor-core efficiency band
BETA_FRAC  = (0.65, 0.85)    # achieved fraction of peak bandwidth
T0_BAND    = (5e-6, 3e-5)    # eager per-kernel launch/dispatch overhead, 5..30 us

# INT8 W8A8 path constants.
INT8_THETA_RATIO = 2.0                       # INT8 IMMA = 2.0x FP16 dense (sm_86)
THETA_INT8 = INT8_THETA_RATIO * THETA_FP16   # 1.4e14 OP/s  (== datasheet 140 TOPS)
EPS_INT8 = (0.40, 0.72)                      # INT8 tensor-core efficiency band
BW_INT8 = 1                                  # int8 = 1 byte

# α is the board-power fraction of TDP.
ALPHA_BAND = (0.50, 1.00)

_ORIG_BLOCK_OPS = op_model.block_operators

# Quantized op leaf-names in the engine multiset (per-token nn.Linear GEMMs we
# wrap with W8A8). adaLN / timestep-embed / final-proj stay FP16.
QUANT_OPS = {"qkv", "o_proj", "mlp_up", "mlp_down", "x_q", "x_kv", "x_o"}


def utcstamp():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def composed_flops(model, B, l, g, S):
    return op_model.composed_flops(model, B, l, g, S)


def composed_runtime_fp16(model, B, l, g, S, eps, beff, t0):
    return op_model.composed_runtime(model, B, l, g, S, eps, beff, t0)


def block_operators_annotated(model, B, l):
    dims, flags = op_model.MODEL_DIMS[model], op_model.ARCH_FLAGS[model]
    d = dims["heads"] * dims["head_dim"]; f = flags["f"]; m = op_model.TEXT_TOKENS[model]
    seq = l + m if (flags["j"] == 1 or flags["s"] == 1) else l
    shapes = {  # name -> (M,K,Nn)
        "qkv": (B*seq, d, 3*d), "o_proj": (B*seq, d, d),
        "mlp_up": (B*seq, d, f*d), "mlp_down": (B*seq, f*d, d),
        "x_q": (B*l, d, d), "x_kv": (B*m, d, 2*d), "x_o": (B*l, d, d),
    }
    ops = _ORIG_BLOCK_OPS(model, B, l)
    for op in ops:
        if op["name"] in shapes:
            M, K, Nn = shapes[op["name"]]
            op["MK"] = M*K; op["MN"] = M*Nn
    return ops


def composed_runtime_int8(model, B, l, g, S, eps_i, eps_f, beff, t0, fused=False):
    N = op_model.MODEL_DIMS[model]["N"]
    beta_eff = beff * BETA_PEAK
    ops = block_operators_annotated(model, B, l)
    t_block = 0.0
    for op in ops:
        name = op["name"]; F, Q = op["F"], op["Q"]
        if name in QUANT_OPS and F > 0:
            t_gemm = max(F / (eps_i * THETA_INT8), (0.5 * Q) / beta_eff) + t0
            if fused:
                t_block += t_gemm
            else:
                mk = op.get("MK", 0); mn = op.get("MN", 0)
                t_quant = (2 * mk + 1 * mk) / beta_eff + t0
                t_dequant = (4 * mn + 2 * mn) / beta_eff + t0
                t_block += t_gemm + t_quant + t_dequant
        else:
            t_block += max(F / (eps_f * THETA_FP16), Q / beta_eff) + t0
    return g * S * N * t_block


def predict_cell(model, B, l, g, S, path):
    F_total = composed_flops(model, B, l, g, S)
    if path == "fp16":
        lo = composed_runtime_fp16(model, B, l, g, S, EPS_FP16[1], BETA_FRAC[1], T0_BAND[0])
        hi = composed_runtime_fp16(model, B, l, g, S, EPS_FP16[0], BETA_FRAC[0], T0_BAND[1])
        theta = THETA_FP16
    elif path == "int8_w8a8":
        lo = composed_runtime_int8(model, B, l, g, S, EPS_INT8[1], EPS_FP16[1], BETA_FRAC[1], T0_BAND[0])
        hi = composed_runtime_int8(model, B, l, g, S, EPS_INT8[0], EPS_FP16[0], BETA_FRAC[0], T0_BAND[1])
        theta = THETA_INT8
    elif path == "int8_w8a8_fused":
        lo = composed_runtime_int8(model, B, l, g, S, EPS_INT8[1], EPS_FP16[1], BETA_FRAC[1], T0_BAND[0], fused=True)
        hi = composed_runtime_int8(model, B, l, g, S, EPS_INT8[0], EPS_FP16[0], BETA_FRAC[0], T0_BAND[1], fused=True)
        theta = THETA_INT8
    elif path == "weight_only_w8a16":
        # Weight-only W8A16 control: weights dequantize to FP16 before FP16 GEMM,
        # so the compute roofline matches FP16.
        lo = composed_runtime_fp16(model, B, l, g, S, EPS_FP16[1], BETA_FRAC[1], T0_BAND[0])
        hi = composed_runtime_fp16(model, B, l, g, S, EPS_FP16[0], BETA_FRAC[0], T0_BAND[1])
        theta = THETA_FP16
    else:
        raise ValueError(path)
    mid = float(np.sqrt(lo * hi))
    return dict(F_total=F_total, pred_lo_s=lo, pred_mid_s=mid, pred_hi_s=hi,
                theta_peak=theta, interval_width_ratio=hi/lo,
                pred_mu_mid=F_total/(mid*theta))


def energy_interval(runtime_lo, runtime_mid, runtime_hi):
    a_lo, a_hi = ALPHA_BAND
    a_mid = float(np.sqrt(a_lo * a_hi))
    return dict(e_lo_J=runtime_lo * a_lo * TDP_WATTS,
                e_mid_J=runtime_mid * a_mid * TDP_WATTS,
                e_hi_J=runtime_hi * a_hi * TDP_WATTS,
                alpha_band=list(ALPHA_BAND), alpha_mid=a_mid, tdp_w=TDP_WATTS)


# Device-agnostic PyTorch module used for eager W8A16 and W8A8 baselines.

class W8A8Linear(torch.nn.Module):
    def __init__(self, lin: torch.nn.Linear):
        super().__init__()
        w = lin.weight.data.float()
        s = (w.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-8)
        self.register_buffer("wq", (w / s).round().clamp(-127, 127).to(torch.int8).contiguous())
        self.register_buffer("ws", s.to(torch.float32).squeeze(1))
        self.bias = torch.nn.Parameter(lin.bias.data.half()) if lin.bias is not None else None
        self.out_features = lin.out_features; self.in_features = lin.in_features
    def forward(self, x):
        orig = x.shape
        xf = x.reshape(-1, orig[-1])
        xs = (xf.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-8)
        xq = (xf / xs).round().clamp(-127, 127).to(torch.int8)
        acc = torch._int_mm(xq, self.wq.t())
        out = ((acc.float() * xs) * self.ws).half()
        if self.bias is not None:
            out = out + self.bias
        return out.reshape(*orig[:-1], self.out_features)


class W8A16Linear(torch.nn.Module):
    def __init__(self, lin: torch.nn.Linear):
        super().__init__()
        w = lin.weight.data.float()
        s = (w.abs().amax(dim=1, keepdim=True)/127.0).clamp(min=1e-8)
        self.register_buffer("wq", (w/s).round().clamp(-127,127).to(torch.int8))
        self.register_buffer("ws", s.to(torch.float16))
        self.bias = torch.nn.Parameter(lin.bias.data.half()) if lin.bias is not None else None
        self.out_features = lin.out_features
    def forward(self, x):
        w = self.wq.to(torch.float16) * self.ws
        return torch.nn.functional.linear(x, w, self.bias)


def _swap(module, targets, cls, prefix="", swapped=None):
    if swapped is None: swapped = []
    for name, child in list(module.named_children()):
        qn = f"{prefix}.{name}" if prefix else name
        if isinstance(child, torch.nn.Linear) and any(qn.endswith(t) for t in targets):
            setattr(module, name, cls(child).to(child.weight.device)); swapped.append(qn)
        else:
            _swap(child, targets, cls, qn, swapped)
    return swapped

def swap_linears_w8a8(module, targets, **kw):  return _swap(module, targets, W8A8Linear, **kw)
def swap_linears_w8a16(module, targets, **kw): return _swap(module, targets, W8A16Linear, **kw)


def _nvml():
    import pynvml as N
    N.nvmlInit()
    handle = N.nvmlDeviceGetHandleByIndex(0)
    raw_uuid = N.nvmlDeviceGetUUID(handle)
    raw_uuid = raw_uuid.decode() if isinstance(raw_uuid, bytes) else raw_uuid
    metered_uuid = raw_uuid.replace("GPU-", "").strip().lower()
    try:
        cuda_uuid = str(
            torch.cuda.get_device_properties(0).uuid
        ).replace("GPU-", "").strip().lower()
    except Exception as error:
        raise RuntimeError("could not resolve the CUDA device UUID") from error
    if metered_uuid != cuda_uuid:
        raise RuntimeError("NVML index 0 UUID does not match the CUDA device")
    return N, handle


def clock_state():
    try:
        N, h = _nvml()
        return dict(sm_mhz=N.nvmlDeviceGetClockInfo(h, N.NVML_CLOCK_SM),
                    mem_mhz=N.nvmlDeviceGetClockInfo(h, N.NVML_CLOCK_MEM),
                    power_w=N.nvmlDeviceGetPowerUsage(h)/1000.0)
    except Exception as e:
        return dict(error=str(e))


def lock_clocks(sm=1710, mem=6251):
    cmds = [["sudo", "nvidia-smi", "-pm", "1"],
            ["sudo", "nvidia-smi", "-lgc", f"{sm},{sm}"],
            ["sudo", "nvidia-smi", "-lmc", f"{mem},{mem}"]]
    out = []
    for c in cmds:
        r = subprocess.run(c, capture_output=True, text=True)
        out.append(dict(cmd=" ".join(c), rc=r.returncode, out=(r.stdout+r.stderr).strip()))
    return out


def warm(sec=3.0):
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    t = time.perf_counter()
    while time.perf_counter() - t < sec:
        for _ in range(20):
            a = torch.mm(a, a) * 1e-4 + 0.1
    torch.cuda.synchronize()
    return clock_state()


class NvmlEnergySampler:
    def __init__(self, period_s=0.02):
        self.N, self.h = _nvml()
        self.period = period_s
        self.samples = []
        self._stop = threading.Event()
        self._poll_error = None

    def _poll(self):
        while not self._stop.is_set():
            try:
                self.samples.append(self.N.nvmlDeviceGetPowerUsage(self.h) / 1000.0)
            except Exception as error:
                self._poll_error = error
                self._stop.set()
                return
            time.sleep(self.period)

    def __enter__(self):
        torch.cuda.synchronize()
        try:
            self.e0 = self.N.nvmlDeviceGetTotalEnergyConsumption(self.h)  # mJ
        except Exception:
            self.e0 = None
        self.t0 = time.perf_counter()
        self._poll_error = None
        self._th = threading.Thread(target=self._poll, daemon=True); self._th.start()
        return self

    def __exit__(self, *x):
        torch.cuda.synchronize()
        self.t1 = time.perf_counter()
        try:
            self.e1 = self.N.nvmlDeviceGetTotalEnergyConsumption(self.h)
        except Exception:
            self.e1 = None
        self._stop.set(); self._th.join(timeout=1.0)
        if self._th.is_alive():
            raise RuntimeError("energy polling thread did not stop")
        if self._poll_error is not None:
            raise RuntimeError("NVML power polling failed") from self._poll_error

    def result(self):
        dt_s = self.t1 - self.t0
        counter_J = ((self.e1 - self.e0) / 1000.0) if (self.e0 is not None and self.e1 is not None) else None
        mean_w = float(np.mean(self.samples)) if self.samples else None
        # prefer the energy-counter mean power if available (integrated), else sampled
        counter_mean_w = (counter_J / dt_s) if (counter_J and dt_s > 0) else None
        return dict(window_s=dt_s, energy_counter_J=counter_J,
                    mean_power_w=counter_mean_w if counter_mean_w else mean_w,
                    sampled_mean_power_w=mean_w, n_power_samples=len(self.samples),
                    alpha=((counter_mean_w or mean_w) / TDP_WATTS) if (counter_mean_w or mean_w) else None)


class TimedTransformer:
    def __init__(self, module):
        self.module = module; self.orig = module.forward; self.times = []
    def __enter__(self):
        def wrapped(*a, **k):
            s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
            s.record(); out = self.orig(*a, **k); e.record(); torch.cuda.synchronize()
            self.times.append(s.elapsed_time(e) / 1000.0)
            return out
        self.module.forward = wrapped; return self
    def __exit__(self, *x): self.module.forward = self.orig
    def reset(self): self.times = []
    def total(self): return float(np.sum(self.times))


class OpCounter:
    def __init__(self): self.c = collections.Counter()
    def __enter__(self):
        from torch.utils._python_dispatch import TorchDispatchMode
        outer = self
        class _M(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                outer.c[str(func)] += 1
                return func(*args, **(kwargs or {}))
        self._m = _M(); self._m.__enter__(); return self
    def __exit__(self, *x): self._m.__exit__(*x)


def conditions_block():
    import diffusers, transformers
    import tensorrt as trt
    out = dict(
        utc=utcstamp(),
        torch=torch.__version__, cuda=torch.version.cuda, tensorrt=trt.__version__,
        diffusers=diffusers.__version__, transformers=transformers.__version__,
        device=torch.cuda.get_device_name(0),
        capability=list(torch.cuda.get_device_capability(0)),
        total_mem_gb=round(torch.cuda.get_device_properties(0).total_memory/1e9, 2),
        clock=clock_state(), tdp_w=TDP_WATTS,
        clock_policy="locked boost sm=1710 MHz via nvidia-smi -lgc (sudo); verified under-load",
        energy_source="NVML nvmlDeviceGetTotalEnergyConsumption (mJ counter) + sampled power",
        specs=dict(theta_fp16=THETA_FP16, theta_int8=THETA_INT8, beta_peak=BETA_PEAK,
                   int8_theta_ratio=INT8_THETA_RATIO, mem_gb=MEM_GB),
        bands=dict(eps_fp16=EPS_FP16, eps_int8=EPS_INT8, beta_frac=BETA_FRAC,
                   t0_eager=T0_BAND, alpha=ALPHA_BAND))
    return out
