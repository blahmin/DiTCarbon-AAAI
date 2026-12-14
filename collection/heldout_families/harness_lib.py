"""Core measurement library for the L40S held-out family validation harness.

Conventions:
  - NVML energy counter + sampled power dual read, clock lock via nvidia-smi
    -lgc verified under load, warm() before timing, conditions block per run.
  - NVML handle resolved by UUID rather than index.
  - Per-cell measurement files written immediately (crash-safe).
"""
from __future__ import annotations

import datetime as dt
import json
import os
import platform
import re
import socket
import subprocess
import threading
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent


# Rated boost SM clock from the GPU datasheet; memory clock is queried live.
DEVICE_CLOCKS = {
    "L40S-48GB-PCIe": {"sm_mhz": 2520},   # L40S datasheet boost (362.05 TFLOP/s basis)
}
# Regex patterns matching nvidia-smi device names per device key.
DEVICE_NAME_PATTERNS = {
    "L40S-48GB-PCIe": re.compile(r"L40S", re.I),
}


def utcstamp() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def nvml():
    import pynvml
    return pynvml


def torch_mod():
    import torch
    return torch


class NvmlDevice:
    """NVML handle for the active CUDA GPU, resolved by UUID rather than index.

    Matches torch.cuda.get_device_properties(0).uuid against physical NVML
    devices (pynvml ignores CUDA_VISIBLE_DEVICES), falling back to index 0
    with verified=False if a CUDA UUID is unavailable.
    """

    def __init__(self):
        N = nvml()
        N.nvmlInit()
        self.N = N
        self.resolution = "index_fallback"
        self.torch_uuid = None
        try:
            t = torch_mod()
            self.torch_uuid = self._norm(str(t.cuda.get_device_properties(0).uuid))
        except Exception:
            self.torch_uuid = None
        self.handle = None
        if self.torch_uuid:
            for j in range(N.nvmlDeviceGetCount()):
                h = N.nvmlDeviceGetHandleByIndex(j)
                if self._norm(self._uuid(h)) == self.torch_uuid:
                    self.handle = h
                    self.resolution = "uuid"
                    break
        if self.handle is None:
            self.handle = N.nvmlDeviceGetHandleByIndex(0)
        self.metered_uuid = self._norm(self._uuid(self.handle))
        self.verified = (self.resolution == "uuid"
                         and self.metered_uuid == self.torch_uuid)

    @staticmethod
    def _norm(u: str) -> str:
        return u.replace("GPU-", "").strip().lower()

    def _uuid(self, h) -> str:
        u = self.N.nvmlDeviceGetUUID(h)
        return u.decode() if isinstance(u, bytes) else u

    def name(self) -> str:
        n = self.N.nvmlDeviceGetName(self.handle)
        return n.decode() if isinstance(n, bytes) else n

    def power_w(self) -> float:
        return self.N.nvmlDeviceGetPowerUsage(self.handle) / 1000.0

    def energy_mj(self):
        try:
            return self.N.nvmlDeviceGetTotalEnergyConsumption(self.handle)
        except Exception:
            return None

    def clocks(self) -> dict:
        N, h = self.N, self.handle
        out = {}
        try:
            out["sm_mhz"] = N.nvmlDeviceGetClockInfo(h, N.NVML_CLOCK_SM)
            out["mem_mhz"] = N.nvmlDeviceGetClockInfo(h, N.NVML_CLOCK_MEM)
        except Exception as e:
            out["error"] = str(e)
        return out

    def telemetry(self) -> dict:
        """One raw NVML telemetry observation from the UUID-resolved GPU."""
        N, h = self.N, self.handle
        out = {"power_w": self.power_w(), **self.clocks()}
        optional = (
            ("temperature_c", lambda: N.nvmlDeviceGetTemperature(
                h, N.NVML_TEMPERATURE_GPU)),
            ("fan_pct", lambda: N.nvmlDeviceGetFanSpeed(h)),
            ("util_gpu_pct", lambda: N.nvmlDeviceGetUtilizationRates(h).gpu),
            ("util_memory_pct", lambda: N.nvmlDeviceGetUtilizationRates(h).memory),
            ("memory_used_bytes", lambda: N.nvmlDeviceGetMemoryInfo(h).used),
            ("throttle_reasons_mask", lambda: int(
                N.nvmlDeviceGetCurrentClocksThrottleReasons(h))),
        )
        for key, getter in optional:
            try:
                out[key] = getter()
            except Exception:
                out[key] = None
        return out

    def report(self) -> dict:
        return {"resolution": self.resolution, "metered_uuid": self.metered_uuid,
                "torch_uuid": self.torch_uuid, "verified": self.verified,
                "name": self.name()}


def _trapezoid(ts, ws) -> float:
    e = 0.0
    for i in range(1, len(ts)):
        e += 0.5 * (ws[i] + ws[i - 1]) * (ts[i] - ts[i - 1])
    return e


class EnergyWindow:
    """NVML-bracketed measurement window over a GPU execution region.

    Uses torch.cuda.synchronize() at entry and exit, recording the NVML
    millijoule total-energy counter delta (primary) alongside a 50 Hz
    background telemetry thread (power trapezoid and under-load SM clock).
    Call mark(label) for synchronized stage boundaries within a single window.
    Keep terminal and file I/O outside the window.
    """

    def __init__(self, dev: NvmlDevice, period_s: float = 0.02):
        self.dev = dev
        self.period = period_s
        self.samples = []          # raw 50 Hz telemetry dictionaries
        self.poll_errors = []
        self.marks = []            # (label, t, energy_mj)
        self._stop = threading.Event()
        self._th = None

    def _poll(self):
        while not self._stop.is_set():
            try:
                t = time.perf_counter()
                self.samples.append({"t": t, **self.dev.telemetry()})
            except Exception as exc:
                self.poll_errors.append(f"{type(exc).__name__}: {exc}")
            self._stop.wait(self.period)

    def __enter__(self):
        torch_mod().cuda.synchronize()
        self.e0 = self.dev.energy_mj()
        self.t0 = time.perf_counter()
        self._th = threading.Thread(target=self._poll, daemon=True)
        self._th.start()
        return self

    def mark(self, label: str):
        """Synced stage boundary inside the window (one sync + one counter
        read — negligible next to a stage that runs >= hundreds of ms)."""
        torch_mod().cuda.synchronize()
        self.marks.append((label, time.perf_counter(), self.dev.energy_mj()))

    def __exit__(self, *exc):
        torch_mod().cuda.synchronize()
        self.t1 = time.perf_counter()
        self.e1 = self.dev.energy_mj()
        self._stop.set()
        if self._th:
            self._th.join(timeout=1.0)

    def _segment(self, ta, tb, ea, eb) -> dict:
        dur = tb - ta
        counter_j = ((eb - ea) / 1000.0) if (ea is not None and eb is not None) else None
        seg = [s for s in self.samples if ta <= s["t"] <= tb]
        ts = [s["t"] for s in seg]
        ps = [s["power_w"] for s in seg]
        cs = [s["sm_mhz"] for s in seg if s.get("sm_mhz") is not None]
        mem_cs = [s["mem_mhz"] for s in seg if s.get("mem_mhz") is not None]
        temps = [s["temperature_c"] for s in seg if s.get("temperature_c") is not None]
        fans = [s["fan_pct"] for s in seg if s.get("fan_pct") is not None]
        utils = [s["util_gpu_pct"] for s in seg if s.get("util_gpu_pct") is not None]
        mem_utils = [s["util_memory_pct"] for s in seg if s.get("util_memory_pct") is not None]
        mem_used = [s["memory_used_bytes"] for s in seg if s.get("memory_used_bytes") is not None]
        trap_j = _trapezoid(ts, ps) if len(ts) >= 2 else None
        mean_w = (counter_j / dur) if (counter_j and dur > 0) else (
            sum(ps) / len(ps) if ps else None)
        return {
            "window_s": dur,
            "energy_counter_J": counter_j,
            "energy_trapezoid_J": trap_j,
            "mean_power_w": mean_w,
            "sampled_mean_power_w": (sum(ps) / len(ps)) if ps else None,
            "n_power_samples": len(ps),
            "power_sampling_period_target_s": self.period,
            "poll_error_count": len(self.poll_errors),
            "poll_errors": self.poll_errors[:10],
            "sm_mhz_mean": (sum(cs) / len(cs)) if cs else None,
            "sm_mhz_min": min(cs) if cs else None,
            "sm_mhz_max": max(cs) if cs else None,
            "mem_mhz_mean": (sum(mem_cs) / len(mem_cs)) if mem_cs else None,
            "mem_mhz_min": min(mem_cs) if mem_cs else None,
            "mem_mhz_max": max(mem_cs) if mem_cs else None,
            "temperature_c_min": min(temps) if temps else None,
            "temperature_c_max": max(temps) if temps else None,
            "fan_pct_mean": (sum(fans) / len(fans)) if fans else None,
            "util_gpu_pct_mean": (sum(utils) / len(utils)) if utils else None,
            "util_gpu_pct_max": max(utils) if utils else None,
            "util_memory_pct_mean": (sum(mem_utils) / len(mem_utils)) if mem_utils else None,
            "memory_used_bytes_max": max(mem_used) if mem_used else None,
            "telemetry_samples": [
                {**{k: v for k, v in s.items() if k != "t"},
                 "t_rel_window_s": s["t"] - ta,
                 "t_rel_generation_s": s["t"] - self.t0}
                for s in seg
            ],
        }

    def result(self) -> dict:
        return self._segment(self.t0, self.t1, self.e0, self.e1)

    def segments(self) -> dict:
        """Split the window at the mark() boundaries.
        Returns {label: segment} where each mark closes the segment that started
        at the previous boundary; the final segment label is '_tail'."""
        out = {}
        prev_t, prev_e = self.t0, self.e0
        for (label, t, e) in self.marks:
            out[label] = self._segment(prev_t, t, prev_e, e)
            prev_t, prev_e = t, e
        out["_tail"] = self._segment(prev_t, self.t1, prev_e, self.e1)
        return out


def _sh(cmd: list[str]) -> dict:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        return {"cmd": " ".join(cmd), "rc": r.returncode,
                "out": (r.stdout + r.stderr).strip()[:4000]}
    except Exception as e:
        return {"cmd": " ".join(cmd), "rc": -1, "out": f"{type(e).__name__}: {e}"}


def lgc_applied(lock_log: list[dict]) -> bool:
    """Return True if nvidia-smi -lgc succeeded (rc == 0); unprivileged containers lack clock-control permissions."""
    return any(e.get("rc") == 0 and "-lgc" in (e.get("cmd") or "")
               for e in (lock_log or []))


def lock_clocks(device_key: str) -> list[dict]:
    """Attempt to enable persistence mode and lock SM and memory clocks via nvidia-smi.

    Callers should check lgc_applied(log) and inspect per-window sm_mhz_mean to
    verify sustained clocks under load.
    """
    sm = DEVICE_CLOCKS[device_key]["sm_mhz"]
    sudo = ["sudo"] if (hasattr(os, "geteuid") and os.geteuid() != 0) else []
    out = [_sh(sudo + ["nvidia-smi", "-pm", "1"]),
           _sh(sudo + ["nvidia-smi", "-lgc", f"{sm},{sm}"])]
    # max supported mem clock (parse `nvidia-smi -q -d SUPPORTED_CLOCKS`)
    q = _sh(["nvidia-smi", "-q", "-d", "SUPPORTED_CLOCKS"])
    mem = None
    m = re.findall(r"Memory\s*:\s*(\d+)\s*MHz", q["out"])
    if m:
        mem = max(int(x) for x in m)
        out.append(_sh(sudo + ["nvidia-smi", "-lmc", f"{mem},{mem}"]))
    else:
        out.append({"cmd": "nvidia-smi -lmc (skipped)", "rc": 0,
                    "out": "no SUPPORTED_CLOCKS parse; mem clock left default"})
    return out


def power_cap_info() -> dict:
    """Query current, enforced, default, and maximum GPU power limits via nvidia-smi."""
    q = _sh(["nvidia-smi", "-q", "-d", "POWER"])
    def grab(pat):
        m = re.search(pat + r"\s*:\s*([\d.]+)\s*W", q["out"])
        return float(m.group(1)) if m else None
    return {"raw": q["out"][:2500],
            "power_limit_w": grab(r"(?:Current Power Limit|Power Limit)"),
            "enforced_limit_w": grab(r"Enforced Power Limit"),
            "default_limit_w": grab(r"(?:Default Power Limit|Requested Power Limit)"),
            "max_limit_w": grab(r"Max Power Limit")}


def warm(seconds: float = 3.0, dev: NvmlDevice | None = None) -> dict:
    """Run a brief FP16 matmul warmup to bring the GPU to steady-state clocks."""
    t = torch_mod()
    a = t.randn(4096, 4096, device="cuda", dtype=t.float16)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        for _ in range(20):
            a = t.mm(a, a) * 1e-4 + 0.1
    t.cuda.synchronize()
    return dev.clocks() if dev else {}


def conditions_block(dev: NvmlDevice, device_key: str, extra: dict | None = None) -> dict:
    """Capture GPU, software, clock, and power-limit metadata for a run."""
    t = torch_mod()
    out = {
        "utc": utcstamp(),
        "host": socket.gethostname(),
        "python": platform.python_version(),
        "device_key": device_key,
        "nvml": dev.report(),
        "power_cap": power_cap_info(),
        "clock_at_capture": dev.clocks(),
        "telemetry_at_capture": dev.telemetry(),
        # Default policy string; callers override via extra once clock-lock status is known.
        "clock_policy": (f"clock-lock target sm={DEVICE_CLOCKS[device_key]['sm_mhz']} MHz "
                         f"(rated boost); see clock_lock_applied / clock_lock_log and "
                         f"per-window sm_mhz_mean/min/max in each energy segment."),
        "energy_source": ("NVML nvmlDeviceGetTotalEnergyConsumption (mJ counter, "
                          "primary) + 50 Hz sampled power trapezoid (secondary); "
                          "handle resolved by UUID"),
    }
    try:
        out["torch"] = t.__version__
        out["cuda"] = t.version.cuda
        out["device_name"] = t.cuda.get_device_name(0)
        out["capability"] = list(t.cuda.get_device_capability(0))
        out["total_mem_gb"] = round(t.cuda.get_device_properties(0).total_memory / 1e9, 2)
    except Exception as e:
        out["torch_env_error"] = f"{type(e).__name__}: {e}"
    try:
        N = nvml()
        drv = N.nvmlSystemGetDriverVersion()
        out["driver"] = drv.decode() if isinstance(drv, bytes) else drv
    except Exception:
        pass
    for mod in ("diffusers", "transformers", "tensorrt", "peft", "safetensors"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = "n/a"
    if extra:
        out.update(extra)
    return out


def verify_device(dev: NvmlDevice, device_key: str, force: bool = False) -> None:
    pat = DEVICE_NAME_PATTERNS[device_key]
    name = dev.name()
    if not pat.search(name):
        msg = (f"GPU is '{name}' but the runplan device is {device_key}. "
               f"Refusing to run the wrong device's cells.")
        if force:
            print(f"[WARN] {msg} (--force-device given, continuing)")
        else:
            raise RuntimeError(msg)
