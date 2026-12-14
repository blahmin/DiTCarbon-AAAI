from __future__ import annotations

import datetime as dt
import json
import os
import re
import subprocess
import threading
import time
import traceback
from pathlib import Path


# Rated boost SM clocks from GPU datasheets; memory clock is queried live.
DEVICE_CLOCKS = {
    "A100-80GB-PCIe": {"sm_mhz": 1410},
    "H100-80GB-SXM": {"sm_mhz": 1980},
    "L40S-48GB-PCIe": {"sm_mhz": 2520},   # L40S datasheet boost (362.05 TFLOP/s basis)
}
# Regex patterns matching nvidia-smi device names per run-plan device key.
DEVICE_NAME_PATTERNS = {
    "A100-80GB-PCIe": re.compile(r"A100.*80GB", re.I),
    "H100-80GB-SXM": re.compile(r"H100", re.I),
    "L40S-48GB-PCIe": re.compile(r"L40S", re.I),
}


def utcstamp() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def load_runplan(path) -> dict:
    p = Path(path)
    plan = json.loads(p.read_text())
    if "cells" not in plan or "campaign" not in plan:
        raise RuntimeError(f"{p} is not a runplan (missing cells/campaign)")
    return plan


def source_plan_provenance(plan: dict) -> dict:
    """Copy the source digest using the archived conditions field name."""
    digest = plan.get("source_prereg_sha256")
    return {"runplan_source_prereg_sha256": digest} if digest is not None else {}


def nvml():
    import pynvml
    return pynvml


def torch_mod():
    import torch
    return torch


class NvmlDevice:
    def __init__(self):
        N = nvml()
        N.nvmlInit()
        self.N = N
        self.resolution = "uuid"
        t = torch_mod()
        self.torch_uuid = self._norm(str(t.cuda.get_device_properties(0).uuid))
        self.handle = None
        for j in range(N.nvmlDeviceGetCount()):
            h = N.nvmlDeviceGetHandleByIndex(j)
            if self._norm(self._uuid(h)) == self.torch_uuid:
                self.handle = h
                break
        if self.handle is None:
            raise RuntimeError("CUDA device UUID has no matching NVML device")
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
        except self.N.NVMLError:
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
    return any(e.get("rc") == 0 and "-lgc" in (e.get("cmd") or "")
               for e in (lock_log or []))


def lock_clocks(device_key: str) -> list[dict]:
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
    t = torch_mod()
    a = t.randn(4096, 4096, device="cuda", dtype=t.float16)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        for _ in range(20):
            a = t.mm(a, a) * 1e-4 + 0.1
    t.cuda.synchronize()
    return dev.clocks() if dev else {}


def conditions_block(dev: NvmlDevice, device_key: str, extra: dict | None = None) -> dict:
    t = torch_mod()
    out = {
        "utc": utcstamp(),
        "device_key": device_key,
        "nvml": dev.report(),
        "power_cap": power_cap_info(),
        "clock_at_capture": dev.clocks(),
        "telemetry_at_capture": dev.telemetry(),
        # Default policy string; run_e2e/run_quant overwrite via extra after lock_clocks().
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
    except Exception as error:
        raise RuntimeError("collection operation failed") from error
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


class ResultsStore:
    def __init__(self, root: Path, campaign: str):
        self.dir = Path(root) / campaign
        self.dir.mkdir(parents=True, exist_ok=True)

    def path(self, cell_id: str) -> Path:
        return self.dir / f"{cell_id}.json"

    def completed(self) -> set[str]:
        return {p.stem for p in self.dir.glob("*.json")
                if not p.name.startswith("_")}

    def failed_ids(self) -> set[str]:
        out = set()
        for p in self.dir.glob("*.json"):
            if p.name.startswith("_"):
                continue
            try:
                if json.loads(p.read_text()).get("status") != "ok":
                    out.add(p.stem)
            except Exception:
                out.add(p.stem)
        return out

    def write(self, cell_id: str, payload: dict) -> Path:
        p = self.path(cell_id)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=1, default=str))
        os.replace(tmp, p)     # atomic on POSIX and Windows
        return p


def could_not_run(cell: dict, stage: str, exc: BaseException,
                  conditions_ref: str, extra: dict | None = None) -> dict:
    out = {
        "cell_id": cell.get("cell_id") or cell.get("config_id"),
        "status": "could_not_run",
        "failed_stage": stage,
        "reason": f"{type(exc).__name__}: {exc}",
        "traceback": traceback.format_exc()[-4000:],
        "cell_config": cell,
        "conditions_ref": conditions_ref,
        "utc": utcstamp(),
    }
    if extra:
        out.update(extra)
    return out


class ProgressBoard:
    def __init__(self, cells: list[dict], done_ids: set[str]):
        self.t_start = time.perf_counter()
        self.weights = {self._cid(c): self.weight(c) for c in cells}
        self.models = {self._cid(c): self._model(c) for c in cells}
        self.pending = [self._cid(c) for c in cells if self._cid(c) not in done_ids]
        self.n_total = len(cells)
        self.n_done_prior = len(cells) - len(self.pending)
        self.cell_times: dict[str, float] = {}
        self.sample_times: list[float] = []      # current cell
        self.i_current = 0
        self.current_id = None
        self._t_cell0 = None

    @staticmethod
    def _cid(c):
        return c.get("cell_id") or c.get("config_id")

    @staticmethod
    def _model(c):
        return c.get("model", "?")

    @staticmethod
    def weight(c) -> float:
        h = c.get("height") or 512
        w = c.get("width") or 512
        f = c.get("frames") or 1
        s = c.get("steps") or 25
        n = c.get("samples_planned") or 1
        l = c.get("l")
        if l:                       # quant cells: tokens x steps
            return float(l * s * (c.get("g") or 1))
        return float(h * w * f * s * n)

    # Call progress logging outside any EnergyWindow.
    def cell_start(self, cell: dict, idx_pending: int):
        self.current_id = self._cid(cell)
        self.i_current = idx_pending
        self.sample_times = []
        self._t_cell0 = time.perf_counter()
        print(f"\n[{utcstamp()}] == CELL {self.n_done_prior + idx_pending + 1}"
              f"/{self.n_total}: {self.current_id}", flush=True)
        print(f"    {self._queue_line()}", flush=True)

    def sample_done(self, i_sample: int, n_samples: int):
        t = time.perf_counter()
        prev = self._t_cell0 + sum(self.sample_times)
        self.sample_times.append(t - prev)
        rem = (n_samples - i_sample - 1)
        mean = sum(self.sample_times) / len(self.sample_times)
        print(f"    sample {i_sample + 1}/{n_samples} done in "
              f"{self.sample_times[-1]:.1f}s | cell ETA {rem * mean:.0f}s",
              flush=True)

    def cell_done(self, status: str):
        dt_s = time.perf_counter() - self._t_cell0
        self.cell_times[self.current_id] = dt_s
        print(f"    CELL {self.current_id}: {status} in {dt_s:.1f}s | "
              f"{self._queue_line()}", flush=True)

    def _queue_line(self) -> str:
        remaining = self.pending[self.i_current + 1:] if self.current_id else self.pending
        if not self.cell_times:
            return (f"queue: {len(remaining)} cells after this; no timing "
                    f"data yet (ETA after first cell)")
        # per-model seconds-per-weight where known, global otherwise
        per_model: dict[str, list[float]] = {}
        for cid, secs in self.cell_times.items():
            per_model.setdefault(self.models[cid], []).append(
                secs / max(self.weights[cid], 1.0))
        g_all = [secs / max(self.weights[cid], 1.0)
                 for cid, secs in self.cell_times.items()]
        g_rate = sum(g_all) / len(g_all)
        eta = 0.0
        n_model_cal = 0
        for cid in remaining:
            rates = per_model.get(self.models[cid])
            if rates:
                eta += self.weights[cid] * (sum(rates) / len(rates))
                n_model_cal += 1
            else:
                eta += self.weights[cid] * g_rate
        return (f"queue ETA ~{eta/60:.0f} min for {len(remaining)} remaining "
                f"cells ({n_model_cal} model-calibrated, rest global-rate; "
                f"rough config-weight estimate)")
