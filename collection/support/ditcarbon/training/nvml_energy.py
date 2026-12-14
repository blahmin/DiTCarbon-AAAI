from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field


def trapezoid_energy_joules(times_s, powers_w) -> float:
    n = len(times_s)
    if n != len(powers_w):
        raise ValueError(f"times_s ({n}) and powers_w ({len(powers_w)}) length mismatch")
    if n < 2:
        return 0.0
    energy = 0.0
    for i in range(1, n):
        dt = times_s[i] - times_s[i - 1]
        if dt < 0:
            raise ValueError("times_s must be non-decreasing")
        energy += 0.5 * (powers_w[i] + powers_w[i - 1]) * dt
    return energy


@dataclass
class EnergyResult:
    energy_joules: float
    method: str                 # nvml_total_energy_counter | nvml_power_sampling | unavailable
    duration_s: float
    n_samples: int
    per_device_joules: dict = field(default_factory=dict)
    counter_before_mj: dict = field(default_factory=dict)
    counter_after_mj: dict = field(default_factory=dict)
    window_start_unix_s: float | None = None
    window_end_unix_s: float | None = None
    power_samples: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "energy_joules": self.energy_joules,
            "energy_method": self.method,
            "energy_window_s": self.duration_s,
            "energy_n_samples": self.n_samples,
            "energy_per_device_joules": dict(self.per_device_joules),
            "counter_before_mj": dict(self.counter_before_mj),
            "counter_after_mj": dict(self.counter_after_mj),
            "window_start_unix_s": self.window_start_unix_s,
            "window_end_unix_s": self.window_end_unix_s,
            "power_samples": dict(self.power_samples),
        }


class EnergyMeter:
    def __init__(
        self,
        device_indices=(0,),
        sample_hz: int = 100,
        prefer_total_energy: bool = True,
        require: bool = True,
        device_uuids=None,
    ):
        self.device_indices = list(device_indices)
        # device_uuids (parallel to device_indices): when provided, NVML handles
        # are resolved by GPU UUID instead of NVML index. This is required under
        # non-exclusive SLURM where CUDA_VISIBLE_DEVICES remaps cuda:local_rank
        # onto an arbitrary physical GPU, so index lookup would meter the wrong device.
        self.device_uuids = ([str(u) for u in device_uuids] if device_uuids else None)
        if self.device_uuids and len(self.device_uuids) != len(self.device_indices):
            raise ValueError("device_uuids must match device_indices")
        self.sample_interval_s = 1.0 / max(1, sample_hz)
        self.prefer_total_energy = prefer_total_energy
        self.require = require

        self._pynvml = None
        self._handles: dict = {}
        self._metered_busid: dict = {}      # logical index -> resolved PCI busId (verification)
        self._metered_uuid: dict = {}       # logical index -> resolved GPU UUID (verification)
        self._resolution = "index"          # "uuid" | "index"
        self._has_total_energy = False
        self._available = False

        self._method = "unavailable"
        self._start_energy_mj: dict = {}
        self._t0 = 0.0
        self._t1 = 0.0

        # Power-sampling fallback state.
        self._samples: dict = {i: [] for i in self.device_indices}   # i -> [(t, w), ...]
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._poll_error: Exception | None = None

        self._init_nvml()

    def _init_nvml(self) -> None:
        try:
            import pynvml
            pynvml.nvmlInit()
            if self.device_uuids:
                self._resolve_by_uuid(pynvml)
            else:
                for i in self.device_indices:
                    self._handles[i] = pynvml.nvmlDeviceGetHandleByIndex(i)
                    self._metered_busid[i] = self._busid(pynvml, self._handles[i])
                    self._metered_uuid[i] = self._uuid_str(pynvml, self._handles[i])
                self._resolution = "index"
            self._pynvml = pynvml
            self._available = True
        except Exception as error:
            self._available = False
            self._pynvml = None
            self._handles = {}
            if self.require:
                raise RuntimeError(
                    "EnergyMeter could not initialize the required NVML devices. "
                    "A real measured run must not proceed without verified GPU metering."
                ) from error
            return

        if self.prefer_total_energy:
            try:
                for i in self.device_indices:
                    _ = self._pynvml.nvmlDeviceGetTotalEnergyConsumption(self._handles[i])
                self._has_total_energy = True
            except Exception:
                self._has_total_energy = False

    @staticmethod
    def _busid(pynvml, handle) -> str:
        try:
            b = pynvml.nvmlDeviceGetPciInfo(handle).busId
            return (b.decode() if isinstance(b, bytes) else b).lower()
        except Exception:
            return ""

    @staticmethod
    def _uuid_str(pynvml, handle) -> str:
        u = pynvml.nvmlDeviceGetUUID(handle)
        u = u.decode() if isinstance(u, bytes) else u
        return u.replace("GPU-", "").strip().lower()

    def _resolve_by_uuid(self, pynvml) -> None:
        umap = {}
        for j in range(pynvml.nvmlDeviceGetCount()):
            h = pynvml.nvmlDeviceGetHandleByIndex(j)
            umap[self._uuid_str(pynvml, h)] = h
        for k, i in enumerate(self.device_indices):
            want = self.device_uuids[k].replace("GPU-", "").strip().lower()
            if want not in umap:
                raise RuntimeError(f"requested GPU UUID was not found by NVML: {want}")
            self._handles[i] = umap[want]
            self._metered_busid[i] = self._busid(pynvml, self._handles[i])
            self._metered_uuid[i] = self._uuid_str(pynvml, self._handles[i])
        self._resolution = "uuid"

    def metering_report(self) -> dict:
        return {"resolution": self._resolution,
                "metered_busid": dict(self._metered_busid),
                "metered_uuid": dict(self._metered_uuid),
                "device_indices": list(self.device_indices),
                "device_uuids": list(self.device_uuids) if self.device_uuids else None}

    @property
    def available(self) -> bool:
        return self._available

    @property
    def method(self) -> str:
        return self._method

    @property
    def supports_per_step(self) -> bool:
        return self._available and self._has_total_energy

    def read_cumulative_joules(self) -> float | None:
        if not (self._available and self._has_total_energy):
            return None
        total_mj = 0.0
        for i in self.device_indices:
            total_mj += self._pynvml.nvmlDeviceGetTotalEnergyConsumption(self._handles[i])
        return total_mj / 1000.0

    def read_utilization(self) -> dict | None:
        if not self._available:
            return None
        sm, mem, k = 0.0, 0.0, 0
        for i in self.device_indices:
            try:
                u = self._pynvml.nvmlDeviceGetUtilizationRates(self._handles[i])
                sm += u.gpu
                mem += u.memory
                k += 1
            except Exception as error:
                raise RuntimeError("collection operation failed") from error
        if k == 0:
            return None
        return {"sm_util_pct": sm / k, "mem_util_pct": mem / k}

    def start(self) -> None:
        if not self._available:
            self._method = "unavailable"
            return
        self._t0 = time.perf_counter()
        self._start_unix = time.time()
        if self._has_total_energy:
            self._method = "nvml_total_energy_counter"
            self._start_energy_mj = {
                i: self._pynvml.nvmlDeviceGetTotalEnergyConsumption(self._handles[i])
                for i in self.device_indices
            }
        else:
            self._method = "nvml_power_sampling"
            with self._lock:
                for i in self.device_indices:
                    self._samples[i] = []
            self._poll_error = None
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._poll_loop, daemon=True)
            self._thread.start()

    def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            t = time.perf_counter()
            for i in self.device_indices:
                try:
                    p_w = self._pynvml.nvmlDeviceGetPowerUsage(self._handles[i]) / 1000.0
                    with self._lock:
                        self._samples[i].append((t, p_w))
                except Exception as error:
                    self._poll_error = error
                    self._stop_event.set()
                    return
            self._stop_event.wait(self.sample_interval_s)

    def stop(self) -> EnergyResult:
        if not self._available:
            return EnergyResult(0.0, "unavailable", 0.0, 0, {})
        self._t1 = time.perf_counter()
        end_unix = time.time()
        duration = self._t1 - self._t0

        per_device = {}
        counter_after = {}
        n_samples = 0
        if self._method == "nvml_total_energy_counter":
            for i in self.device_indices:
                end_mj = self._pynvml.nvmlDeviceGetTotalEnergyConsumption(self._handles[i])
                counter_after[i] = end_mj
                if end_mj < self._start_energy_mj[i]:
                    raise RuntimeError("NVML energy counter decreased/reset during measurement")
                joules = (end_mj - self._start_energy_mj[i]) / 1000.0
                per_device[i] = joules
            n_samples = 2 * len(self.device_indices)
        else:
            self._stop_event.set()
            if self._thread is not None:
                self._thread.join(timeout=2.0)
                if self._thread.is_alive():
                    raise RuntimeError("energy polling thread did not stop")
                self._thread = None
            if self._poll_error is not None:
                raise RuntimeError("NVML power polling failed") from self._poll_error
            with self._lock:
                for i in self.device_indices:
                    samples = self._samples[i]
                    ts = [s[0] for s in samples]
                    ws = [s[1] for s in samples]
                    per_device[i] = trapezoid_energy_joules(ts, ws)
                    n_samples += len(samples)

        total = sum(per_device.values())
        return EnergyResult(
            energy_joules=total, method=self._method, duration_s=duration,
            n_samples=n_samples, per_device_joules=per_device,
            counter_before_mj=dict(self._start_energy_mj), counter_after_mj=counter_after,
            window_start_unix_s=self._start_unix, window_end_unix_s=end_unix,
            power_samples={i: list(s) for i, s in self._samples.items()} if self._method == "nvml_power_sampling" else {},
        )

    def shutdown(self) -> None:
        if self._pynvml is not None:
            try:
                self._pynvml.nvmlShutdown()
            except Exception as error:
                raise RuntimeError("collection operation failed") from error
