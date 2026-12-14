from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

def steady_state_stats(values) -> dict:
    xs = [float(v) for v in values]
    n = len(xs)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "std": float("nan"),
                "cv": float("nan"), "min": float("nan"), "max": float("nan"),
                "median": float("nan")}
    mean = sum(xs) / n
    if n == 1:
        std = 0.0
    else:
        var = sum((x - mean) ** 2 for x in xs) / (n - 1)
        std = math.sqrt(var)
    cv = (std / mean) if mean != 0 else float("inf")
    srt = sorted(xs)
    mid = n // 2
    median = srt[mid] if n % 2 == 1 else 0.5 * (srt[mid - 1] + srt[mid])
    return {"n": n, "mean": mean, "std": std, "cv": cv,
            "min": srt[0], "max": srt[-1], "median": median}


@dataclass
class StepTiming:
    total_ms: float = 0.0
    forward_ms: float = 0.0
    backward_ms: float = 0.0
    optimizer_ms: float = 0.0
    dataload_ms: float = 0.0
    comm_ms: float | None = None             # exposed comm/sync, if measurable
    allgather_ms: float | None = None        # FSDP all-gather, if measurable
    reducescatter_ms: float | None = None    # FSDP reduce-scatter, if measurable
    extra: dict = field(default_factory=dict)

    @property
    def comm_fraction(self) -> float | None:
        if self.comm_ms is None or self.total_ms <= 0:
            return None
        return self.comm_ms / self.total_ms

    def as_row(self) -> dict:
        d = {
            "total_ms": self.total_ms, "forward_ms": self.forward_ms,
            "backward_ms": self.backward_ms, "optimizer_ms": self.optimizer_ms,
            "dataload_ms": self.dataload_ms, "comm_ms": self.comm_ms,
            "allgather_ms": self.allgather_ms, "reducescatter_ms": self.reducescatter_ms,
            "comm_fraction": self.comm_fraction,
        }
        d.update(self.extra)
        return d


class PhaseTimer:
    def __init__(self, use_cuda: bool | None = None):
        self._torch = None
        if use_cuda is None:
            try:
                import torch
                self._torch = torch
                use_cuda = torch.cuda.is_available()
            except Exception:
                use_cuda = False
        elif use_cuda:
            import torch
            self._torch = torch
        self.use_cuda = bool(use_cuda)
        self._events: list[tuple[str, object, object]] = []   # (name, start_evt, end_evt)
        self._cpu: dict[str, float] = {}
        self._cpu_open: dict[str, float] = {}

    class _Region:
        def __init__(self, timer, name):
            self.timer = timer
            self.name = name

        def __enter__(self):
            t = self.timer
            if t.use_cuda:
                start = t._torch.cuda.Event(enable_timing=True)
                end = t._torch.cuda.Event(enable_timing=True)
                start.record()
                t._events.append([self.name, start, end])
            else:
                t._cpu_open[self.name] = time.perf_counter()
            return self

        def __exit__(self, *exc):
            t = self.timer
            if t.use_cuda:
                # last appended event for this name is the open one
                for rec in reversed(t._events):
                    if rec[0] == self.name and rec[2] is not None and not getattr(rec[2], "_recorded", False):
                        rec[2].record()
                        rec[2]._recorded = True
                        break
                else:
                    # fall through: record on the most recent matching
                    for rec in reversed(t._events):
                        if rec[0] == self.name:
                            rec[2].record()
                            break
            else:
                dt = (time.perf_counter() - t._cpu_open.pop(self.name)) * 1000.0
                t._cpu[self.name] = t._cpu.get(self.name, 0.0) + dt
            return False

    def phase(self, name: str):
        return PhaseTimer._Region(self, name)

    def results(self) -> dict:
        if self.use_cuda:
            self._torch.cuda.synchronize()
            out: dict[str, float] = {}
            for name, start, end in self._events:
                ms = start.elapsed_time(end)
                out[name] = out.get(name, 0.0) + ms
            return out
        return dict(self._cpu)
