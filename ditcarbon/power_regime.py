"""GPU busy-power range selection for DiTCarbon.

Implements the hardware-specification power-regime rule in Section 3.3.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .config import load_json


class PowerRegimeError(KeyError):
    pass


@dataclass(frozen=True)
class PowerRegimeAssignment:
    power_regime: str
    density_tflops_per_watt: float | None
    busy_power_range: tuple[float, float] | None
    gap_power_range: tuple[float, float]


def _default_ranges() -> Mapping[str, Any]:
    path = Path(__file__).resolve().parents[1] / "configs" / "ranges.json"
    return load_json(path)["power"]


def assign_power_regime(
    specification: Mapping[str, Any],
    ranges: Mapping[str, Any] | None = None,
) -> PowerRegimeAssignment:
    ranges = ranges or _default_ranges()
    gap = tuple(float(value) for value in ranges["gap"])
    scope = specification.get("rated_power_scope", "board")
    if scope != "board":
        return PowerRegimeAssignment("soc", None, None, gap)

    raw_throughput = specification.get(
        "tensor_throughput_fp16_fp32acc_flops_per_s",
        specification.get("dense_tensor_tflops_fp32acc"),
    )
    if raw_throughput is None or float(raw_throughput) <= 0:
        raise PowerRegimeError(
            "tensor throughput with FP32 accumulation must be positive"
        )
    throughput_tflops = float(raw_throughput)
    if throughput_tflops > 1e6:
        throughput_tflops /= 1e12

    raw_power = specification.get("board_power_w", specification.get("tdp_watts"))
    raw_rt_cores = specification.get("rt_core_count", specification.get("rt_cores"))
    missing = [
        name
        for name, value in (
            ("board_power_w", raw_power),
            ("rt_core_count", raw_rt_cores),
            ("memory_type", specification.get("memory_type")),
        )
        if value is None
    ]
    if missing:
        raise PowerRegimeError(f"missing specification fields: {missing}")
    rated_power = float(raw_power)
    if rated_power <= 0:
        raise PowerRegimeError("board_power_w must be positive")

    density = throughput_tflops / rated_power
    if int(raw_rt_cores) == 0 or density >= float(ranges["density_upper"]):
        regime = "near-tdp"
        band = ranges["near_tdp"]
    elif density <= float(ranges["density_lower"]):
        regime = "sub-tdp"
        band = ranges["sub_tdp"]
    else:
        regime = "combined-range"
        band = ranges["combined"]
    return PowerRegimeAssignment(
        regime,
        density,
        tuple(float(value) for value in band),
        gap,
    )
