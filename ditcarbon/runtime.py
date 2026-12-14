"""Operator- and stage-level runtime prediction for DiTCarbon.
Implements Section 3.2 and Equation (3) of the main paper.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

from .workload import (
    VAE_FULL_PARAMETERS,
    expand_operators,
    flop_breakdown,
)


@dataclass(frozen=True)
class TimeComponents:
    compute: float = 0.0
    memory: float = 0.0
    gap: float = 0.0

    @property
    def total(self) -> float:
        return self.compute + self.memory + self.gap

    def scaled(self, factor: float) -> "TimeComponents":
        return TimeComponents(
            self.compute * factor,
            self.memory * factor,
            self.gap * factor,
        )


def _add(left: TimeComponents, right: TimeComponents) -> TimeComponents:
    return TimeComponents(
        left.compute + right.compute,
        left.memory + right.memory,
        left.gap + right.gap,
    )


def wave_fill(m: float, n: float, sm_count: int, ranges: Mapping[str, Any]) -> float:
    tile = int(ranges["wave_tile"])
    reference = int(ranges["reference_sm_count"])

    def exact(count: int) -> float:
        waves = math.ceil(m / tile) * math.ceil(n / tile)
        return waves / (count * math.ceil(waves / count))

    if sm_count == reference:
        return 1.0
    return min(1.0, exact(sm_count) / exact(reference))


def _operator_components(
    operator: Mapping[str, Any],
    *,
    hardware: Mapping[str, Any],
    workload: Mapping[str, Any],
    ranges: Mapping[str, Any],
    efficiency: float,
    bandwidth_fraction: float,
    launch_seconds: float,
    fast: bool,
    variant: str,
) -> TimeComponents:
    flops = float(operator["F"])
    traffic = float(operator["Q"])
    peak = float(hardware[f"tensor_throughput_{workload['dtype']}_fp32acc_flops_per_s"])
    bandwidth = float(hardware["memory_bandwidth_bytes_per_s"])
    effective_efficiency = efficiency
    fill = 1.0
    name = str(operator["name"])
    if flops > 0 and operator.get("M") is not None:
        if variant != "no_wave_fill":
            fill = wave_fill(
                float(operator["M"]),
                float(operator["N"]),
                int(hardware["sm_count"]),
                ranges,
            )
    elif flops > 0 and name.endswith("_fused"):
        if int(hardware["sm_count"]) == 132:
            effective_efficiency = float(ranges["attention"]["sm90"][1 if fast else 0])
        elif int(hardware["sm_count"]) == 108 and int(workload["head_dim"]) < int(
            ranges["attention"]["head_dimension_threshold"]
        ):
            effective_efficiency = float(
                ranges["attention"]["sm80_low_head_dimension"][1 if fast else 0]
            )
    if flops > 0 and name in set(ranges["convolution_operators"]):
        effective_efficiency = float(ranges["convolution_efficiency"][1 if fast else 0])
        fill = 1.0

    compute = flops / (effective_efficiency * peak * fill) if flops > 0 else 0.0
    memory = traffic / (bandwidth_fraction * bandwidth)
    gap = float(operator.get("launches", 1)) * launch_seconds
    if variant == "compute_only":
        return TimeComponents(compute, 0.0, gap)
    if compute >= memory:
        return TimeComponents(compute, 0.0, gap)
    return TimeComponents(0.0, memory, gap)


def _denoiser_corner(
    workload: Mapping[str, Any],
    hardware: Mapping[str, Any],
    ranges: Mapping[str, Any],
    *,
    fast: bool,
    variant: str,
) -> TimeComponents:
    band = ranges["denoiser"]
    efficiency = float(band["efficiency"][1 if fast else 0])
    bandwidth_fraction = float(band["bandwidth_fraction"][1 if fast else 0])
    launch_band = ranges["launch_seconds"]["eager"]
    launch_seconds = (
        0.0 if variant == "no_launch" else float(launch_band[0 if fast else 1])
    )
    total = TimeComponents()
    for operator in expand_operators(workload):
        component = _operator_components(
            operator,
            hardware=hardware,
            workload=workload,
            ranges=ranges,
            efficiency=efficiency,
            bandwidth_fraction=bandwidth_fraction,
            launch_seconds=launch_seconds,
            fast=fast,
            variant=variant,
        ).scaled(int(operator["count"]))
        total = _add(total, component)
    return total


def _one_shot(
    flops: float,
    traffic: float,
    kernels: int,
    *,
    band: Mapping[str, Any],
    hardware: Mapping[str, Any],
    workload: Mapping[str, Any],
    launch_band: list[float],
    fast: bool,
    variant: str,
) -> TimeComponents:
    if flops <= 0 and traffic <= 0:
        return TimeComponents()
    peak = float(hardware[f"tensor_throughput_{workload['dtype']}_fp32acc_flops_per_s"])
    efficiency = float(band["efficiency"][1 if fast else 0])
    bandwidth_fraction = float(band["bandwidth_fraction"][1 if fast else 0])
    launch = 0.0 if variant == "no_launch" else float(launch_band[0 if fast else 1])
    compute = flops / (efficiency * peak) if flops > 0 else 0.0
    gap = kernels * launch
    if variant == "compute_only":
        return TimeComponents(compute, 0.0, gap)
    memory = traffic / (
        bandwidth_fraction * float(hardware["memory_bandwidth_bytes_per_s"])
    )
    if compute >= memory:
        return TimeComponents(compute, 0.0, gap)
    return TimeComponents(0.0, memory, gap)


def predict_runtime(
    workload: Mapping[str, Any],
    hardware: Mapping[str, Any],
    ranges: Mapping[str, Any],
    *,
    variant: str = "full",
    stage_record: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    runtime_ranges = ranges["runtime"]
    flops = flop_breakdown(workload, stage_record)
    width = 2 if workload["dtype"] in {"fp16", "bf16"} else 4
    latent_pixels = (
        (int(workload["height"]) // 8)
        * (int(workload["width"]) // 8)
        * 3
        * int(workload["frames"])
    )
    text_traffic = width * float(workload["text_encoder_parameters"])
    vae_traffic = width * (VAE_FULL_PARAMETERS + latent_pixels)
    launch_band = runtime_ranges["launch_seconds"]["eager"]

    den_fast = _denoiser_corner(
        workload, hardware, runtime_ranges, fast=True, variant=variant
    )
    den_slow = _denoiser_corner(
        workload, hardware, runtime_ranges, fast=False, variant=variant
    )
    text_fast = _one_shot(
        flops["text_encoder"],
        text_traffic,
        220,
        band=runtime_ranges["text_encoder"],
        hardware=hardware,
        workload=workload,
        launch_band=launch_band,
        fast=True,
        variant=variant,
    )
    text_slow = _one_shot(
        flops["text_encoder"],
        text_traffic,
        220,
        band=runtime_ranges["text_encoder"],
        hardware=hardware,
        workload=workload,
        launch_band=launch_band,
        fast=False,
        variant=variant,
    )
    vae_fast = _one_shot(
        flops["vae"] / int(workload["batch_size"]),
        vae_traffic,
        60,
        band=runtime_ranges["vae"],
        hardware=hardware,
        workload=workload,
        launch_band=launch_band,
        fast=True,
        variant=variant,
    ).scaled(int(workload["batch_size"]))
    vae_slow = _one_shot(
        flops["vae"] / int(workload["batch_size"]),
        vae_traffic,
        60,
        band=runtime_ranges["vae"],
        hardware=hardware,
        workload=workload,
        launch_band=launch_band,
        fast=False,
        variant=variant,
    ).scaled(int(workload["batch_size"]))

    stages = {}
    for name, fast_value, slow_value in (
        ("text_encoder", text_fast, text_slow),
        ("denoiser", den_fast, den_slow),
        ("vae", vae_fast, vae_slow),
    ):
        lower = fast_value.total
        upper = slow_value.total
        stages[name] = {
            "lower": lower,
            "midpoint": math.sqrt(lower * upper) if lower > 0 else 0.0,
            "upper": upper,
            "fast_components": fast_value,
            "slow_components": slow_value,
        }
    stages["e2e"] = {
        endpoint: sum(
            stages[name][endpoint] for name in ("text_encoder", "denoiser", "vae")
        )
        for endpoint in ("lower", "midpoint", "upper")
    }
    return stages
