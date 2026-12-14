"""Phase-separated device-energy prediction for DiTCarbon.
Implements Section 3.3 and Equation (5) of the main paper.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

from .power_regime import PowerRegimeAssignment


def predict_device_energy(
    runtime: Mapping[str, Any],
    hardware: Mapping[str, Any],
    assignment: PowerRegimeAssignment,
    *,
    variant: str = "full",
) -> dict[str, Any]:
    if assignment.busy_power_range is None:
        raise ValueError("board-level power is required for this calculation")
    busy_lower, busy_upper = assignment.busy_power_range
    gap_lower, gap_upper = assignment.gap_power_range
    busy_mid = math.sqrt(busy_lower * busy_upper)
    gap_mid = math.sqrt(gap_lower * gap_upper)
    rated_power = float(hardware["board_power_w"])
    stages = {}
    for name in ("text_encoder", "denoiser", "vae"):
        stage = runtime[name]
        fast = stage["fast_components"]
        denominator = fast.total
        if denominator <= 0:
            busy_fraction = 0.0
        else:
            busy_fraction = (fast.compute + fast.memory) / denominator
        if variant == "single_phase_power":
            lower_power = busy_lower
            midpoint_power = busy_mid
            upper_power = busy_upper
        else:
            lower_power = busy_fraction * busy_lower + (1 - busy_fraction) * gap_lower
            midpoint_power = busy_fraction * busy_mid + (1 - busy_fraction) * gap_mid
            upper_power = busy_fraction * busy_upper + (1 - busy_fraction) * gap_upper
        stages[name] = {
            "lower": lower_power * stage["lower"] * rated_power / 3600.0,
            "midpoint": midpoint_power * stage["midpoint"] * rated_power / 3600.0,
            "upper": upper_power * stage["upper"] * rated_power / 3600.0,
            "busy_fraction": busy_fraction,
        }
    stages["e2e"] = {
        endpoint: sum(
            stages[name][endpoint] for name in ("text_encoder", "denoiser", "vae")
        )
        for endpoint in ("lower", "midpoint", "upper")
    }
    return stages


def predict_stage_band_energy(
    runtime: Mapping[str, Any],
    hardware: Mapping[str, Any],
    power_fractions: Mapping[str, list[float]],
) -> dict[str, Any]:
    rated_power = float(hardware["board_power_w"])
    stages = {}
    for name in ("text_encoder", "denoiser", "vae"):
        lower_fraction, upper_fraction = power_fractions[name]
        lower = runtime[name]["lower"] * float(lower_fraction) * rated_power / 3600.0
        upper = runtime[name]["upper"] * float(upper_fraction) * rated_power / 3600.0
        stages[name] = {
            "lower": lower,
            "midpoint": math.sqrt(lower * upper) if lower > 0 else 0.0,
            "upper": upper,
        }
    stages["e2e"] = {
        endpoint: sum(
            stages[name][endpoint] for name in ("text_encoder", "denoiser", "vae")
        )
        for endpoint in ("lower", "midpoint", "upper")
    }
    return stages
