"""Operational, embodied, and lifecycle carbon accounting for DiTCarbon.
Implements Section 3.3 and Equation (4) of the main paper.
"""

from __future__ import annotations

from typing import Any, Mapping


def operational_carbon(
    device_energy_wh: float,
    *,
    pue: float,
    grid_intensity_g_per_kwh: float,
) -> float:
    return device_energy_wh * pue * grid_intensity_g_per_kwh / 1000.0


def embodied_carbon(
    runtime_seconds: float,
    hardware: Mapping[str, Any],
    ranges: Mapping[str, Any],
    *,
    gpu_count: int = 1,
) -> float:
    lifetime = (
        float(ranges["lifetime_years"])
        * float(ranges["seconds_per_year"])
        * float(ranges["utilization"])
    )
    fraction = runtime_seconds / lifetime
    per_node = float(ranges["gpus_per_node"])
    gpu_kg = (
        float(hardware["chip_area_mm2"])
        / 100.0
        * float(hardware["cpa_kg_co2_per_cm2"])
        * gpu_count
    )
    cpu_kg = (
        float(ranges["cpu_chip_area_mm2"])
        / 100.0
        * float(ranges["cpu_cpa_kg_per_cm2"])
        / per_node
    )
    dram_kg = (
        float(ranges["dram_capacity_gb"])
        * float(ranges["dram_cpa_kg_per_gb"])
        / per_node
    )
    ssd_kg = (
        float(ranges["ssd_capacity_gb"]) * float(ranges["ssd_cpa_kg_per_gb"]) / per_node
    )
    core_grams = 1000.0 * (gpu_kg + cpu_kg + dram_kg + ssd_kg)
    return fraction * core_grams / (1.0 - float(ranges["other_embodied_fraction"]))


def lifecycle_carbon(
    runtime_seconds: float,
    device_energy_wh: float,
    hardware: Mapping[str, Any],
    ranges: Mapping[str, Any],
    *,
    pue: float,
    grid_intensity_g_per_kwh: float,
) -> dict[str, float]:
    operational = operational_carbon(
        device_energy_wh,
        pue=pue,
        grid_intensity_g_per_kwh=grid_intensity_g_per_kwh,
    )
    embodied = embodied_carbon(runtime_seconds, hardware, ranges)
    return {
        "operational_g": operational,
        "embodied_g": embodied,
        "lifecycle_g": operational + embodied,
    }
