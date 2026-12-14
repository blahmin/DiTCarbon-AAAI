"""End-to-end composition of DiTCarbon predictions.
Implements Sections 3.1-3.3 and Figure 1 of the main paper.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from .carbon import lifecycle_carbon
from .config import load_json
from .energy import predict_device_energy
from .power_regime import assign_power_regime
from .runtime import predict_runtime
from .workload import flop_breakdown, memory_traffic_breakdown


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
HARDWARE_FILES = {
    "A10G": "a10g.json",
    "A100-80GB-PCIe": "a100_80gb_pcie.json",
    "A100-40GB-PCIe": "a100_40gb_pcie.json",
    "A100-40GB-SXM4": "a100_40gb_sxm4.json",
    "H100-80GB-SXM": "h100_80gb_sxm.json",
    "L40S-48GB-PCIe": "l40s_48gb.json",
    "V100": "v100.json",
}


def load_ranges(path: Path | None = None) -> dict[str, Any]:
    path = path or PACKAGE_ROOT / "configs" / "ranges.json"
    return load_json(path)


def load_hardware(hardware_id: str) -> dict[str, Any]:
    filename = HARDWARE_FILES[hardware_id]
    path = PACKAGE_ROOT / "configs" / "hardware" / filename
    return load_json(path)


def load_workload(workload_id: str) -> dict[str, Any]:
    path = PACKAGE_ROOT / "data" / "workload_operators.json"
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)[workload_id]


def predict(
    workload: str | Mapping[str, Any],
    *,
    hardware: str | Mapping[str, Any] | None = None,
    carbon_inputs: Mapping[str, float] | None = None,
    variant: str = "full",
) -> dict[str, Any]:
    workload_data = (
        load_workload(workload) if isinstance(workload, str) else dict(workload)
    )
    hardware_value = hardware or workload_data["hardware_id"]
    hardware_data = (
        load_hardware(hardware_value)
        if isinstance(hardware_value, str)
        else dict(hardware_value)
    )
    ranges = load_ranges()
    assignment = assign_power_regime(hardware_data, ranges["power"])
    runtime = predict_runtime(
        workload_data,
        hardware_data,
        ranges,
        variant=variant,
    )
    energy = predict_device_energy(runtime, hardware_data, assignment, variant=variant)
    divisor = float(workload_data.get("output_divisor", 1))
    if divisor != 1:
        for stage in ("text_encoder", "denoiser", "vae", "e2e"):
            for endpoint in ("lower", "midpoint", "upper"):
                runtime[stage][endpoint] /= divisor
                energy[stage][endpoint] /= divisor
    result = {
        "workload_id": workload_data.get("workload_id"),
        "hardware_id": (hardware_value if isinstance(hardware_value, str) else None),
        "power_regime": assignment.power_regime,
        "one_shot_stage_source": "graph_derived",
        "power_density_tflops_per_watt": assignment.density_tflops_per_watt,
        "busy_power_range": assignment.busy_power_range,
        "gap_power_range": assignment.gap_power_range,
        "workload": {
            "flops": flop_breakdown(workload_data),
            "memory_traffic_bytes": memory_traffic_breakdown(workload_data),
        },
        "runtime": runtime,
        "energy": energy,
    }
    if carbon_inputs:
        result["carbon"] = {
            endpoint: lifecycle_carbon(
                runtime["e2e"][endpoint],
                energy["e2e"][endpoint],
                hardware_data,
                ranges["carbon"],
                pue=float(carbon_inputs["pue"]),
                grid_intensity_g_per_kwh=float(
                    carbon_inputs["grid_intensity_g_per_kwh"]
                ),
            )
            for endpoint in ("lower", "midpoint", "upper")
        }
    return result
