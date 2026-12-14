"""Quantized execution-path evaluation for DiTCarbon.
Implements Section 4.3 and Table 4 of the main paper.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from ditcarbon.pipeline import load_hardware, load_ranges
from ditcarbon.power_regime import assign_power_regime
from ditcarbon.runtime import wave_fill
from experiments.common import (
    DATA_DIR,
    RESULTS_DIR,
    read_csv,
    write_csv,
    write_json,
)


QUANTIZED_ALL = {"qkv", "o_proj", "mlp_up", "mlp_down", "x_q", "x_kv", "x_o"}
QUANTIZED_MLP = {"mlp_up", "mlp_down"}
HARDWARE_IDS = {
    "A10G": "A10G",
    "A100": "A100-80GB-PCIe",
    "H100": "H100-80GB-SXM",
}
QUANTIZATION_FEATURE_FIELDS = (
    "device",
    "backend",
    "recipe",
    "fused",
    "head_dim",
)


def _quantized_operators(recipe: str) -> set[str]:
    if recipe in {"all_linears_int8", "eager_w8a8", "w8a16_control"}:
        return QUANTIZED_ALL
    if recipe == "mlp_only_int8":
        return QUANTIZED_MLP
    return set()


def prediction_features(cell: dict[str, Any]) -> dict[str, Any]:
    return {field: cell[field] for field in QUANTIZATION_FEATURE_FIELDS}


def _corner(
    cell: dict[str, Any],
    operators: list[dict],
    *,
    fast: bool,
) -> tuple[float, float, float, float]:
    ranges = load_ranges()
    quant_ranges = ranges["quantization"]
    runtime_ranges = ranges["runtime"]
    hardware = load_hardware(HARDWARE_IDS[cell["device"]])
    peak = float(hardware["tensor_throughput_fp16_fp32acc_flops_per_s"])
    int8_peak = peak * float(quant_ranges["int8_throughput_multiplier"])
    bandwidth = float(hardware["memory_bandwidth_bytes_per_s"])
    fp_efficiency = float(quant_ranges["fp16_efficiency"][1 if fast else 0])
    int8_efficiency = float(quant_ranges["int8_efficiency"][1 if fast else 0])
    bandwidth_fraction = float(quant_ranges["bandwidth_fraction"][1 if fast else 0])
    launch_band = runtime_ranges["launch_seconds"][cell["backend"]]
    launch_seconds = float(launch_band[0 if fast else 1])
    quantized_names = _quantized_operators(cell["recipe"])
    compute_total = memory_total = gap_total = 0.0

    for operator in operators:
        count = int(operator["count"])
        name = operator["name"]
        flops = float(operator["F"])
        traffic = float(operator["Q"])
        quantized = name in quantized_names and flops > 0
        weight_only = cell["recipe"] == "w8a16_control" and quantized
        operator_peak = int8_peak if quantized and not weight_only else peak
        efficiency = int8_efficiency if quantized and not weight_only else fp_efficiency
        if flops > 0 and operator.get("M") is not None:
            efficiency *= wave_fill(
                float(operator["M"]),
                float(operator["N"]),
                int(hardware["sm_count"]),
                runtime_ranges,
            )
        elif flops > 0 and name.endswith("_fused"):
            if cell["device"] == "H100":
                efficiency = float(
                    runtime_ranges["attention"]["sm90"][1 if fast else 0]
                )
            elif cell["device"] == "A100" and int(cell["head_dim"]) < 128:
                efficiency = float(
                    runtime_ranges["attention"]["sm80_low_head_dimension"][
                        1 if fast else 0
                    ]
                )
        if quantized and not weight_only:
            traffic *= float(quant_ranges["int8_traffic_multiplier"])
        compute = flops / (efficiency * operator_peak) if flops else 0.0
        memory = traffic / (bandwidth_fraction * bandwidth)
        if compute >= memory:
            compute_total += count * compute
        else:
            memory_total += count * memory
        gap_total += count * float(operator.get("launches", 1)) * launch_seconds

        # Conversion operators
        if quantized and not cell["fused"]:
            m_value = float(operator.get("M", 0))
            n_value = float(operator.get("N", 0))
            if m_value and n_value:
                k_value = flops / (2 * m_value * n_value)
                if weight_only:
                    memory_total += (
                        count * 3 * k_value * n_value / (bandwidth_fraction * bandwidth)
                    )
                    gap_total += count * launch_seconds
                else:
                    memory_total += (
                        count
                        * (3 * m_value * k_value + 6 * m_value * n_value)
                        / (bandwidth_fraction * bandwidth)
                    )
                    gap_total += count * 2 * launch_seconds
    total = compute_total + memory_total + gap_total
    return total, compute_total, memory_total, gap_total


def predict_cell(cell: dict[str, Any], operators: list[dict]) -> dict[str, float]:
    unexpected = set(cell) - set(QUANTIZATION_FEATURE_FIELDS)
    if unexpected:
        raise ValueError(
            "quantization predictor received non-feature fields: "
            f"{sorted(unexpected)}"
        )
    lower, c_lower, m_lower, gap_lower = _corner(cell, operators, fast=True)
    upper, c_upper, m_upper, gap_upper = _corner(cell, operators, fast=False)
    hardware = load_hardware(HARDWARE_IDS[cell["device"]])
    ranges = load_ranges()
    assignment = assign_power_regime(hardware, ranges["power"])
    busy_lower, busy_upper = assignment.busy_power_range
    gap_power_lower, gap_power_upper = assignment.gap_power_range
    rated_power = float(hardware["board_power_w"])
    energy_lower = rated_power * (
        busy_lower * (c_lower + m_lower) + gap_power_lower * gap_lower
    )
    energy_upper = rated_power * (
        busy_upper * (c_upper + m_upper) + gap_power_upper * gap_upper
    )
    return {
        "predicted_runtime_lower_s": lower,
        "predicted_runtime_mid_s": math.sqrt(lower * upper),
        "predicted_runtime_upper_s": upper,
        "predicted_energy_lower_j": energy_lower,
        "predicted_energy_mid_j": math.sqrt(energy_lower * energy_upper),
        "predicted_energy_upper_j": energy_upper,
    }


def generate() -> list[dict]:
    rows = read_csv(DATA_DIR / "quantization_measurements.csv")
    with (DATA_DIR / "quantization_operators.json").open(encoding="utf-8") as handle:
        operators = json.load(handle)
    predictions = []
    for raw in rows:
        cell: dict[str, Any] = dict(raw)
        for key in ("batch", "g", "head_dim", "l", "m", "steps"):
            cell[key] = int(float(cell[key]))
        for key in ("measured_energy_J", "measured_runtime_s"):
            cell[key] = float(cell[key])
        cell["fused"] = cell["fused"] == "True"
        features = prediction_features(cell)
        predicted = predict_cell(features, operators[cell["cell_id"]])
        predictions.append(
            {
                **cell,
                **predicted,
                "runtime_covered": (
                    predicted["predicted_runtime_lower_s"]
                    <= cell["measured_runtime_s"]
                    <= predicted["predicted_runtime_upper_s"]
                ),
                "energy_covered": (
                    predicted["predicted_energy_lower_j"]
                    <= cell["measured_energy_J"]
                    <= predicted["predicted_energy_upper_j"]
                ),
            }
        )
    write_csv(RESULTS_DIR / "quantization_predictions.csv", predictions)
    return predictions


def _geometric_mean(values: list[float]) -> float:
    return math.exp(statistics.fmean(math.log(value) for value in values))


def _pairs(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["device"], row["backend"], row["workload_key"])].append(row)
    pairs = []
    for (device, backend, workload), cells in sorted(groups.items()):
        references = [row for row in cells if row["recipe"] == "fp16"]
        if len(references) != 1:
            raise AssertionError(
                f"matched FP16 reference count for {device}/{backend}/{workload}: "
                f"{len(references)}"
            )
        reference = references[0]
        for row in cells:
            if row["recipe"] == "fp16":
                continue
            pairs.append(
                {
                    "device": device,
                    "backend": backend,
                    "workload_key": workload,
                    "measured_energy_ratio": (
                        row["measured_energy_J"] / reference["measured_energy_J"]
                    ),
                    "predicted_energy_ratio": (
                        row["predicted_energy_mid_j"]
                        / reference["predicted_energy_mid_j"]
                    ),
                }
            )
    return pairs


def evaluate(rows: list[dict]) -> dict:
    pairs = _pairs(rows)
    table = []
    for backend in ("TensorRT", "eager"):
        for device in ("A10G", "A100", "H100"):
            cells = [
                row
                for row in rows
                if row["backend"] == backend and row["device"] == device
            ]
            paired = [
                row
                for row in pairs
                if row["backend"] == backend and row["device"] == device
            ]
            table.append(
                {
                    "execution_path": backend,
                    "device": device,
                    "cell_count": len(cells),
                    "energy_mape_percent": statistics.fmean(
                        abs(
                            row["predicted_energy_mid_j"] / row["measured_energy_J"]
                            - 1.0
                        )
                        * 100.0
                        for row in cells
                    ),
                    "energy_coverage_percent": 100.0
                    * statistics.fmean(row["energy_covered"] for row in cells),
                    "measured_geometric_energy_ratio": _geometric_mean(
                        [row["measured_energy_ratio"] for row in paired]
                    ),
                    "pair_count": len(paired),
                }
            )
    payload = {
        "configuration_count": len(rows),
        "pair_count": len(pairs),
        "table_4": table,
    }
    write_json(RESULTS_DIR / "quantization_metrics.json", payload)
    return payload


def main() -> int:
    rows = generate()
    evaluate(rows)
    print(f"Quantization configurations: {len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
