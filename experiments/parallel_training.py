"""Multi-GPU inference, FSDP, and DDP evaluation for DiTCarbon.
Implements Sections 3.4 and 4.4 of the main paper.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from ditcarbon.training import predict_training_configuration
from ditcarbon.config import load_json
from ditcarbon.energy import predict_stage_band_energy
from ditcarbon.pipeline import load_hardware, load_ranges
from ditcarbon.runtime import predict_runtime
from ditcarbon.workload import load_exact_stage_inputs
from experiments.common import DATA_DIR, RESULTS_DIR, read_csv, write_csv, write_json


CONFIG_PATH = PACKAGE_ROOT / "configs" / "training_extension.json"
RANGES_PATH = PACKAGE_ROOT / "configs" / "ranges.json"
HARDWARE_PATH = PACKAGE_ROOT / "configs" / "hardware" / "v100.json"
MEASUREMENTS_PATH = PACKAGE_ROOT / "data" / "fsdp_measurements.csv"
PREDICTIONS_PATH = RESULTS_DIR / "training_predictions.csv"
EVALUATION_PATH = RESULTS_DIR / "fsdp_evaluation.json"
PARALLEL_WORKLOADS_PATH = DATA_DIR / "parallel_workload_operators.json"
PARALLEL_STAGE_TEMPLATE_IDS = {
    "DiT-XL/2-512": "workload_132",
    "SD3-Medium": "workload_122",
}

FSDP_FEATURE_FIELDS = [
    "configuration_id",
    "model",
    "workload",
    "nproc",
    "checkpointing",
    "batch_per_gpu",
    "latent_tokens",
    "text_tokens",
]

PREDICTION_FIELDS = [
    "configuration_id",
    "model",
    "workload",
    "nproc",
    "checkpointing",
    "batch_per_gpu",
    "latent_tokens",
    "text_tokens",
    "measured_step_ms",
    "measured_energy_j_per_step",
    "predicted_step_ms_lower",
    "predicted_step_ms",
    "predicted_step_ms_upper",
    "predicted_energy_j_lower",
    "predicted_energy_j",
    "predicted_energy_j_upper",
    "energy_ratio",
    "energy_absolute_percentage_error_percent",
    "energy_interval_covered",
    "modeled_step_flops",
]

PREDICTED_FLOAT_FIELDS = [
    "predicted_step_ms_lower",
    "predicted_step_ms",
    "predicted_step_ms_upper",
    "predicted_energy_j_lower",
    "predicted_energy_j",
    "predicted_energy_j_upper",
]


def _parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise ValueError(f"Expected true or false, found {value!r}")


def load_settings(
    path: Path = CONFIG_PATH,
    hardware_path: Path = HARDWARE_PATH,
) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        settings = json.load(handle)
    ranges = load_json(RANGES_PATH)["training"]
    settings["runtime_ranges"] = {
        "compute_efficiency": ranges["runtime_efficiency"],
        "memory_bandwidth_fraction": ranges["memory_bandwidth_fraction"],
        "launch_seconds": ranges["launch_seconds"],
    }
    settings["power_ranges"] = {
        "memory": ranges["memory_power"],
        "communication": ranges["communication_power"],
    }
    interconnect = ranges["interconnect"]
    settings["interconnect"] = {
        "bandwidth_bytes_per_s": {
            "2": interconnect["two_gpu"]["bandwidth_bytes_per_s"],
            "4": interconnect["four_gpu"]["bandwidth_bytes_per_s"],
        },
        "latency_seconds": {
            "2": interconnect["two_gpu"]["latency_seconds"],
            "4": interconnect["four_gpu"]["latency_seconds"],
        },
    }
    settings["hardware"] = load_json(hardware_path)
    return settings


def load_measurements(path: Path = MEASUREMENTS_PATH) -> list[dict[str, Any]]:
    integer_fields = [
        "nproc",
        "batch_per_gpu",
        "latent_tokens",
        "text_tokens",
    ]
    float_fields = ["measured_step_ms", "measured_energy_j_per_step"]
    rows: list[dict[str, Any]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for raw_row in csv.DictReader(handle):
            row: dict[str, Any] = dict(raw_row)
            for field in integer_fields:
                row[field] = int(row[field])
            for field in float_fields:
                row[field] = float(row[field])
            row["checkpointing"] = _parse_bool(row["checkpointing"])
            rows.append(row)
    return rows


def generate_predictions(
    settings: dict[str, Any],
    measurements: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    predictions: list[dict[str, Any]] = []
    for measurement in measurements:
        features = {field: measurement[field] for field in FSDP_FEATURE_FIELDS}
        prediction = predict_training_configuration(features, settings)
        measured_energy = measurement["measured_energy_j_per_step"]
        energy_ratio = prediction["predicted_energy_j"] / measured_energy
        covered = (
            prediction["predicted_energy_j_lower"]
            <= measured_energy
            <= prediction["predicted_energy_j_upper"]
        )
        predictions.append(
            {
                **{
                    field: measurement[field]
                    for field in [
                        "configuration_id",
                        "model",
                        "workload",
                        "nproc",
                        "checkpointing",
                        "batch_per_gpu",
                        "latent_tokens",
                        "text_tokens",
                        "measured_step_ms",
                        "measured_energy_j_per_step",
                    ]
                },
                **prediction,
                "energy_ratio": energy_ratio,
                "energy_absolute_percentage_error_percent": (
                    abs(energy_ratio - 1.0) * 100.0
                ),
                "energy_interval_covered": covered,
            }
        )
    return predictions


def evaluate_predictions(
    predictions: list[dict[str, Any]],
) -> dict[str, Any]:
    if not predictions:
        raise ValueError("No training predictions were generated")
    covered_count = sum(int(row["energy_interval_covered"]) for row in predictions)
    return {
        "description": (
            "The training extension is evaluated on 20 measured FSDP " "configurations."
        ),
        "evaluation_design": "same-corpus evaluation",
        "configuration_count": len(predictions),
        "step_energy_mape_percent": sum(
            row["energy_absolute_percentage_error_percent"] for row in predictions
        )
        / len(predictions),
        "energy_interval_covered_count": covered_count,
        "energy_interval_coverage_percent": (covered_count / len(predictions) * 100.0),
    }


def write_outputs(
    predictions: list[dict[str, Any]],
    evaluation: dict[str, Any],
) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with PREDICTIONS_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PREDICTION_FIELDS)
        writer.writeheader()
        writer.writerows(
            {field: row[field] for field in PREDICTION_FIELDS} for row in predictions
        )

    with EVALUATION_PATH.open("w", encoding="utf-8") as handle:
        json.dump(evaluation, handle, indent=2)
        handle.write("\n")


def _load_parallel_workloads() -> dict[str, dict]:
    with PARALLEL_WORKLOADS_PATH.open(encoding="utf-8") as handle:
        return json.load(handle)


def _parallel_stage_record(workload: dict) -> dict:
    template_id = PARALLEL_STAGE_TEMPLATE_IDS[workload["model"]]
    record = dict(load_exact_stage_inputs()[template_id])
    batch_size = int(workload["batch_size"])
    record.update(
        workload_id=workload["workload_id"],
        model_family=workload["model"],
        batch_size=batch_size,
        exact_total_text_flops=(
            record["exact_text_flops_per_encode"]
            * record["prompt_encode_count"]
            * batch_size
        ),
    )
    return record


def _ddp_features(row: dict) -> dict:
    return {key: row[key] for key in ("nproc", "parameters", "measured_compute_ms")}


def _runtime_informed_ddp_premium(
    features: dict, ranges: dict, interconnect: dict
) -> float:
    """Estimate the premium using the single-GPU FSDP step time for each workload."""
    allowed_fields = {"nproc", "parameters", "measured_compute_ms"}
    unexpected = set(features) - allowed_fields
    if unexpected:
        raise ValueError(
            "DDP estimator received non-feature fields: " f"{sorted(unexpected)}"
        )
    nproc = int(features["nproc"])
    if nproc == 1:
        lower = upper = 1.0
    else:
        parameters = int(features["parameters"])
        gradient_bytes = int(ranges["ddp_gradient_bytes"])
        bucket_bytes = int(ranges["ddp_bucket_bytes"])
        bucket_count = max(1, parameters * gradient_bytes // bucket_bytes + 1)
        allreduce_bytes = 2.0 * (nproc - 1) / nproc * parameters * gradient_bytes
        link = interconnect["two_gpu" if nproc == 2 else "four_gpu"]
        bandwidth = float(link["bandwidth_bytes_per_s"])
        latency_lower, latency_upper = link["latency_seconds"]
        communication_lower = allreduce_bytes / bandwidth + bucket_count * latency_lower
        communication_upper = allreduce_bytes / bandwidth + bucket_count * latency_upper
        overlap_lower, overlap_upper = ranges["ddp_overlap"]
        exposed_lower = (1.0 - overlap_upper) * communication_lower
        exposed_upper = (1.0 - overlap_lower) * communication_upper
        compute_seconds = float(features["measured_compute_ms"]) / 1000.0
        power_lower, power_upper = ranges["ddp_communication_power_fraction"]
        lower = 1.0 + exposed_lower / compute_seconds * power_lower
        upper = 1.0 + exposed_upper / compute_seconds * power_upper
    return math.sqrt(round(lower, 4) * round(upper, 4))


def _is_declared_ddp_premium_member(
    premium: float,
    ranges: dict,
) -> bool:
    lower, upper = ranges["ddp_declared_premium_range"]
    return float(lower) <= premium <= float(upper)


def evaluate_ddp() -> tuple[list[dict], dict]:
    rows = read_csv(DATA_DIR / "ddp_measurements.csv")
    all_ranges = load_ranges()
    ranges = all_ranges["parallelism"]
    interconnect = all_ranges["training"]["interconnect"]
    baseline = {
        (row["model"], row["workload"]): float(row["measured_energy_j_per_step"])
        for row in rows
        if int(row["nproc"]) == 1
    }
    predictions = []
    errors = []
    declared_members = 0
    declared_lower, declared_upper = ranges["ddp_declared_premium_range"]
    measured_premiums = []
    for row in rows:
        features = _ddp_features(row)
        estimated_premium = _runtime_informed_ddp_premium(
            features, ranges, interconnect
        )
        nproc = int(row["nproc"])
        measured_ratio = (
            float(row["measured_energy_j_per_step"])
            / nproc
            / baseline[(row["model"], row["workload"])]
        )
        result = {
            **row,
            "runtime_informed": True,
            "estimated_premium": estimated_premium,
            "declared_premium_range_lower": declared_lower,
            "declared_premium_range_upper": declared_upper,
            "measured_premium": measured_ratio,
        }
        predictions.append(result)
        if nproc > 1:
            measured_premiums.append(measured_ratio)
            errors.append(abs(estimated_premium / measured_ratio - 1.0) * 100.0)
            declared_members += int(
                _is_declared_ddp_premium_member(measured_ratio, ranges)
            )
    metrics = {
        "declared_premium_range_lower": declared_lower,
        "declared_premium_range_upper": declared_upper,
        "declared_range_member_count": declared_members,
        "evaluation_count": len(errors),
        "runtime_informed": True,
        "premium_mape_percent": statistics.fmean(errors),
        "measured_premium_minimum": min(measured_premiums),
        "measured_premium_maximum": max(measured_premiums),
    }
    write_csv(RESULTS_DIR / "ddp_predictions.csv", predictions)
    return predictions, metrics


def _cfg_prediction(
    row: dict,
    workloads: dict[str, dict],
    ranges: dict,
    workload_settings: dict,
) -> tuple[float, float]:
    hardware = load_hardware("V100")
    base_workload = workloads[row["workload_n1_id"]]
    rank_workload = workloads[row["workload_n_id"]]
    runtime_ranges = load_ranges()
    base_runtime = predict_runtime(
        base_workload,
        hardware,
        runtime_ranges,
        stage_record=_parallel_stage_record(base_workload),
    )
    rank_runtime = predict_runtime(
        rank_workload,
        hardware,
        runtime_ranges,
        stage_record=_parallel_stage_record(rank_workload),
    )
    base_energy = predict_stage_band_energy(
        base_runtime, hardware, ranges["stage_power_fraction"]
    )
    rank_energy = predict_stage_band_energy(
        rank_runtime, hardware, ranges["stage_power_fraction"]
    )
    batch = int(row["batch"])
    nproc = int(row["nproc"])
    latent_channels = int(workload_settings["cfg_latent_channels"][row["model"]])
    latent_values = (
        2
        * batch
        * (int(base_workload["height"]) // 8)
        * (int(base_workload["width"]) // 8)
        * int(base_workload["frames"])
        * latent_channels
        * 4
        * int(ranges["dtype_bytes"])
    )
    bandwidth_lower, bandwidth_upper = ranges["cfg_p2p_bandwidth_bytes_per_s"]
    latency_lower, latency_upper = ranges["cfg_hop_latency_seconds"]
    ring_steps = 2 * (nproc - 1)
    communication_step_lower = (
        latent_values / bandwidth_upper + ring_steps * latency_lower
    )
    communication_step_upper = (
        latent_values / bandwidth_lower + ring_steps * latency_upper
    )
    steps = int(base_workload["steps"])
    communication_lower = communication_step_lower * steps
    communication_upper = communication_step_upper * steps
    communication_power = (
        float(ranges["cfg_communication_power_fraction"])
        * float(hardware["board_power_w"])
        / 3600.0
    )
    energy_lower = (
        nproc * rank_energy["denoiser"]["lower"]
        + communication_lower * communication_power
        + base_energy["vae"]["lower"]
    ) / batch
    energy_upper = (
        nproc * rank_energy["denoiser"]["upper"]
        + communication_upper * communication_power
        + base_energy["vae"]["upper"]
    ) / batch
    baseline_lower = (
        base_energy["denoiser"]["lower"] + base_energy["vae"]["lower"]
    ) / batch
    baseline_upper = (
        base_energy["denoiser"]["upper"] + base_energy["vae"]["upper"]
    ) / batch
    first = round(energy_lower, 6) / round(baseline_lower, 6)
    second = round(energy_upper, 6) / round(baseline_upper, 6)
    return round(min(first, second), 4), round(max(first, second), 4)


def evaluate_multi_gpu_inference() -> tuple[list[dict], dict]:
    rows = read_csv(DATA_DIR / "multi_gpu_measurements.csv")
    workloads = _load_parallel_workloads()
    ranges = load_ranges()["parallelism"]
    workload_settings = load_json(PACKAGE_ROOT / "configs" / "workloads.json")[
        "parallelism"
    ]
    predictions = []
    errors = []
    covered = 0
    for row in rows:
        if row["arm"] == "replica":
            lower, upper = ranges["replica_compute_bound_ratio"]
        else:
            lower, upper = _cfg_prediction(row, workloads, ranges, workload_settings)
        measured = float(row["measured_energy_j_per_output_n"]) / float(
            row["measured_energy_j_per_output_n1"]
        )
        midpoint = math.sqrt(float(lower) * float(upper))
        error = abs(midpoint - measured) / measured * 100.0
        covered += int(float(lower) <= measured <= float(upper))
        predictions.append(
            {
                **row,
                "predicted_ratio_lower": lower,
                "predicted_ratio_upper": upper,
                "measured_ratio": measured,
                "absolute_percentage_error_percent": error,
            }
        )
        errors.append(error)
    metrics = {
        "configuration_count": len(predictions),
        "mape_percent": statistics.fmean(errors),
        "median_ape_percent": statistics.median(errors),
        "covered_count": covered,
    }
    write_csv(RESULTS_DIR / "multi_gpu_predictions.csv", predictions)
    return predictions, metrics


def main() -> int:
    settings = load_settings()
    measurements = load_measurements()
    predictions = generate_predictions(settings, measurements)
    evaluation = evaluate_predictions(predictions)
    write_outputs(predictions, evaluation)
    _, ddp_metrics = evaluate_ddp()
    _, inference_metrics = evaluate_multi_gpu_inference()
    extension_metrics = {
        "fsdp": evaluation,
        "ddp": ddp_metrics,
        "multi_gpu_inference": inference_metrics,
    }
    write_json(RESULTS_DIR / "parallel_training_metrics.json", extension_metrics)

    print(evaluation["description"])
    print(f"Evaluated configurations: {evaluation['configuration_count']}")
    print("Step-energy MAPE: " f"{evaluation['step_energy_mape_percent']:.5f}%")
    print(
        "Measurements inside prediction intervals: "
        f"{evaluation['energy_interval_covered_count']}/"
        f"{evaluation['configuration_count']}"
    )
    print(
        f"DDP premiums: {ddp_metrics['evaluation_count']}, "
        f"MAPE {ddp_metrics['premium_mape_percent']:.2f}%"
    )
    print(
        f"Multi-GPU inference: {inference_metrics['configuration_count']}, "
        f"MAPE {inference_metrics['mape_percent']:.2f}%"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
