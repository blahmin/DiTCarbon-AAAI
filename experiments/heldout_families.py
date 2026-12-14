"""Held-out model-family evaluation on L40S for DiTCarbon.
Implements Section 4.1 (Model-family transfer) and Table 1 of the main paper.
"""

from __future__ import annotations

import math
import statistics
import sys
from pathlib import Path
from typing import Any


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from ditcarbon import runtime as runtime_engine
from ditcarbon.energy import predict_device_energy
from ditcarbon.pipeline import load_hardware, load_ranges, predict
from ditcarbon.power_regime import assign_power_regime
from ditcarbon.workload import VAE_FULL_PARAMETERS
from experiments.common import (
    DATA_DIR,
    RESULTS_DIR,
    metric,
    read_csv,
    read_json,
    write_csv,
    write_json,
)


EXPECTED_CELL_COUNT = 15
EXPECTED_SAMPLE_COUNT = 45
WORKLOADS_PATH = DATA_DIR / "heldout_family_workloads.json"
SAMPLES_PATH = DATA_DIR / "heldout_family_samples.csv"
PREDICTIONS_PATH = RESULTS_DIR / "heldout_family_predictions.csv"
METRICS_PATH = RESULTS_DIR / "heldout_family_metrics.json"


def _predict_single_prompt(
    entry: dict[str, Any],
    prompt: dict[str, Any],
    hardware: dict[str, Any],
    ranges: dict[str, Any],
) -> dict[str, Any]:
    steps = int(entry["steps"])
    operators = [
        {**op, "count": int(op["count"]) * steps}
        for op in prompt["operators_per_step"]
    ]
    workload = {
        "workload_id": entry["cell_id"],
        "model": entry["model"],
        "height": int(entry["height"]),
        "width": int(entry["width"]),
        "frames": int(entry["frames"]),
        "steps": steps,
        "batch_size": int(entry["batch_size"]),
        "dtype": entry["dtype"],
        "vae_dtype": entry["vae_dtype"],
        "hardware_id": entry["hardware_id"],
        "head_dim": int(entry["head_dim"]),
        "text_encoder_parameters": int(entry["text_encoder_parameters"]),
        "operators": operators,
        "graph_stage_inputs": {
            "batch_size": int(entry["batch_size"]),
            "exact_total_text_flops": int(prompt["exact_total_text_flops"]),
            "exact_vae_decoder_flops_per_sample": int(entry["vae_flops"]),
        },
    }
    result = predict(workload, hardware=hardware)
    if entry["vae_dtype"] == "fp32":
        # Tiled FP32 decoder uses L40S TF32/FP32 tensor throughput envelope.
        latent_pixels = (
            (int(entry["height"]) // 8)
            * (int(entry["width"]) // 8)
            * 3
            * int(entry["frames"])
        )
        kwargs = {
            "flops": float(entry["vae_flops"]),
            "traffic": 4.0 * (VAE_FULL_PARAMETERS + latent_pixels),
            "kernels": 60,
            "band": ranges["runtime"]["vae"],
            "workload": {**workload, "dtype": "fp32"},
            "launch_band": ranges["runtime"]["launch_seconds"]["eager"],
            "variant": "full",
        }
        fast = runtime_engine._one_shot(
            **kwargs,
            hardware={**hardware, "tensor_throughput_fp32_fp32acc_flops_per_s": 183e12},
            fast=True,
        )
        slow = runtime_engine._one_shot(
            **kwargs,
            hardware={**hardware, "tensor_throughput_fp32_fp32acc_flops_per_s": 91.6e12},
            fast=False,
        )
        result["runtime"]["vae"] = {
            "lower": fast.total,
            "upper": slow.total,
            "midpoint": math.sqrt(fast.total * slow.total),
            "fast_components": fast,
            "slow_components": slow,
        }
        result["runtime"]["e2e"] = {
            endpoint: sum(
                result["runtime"][stage][endpoint]
                for stage in ("text_encoder", "denoiser", "vae")
            )
            for endpoint in ("lower", "midpoint", "upper")
        }
        assignment = assign_power_regime(hardware, ranges["power"])
        result["energy"] = predict_device_energy(
            result["runtime"], hardware, assignment
        )
    return result


def generate_predictions() -> list[dict[str, Any]]:
    workloads = read_json(WORKLOADS_PATH)
    sample_rows = read_csv(SAMPLES_PATH)
    if len(workloads) != EXPECTED_CELL_COUNT:
        raise ValueError(f"Expected {EXPECTED_CELL_COUNT} held-out workloads")
    if len(sample_rows) != EXPECTED_SAMPLE_COUNT:
        raise ValueError(f"Expected {EXPECTED_SAMPLE_COUNT} held-out samples")

    samples_by_cell: dict[str, list[dict[str, str]]] = {}
    for row in sample_rows:
        samples_by_cell.setdefault(row["cell_id"], []).append(row)

    hardware = load_hardware("L40S-48GB-PCIe")
    ranges = load_ranges()
    rows: list[dict[str, Any]] = []
    for cell_id, entry in workloads.items():
        cell_samples = samples_by_cell.get(cell_id, [])
        if len(cell_samples) != 3:
            raise ValueError(f"Expected 3 measured samples for {cell_id}")
        prompt_predictions = [
            _predict_single_prompt(entry, prompt, hardware, ranges)
            for prompt in entry["prompts"]
        ]
        measured_rt = statistics.median(float(s["runtime_s"]) for s in cell_samples)
        measured_en = statistics.median(float(s["total_energy_Wh"]) for s in cell_samples)
        rt_lower = statistics.median(p["runtime"]["e2e"]["lower"] for p in prompt_predictions)
        rt_mid = statistics.median(p["runtime"]["e2e"]["midpoint"] for p in prompt_predictions)
        rt_upper = statistics.median(p["runtime"]["e2e"]["upper"] for p in prompt_predictions)
        en_lower = statistics.median(p["energy"]["e2e"]["lower"] for p in prompt_predictions)
        en_mid = statistics.median(p["energy"]["e2e"]["midpoint"] for p in prompt_predictions)
        en_upper = statistics.median(p["energy"]["e2e"]["upper"] for p in prompt_predictions)
        rows.append(
            {
                "cell_id": cell_id,
                "model": entry["model"],
                "model_key": entry["model_key"],
                "media": entry["media"],
                "device": "L40S",
                "height": int(entry["height"]),
                "width": int(entry["width"]),
                "frames": int(entry["frames"]),
                "steps": int(entry["steps"]),
                "samples": len(cell_samples),
                "measured_runtime_s": measured_rt,
                "predicted_runtime_lower": rt_lower,
                "predicted_runtime_mid": rt_mid,
                "predicted_runtime_upper": rt_upper,
                "measured_energy_wh": measured_en,
                "predicted_energy_lower": en_lower,
                "predicted_energy_mid": en_mid,
                "predicted_energy_upper": en_upper,
            }
        )
    write_csv(PREDICTIONS_PATH, rows)
    return rows


def _score_subset(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "runtime": metric(
            rows,
            measured_key="measured_runtime_s",
            midpoint_key="predicted_runtime_mid",
            lower_key="predicted_runtime_lower",
            upper_key="predicted_runtime_upper",
        ),
        "energy": metric(
            rows,
            measured_key="measured_energy_wh",
            midpoint_key="predicted_energy_mid",
            lower_key="predicted_energy_lower",
            upper_key="predicted_energy_upper",
        ),
    }


def evaluate(rows: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    rows = rows if rows is not None else generate_predictions()
    image_rows = [row for row in rows if row["media"] == "image"]
    video_rows = [row for row in rows if row["media"] == "video"]
    per_family = {}
    for family in sorted({row["model"] for row in rows}):
        family_rows = [row for row in rows if row["model"] == family]
        per_family[family] = {
            "media": family_rows[0]["media"],
            "count": len(family_rows),
            **_score_subset(family_rows),
        }
    payload = {
        "configuration_count": len(rows),
        "family_count": len(per_family),
        "metrics": {
            "all": _score_subset(rows),
            "image": _score_subset(image_rows),
            "video": _score_subset(video_rows),
        },
        "per_family": per_family,
    }
    write_json(METRICS_PATH, payload)
    return payload


def main() -> int:
    payload = evaluate()
    all_metrics = payload["metrics"]["all"]
    print(
        f"Held-out families ({payload['configuration_count']}): "
        f"runtime MAPE {all_metrics['runtime']['mape_percent']:.2f}% "
        f"(coverage {all_metrics['runtime']['coverage_percent']:.1f}%), "
        f"energy MAPE {all_metrics['energy']['mape_percent']:.2f}% "
        f"(coverage {all_metrics['energy']['coverage_percent']:.1f}%)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
