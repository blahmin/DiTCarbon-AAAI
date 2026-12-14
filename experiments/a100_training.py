"""Single-GPU A100 PCIe 40 GB training-step evaluation for DiTCarbon.
Implements Section 4.4 (A100 training evaluation) of the main paper.
"""

from __future__ import annotations

import statistics
import sys
from pathlib import Path
from typing import Any


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from ditcarbon.training import predict_training_configuration
from experiments.common import (
    DATA_DIR,
    RESULTS_DIR,
    metric,
    read_csv,
    write_csv,
    write_json,
)
from experiments.parallel_training import load_settings


TRIALS_PATH = DATA_DIR / "a100_training_trials.csv"
HARDWARE_PATH = PACKAGE_ROOT / "configs" / "hardware" / "a100_40gb_pcie.json"
PREDICTIONS_PATH = RESULTS_DIR / "a100_training_predictions.csv"
METRICS_PATH = RESULTS_DIR / "a100_training_metrics.json"
EXPECTED_CONFIG_IDS = ("b1", "l1", "c1")


def generate() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    trials = read_csv(TRIALS_PATH)
    if len(trials) != 9:
        raise ValueError(f"Expected 9 A100 training trials, found {len(trials)}")
    settings = load_settings(hardware_path=HARDWARE_PATH)

    by_config: dict[str, list[dict[str, str]]] = {}
    for row in trials:
        by_config.setdefault(row["configuration_id"], []).append(row)

    rows: list[dict[str, Any]] = []
    for config_id in EXPECTED_CONFIG_IDS:
        group = by_config.get(config_id, [])
        if len(group) != 3:
            raise ValueError(f"Expected 3 trials for {config_id}")
        first = group[0]
        features = {
            "configuration_id": config_id,
            "model": first["model"],
            "workload": first["workload"],
            "nproc": int(first["nproc"]),
            "checkpointing": first["checkpointing"].strip().lower() == "true",
            "batch_per_gpu": int(first["batch_per_gpu"]),
            "latent_tokens": int(first["latent_tokens"]),
            "text_tokens": int(first["text_tokens"]),
        }
        prediction = predict_training_configuration(features, settings)
        measured_energy = statistics.fmean(
            float(item["measured_energy_j_per_step"]) for item in group
        )
        measured_step_ms = statistics.fmean(
            float(item["measured_step_ms_mean"]) for item in group
        )
        energy_ratio = prediction["predicted_energy_j"] / measured_energy
        covered = (
            prediction["predicted_energy_j_lower"]
            <= measured_energy
            <= prediction["predicted_energy_j_upper"]
        )
        rows.append(
            {
                **features,
                "trials": len(group),
                "measured_step_ms": measured_step_ms,
                "measured_energy_j_per_step": measured_energy,
                **prediction,
                "energy_ratio": energy_ratio,
                "energy_absolute_percentage_error_percent": (
                    abs(energy_ratio - 1.0) * 100.0
                ),
                "energy_interval_covered": covered,
            }
        )
    write_csv(PREDICTIONS_PATH, rows)

    energy_metrics = metric(
        rows,
        measured_key="measured_energy_j_per_step",
        midpoint_key="predicted_energy_j",
        lower_key="predicted_energy_j_lower",
        upper_key="predicted_energy_j_upper",
    )
    runtime_metrics = metric(
        rows,
        measured_key="measured_step_ms",
        midpoint_key="predicted_step_ms",
        lower_key="predicted_step_ms_lower",
        upper_key="predicted_step_ms_upper",
    )
    payload = {
        "hardware": "A100-40GB-PCIe",
        "configuration_count": len(rows),
        "trials_per_configuration": 3,
        "step_energy_mape_percent": energy_metrics["mape_percent"],
        "energy_interval_covered_count": sum(
            int(row["energy_interval_covered"]) for row in rows
        ),
        "energy": energy_metrics,
        "runtime": runtime_metrics,
    }
    write_json(METRICS_PATH, payload)
    return rows, payload


def main() -> int:
    _, payload = generate()
    print(
        f"A100 single-GPU training ({payload['configuration_count']} models x "
        f"{payload['trials_per_configuration']} trials): "
        f"energy MAPE {payload['step_energy_mape_percent']:.2f}%, "
        f"coverage {payload['energy_interval_covered_count']}/{payload['configuration_count']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
