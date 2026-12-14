"""Primary inference evaluation and zero-shot transfer reproduction.
Implements Section 4.1, Table 1, and Figure 2 of the main paper.
"""

from __future__ import annotations

import csv
import math
import statistics
import sys
from collections import Counter
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from ditcarbon.pipeline import predict
from ditcarbon.workload import model_configs, parameter_count
from experiments.common import (
    DATA_DIR,
    REFERENCE_DIR,
    RESULTS_DIR,
    compare_rows,
    metric,
    read_csv,
    write_csv,
    write_json,
)


PREDICTION_PATH = RESULTS_DIR / "primary_predictions.csv"
METRICS_PATH = RESULTS_DIR / "primary_metrics.json"
PARAMETER_PATH = RESULTS_DIR / "parameter_validation.csv"


def validate_parameters() -> list[dict]:
    rows = []
    for model in model_configs():
        estimated = parameter_count(model)
        if estimated != int(model["estimated_parameters"]):
            raise AssertionError(f"parameter term mismatch for {model['model']}")
        reference = int(model["reference_parameters"])
        error = 100.0 * (estimated / reference - 1.0)
        rows.append(
            {
                "model": model["model"],
                "estimated_parameters": estimated,
                "reference_parameters": reference,
                "signed_error_percent": error,
                "absolute_error_percent": abs(error),
            }
        )
    if len(rows) != 12 or max(row["absolute_error_percent"] for row in rows) >= 0.7:
        raise AssertionError("parameter validation failed")
    write_csv(PARAMETER_PATH, rows)
    return rows


def generate_predictions(
    *,
    output_path: Path = PREDICTION_PATH,
) -> list[dict]:
    measurements = read_csv(DATA_DIR / "primary_measurements.csv")
    rows = []
    for measurement in measurements:
        result = predict(measurement["workload_id"])
        rows.append(
            {
                **measurement,
                "power_regime": result["power_regime"],
                "predicted_runtime_lower": result["runtime"]["e2e"]["lower"],
                "predicted_runtime_mid": result["runtime"]["e2e"]["midpoint"],
                "predicted_runtime_upper": result["runtime"]["e2e"]["upper"],
                "predicted_energy_lower": result["energy"]["e2e"]["lower"],
                "predicted_energy_mid": result["energy"]["e2e"]["midpoint"],
                "predicted_energy_upper": result["energy"]["e2e"]["upper"],
            }
        )
    write_csv(output_path, rows)
    return rows


def _scores(rows: list[dict]) -> dict:
    def pair(subset):
        return {
            "runtime": metric(
                subset,
                measured_key="measured_runtime_s",
                midpoint_key="predicted_runtime_mid",
                lower_key="predicted_runtime_lower",
                upper_key="predicted_runtime_upper",
            ),
            "energy": metric(
                subset,
                measured_key="measured_energy_wh",
                midpoint_key="predicted_energy_mid",
                lower_key="predicted_energy_lower",
                upper_key="predicted_energy_upper",
            ),
        }

    scores = {"all": pair(rows)}
    scores["development"] = pair([row for row in rows if row["device"] != "L40S"])
    scores["l40s"] = pair([row for row in rows if row["device"] == "L40S"])
    for device in sorted({row["device"] for row in rows}):
        scores[device] = pair([row for row in rows if row["device"] == device])
    return scores


def evaluate(
    rows: list[dict],
    *,
    metrics_path: Path = METRICS_PATH,
    compare_reference: bool = True,
) -> dict:
    counts = Counter(row["device"] for row in rows)
    roster = {
        "primary": len(rows),
        "development": sum(row["device"] != "L40S" for row in rows),
        "l40s": sum(row["device"] == "L40S" for row in rows),
        "image": sum(row["media"] == "image" for row in rows),
        "video": sum(row["media"] == "video" for row in rows),
        "devices": dict(sorted(counts.items())),
    }
    expected_roster = {
        "primary": 136,
        "development": 107,
        "l40s": 29,
        "image": 106,
        "video": 30,
        "devices": {"A100": 36, "A10G": 25, "H100": 41, "L40S": 29, "V100": 5},
    }
    if roster != expected_roster:
        raise AssertionError(f"primary roster mismatch: {roster}")
    differences = []
    if compare_reference:
        reference = read_csv(REFERENCE_DIR / "primary_predictions.csv")
        differences = compare_rows(
            rows,
            reference,
            id_key="cell_id",
            fields=[
                "predicted_runtime_lower",
                "predicted_runtime_mid",
                "predicted_runtime_upper",
                "predicted_energy_lower",
                "predicted_energy_mid",
                "predicted_energy_upper",
            ],
        )
    repetition_rows = read_csv(DATA_DIR / "repetition_summaries.csv")
    runtime_cv = sorted(float(row["runtime_cv_percent"]) for row in repetition_rows)
    energy_cv = sorted(float(row["energy_cv_percent"]) for row in repetition_rows)
    repetition = {
        "count": len(repetition_rows),
        "runtime_cv_median_percent": statistics.median(runtime_cv),
        "runtime_cv_p90_percent": runtime_cv[math.ceil(0.9 * len(runtime_cv)) - 1],
        "energy_cv_median_percent": statistics.median(energy_cv),
        "energy_cv_p90_percent": energy_cv[math.ceil(0.9 * len(energy_cv)) - 1],
    }
    payload = {
        "roster": roster,
        "metrics": _scores(rows),
        "repetition_variability": repetition,
        "reference_comparison_passed": not differences,
        "reference_comparison_performed": compare_reference,
        "reference_differences": differences,
    }
    write_json(metrics_path, payload)
    return payload


def main() -> int:
    parameter_rows = validate_parameters()
    predictions = generate_predictions()
    evaluation = evaluate(predictions)
    print(f"Parameter models: {len(parameter_rows)}")
    print(f"Primary configurations: {len(predictions)}")
    print(
        "Runtime / energy MAPE: "
        f"{evaluation['metrics']['all']['runtime']['mape_percent']:.2f}% / "
        f"{evaluation['metrics']['all']['energy']['mape_percent']:.2f}%"
    )
    passed = evaluation["reference_comparison_passed"]
    print(f"Primary reference comparison: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
