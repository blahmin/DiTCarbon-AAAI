"""Common-subset baseline evaluation for DiTCarbon.
Implements Section 4.2 and Table 2 of the main paper.
"""

from __future__ import annotations

import math
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from ditcarbon.config import load_json
from experiments.common import (
    DATA_DIR,
    REFERENCE_DIR,
    RESULTS_DIR,
    compare_rows,
    read_csv,
    write_csv,
    write_json,
)


RIDGE_CELL_ATOL_WH = 1e-8
RIDGE_CELL_RTOL = 1e-11
RIDGE_METRIC_ATOL_PERCENT = 1e-9
RIDGE_METRIC_RTOL = 1e-11


def _feature_fields() -> list[str]:
    return [f"feature_{index:02d}" for index in range(1, 25)]


def ridge_predictions(
    rows: list[dict], settings: dict
) -> tuple[dict[str, float], dict[str, dict]]:
    features = _feature_fields()
    alphas = load_json(PACKAGE_ROOT / "configs/ridge_features.json")["alphas"]
    predictions = {}
    folds_by_family = {}
    for family in sorted({row["model_family"] for row in rows}):
        training = [row for row in rows if row["model_family"] != family]
        testing = [row for row in rows if row["model_family"] == family]
        raw_x = np.asarray(
            [[float(row[field]) for field in features] for row in training]
        )
        raw_test = np.asarray(
            [[float(row[field]) for field in features] for row in testing]
        )
        mean = raw_x.mean(axis=0)
        standard_deviation = raw_x.std(axis=0)
        standard_deviation[standard_deviation < 1e-12] = 1.0
        x = (raw_x - mean) / standard_deviation
        x_test = (raw_test - mean) / standard_deviation
        y = np.log(np.asarray([float(row["measured_energy_wh"]) for row in training]))
        scores = []
        for alpha in alphas:
            errors = []
            folds = KFold(
                n_splits=int(settings["ridge_inner_folds"]),
                shuffle=True,
                random_state=int(settings["ridge_random_seed"]),
            )
            for train_index, validation_index in folds.split(x):
                model = Ridge(alpha=float(alpha)).fit(x[train_index], y[train_index])
                errors.append(
                    np.mean(
                        (model.predict(x[validation_index]) - y[validation_index]) ** 2
                    )
                )
            scores.append(float(np.mean(errors)))
        alpha = float(alphas[int(np.argmin(scores))])
        model = Ridge(alpha=alpha).fit(x, y)
        for row, prediction in zip(testing, np.exp(model.predict(x_test))):
            predictions[row["baseline_id"]] = float(prediction)
        folds_by_family[family] = {
            "heldout_family": family,
            "test_n": len(testing),
            "train_n": len(training),
            "ridge_alpha": alpha,
        }
    return predictions, folds_by_family


def fixed_mu_predictions(
    rows: list[dict], primary: dict[str, dict]
) -> tuple[dict[str, float], dict[str, float]]:
    predictions = {}
    fold_efficiency = {}
    for family in sorted({row["model_family"] for row in rows}):
        training = [row for row in rows if row["model_family"] != family]
        efficiencies = []
        for row in training:
            peak_runtime = math.exp(float(row["feature_01"])) / math.exp(
                float(row["feature_11"])
            )
            measured_runtime = float(
                primary[row["primary_cell_id"]]["measured_runtime_s"]
            )
            efficiencies.append(peak_runtime / measured_runtime)
        efficiency = math.exp(statistics.fmean(math.log(x) for x in efficiencies))
        fold_efficiency[family] = efficiency
        for row in rows:
            if row["model_family"] != family:
                continue
            peak_energy = (
                math.exp(float(row["feature_01"]))
                / math.exp(float(row["feature_11"]))
                * math.exp(float(row["feature_13"]))
                / 3600.0
            )
            predictions[row["baseline_id"]] = peak_energy / efficiency
    return predictions, fold_efficiency


def energy_scaling_predictions(rows: list[dict]) -> dict[str, float]:
    predictions = {}
    for family in sorted({row["model_family"] for row in rows}):
        training = [row for row in rows if row["model_family"] != family]
        testing = [row for row in rows if row["model_family"] == family]
        gpu_levels = sorted({row["device"] for row in training} - {"A100"})

        def features(row):
            values = [1.0, math.log(float(row["official_style_flops"]))]
            values += [float(row["device"] == device) for device in gpu_levels]
            values.append(math.log(int(row["height"]) * int(row["width"]) / 256.0))
            return values

        x = np.asarray([features(row) for row in training])
        y = np.log([float(row["measured_energy_wh"]) for row in training])
        coefficients = np.linalg.lstsq(x, y, rcond=None)[0]
        predicted = np.exp(
            np.asarray([features(row) for row in testing]) @ coefficients
        )
        for row, value in zip(testing, predicted):
            predictions[row["primary_cell_id"]] = float(value)
    return predictions


def _mape(rows: list[dict], field: str) -> float:
    return statistics.fmean(
        abs(float(row[field]) / float(row["measured_energy_wh"]) - 1.0) * 100.0
        for row in rows
    )


def _validate_corpus(
    ridge_rows: list[dict],
    scaling_rows: list[dict],
    primary: dict[str, dict],
) -> None:
    if len(ridge_rows) != 101 or len(scaling_rows) != 101:
        raise AssertionError("the baseline corpus must contain 101 rows")
    expected_devices = Counter({"A10G": 25, "A100": 23, "H100": 27, "L40S": 26})
    if Counter(row["device"] for row in ridge_rows) != expected_devices:
        raise AssertionError("the 101-cell device distribution changed")
    if any(
        row["media"] != "image" or row["precision"] != "bf16" or int(row["frames"]) != 1
        for row in ridge_rows
    ):
        raise AssertionError("the baseline corpus must contain only BF16 images")
    ridge_ids = {row["primary_cell_id"] for row in ridge_rows}
    scaling_ids = {row["primary_cell_id"] for row in scaling_rows}
    if ridge_ids != scaling_ids or len(ridge_ids) != 101:
        raise AssertionError("all baseline methods must use the same 101 cells")
    for row in ridge_rows:
        primary_row = primary[row["primary_cell_id"]]
        if not math.isclose(
            float(row["measured_energy_wh"]),
            float(primary_row["measured_energy_wh"]),
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise AssertionError(
                f"measured energy changed for {row['primary_cell_id']}"
            )


def generate(*, compare_reference: bool = True) -> tuple[list[dict], dict]:
    settings = load_json(PACKAGE_ROOT / "configs" / "baselines.json")
    ridge_rows = read_csv(DATA_DIR / "ridge_corpus.csv")
    primary_rows = {
        row["cell_id"]: row for row in read_csv(RESULTS_DIR / "primary_predictions.csv")
    }
    scaling_rows = read_csv(DATA_DIR / "energy_scaling_corpus.csv")
    _validate_corpus(ridge_rows, scaling_rows, primary_rows)

    ridge, ridge_folds = ridge_predictions(ridge_rows, settings)
    fixed, fixed_folds = fixed_mu_predictions(ridge_rows, primary_rows)
    scaling = energy_scaling_predictions(scaling_rows)

    rows = []
    for row in ridge_rows:
        primary_id = row["primary_cell_id"]
        primary = primary_rows[primary_id]
        peak = (
            math.exp(float(row["feature_01"]))
            / math.exp(float(row["feature_11"]))
            * math.exp(float(row["feature_13"]))
            / 3600.0
        )
        mlco2 = (
            float(primary["measured_runtime_s"])
            * float(settings["mlco2_power_w"][row["device"]])
            / 3600.0
        )
        rows.append(
            {
                "cell_id": primary_id,
                "stable_id": row["stable_id"],
                "device": row["device"],
                "model_family": row["model_family"],
                "measured_energy_wh": row["measured_energy_wh"],
                "peak_tdp_wh": peak,
                "fixed_mu_wh": fixed[row["baseline_id"]],
                "ridge_wh": ridge[row["baseline_id"]],
                "energy_scaling_wh": scaling[primary_id],
                "mlco2_wh": mlco2,
                "ditcarbon_wh": primary["predicted_energy_mid"],
                "ditcarbon_lower_wh": primary["predicted_energy_lower"],
                "ditcarbon_upper_wh": primary["predicted_energy_upper"],
            }
        )
    write_csv(RESULTS_DIR / "baseline_predictions.csv", rows)

    fold_rows = []
    for family in sorted(ridge_folds):
        fold = dict(ridge_folds[family])
        fold["fixed_mu_bar"] = fixed_folds[family]
        fold_rows.append(fold)
    write_csv(RESULTS_DIR / "baseline_fold_details.csv", fold_rows)

    differences = []
    if compare_reference:
        reference = read_csv(REFERENCE_DIR / "baseline_predictions.csv")
        fields = [
            "peak_tdp_wh",
            "fixed_mu_wh",
            "energy_scaling_wh",
            "mlco2_wh",
            "ditcarbon_wh",
            "ditcarbon_lower_wh",
            "ditcarbon_upper_wh",
        ]
        differences = compare_rows(
            rows,
            reference,
            id_key="cell_id",
            fields=fields,
            relative_tolerance=1e-12,
            absolute_tolerance=1e-12,
        )
        differences += compare_rows(
            rows,
            reference,
            id_key="cell_id",
            fields=["ridge_wh"],
            relative_tolerance=RIDGE_CELL_RTOL,
            absolute_tolerance=RIDGE_CELL_ATOL_WH,
        )
    if differences:
        raise AssertionError(
            "baseline predictions differ from reference values: "
            + "; ".join(differences)
        )

    methods = [
        ("Peak/TDP", "peak_tdp_wh"),
        ("Fixed-mu", "fixed_mu_wh"),
        ("Ridge regression", "ridge_wh"),
        ("Energy Scaling Law", "energy_scaling_wh"),
        ("MLCO2", "mlco2_wh"),
        ("DiTCarbon", "ditcarbon_wh"),
    ]
    table = [
        {
            "method": method,
            "supported_cells": 101,
            "energy_mape_percent": _mape(rows, field),
        }
        for method, field in methods
    ]
    coverage = 100.0 * statistics.fmean(
        float(row["ditcarbon_lower_wh"])
        <= float(row["measured_energy_wh"])
        <= float(row["ditcarbon_upper_wh"])
        for row in rows
    )
    half_width = statistics.median(
        math.sqrt(float(row["ditcarbon_upper_wh"]) / float(row["ditcarbon_lower_wh"]))
        for row in rows
    )
    payload = {
        "evaluation_count": 101,
        "device_distribution": {
            "A10G": 25,
            "A100": 23,
            "H100": 27,
            "L40S": 26,
        },
        "eligibility": "all BF16 image configurations excluding V100",
        "table_2": table,
        "ditcarbon_interval_coverage_percent": coverage,
        "ditcarbon_median_multiplicative_half_width": half_width,
        "fold_count": len(fold_rows),
        "reference_comparison_passed": not differences,
        "reference_comparison_performed": compare_reference,
        "reference_differences": differences,
    }
    write_json(RESULTS_DIR / "baseline_metrics.json", payload)
    return rows, payload


def main() -> int:
    _, payload = generate()
    print(f"Baseline configurations: {payload['evaluation_count']}")
    for row in payload["table_2"]:
        print(f"{row['method']}: {row['energy_mape_percent']:.2f}%")
    print(
        "DiTCarbon interval: "
        f"{payload['ditcarbon_interval_coverage_percent']:.1f}% coverage, "
        f"{payload['ditcarbon_median_multiplicative_half_width']:.3f}x "
        "median half-width"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
