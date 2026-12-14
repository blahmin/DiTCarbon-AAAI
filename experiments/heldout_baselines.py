"""Common held-out model-family baseline comparison on L40S.
Implements Section 4.2 (Common held-out evaluation) and Table 3 of the main paper.
"""

from __future__ import annotations

import math
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from ditcarbon.config import load_json
from experiments.common import (
    DATA_DIR,
    RESULTS_DIR,
    read_csv,
    write_csv,
    write_json,
)


FEATURE_FIELDS = [f"feature_{index:02d}" for index in range(1, 25)]
METHODS = ("Energy Scaling Law", "Ridge-Image", "Ridge-ImageVideo", "DiTCarbon")
PREDICTIONS_PATH = RESULTS_DIR / "heldout_baseline_predictions.csv"
METRICS_PATH = RESULTS_DIR / "heldout_baseline_metrics.json"


def _feature_matrix(rows: list[dict[str, str]]) -> np.ndarray:
    return np.asarray(
        [[float(row[field]) for field in FEATURE_FIELDS] for row in rows],
        dtype=float,
    )


def _fit_ridge(
    training_rows: list[dict[str, str]],
    alphas: list[float],
    inner_folds: int,
    seed: int,
) -> dict[str, Any]:
    raw_x = _feature_matrix(training_rows)
    y = np.log(
        np.asarray([float(row["measured_energy_wh"]) for row in training_rows])
    )
    mean = raw_x.mean(axis=0)
    standard_deviation = raw_x.std(axis=0)
    standard_deviation[standard_deviation < 1e-12] = 1.0
    x = (raw_x - mean) / standard_deviation
    splits = list(
        KFold(n_splits=inner_folds, shuffle=True, random_state=seed).split(x)
    )
    losses = [
        [
            float(
                np.mean(
                    (Ridge(alpha=float(alpha)).fit(x[tr], y[tr]).predict(x[va]) - y[va])
                    ** 2
                )
            )
            for tr, va in splits
        ]
        for alpha in alphas
    ]
    alpha = float(alphas[int(np.argmin(np.mean(losses, axis=1)))])
    model = Ridge(alpha=alpha).fit(x, y)
    return {
        "kind": "ridge",
        "alpha": alpha,
        "intercept": float(model.intercept_),
        "coefficients": model.coef_,
        "mean": mean,
        "std": standard_deviation,
    }


def _esl_matrix(rows: list[dict[str, str]], gpu_levels: list[str]) -> np.ndarray:
    return np.asarray(
        [
            [1.0, math.log(float(row["official_style_flops"]))]
            + [float(row["device"] == gpu) for gpu in gpu_levels]
            + [math.log(int(row["height"]) * int(row["width"]) / 256.0)]
            for row in rows
        ],
        dtype=float,
    )


def _fit_esl(training_rows: list[dict[str, str]]) -> dict[str, Any]:
    gpu_levels = sorted({row["device"] for row in training_rows} - {"A100"})
    x = _esl_matrix(training_rows, gpu_levels)
    y = np.log(
        np.asarray([float(row["measured_energy_wh"]) for row in training_rows])
    )
    coefficients = np.linalg.lstsq(x, y, rcond=None)[0]
    return {
        "kind": "esl",
        "gpu_levels": gpu_levels,
        "coefficients": coefficients,
    }


def _predict_model(model: dict[str, Any], rows: list[dict[str, str]]) -> np.ndarray:
    if model["kind"] == "ridge":
        z = (_feature_matrix(rows) - model["mean"]) / model["std"]
        return np.exp(z @ model["coefficients"] + model["intercept"])
    return np.exp(_esl_matrix(rows, model["gpu_levels"]) @ model["coefficients"])


def generate() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    settings = load_json(PACKAGE_ROOT / "configs" / "baselines.json")
    alphas = load_json(PACKAGE_ROOT / "configs" / "ridge_features.json")["alphas"]
    ridge_image_rows = read_csv(DATA_DIR / "ridge_corpus.csv")
    ridge_video_rows = read_csv(DATA_DIR / "ridge_video_corpus.csv")
    esl_rows = read_csv(DATA_DIR / "energy_scaling_corpus.csv")
    test_rows = read_csv(DATA_DIR / "heldout_family_features.csv")
    sample_rows = read_csv(DATA_DIR / "heldout_family_samples.csv")
    ditcarbon_rows = {
        row["cell_id"]: row
        for row in read_csv(RESULTS_DIR / "heldout_family_predictions.csv")
    }

    if len(ridge_image_rows) != 101 or len(ridge_video_rows) != 30:
        raise ValueError("Expected 101 image rows and 30 video rows for fitting")
    if len(esl_rows) != 101 or len(test_rows) != 15:
        raise ValueError("Expected 101 ESL training rows and 15 test rows")

    ridge_image_video_rows = ridge_image_rows + ridge_video_rows
    heldout_families = {row["model_family"] for row in test_rows}
    if heldout_families & {row["model_family"] for row in ridge_image_video_rows}:
        raise AssertionError("Held-out test family present in training corpus")

    samples_by_cell: dict[str, list[float]] = {}
    for row in sample_rows:
        samples_by_cell.setdefault(row["cell_id"], []).append(
            float(row["total_energy_Wh"])
        )
    measured_by_cell = {
        cell_id: statistics.median(values)
        for cell_id, values in samples_by_cell.items()
    }

    inner_folds = int(settings["ridge_inner_folds"])
    seed = int(settings["ridge_random_seed"])
    models = {
        "Energy Scaling Law": _fit_esl(esl_rows),
        "Ridge-Image": _fit_ridge(ridge_image_rows, alphas, inner_folds, seed),
        "Ridge-ImageVideo": _fit_ridge(
            ridge_image_video_rows, alphas, inner_folds, seed
        ),
    }

    image_test = [row for row in test_rows if row["media"] == "image"]
    predictions_by_method: dict[str, dict[str, float]] = {
        "Energy Scaling Law": {
            row["cell_id"]: float(pred)
            for row, pred in zip(
                image_test, _predict_model(models["Energy Scaling Law"], image_test)
            )
        },
        "Ridge-Image": {
            row["cell_id"]: float(pred)
            for row, pred in zip(
                image_test, _predict_model(models["Ridge-Image"], image_test)
            )
        },
        "Ridge-ImageVideo": {
            row["cell_id"]: float(pred)
            for row, pred in zip(
                test_rows, _predict_model(models["Ridge-ImageVideo"], test_rows)
            )
        },
        "DiTCarbon": {
            row["cell_id"]: float(ditcarbon_rows[row["cell_id"]]["predicted_energy_mid"])
            for row in test_rows
        },
    }

    per_cell_rows: list[dict[str, Any]] = []
    for method in METHODS:
        subset = image_test if method in ("Energy Scaling Law", "Ridge-Image") else test_rows
        for row in subset:
            cell_id = row["cell_id"]
            measured = measured_by_cell[cell_id]
            predicted = predictions_by_method[method][cell_id]
            signed_pct = (predicted / measured - 1.0) * 100.0
            per_cell_rows.append(
                {
                    "method": method,
                    "cell_id": cell_id,
                    "family": row["model_family"],
                    "media": row["media"],
                    "measured_energy_wh": measured,
                    "predicted_energy_wh": predicted,
                    "signed_error_percent": signed_pct,
                    "ape_percent": abs(signed_pct),
                }
            )
    write_csv(PREDICTIONS_PATH, per_cell_rows)

    summary_table: list[dict[str, Any]] = []
    for method in METHODS:
        method_rows = [row for row in per_cell_rows if row["method"] == method]
        entry: dict[str, Any] = {"method": method}
        for subset in ("image", "video", "all"):
            sub_rows = [
                row
                for row in method_rows
                if subset == "all" or row["media"] == subset
            ]
            if subset == "all" and len(sub_rows) != 15:
                entry[f"{subset}_mape_percent"] = None
                entry[f"{subset}_count"] = 0
            elif not sub_rows:
                entry[f"{subset}_mape_percent"] = None
                entry[f"{subset}_count"] = 0
            else:
                entry[f"{subset}_mape_percent"] = statistics.fmean(
                    float(row["ape_percent"]) for row in sub_rows
                )
                entry[f"{subset}_count"] = len(sub_rows)
        summary_table.append(entry)

    payload = {
        "evaluation_count": len(test_rows),
        "fitting_counts": {
            "Energy Scaling Law": len(esl_rows),
            "Ridge-Image": len(ridge_image_rows),
            "Ridge-ImageVideo": len(ridge_image_video_rows),
        },
        "ridge_selected_alpha": {
            "Ridge-Image": models["Ridge-Image"]["alpha"],
            "Ridge-ImageVideo": models["Ridge-ImageVideo"]["alpha"],
        },
        "table_3": summary_table,
    }
    write_json(METRICS_PATH, payload)
    return per_cell_rows, payload


def main() -> int:
    _, payload = generate()
    for row in payload["table_3"]:
        img = f"{row['image_mape_percent']:.2f}%" if row["image_mape_percent"] is not None else "---"
        vid = f"{row['video_mape_percent']:.2f}%" if row["video_mape_percent"] is not None else "---"
        pooled = f"{row['all_mape_percent']:.2f}%" if row["all_mape_percent"] is not None else "---"
        print(f"  {row['method']}: Image(9)={img}, Video(6)={vid}, All(15)={pooled}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
