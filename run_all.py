from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

REQUIRED_DEPENDENCIES = {
    "numpy": "NumPy",
    "sklearn": "scikit-learn",
    "matplotlib": "Matplotlib",
}
missing_dependencies = [
    name
    for module, name in REQUIRED_DEPENDENCIES.items()
    if importlib.util.find_spec(module) is None
]
if missing_dependencies:
    print(
        "Missing required dependencies: "
        + ", ".join(missing_dependencies)
        + ". Install them with: python -m pip install -r requirements.txt",
        file=sys.stderr,
    )
    raise SystemExit(2)

from ditcarbon.config import load_json
from experiments import (
    a100_training,
    ablation,
    baselines,
    case_study,
    heldout_baselines,
    heldout_families,
    make_figures,
    parallel_training,
    primary,
    quantization,
)
from experiments.common import (
    DATA_DIR,
    REFERENCE_DIR,
    RESULTS_DIR,
    read_csv,
    read_json,
    write_json,
)


SCHEMAS = {
    "primary_measurements.csv": {
        "cell_id",
        "workload_id",
        "device",
        "model",
        "media",
        "measured_runtime_s",
        "measured_energy_wh",
    },
    "exact_stage_inputs.csv": {
        "workload_id",
        "model_family",
        "exact_text_flops_per_encode",
        "prompt_encode_count",
        "exact_total_text_flops",
        "exact_vae_decoder_flops_per_sample",
        "batch_size",
        "provenance_type",
        "evidence_basis",
    },
    "quantization_measurements.csv": {
        "cell_id",
        "device",
        "backend",
        "recipe",
        "measured_runtime_s",
        "measured_energy_J",
        "workload_key",
        "fused",
    },
    "fsdp_measurements.csv": {
        "configuration_id",
        "model",
        "workload",
        "nproc",
        "measured_step_ms",
        "measured_energy_j_per_step",
    },
    "ddp_measurements.csv": {
        "configuration_id",
        "model",
        "workload",
        "nproc",
        "parameters",
        "measured_compute_ms",
        "measured_energy_j_per_step",
    },
    "multi_gpu_measurements.csv": {
        "configuration_id",
        "arm",
        "model",
        "batch",
        "nproc",
        "measured_energy_j_per_output_n1",
        "measured_energy_j_per_output_n",
    },
    "ridge_corpus.csv": {
        "baseline_id",
        "stable_id",
        "primary_cell_id",
        "device",
        "model_family",
        "media",
        "precision",
        "frames",
        "recorded_text_tokens",
        "measured_energy_wh",
    },
    "energy_scaling_corpus.csv": {
        "scaling_id",
        "primary_cell_id",
        "device",
        "model_family",
        "height",
        "width",
        "official_style_flops",
        "measured_energy_wh",
    },
    "heldout_family_samples.csv": {
        "cell_id",
        "model",
        "model_key",
        "media",
        "height",
        "width",
        "frames",
        "steps",
        "sample",
        "seed",
        "runtime_s",
        "total_energy_J",
        "total_energy_Wh",
    },
    "ridge_video_corpus.csv": {
        "stable_id",
        "device",
        "model_family",
        "media",
        "precision",
        "frames",
        "measured_energy_wh",
    },
    "heldout_family_features.csv": {
        "cell_id",
        "device",
        "model_family",
        "media",
        "height",
        "width",
        "frames",
        "steps",
        "official_style_flops",
    },
    "a100_training_trials.csv": {
        "configuration_id",
        "model",
        "workload",
        "nproc",
        "checkpointing",
        "batch_per_gpu",
        "latent_tokens",
        "text_tokens",
        "seed",
        "measured_energy_j_per_step",
        "measured_step_ms_mean",
    },
}


def validate_inputs() -> dict:
    required = [
        PACKAGE_ROOT / "configs" / "ranges.json",
        PACKAGE_ROOT / "configs" / "workloads.json",
        PACKAGE_ROOT / "configs" / "case_study.json",
        PACKAGE_ROOT / "configs" / "hardware" / "a100_40gb_pcie.json",
        DATA_DIR / "workload_operators.json",
        DATA_DIR / "parallel_workload_operators.json",
        DATA_DIR / "heldout_family_workloads.json",
        REFERENCE_DIR / "expected_metrics.json",
        REFERENCE_DIR / "primary_predictions.csv",
        REFERENCE_DIR / "baseline_predictions.csv",
    ]
    required += [DATA_DIR / name for name in SCHEMAS]
    missing = [
        str(path.relative_to(PACKAGE_ROOT)) for path in required if not path.exists()
    ]
    if missing:
        raise FileNotFoundError("Missing package inputs: " + ", ".join(missing))
    for filename, required_columns in SCHEMAS.items():
        rows = read_csv(DATA_DIR / filename)
        columns = set(rows[0]) if rows else set()
        absent = sorted(required_columns - columns)
        if absent:
            raise ValueError(f"{filename} is missing columns: {absent}")
    if len(read_csv(DATA_DIR / "primary_measurements.csv")) != 136:
        raise ValueError("primary_measurements.csv must contain 136 rows")
    if len(read_csv(DATA_DIR / "exact_stage_inputs.csv")) != 136:
        raise ValueError("exact_stage_inputs.csv must contain 136 rows")
    if len(read_csv(DATA_DIR / "quantization_measurements.csv")) != 72:
        raise ValueError("quantization_measurements.csv must contain 72 rows")
    if len(read_csv(DATA_DIR / "fsdp_measurements.csv")) != 20:
        raise ValueError("fsdp_measurements.csv must contain 20 rows")
    if len(read_csv(DATA_DIR / "multi_gpu_measurements.csv")) != 36:
        raise ValueError("multi_gpu_measurements.csv must contain 36 rows")
    if len(read_csv(DATA_DIR / "ridge_corpus.csv")) != 101:
        raise ValueError("ridge_corpus.csv must contain 101 rows")
    if len(read_csv(DATA_DIR / "energy_scaling_corpus.csv")) != 101:
        raise ValueError("energy_scaling_corpus.csv must contain 101 rows")
    if len(read_csv(DATA_DIR / "heldout_family_samples.csv")) != 45:
        raise ValueError("heldout_family_samples.csv must contain 45 rows")
    if len(read_json(DATA_DIR / "heldout_family_workloads.json")) != 15:
        raise ValueError("heldout_family_workloads.json must contain 15 entries")
    if len(read_csv(DATA_DIR / "ridge_video_corpus.csv")) != 30:
        raise ValueError("ridge_video_corpus.csv must contain 30 rows")
    if len(read_csv(DATA_DIR / "heldout_family_features.csv")) != 15:
        raise ValueError("heldout_family_features.csv must contain 15 rows")
    if len(read_csv(DATA_DIR / "a100_training_trials.csv")) != 9:
        raise ValueError("a100_training_trials.csv must contain 9 rows")
    load_json(PACKAGE_ROOT / "configs" / "ranges.json")
    payload = {
        "validated": True,
        "dependencies": list(REQUIRED_DEPENDENCIES.values()),
    }
    write_json(RESULTS_DIR / "input_validation.json", payload)
    return payload


def _actual_results() -> dict:
    primary_metrics = read_json(RESULTS_DIR / "primary_metrics.json")
    parameter_rows = read_csv(RESULTS_DIR / "parameter_validation.csv")
    baseline_metrics = read_json(RESULTS_DIR / "baseline_metrics.json")
    ablation_metrics = read_json(RESULTS_DIR / "ablation_metrics.json")
    quantization_metrics = read_json(RESULTS_DIR / "quantization_metrics.json")
    extension_metrics = read_json(RESULTS_DIR / "parallel_training_metrics.json")
    heldout_family_metrics = read_json(RESULTS_DIR / "heldout_family_metrics.json")
    heldout_baseline_metrics = read_json(RESULTS_DIR / "heldout_baseline_metrics.json")
    a100_training_metrics = read_json(RESULTS_DIR / "a100_training_metrics.json")
    figure3 = read_csv(RESULTS_DIR / "figure3_source.csv")
    regions = read_csv(RESULTS_DIR / "figure3_regions.csv")

    baseline_map = {
        row["method"]: row["energy_mape_percent"] for row in baseline_metrics["table_2"]
    }
    ablation_map = {}
    for row in ablation_metrics["table_5"]:
        variant = row["variant"]
        values = {
            key: value
            for key, value in row.items()
            if key
            in {
                "runtime_mape_percent",
                "energy_mape_percent",
                "energy_coverage_percent",
            }
            and value is not None
        }
        if variant != "full":
            values["energy_bias_percent"] = ablation_metrics["scores"][variant][
                "energy"
            ]["bias_percent"]
        ablation_map[variant] = values
    quantization_map = {}
    for row in quantization_metrics["table_4"]:
        quantization_map.setdefault(row["execution_path"], {})[row["device"]] = {
            key: row[key]
            for key in (
                "cell_count",
                "energy_mape_percent",
                "energy_coverage_percent",
                "measured_geometric_energy_ratio",
            )
        }
    heldout_baseline_map = {
        row["method"]: {
            subset: row[f"{subset}_mape_percent"]
            for subset in ("image", "video", "all")
            if row[f"{subset}_mape_percent"] is not None
        }
        for row in heldout_baseline_metrics["table_3"]
    }
    return {
        "parameter_validation": {
            "model_count": len(parameter_rows),
            "maximum_absolute_error_percent": max(
                float(row["absolute_error_percent"]) for row in parameter_rows
            ),
        },
        "primary": primary_metrics["metrics"],
        "repetition_variability": primary_metrics["repetition_variability"],
        "roster": primary_metrics["roster"],
        "training_extension": {
            key: extension_metrics["fsdp"][key]
            for key in (
                "configuration_count",
                "step_energy_mape_percent",
                "energy_interval_covered_count",
            )
        },
        "a100_training": {
            "configuration_count": a100_training_metrics["configuration_count"],
            "trials_per_configuration": a100_training_metrics[
                "trials_per_configuration"
            ],
            "step_energy_mape_percent": a100_training_metrics[
                "step_energy_mape_percent"
            ],
            "energy_interval_covered_count": a100_training_metrics[
                "energy_interval_covered_count"
            ],
        },
        "heldout_families": {
            "configuration_count": heldout_family_metrics["configuration_count"],
            "family_count": heldout_family_metrics["family_count"],
            "metrics": heldout_family_metrics["metrics"],
        },
        "heldout_baselines": {
            "evaluation_count": heldout_baseline_metrics["evaluation_count"],
            "fitting_counts": heldout_baseline_metrics["fitting_counts"],
            "energy_mape_percent": heldout_baseline_map,
        },
        "baselines": {
            "evaluation_count": baseline_metrics["evaluation_count"],
            "ditcarbon_interval_coverage_percent": baseline_metrics[
                "ditcarbon_interval_coverage_percent"
            ],
            "ditcarbon_median_multiplicative_half_width": baseline_metrics[
                "ditcarbon_median_multiplicative_half_width"
            ],
            "energy_mape_percent": baseline_map,
        },
        "ablation": {
            "cell_count_per_variant": ablation_metrics["cell_count_per_variant"],
            **ablation_map,
        },
        "quantization": {
            "configuration_count": quantization_metrics["configuration_count"],
            "pair_count": quantization_metrics["pair_count"],
            **quantization_map,
        },
        "parallelism": {
            "multi_gpu_inference_configuration_count": extension_metrics[
                "multi_gpu_inference"
            ]["configuration_count"],
            "multi_gpu_inference_mape_percent": extension_metrics[
                "multi_gpu_inference"
            ]["mape_percent"],
            "multi_gpu_inference_covered_count": extension_metrics[
                "multi_gpu_inference"
            ]["covered_count"],
            "ddp_evaluation_count": extension_metrics["ddp"]["evaluation_count"],
            "ddp_premium_mape_percent": extension_metrics["ddp"][
                "premium_mape_percent"
            ],
            "ddp_declared_range_member_count": extension_metrics["ddp"][
                "declared_range_member_count"
            ],
            "ddp_declared_premium_range_lower": extension_metrics["ddp"][
                "declared_premium_range_lower"
            ],
            "ddp_declared_premium_range_upper": extension_metrics["ddp"][
                "declared_premium_range_upper"
            ],
            "ddp_runtime_informed": extension_metrics["ddp"]["runtime_informed"],
        },
        "figure_3": {
            "workload_lifecycle_mid_g": {
                row["workload_id"]: float(row["lifecycle_mid_g"]) for row in figure3
            },
            "region_lifecycle_mid_g": {
                row["region"]: float(row["lifecycle_mid_g"]) for row in regions
            },
            "region_ratio": float(regions[1]["lifecycle_mid_g"])
            / float(regions[0]["lifecycle_mid_g"]),
        },
    }


def _compare_tree(actual, expected, path: str = "") -> list[str]:
    differences = []
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return [f"{path}: expected an object"]
        for key, value in expected.items():
            next_path = f"{path}.{key}" if path else key
            if key not in actual:
                differences.append(f"{next_path}: missing")
            else:
                differences.extend(_compare_tree(actual[key], value, next_path))
        return differences
    if isinstance(expected, int) and not isinstance(expected, bool):
        if actual != expected:
            differences.append(f"{path}: {actual} != {expected}")
    elif isinstance(expected, float):
        if path in {
            "baselines.energy_mape_percent.Ridge regression",
            "heldout_baselines.energy_mape_percent.Ridge-Image.image",
            "heldout_baselines.energy_mape_percent.Ridge-ImageVideo.image",
            "heldout_baselines.energy_mape_percent.Ridge-ImageVideo.video",
            "heldout_baselines.energy_mape_percent.Ridge-ImageVideo.all",
        }:
            relative_tolerance = baselines.RIDGE_METRIC_RTOL
            absolute_tolerance = baselines.RIDGE_METRIC_ATOL_PERCENT
        else:
            relative_tolerance = 1e-12
            absolute_tolerance = 1e-12
        if not math.isclose(
            float(actual),
            expected,
            rel_tol=relative_tolerance,
            abs_tol=absolute_tolerance,
        ):
            differences.append(f"{path}: {actual} != {expected}")
    elif actual != expected:
        differences.append(f"{path}: {actual!r} != {expected!r}")
    return differences


def compare_expected() -> list[str]:
    expected = read_json(REFERENCE_DIR / "expected_metrics.json")
    differences = _compare_tree(_actual_results(), expected)
    write_json(
        RESULTS_DIR / "metrics_comparison.json",
        {"passed": not differences, "differences": differences},
    )
    return differences


def _require_row_match(payload: dict, name: str) -> dict:
    if not payload["reference_comparison_passed"]:
        differences = payload.get("reference_differences", [])
        raise AssertionError(
            f"{name} differs from its cell-level reference: {differences}"
        )
    return payload


def _run_primary() -> dict:
    primary.validate_parameters()
    return _require_row_match(
        primary.evaluate(primary.generate_predictions()), "primary"
    )


def _run_baselines():
    rows, payload = baselines.generate()
    values = ", ".join(
        f"{row['method']} {row['energy_mape_percent']:.1f}%"
        for row in payload["table_2"]
    )
    print(f"  101-cell energy MAPE: {values}")
    print(
        "  DiTCarbon interval: "
        f"{payload['ditcarbon_interval_coverage_percent']:.1f}% coverage, "
        f"{payload['ditcarbon_median_multiplicative_half_width']:.3f}x "
        "median half-width"
    )
    return rows, payload


def _run_heldout_families() -> dict:
    payload = heldout_families.evaluate(heldout_families.generate_predictions())
    all_metrics = payload["metrics"]["all"]
    print(
        f"  Held-out families ({payload['configuration_count']}): "
        f"runtime {all_metrics['runtime']['mape_percent']:.1f}% "
        f"({all_metrics['runtime']['coverage_percent']:.1f}% cov), "
        f"energy {all_metrics['energy']['mape_percent']:.1f}% "
        f"({all_metrics['energy']['coverage_percent']:.1f}% cov)"
    )
    return payload


def _run_heldout_baselines():
    rows, payload = heldout_baselines.generate()
    summary = ", ".join(
        f"{row['method']} {row['all_mape_percent']:.2f}%"
        for row in payload["table_3"]
        if row["all_mape_percent"] is not None
    )
    print(f"  15-cell pooled energy MAPE: {summary}")
    return rows, payload


def _run_a100_training():
    rows, payload = a100_training.generate()
    print(
        f"  A100 single-GPU training ({payload['configuration_count']} models): "
        f"energy {payload['step_energy_mape_percent']:.1f}% "
        f"({payload['energy_interval_covered_count']}/{payload['configuration_count']} cov)"
    )
    return rows, payload


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    if arguments:
        print(
            "run_all.py does not accept command-line arguments",
            file=sys.stderr,
        )
        return 2
    print("Table 6: SKIPPED (requires authorized external inputs)")
    stages = [
        ("inputs", validate_inputs),
        ("primary", _run_primary),
        ("heldout_families", _run_heldout_families),
        ("baselines", _run_baselines),
        ("heldout_baselines", _run_heldout_baselines),
        (
            "ablation",
            lambda: ablation.evaluate(ablation.generate()),
        ),
        (
            "quantization",
            lambda: quantization.evaluate(quantization.generate()),
        ),
        ("parallel and training", parallel_training.main),
        ("a100_training", _run_a100_training),
        ("case study", case_study.generate),
        ("figures", make_figures.generate),
    ]
    status = []
    for name, action in stages:
        try:
            result = action()
            if isinstance(result, int) and result != 0:
                raise RuntimeError(f"{name} returned {result}")
        except Exception as error:
            status.append((name, False, str(error)))
            print(f"{name}: FAIL")
            print(f"  {error}")
            break
        else:
            status.append((name, True, ""))
            print(f"{name}: PASS")
    if all(passed for _, passed, _ in status) and len(status) == len(stages):
        differences = compare_expected()
        status.append(
            (
                "metrics comparison",
                not differences,
                "; ".join(differences),
            )
        )
        print("metrics comparison: " f"{'PASS' if not differences else 'FAIL'}")
        for difference in differences:
            print(f"  {difference}")
    passed = len(status) == len(stages) + 1 and all(item[1] for item in status)
    print(f"overall: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
