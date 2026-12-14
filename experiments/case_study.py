"""Marketplace and regional decision-support evaluation for DiTCarbon.
Implements Section 5, Table 6, and Figure 3 of the main paper.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from ditcarbon.pipeline import load_workload, predict
from experiments.common import (
    DATA_DIR,
    RESULTS_DIR,
    read_csv,
    write_csv,
    write_json,
)
from ditcarbon.config import load_json


def _grid_factors() -> dict[tuple[str, str], float]:
    return {
        (row["country"], row["state_or_subregion"]): float(row["factor_value"])
        for row in read_csv(DATA_DIR / "grid_factors.csv")
    }


def _is_true(value: str) -> bool:
    return value.strip().lower() == "true"


def _select_offerings(offerings: list[dict], settings: dict) -> list[dict]:
    """Check eligibility within the five preselected offers from the original 22."""
    eligible = [
        row
        for row in offerings
        if _is_true(row["verified"])
        and float(row["reliability_percent"]) >= 99.0
        and int(row["minimum_duration_days"]) >= 7
        and _is_true(row["vram_sufficient"])
        and _is_true(row["execution_path_compatible"])
        and _is_true(row["profile_ready"])
        and row["hardware_id"]
    ]
    selected_ids = set()
    for gpu_class in settings["cross_gpu_classes"]:
        candidates = [row for row in eligible if row["gpu_class"] == gpu_class]
        chosen = min(
            candidates,
            key=lambda row: (
                float(row["hourly_rate_usd"]),
                -float(row["reliability_percent"]),
                row["candidate_id"],
            ),
        )
        selected_ids.add(chosen["candidate_id"])
    controlled_gpu = settings["controlled_region_gpu"]
    for country in settings["controlled_region_countries"]:
        candidates = [
            row
            for row in eligible
            if row["gpu_class"] == controlled_gpu and row["country"] == country
        ]
        chosen = min(
            candidates,
            key=lambda row: (
                float(row["hourly_rate_usd"]),
                -float(row["reliability_percent"]),
                row["candidate_id"],
            ),
        )
        selected_ids.add(chosen["candidate_id"])
    selected = [dict(row) for row in offerings if row["candidate_id"] in selected_ids]
    for index, row in enumerate(selected, 1):
        row["offering_id"] = f"offering_{index:02d}"
    return selected


def generate_marketplace(
    *,
    offerings_path: Path,
    results_dir: Path,
) -> tuple[list[dict], int]:
    settings = load_json(PACKAGE_ROOT / "configs" / "case_study.json")
    workload_settings = load_json(PACKAGE_ROOT / "configs" / "workloads.json")[
        "marketplace"
    ]
    workload = load_workload(workload_settings["source_workload_id"])
    workload["dtype"] = workload_settings["dtype"]
    factors = _grid_factors()
    output_path = results_dir / "case_study_results.csv"
    if any(path.resolve().is_relative_to(PACKAGE_ROOT) for path in (offerings_path, output_path)):
        raise ValueError("Keep Table 6 inputs and outputs outside the repository")
    if offerings_path.resolve() == output_path.resolve():
        raise ValueError("Table 6 output would overwrite the input")
    offerings = read_csv(offerings_path)
    # Bind the replay to the five archived rows in table order.
    digest = hashlib.sha256(json.dumps(offerings, sort_keys=True).encode()).hexdigest()
    if len(offerings) != 5 or digest != "5ee218c958ede078c403676103216b0ab64ed0ebe3d710a94d5ea1c5aec918b8":
        raise ValueError("Expected the authorized five-row July 22 extract")
    selected = _select_offerings(offerings, settings)
    rows = []
    for offering in selected:
        grid_intensity = factors[(offering["country"], offering["region_or_state"])]
        result = predict(
            workload,
            hardware=offering["hardware_id"],
            carbon_inputs={
                "pue": float(settings["pue"]),
                "grid_intensity_g_per_kwh": grid_intensity,
            },
        )
        output = {}
        for endpoint, label in (
            ("lower", "lo"),
            ("midpoint", "mid"),
            ("upper", "hi"),
        ):
            runtime = result["runtime"]["e2e"][endpoint]
            energy = result["energy"]["e2e"][endpoint]
            carbon = result["carbon"][endpoint]
            cost = runtime / 3600.0 * float(offering["hourly_rate_usd"])
            output.update(
                {
                    f"runtime_{label}_s_per_output": runtime,
                    f"cost_{label}_usd_per_output": cost,
                    f"cost_{label}_usd_per_1000": cost * 1000.0,
                    f"cost_{label}_usd_per_million": cost * 1_000_000.0,
                    f"device_energy_{label}_wh_per_output": energy,
                    f"operational_carbon_{label}_g_per_output": carbon["operational_g"],
                    f"embodied_carbon_{label}_g_per_output": carbon["embodied_g"],
                    f"lifecycle_carbon_{label}_g_per_output": carbon["lifecycle_g"],
                    f"lifecycle_carbon_{label}_kg_per_million": carbon["lifecycle_g"]
                    * 1000.0,
                    f"lifecycle_carbon_{label}_tonnes_per_billion": carbon[
                        "lifecycle_g"
                    ]
                    * 1000.0,
                }
            )
        output["offering_id"] = offering["offering_id"]
        rows.append(output)
    if len(rows) != 5:
        raise ValueError("Expected five eligible offerings")
    write_csv(output_path, rows)
    return rows, len(offerings)


def generate_figure3_sources(
    *,
    results_dir: Path = RESULTS_DIR,
) -> tuple[list[dict], list[dict]]:
    settings = load_json(PACKAGE_ROOT / "configs" / "workloads.json")["figure_3"]
    workload_ids = settings["workloads"]
    pue = float(settings["pue"])
    grid_intensity = float(settings["grid_intensity_g_per_kwh"])
    measurements = {
        row["cell_id"]: row for row in read_csv(DATA_DIR / "primary_measurements.csv")
    }
    rows = []
    for order, (name, cell_id) in enumerate(workload_ids.items()):
        measurement = measurements[cell_id]
        result = predict(
            measurement["workload_id"],
            carbon_inputs={
                "pue": pue,
                "grid_intensity_g_per_kwh": grid_intensity,
            },
        )
        energy = result["energy"]
        operational_scale = grid_intensity / 1000.0
        midpoint_energy = energy["e2e"]["midpoint"]
        carbon = result["carbon"]["midpoint"]
        row = {
            "order": order,
            "workload_id": name,
            "model": measurement["model"],
            "resolution": f"{measurement['height']}x{measurement['width']}",
            "frames": measurement["frames"],
            "steps": measurement["steps"],
            "batch": measurement["batch"],
            "grid_intensity_g_per_kwh": grid_intensity,
            "pue": pue,
            "predicted_runtime_mid_s": result["runtime"]["e2e"]["midpoint"],
            "predicted_device_energy_mid_wh": midpoint_energy,
            "text_encoder_g": energy["text_encoder"]["midpoint"] * operational_scale,
            "denoiser_g": energy["denoiser"]["midpoint"] * operational_scale,
            "vae_decode_g": energy["vae"]["midpoint"] * operational_scale,
            "pue_overhead_g": midpoint_energy * (pue - 1.0) * operational_scale,
            "embodied_g": carbon["embodied_g"],
            "lifecycle_mid_g": carbon["lifecycle_g"],
            "lifecycle_lo_g": result["carbon"]["lower"]["lifecycle_g"],
            "lifecycle_hi_g": result["carbon"]["upper"]["lifecycle_g"],
            "primary_cell_id": cell_id,
        }
        rows.append(row)
    write_csv(results_dir / "figure3_source.csv", rows)

    regions = []
    for region in read_csv(DATA_DIR / "region_factors.csv"):
        scenario = predict(
            measurements[workload_ids["pixart_sigma_1024"]]["workload_id"],
            carbon_inputs={
                "pue": 1.10,
                "grid_intensity_g_per_kwh": float(region["grid_intensity_g_per_kwh"]),
            },
        )
        regions.append(
            {
                "region": region["region"],
                "lifecycle_mid_g": scenario["carbon"]["midpoint"]["lifecycle_g"],
                "lifecycle_lower_g": scenario["carbon"]["lower"]["lifecycle_g"],
                "lifecycle_upper_g": scenario["carbon"]["upper"]["lifecycle_g"],
            }
        )
    write_csv(results_dir / "figure3_regions.csv", regions)
    return rows, regions


def generate(
    *,
    results_dir: Path = RESULTS_DIR,
) -> dict:
    figure_rows, region_rows = generate_figure3_sources(results_dir=results_dir)
    payload = {
        "one_shot_stage_source": "graph_derived",
        "marketplace_original_screen_count": 22,
        "marketplace_scope": "Table 6 excluded from default replay",
        "figure3_workload_count": len(figure_rows),
        "figure3_region_count": len(region_rows),
    }
    write_json(results_dir / "case_study_metrics.json", payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offerings", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.offerings and args.output_dir:
        rows, _ = generate_marketplace(offerings_path=args.offerings, results_dir=args.output_dir)
        print(f"Table 6 predictions: {len(rows)}")
        return 0
    if args.offerings or args.output_dir:
        parser.error("Supply both --offerings and --output-dir for Table 6")
    print("Table 6: SKIPPED (requires authorized external inputs)")
    payload = generate()
    print(f"Figure 3 workloads: {payload['figure3_workload_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
