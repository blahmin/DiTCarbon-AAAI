"""Component-ablation reproduction for DiTCarbon.
Implements Section 4.5 and Table 5 of the main paper.
"""

from __future__ import annotations

import sys
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from ditcarbon.pipeline import predict
from experiments.common import (
    RESULTS_DIR,
    metric,
    read_csv,
    write_csv,
    write_json,
)


VARIANTS = [
    "full",
    "compute_only",
    "no_launch",
    "no_wave_fill",
    "single_phase_power",
]


def generate() -> list[dict]:
    primary = read_csv(RESULTS_DIR / "primary_predictions.csv")
    development = [row for row in primary if row["device"] != "L40S"]
    if len(development) != 107:
        raise AssertionError("primary predictions must contain 107 development cells")
    rows = []
    for variant in VARIANTS:
        for source in development:
            result = predict(
                source["workload_id"],
                variant=variant,
            )
            rows.append(
                {
                    "variant": variant,
                    "cell_id": source["cell_id"],
                    "measured_runtime_s": source["measured_runtime_s"],
                    "measured_energy_wh": source["measured_energy_wh"],
                    "predicted_runtime_mid_s": result["runtime"]["e2e"]["midpoint"],
                    "predicted_runtime_lower_s": result["runtime"]["e2e"]["lower"],
                    "predicted_runtime_upper_s": result["runtime"]["e2e"]["upper"],
                    "predicted_energy_mid_wh": result["energy"]["e2e"]["midpoint"],
                    "predicted_energy_lower_wh": result["energy"]["e2e"]["lower"],
                    "predicted_energy_upper_wh": result["energy"]["e2e"]["upper"],
                }
            )
    write_csv(RESULTS_DIR / "ablation_predictions.csv", rows)
    return rows


def evaluate(rows: list[dict]) -> dict:
    scores = {}
    for variant in VARIANTS:
        subset = [row for row in rows if row["variant"] == variant]
        scores[variant] = {
            "runtime": metric(
                subset,
                measured_key="measured_runtime_s",
                midpoint_key="predicted_runtime_mid_s",
                lower_key="predicted_runtime_lower_s",
                upper_key="predicted_runtime_upper_s",
            ),
            "energy": metric(
                subset,
                measured_key="measured_energy_wh",
                midpoint_key="predicted_energy_mid_wh",
                lower_key="predicted_energy_lower_wh",
                upper_key="predicted_energy_upper_wh",
            ),
        }
    full_energy = scores["full"]["energy"]["mape_percent"]
    table = []
    for variant in VARIANTS:
        table.append(
            {
                "variant": variant,
                "runtime_mape_percent": (
                    None
                    if variant == "single_phase_power"
                    else scores[variant]["runtime"]["mape_percent"]
                ),
                "runtime_coverage_percent": (
                    None
                    if variant == "single_phase_power"
                    else scores[variant]["runtime"]["coverage_percent"]
                ),
                "energy_mape_percent": scores[variant]["energy"]["mape_percent"],
                "energy_coverage_percent": scores[variant]["energy"][
                    "coverage_percent"
                ],
                "energy_mape_change_points": (
                    scores[variant]["energy"]["mape_percent"] - full_energy
                ),
            }
        )
    payload = {
        "cell_count_per_variant": 107,
        "scores": scores,
        "table_5": table,
    }
    write_json(RESULTS_DIR / "ablation_metrics.json", payload)
    return payload


def main() -> int:
    rows = generate()
    evaluate(rows)
    print("Ablation configurations: 107 x 5")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
