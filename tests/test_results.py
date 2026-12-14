from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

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
from experiments.common import DATA_DIR, REFERENCE_DIR, compare_rows, read_csv, read_json


class PaperResultTests(unittest.TestCase):
    def test_heldout_ridge_tolerance_scope(self) -> None:
        from run_all import _compare_tree

        prefix = "heldout_baselines.energy_mape_percent."
        for metric in ("Ridge-Image.image", "Ridge-ImageVideo.image",
                       "Ridge-ImageVideo.video", "Ridge-ImageVideo.all"):
            self.assertFalse(_compare_tree(1.0 + 4e-10, 1.0, prefix + metric))
            self.assertTrue(_compare_tree(1.0 + 2e-9, 1.0, prefix + metric))
        self.assertTrue(_compare_tree(1.0 + 4e-10, 1.0, prefix + "DiTCarbon.image"))
        self.assertTrue(_compare_tree(14, 15, "heldout_baselines.evaluation_count"))

    def test_table_1_and_repetition_metrics(self) -> None:
        metrics = primary.evaluate(primary.generate_predictions())
        expected = read_json(REFERENCE_DIR / "expected_metrics.json")
        self.assertEqual(metrics["roster"], expected["roster"])
        self.assertEqual(
            metrics["repetition_variability"],
            expected["repetition_variability"],
        )
        for subset in ("development", "l40s", "all"):
            for quantity in ("runtime", "energy"):
                for field in ("mape_percent", "coverage_percent", "bias_percent"):
                    self.assertTrue(
                        math.isclose(
                            metrics["metrics"][subset][quantity][field],
                            expected["primary"][subset][quantity][field],
                            rel_tol=1e-12,
                            abs_tol=1e-12,
                        )
                    )

    def test_primary_cell_equivalence(self) -> None:
        generated = primary.generate_predictions()
        reference = read_csv(REFERENCE_DIR / "primary_predictions.csv")
        differences = compare_rows(
            generated,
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
        self.assertEqual(len(generated), 136)
        self.assertEqual(differences, [])

    def test_table_2_direct_calculation(self) -> None:
        primary.generate_predictions()
        rows, metrics = baselines.generate()
        expected = read_json(REFERENCE_DIR / "expected_metrics.json")["baselines"]
        self.assertEqual(metrics["evaluation_count"], expected["evaluation_count"])
        self.assertEqual(len(rows), 101)
        self.assertTrue(
            all(row["supported_cells"] == 101 for row in metrics["table_2"])
        )
        actual = {
            row["method"]: row["energy_mape_percent"] for row in metrics["table_2"]
        }
        for method, value in expected["energy_mape_percent"].items():
            relative_tolerance = (
                baselines.RIDGE_METRIC_RTOL if method == "Ridge regression" else 1e-12
            )
            absolute_tolerance = (
                baselines.RIDGE_METRIC_ATOL_PERCENT
                if method == "Ridge regression"
                else 1e-12
            )
            self.assertTrue(
                math.isclose(
                    actual[method],
                    value,
                    rel_tol=relative_tolerance,
                    abs_tol=absolute_tolerance,
                )
            )
        self.assertTrue(
            math.isclose(
                metrics["ditcarbon_interval_coverage_percent"],
                expected["ditcarbon_interval_coverage_percent"],
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
        )
        self.assertTrue(
            math.isclose(
                metrics["ditcarbon_median_multiplicative_half_width"],
                expected["ditcarbon_median_multiplicative_half_width"],
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
        )
        self.assertEqual(
            compare_rows(
                rows,
                read_csv(REFERENCE_DIR / "baseline_predictions.csv"),
                id_key="cell_id",
                fields=[
                    "peak_tdp_wh",
                    "fixed_mu_wh",
                    "ridge_wh",
                    "energy_scaling_wh",
                    "mlco2_wh",
                    "ditcarbon_wh",
                    "ditcarbon_lower_wh",
                    "ditcarbon_upper_wh",
                ],
                relative_tolerance=baselines.RIDGE_CELL_RTOL,
                absolute_tolerance=baselines.RIDGE_CELL_ATOL_WH,
            ),
            [],
        )

    def test_common_101_inputs_and_folds(self) -> None:
        measurements = {
            row["cell_id"]: row
            for row in read_csv(DATA_DIR / "primary_measurements.csv")
        }
        workloads = read_json(DATA_DIR / "workload_operators.json")
        ridge_rows = read_csv(DATA_DIR / "ridge_corpus.csv")
        required_workload_fields = {
            "batch_size",
            "frames",
            "hardware_id",
            "height",
            "model",
            "operators",
            "steps",
            "text_tokens",
            "width",
            "workload_id",
        }
        for row in ridge_rows:
            workload_id = measurements[row["primary_cell_id"]]["workload_id"]
            workload = workloads[workload_id]
            self.assertTrue(required_workload_fields <= workload.keys())
            self.assertEqual(
                int(row["recorded_text_tokens"]), int(workload["text_tokens"])
            )

        a10g_sd35 = [
            row
            for row in ridge_rows
            if row["device"] == "A10G"
            and row["model_family"] == "SD3.5-Medium"
        ]
        self.assertEqual(len(a10g_sd35), 7)
        self.assertEqual(
            {int(row["recorded_text_tokens"]) for row in a10g_sd35}, {154}
        )

        primary.generate_predictions()
        rows, metrics = baselines.generate()
        folds = read_csv(PACKAGE_ROOT / "results" / "baseline_fold_details.csv")
        expected_membership = {
            family: sum(row["model_family"] == family for row in ridge_rows)
            for family in {row["model_family"] for row in ridge_rows}
        }
        self.assertEqual(
            {row["heldout_family"]: int(row["test_n"]) for row in folds},
            expected_membership,
        )
        self.assertEqual(len(rows), 101)
        self.assertEqual(
            min(metrics["table_2"], key=lambda row: row["energy_mape_percent"])[
                "method"
            ],
            "DiTCarbon",
        )

    def test_extension_counts_and_metrics(self) -> None:
        quantization_metrics = quantization.evaluate(quantization.generate())
        self.assertEqual(quantization_metrics["configuration_count"], 72)
        self.assertEqual(quantization_metrics["pair_count"], 48)

        settings = parallel_training.load_settings()
        measurements = parallel_training.load_measurements()
        fsdp_predictions = parallel_training.generate_predictions(
            settings, measurements
        )
        fsdp = parallel_training.evaluate_predictions(fsdp_predictions)
        self.assertEqual(fsdp["configuration_count"], 20)
        self.assertAlmostEqual(
            fsdp["step_energy_mape_percent"], 12.721971327867426, places=12
        )
        self.assertEqual(fsdp["energy_interval_covered_count"], 20)

        _, ddp = parallel_training.evaluate_ddp()
        self.assertEqual(ddp["evaluation_count"], 12)
        self.assertAlmostEqual(
            ddp["premium_mape_percent"], 11.28960367718939, places=12
        )
        self.assertEqual(ddp["declared_range_member_count"], 12)
        self.assertEqual(ddp["declared_premium_range_lower"], 1.0)
        self.assertEqual(ddp["declared_premium_range_upper"], 1.35)
        self.assertTrue(ddp["runtime_informed"])

        predictions, inference = parallel_training.evaluate_multi_gpu_inference()
        for row in predictions:
            measured = row["measured_ratio"]
            predicted = math.sqrt(row["predicted_ratio_lower"] * row["predicted_ratio_upper"])
            self.assertAlmostEqual(
                row["absolute_percentage_error_percent"],
                abs(predicted - measured) * 100 / measured,
                places=12,
            )
        self.assertEqual(inference["configuration_count"], 36)
        self.assertAlmostEqual(inference["mape_percent"], 4.318035329838105, places=12)

    def test_tables_4_and_5(self) -> None:
        primary.generate_predictions()
        expected = read_json(REFERENCE_DIR / "expected_metrics.json")
        ablation_metrics = ablation.evaluate(ablation.generate())
        self.assertEqual(
            ablation_metrics["cell_count_per_variant"],
            expected["ablation"]["cell_count_per_variant"],
        )
        for row in ablation_metrics["table_5"]:
            values = expected["ablation"][row["variant"]]
            for field in (
                "runtime_mape_percent",
                "energy_mape_percent",
                "energy_coverage_percent",
            ):
                if field in values:
                    self.assertTrue(
                        math.isclose(
                            row[field],
                            values[field],
                            rel_tol=1e-12,
                            abs_tol=1e-12,
                        )
                    )

        quantization_metrics = quantization.evaluate(quantization.generate())
        for row in quantization_metrics["table_4"]:
            values = expected["quantization"][row["execution_path"]][row["device"]]
            for field, value in values.items():
                if isinstance(value, int):
                    self.assertEqual(row[field], value)
                else:
                    self.assertTrue(
                        math.isclose(
                            row[field],
                            value,
                            rel_tol=1e-12,
                            abs_tol=1e-12,
                        )
                    )

    def test_table_6_and_figure_sources(self) -> None:
        primary.generate_predictions()
        metrics = case_study.generate()
        self.assertEqual(metrics["marketplace_original_screen_count"], 22)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "offers.csv"
            path.write_text("candidate_id\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                case_study.generate_marketplace(offerings_path=path, results_dir=path.parent)
            self.assertFalse((path.parent / "case_study_results.csv").exists())
        self.assertEqual(metrics["figure3_workload_count"], 4)
        self.assertEqual(metrics["figure3_region_count"], 2)
        figure_metrics = make_figures.generate()
        self.assertEqual(figure_metrics["figure_count"], 2)
        for filename in ("figure2.pdf", "figure2.png", "figure3.pdf", "figure3.png"):
            self.assertTrue((PACKAGE_ROOT / "figures" / filename).is_file())

    def test_heldout_families_and_baselines(self) -> None:
        hf = heldout_families.evaluate(heldout_families.generate_predictions())
        expected = read_json(REFERENCE_DIR / "expected_metrics.json")
        self.assertEqual(hf["configuration_count"], 15)
        self.assertEqual(hf["family_count"], 6)
        for subset in ("all", "image", "video"):
            for quantity in ("runtime", "energy"):
                for field in ("mape_percent", "coverage_percent"):
                    self.assertTrue(
                        math.isclose(
                            hf["metrics"][subset][quantity][field],
                            expected["heldout_families"]["metrics"][subset][quantity][field],
                            rel_tol=1e-12,
                            abs_tol=1e-12,
                        )
                    )

        _, hb = heldout_baselines.generate()
        self.assertEqual(hb["evaluation_count"], 15)
        for row in hb["table_3"]:
            exp_row = expected["heldout_baselines"]["energy_mape_percent"][row["method"]]
            for subset, exp_val in exp_row.items():
                self.assertTrue(
                    math.isclose(
                        row[f"{subset}_mape_percent"],
                        exp_val,
                        rel_tol=1e-11,
                        abs_tol=1e-11,
                    )
                )

    def test_a100_single_gpu_training(self) -> None:
        rows, payload = a100_training.generate()
        expected = read_json(REFERENCE_DIR / "expected_metrics.json")["a100_training"]
        self.assertEqual(len(rows), 3)
        self.assertEqual(payload["configuration_count"], expected["configuration_count"])
        self.assertEqual(
            payload["energy_interval_covered_count"],
            expected["energy_interval_covered_count"],
        )
        self.assertTrue(
            math.isclose(
                payload["step_energy_mape_percent"],
                expected["step_energy_mape_percent"],
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
        )


if __name__ == "__main__":
    unittest.main()
