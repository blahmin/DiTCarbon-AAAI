from __future__ import annotations

import copy
import json
import math
import sys
import unittest
from collections import Counter
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from ditcarbon.pipeline import load_workload, load_ranges, predict
from ditcarbon.workload import (
    graph_stage_input,
    load_exact_stage_inputs,
    token_count,
)
from experiments import parallel_training, quantization
from experiments.common import DATA_DIR, read_csv


class GraphDerivedStageTests(unittest.TestCase):
    def test_explicit_class_conditional_stages(self) -> None:
        workload = load_workload("workload_132")
        stages = graph_stage_input(workload)
        self.assertEqual(stages["exact_total_text_flops"], 0)
        self.assertEqual(
            predict("workload_132"), predict({**workload, "graph_stage_inputs": stages})
        )
        for key in ("batch_size", "exact_vae_decoder_flops_per_sample"):
            with self.assertRaises(ValueError):
                predict({**workload, "graph_stage_inputs": {**stages, key: 0}})
        conditioned = load_workload("workload_001")
        for total in (0, 1):
            with self.assertRaises(ValueError):
                predict({**conditioned, "graph_stage_inputs": {
                    **graph_stage_input(conditioned), "exact_total_text_flops": total
                }})

    def test_stage_inventory_is_complete_and_traceable(self) -> None:
        records = load_exact_stage_inputs()
        self.assertEqual(len(records), 136)
        self.assertEqual(
            Counter(row["provenance_type"] for row in records.values()),
            Counter({"frozen": 118, "deterministic_meta_rebuild": 18}),
        )
        measurements = {
            row["workload_id"]: row
            for row in read_csv(DATA_DIR / "primary_measurements.csv")
        }
        self.assertEqual(set(records), set(measurements))
        for workload_id, record in records.items():
            workload = load_workload(workload_id)
            self.assertEqual(record, graph_stage_input(workload))
            self.assertEqual(
                record["exact_total_text_flops"],
                record["exact_text_flops_per_encode"]
                * record["prompt_encode_count"]
                * record["batch_size"],
            )
            self.assertGreater(record["exact_vae_decoder_flops_per_sample"], 0)

    def test_l40s_stage_inputs_are_frozen_graph_evidence(self) -> None:
        records = load_exact_stage_inputs()
        measurements = read_csv(DATA_DIR / "primary_measurements.csv")
        l40s = [
            records[row["workload_id"]]
            for row in measurements
            if row["device"] == "L40S"
        ]
        self.assertEqual(len(l40s), 29)
        self.assertTrue(all(row["provenance_type"] == "frozen" for row in l40s))
        self.assertTrue(
            all(
                row["evidence_basis"] == "frozen_graph_and_configuration"
                for row in l40s
            )
        )

    def test_missing_stage_id_raises_clear_key_error(self) -> None:
        workload = load_workload("workload_001")
        workload["workload_id"] = "missing_workload"
        with self.assertRaisesRegex(KeyError, "missing_workload"):
            graph_stage_input(workload)

    def test_primary_prediction_ignores_measurement_labels(self) -> None:
        measurement = read_csv(DATA_DIR / "primary_measurements.csv")[0]
        original = predict(measurement["workload_id"])
        mutated = copy.deepcopy(measurement)
        mutated["measured_runtime_s"] = "999999"
        mutated["measured_energy_wh"] = "999999"
        changed = predict(mutated["workload_id"])
        self.assertEqual(original, changed)

    def test_quantization_prediction_accepts_features_only(self) -> None:
        measurement = read_csv(DATA_DIR / "quantization_measurements.csv")[0]
        with (DATA_DIR / "quantization_operators.json").open(
            encoding="utf-8"
        ) as handle:
            operators = json.load(handle)[measurement["cell_id"]]
        cell = dict(measurement)
        cell["fused"] = cell["fused"] == "True"
        cell["head_dim"] = int(float(cell["head_dim"]))
        features = quantization.prediction_features(cell)
        original = quantization.predict_cell(features, operators)
        mutated = {**cell, "measured_runtime_s": 999999.0}
        mutated["measured_energy_J"] = 999999.0
        self.assertEqual(
            original,
            quantization.predict_cell(
                quantization.prediction_features(mutated),
                operators,
            ),
        )

    def test_fsdp_generator_strips_measurement_labels(self) -> None:
        settings = parallel_training.load_settings()
        measurement = parallel_training.load_measurements()[0]
        original = parallel_training.generate_predictions(settings, [measurement])[0]
        mutated = copy.deepcopy(measurement)
        mutated["measured_step_ms"] *= 1000.0
        mutated["measured_energy_j_per_step"] *= 1000.0
        changed = parallel_training.generate_predictions(settings, [mutated])[0]
        for field in parallel_training.PREDICTED_FLOAT_FIELDS:
            self.assertEqual(original[field], changed[field])

    def test_ddp_is_runtime_informed_but_energy_label_independent(self) -> None:
        ranges = load_ranges()
        parallel_ranges = ranges["parallelism"]
        interconnect = ranges["training"]["interconnect"]
        measurement = next(
            row
            for row in read_csv(DATA_DIR / "ddp_measurements.csv")
            if int(row["nproc"]) > 1
        )
        features = parallel_training._ddp_features(measurement)
        original = parallel_training._runtime_informed_ddp_premium(
            features, parallel_ranges, interconnect
        )
        energy_mutation = {
            **measurement,
            "measured_energy_j_per_step": 999999.0,
        }
        self.assertEqual(
            original,
            parallel_training._runtime_informed_ddp_premium(
                parallel_training._ddp_features(energy_mutation),
                parallel_ranges,
                interconnect,
            ),
        )
        runtime_mutation = {
            **features,
            "measured_compute_ms": 2.0 * float(features["measured_compute_ms"]),
        }
        self.assertFalse(
            math.isclose(
                original,
                parallel_training._runtime_informed_ddp_premium(
                    runtime_mutation, parallel_ranges, interconnect
                ),
            )
        )
        self.assertTrue(
            parallel_training._is_declared_ddp_premium_member(1.20, parallel_ranges)
        )
        narrowed = copy.deepcopy(parallel_ranges)
        narrowed["ddp_declared_premium_range"] = [1.0, 1.1]
        self.assertFalse(
            parallel_training._is_declared_ddp_premium_member(1.20, narrowed)
        )

    def test_causal_token_helper_uses_anchor_frame_convention(self) -> None:
        self.assertEqual(
            token_count(
                480,
                720,
                49,
                spatial_downsample=8,
                temporal_downsample=4,
                patch_size=2,
            ),
            13 * 30 * 45,
        )


if __name__ == "__main__":
    unittest.main()
