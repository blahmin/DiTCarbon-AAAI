from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from ditcarbon.config import load_json
from ditcarbon.power_regime import assign_power_regime
from ditcarbon.training import predict_training_configuration
from experiments import parallel_training


class ExtensionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.settings = parallel_training.load_settings()
        cls.measurements = parallel_training.load_measurements()
        cls.predictions = parallel_training.generate_predictions(
            cls.settings, cls.measurements
        )
        cls.evaluation = parallel_training.evaluate_predictions(cls.predictions)
        cls.expected = load_json(PACKAGE_ROOT / "reference" / "expected_metrics.json")[
            "training_extension"
        ]

    def test_fsdp_metrics(self) -> None:
        self.assertEqual(
            len(self.measurements),
            self.expected["configuration_count"],
        )
        self.assertAlmostEqual(
            self.evaluation["step_energy_mape_percent"],
            self.expected["step_energy_mape_percent"],
            places=12,
        )
        self.assertEqual(
            self.evaluation["energy_interval_covered_count"],
            self.expected["energy_interval_covered_count"],
        )

    def test_fsdp_prediction_excludes_measurement_labels(self) -> None:
        configuration = copy.deepcopy(self.measurements[0])
        features = {
            field: configuration[field]
            for field in parallel_training.FSDP_FEATURE_FIELDS
        }
        original = predict_training_configuration(features, self.settings)
        configuration["measured_step_ms"] *= 1000.0
        configuration["measured_energy_j_per_step"] *= 1000.0
        changed = predict_training_configuration(
            {
                field: configuration[field]
                for field in parallel_training.FSDP_FEATURE_FIELDS
            },
            self.settings,
        )
        self.assertEqual(original, changed)

    def test_fsdp_power_boundary(self) -> None:
        assignment = assign_power_regime(self.settings["hardware"])
        self.assertEqual(assignment.power_regime, "near-tdp")
        self.assertEqual(assignment.busy_power_range, (0.90, 1.00))


if __name__ == "__main__":
    unittest.main()
