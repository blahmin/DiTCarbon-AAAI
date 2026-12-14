from __future__ import annotations

import sys
import unittest
from collections import Counter
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from ditcarbon.carbon import lifecycle_carbon, operational_carbon
from ditcarbon.energy import predict_stage_band_energy
from ditcarbon.pipeline import load_hardware, load_ranges
from ditcarbon.power_regime import assign_power_regime
from ditcarbon.runtime import TimeComponents, wave_fill
from ditcarbon.workload import model_configs, parameter_count
from experiments.common import DATA_DIR, read_csv


class CoreModelTests(unittest.TestCase):
    def test_primary_hardware_power_assignments(self) -> None:
        ranges = load_ranges()["power"]
        hardware_ids = [
            "A10G",
            "A100-80GB-PCIe",
            "H100-80GB-SXM",
            "L40S-48GB-PCIe",
            "V100",
        ]
        expected = {
            "A10G": ("sub-tdp", (0.55, 0.95)),
            "A100-80GB-PCIe": ("near-tdp", (0.90, 1.00)),
            "H100-80GB-SXM": ("near-tdp", (0.90, 1.00)),
            "L40S-48GB-PCIe": ("near-tdp", (0.90, 1.00)),
            "V100": ("near-tdp", (0.90, 1.00)),
        }
        for hardware_id in hardware_ids:
            with self.subTest(hardware_id=hardware_id):
                assignment = assign_power_regime(load_hardware(hardware_id), ranges)
                regime, busy_range = expected[hardware_id]
                self.assertEqual(assignment.power_regime, regime)
                self.assertEqual(assignment.busy_power_range, busy_range)
                self.assertEqual(assignment.gap_power_range, (0.05, 0.20))

    def test_parameter_screen(self) -> None:
        models = model_configs()
        self.assertEqual(len(models), 12)
        for model in models:
            estimated = parameter_count(model)
            self.assertEqual(estimated, int(model["estimated_parameters"]))
            error = abs(estimated / int(model["reference_parameters"]) - 1.0)
            self.assertLess(error, 0.007)

    def test_ridge_parameter_feature_is_constant_per_family(self) -> None:
        rows = read_csv(DATA_DIR / "ridge_corpus.csv")
        self.assertEqual(len(rows), 101)
        values = {}
        for row in rows:
            values.setdefault(row["model_family"], set()).add(float(row["feature_02"]))
        self.assertTrue(values)
        self.assertTrue(all(len(group) == 1 for group in values.values()))

    def test_primary_roster(self) -> None:
        rows = read_csv(DATA_DIR / "primary_measurements.csv")
        self.assertEqual(len(rows), 136)
        self.assertEqual(
            Counter(row["device"] for row in rows),
            Counter({"A100": 36, "A10G": 25, "H100": 41, "L40S": 29, "V100": 5}),
        )
        self.assertEqual(sum(row["device"] != "L40S" for row in rows), 107)
        self.assertEqual(sum(row["device"] == "L40S" for row in rows), 29)
        self.assertEqual(sum(row["media"] == "image" for row in rows), 106)
        self.assertEqual(sum(row["media"] == "video" for row in rows), 30)

    def test_runtime_energy_and_carbon_formulas(self) -> None:
        components = TimeComponents(compute=2.0, memory=3.0, gap=5.0)
        self.assertEqual(components.total, 10.0)
        self.assertEqual(components.scaled(2.0).total, 20.0)
        self.assertEqual(
            wave_fill(256, 256, 80, load_ranges()["runtime"]),
            1.0,
        )

        stage = {"lower": 10.0, "upper": 40.0}
        runtime = {name: stage for name in ("text_encoder", "denoiser", "vae")}
        energy = predict_stage_band_energy(
            runtime,
            {"board_power_w": 360.0},
            {name: [0.5, 1.0] for name in runtime},
        )
        self.assertEqual(energy["text_encoder"]["lower"], 0.5)
        self.assertEqual(
            energy["text_encoder"]["midpoint"],
            (0.5 * 4.0) ** 0.5,
        )
        self.assertEqual(energy["text_encoder"]["upper"], 4.0)
        self.assertEqual(
            energy["e2e"]["midpoint"],
            3.0 * (0.5 * 4.0) ** 0.5,
        )

        self.assertEqual(
            operational_carbon(
                1000.0,
                pue=1.2,
                grid_intensity_g_per_kwh=500.0,
            ),
            600.0,
        )
        carbon = lifecycle_carbon(
            10.0,
            1000.0,
            load_hardware("A100-80GB-PCIe"),
            load_ranges()["carbon"],
            pue=1.2,
            grid_intensity_g_per_kwh=500.0,
        )
        self.assertEqual(
            carbon["lifecycle_g"],
            carbon["operational_g"] + carbon["embodied_g"],
        )


if __name__ == "__main__":
    unittest.main()
