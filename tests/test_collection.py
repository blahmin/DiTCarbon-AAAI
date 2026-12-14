"""CPU-only checks for the published collection plans."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
COLLECTION = ROOT / "collection"


def load(path):
    return json.loads((COLLECTION / path).read_text(encoding="utf-8"))


def rows(name):
    with (ROOT / "data" / f"{name}.csv").open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class CollectionTests(unittest.TestCase):
    def test_primary_and_v100_plans(self):
        primary = rows("primary_measurements")
        for gpu in ("a100", "h100", "l40s"):
            plan = load(f"inference_e2e/runplan_{gpu}.json")
            expected = {r["cell_id"]: r for r in primary if r["device"].lower() == gpu}
            self.assertCountEqual([c["primary_id"] for c in plan["cells"]], list(expected))
            self.assertEqual(len(expected), plan["n_cells"])
            ids = {c["cell_id"] for c in plan["cells"]}
            self.assertEqual(len(ids), len(expected))
            for cell in plan["cells"]:
                if "same_config_as" in cell:
                    self.assertIn(cell["same_config_as"], ids)
                for field in ("model", "height", "width", "frames", "steps", "batch"):
                    self.assertEqual(str(cell[field]), expected[cell["primary_id"]][field])
        output = subprocess.check_output(
            [sys.executable, "-B", str(COLLECTION / "a10g/generate_matrix.py"), "--dry-run"]
        ).decode("utf-8", errors="replace")
        self.assertCountEqual(
            [line for line in output.splitlines() if line.startswith("workload_")],
            ["{workload_id} {model}@{height}x{width}_b{batch}".format(**r)
             for r in primary if r["device"] == "A10G"],
        )
        plan = load("multi_gpu/runplan.json")
        self.assertEqual(len(plan), 56)
        self.assertCountEqual([c["primary_id"] for c in plan if "primary_id" in c],
                              [r["cell_id"] for r in primary if r["device"] == "V100"])
        self.assertCountEqual(
            [(rid, c["nproc"]) for c in plan for rid in c["comparisons"]],
            [(r["configuration_id"], n) for r in rows("multi_gpu_measurements")
             for n in (1, int(r["nproc"]))],
        )

    def test_training_matrix(self):
        plan = load("training/configs/matrix.json")
        self.assertEqual(len(plan), 38)
        for group in ("fsdp", "ddp"):
            expected = {r["configuration_id"]: r for r in rows(group + "_measurements")}
            cases = [c for c in plan if c["regime"] == group]
            self.assertCountEqual([c["configuration_id"] for c in cases], list(expected))
            for case in cases:
                record = expected[case["configuration_id"]]
                for key in case.keys() & record.keys():
                    self.assertEqual(str(case[key]).lower(), record[key].lower())
                self.assertEqual((case["warmup_steps"], case["measured_steps"]), (40, 300))
        self.assertTrue((COLLECTION / "training/preflight_fit.py").is_file())

    def test_quantization_and_controls(self):
        roster = rows("quantization_measurements")
        for device in ("a100", "h100", "a10g"):
            plan = load(f"quantization/runplan_quant_{device}.json")
            if device == "a10g":
                cases = plan["tensorrt"] + list(plan["eager"]["results"].values())
            else:
                cases = plan["cells"] + plan["auxiliary_controls"]
                self.assertEqual({c["fp16_control"] for c in plan["cells"] if "fp16_control" in c},
                                 {c["raw_id"] for c in plan["auxiliary_controls"]})
            self.assertCountEqual([c["evaluation_id"] for c in cases],
                                  [r["cell_id"] for r in roster if r["device"].lower() == device])
        for record in roster:
            matches = [r for r in roster if r["recipe"] == "fp16" and all(
                r[k] == record[k] for k in ("device", "model", "backend", "workload_key", "batch")
            )]
            self.assertEqual(len(matches), 1)

    def test_heldout_configs_and_worker(self):
        folder = COLLECTION / "heldout_families"
        manifests = list((folder / "prediction_configs").glob("*/manifest.json"))
        self.assertEqual(len(manifests), 6)
        self.assertEqual(sum(len(load(m)["files"]) for m in manifests), 31)
        for manifest in manifests:
            record = load(manifest)
            self.assertRegex(record["revision"], r"^[a-f0-9]{40}$")
            for name, checksum in record["files"].items():
                self.assertRegex(checksum, r"^[a-f0-9]{64}$")
                self.assertFalse((manifest.parent / name).exists())
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            freeze = out / "freeze.json"
            subprocess.run([sys.executable, "-B", folder / "make_plan.py", "--output",
                            out / "plan.json", "--freeze", freeze], check=True, capture_output=True)
            plan = load(freeze)["payload"]["plan"]
            self.assertCountEqual(
                [(c["cell_id"], i, seed) for c in plan["cells"] for i, seed in enumerate(c["seeds"])],
                [(r["cell_id"], int(r["sample"]), int(r["seed"])) for r in rows("heldout_family_samples")],
            )
            command = [sys.executable, "-B", folder / "worker.py", "--freeze", freeze,
                       "--out", out, "--mode", "measure", "--cell", plan["cells"][0]["cell_id"], "--dry-run"]
            subprocess.run(command, check=True, capture_output=True)
            data = load(freeze)
            data["payload"]["plan"]["cells"].pop()
            freeze.write_text(json.dumps(data), encoding="utf-8")
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
