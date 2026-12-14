from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from experiments.common import read_csv
from parsing import (
    parse_a10g,
    parse_ddp,
    parse_fsdp,
    parse_inference_e2e,
    parse_multi_gpu,
    parse_quantization,
)
from parsing.records import normalize_records


class ParserTests(unittest.TestCase):
    def test_parser_fixtures_reproduce(self) -> None:
        cases = [
            ("inference_e2e", parse_inference_e2e.FIELDS, "cell_id"),
            ("a10g", parse_a10g.FIELDS, "cell_id"),
            ("fsdp", parse_fsdp.FIELDS, "configuration_id"),
            ("ddp", parse_ddp.FIELDS, "configuration_id"),
            ("multi_gpu", parse_multi_gpu.FIELDS, "configuration_id"),
            ("quantization", parse_quantization.FIELDS, "cell_id"),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            temporary = Path(temporary)
            for name, fields, id_field in cases:
                with self.subTest(name=name):
                    fixture = PACKAGE_ROOT / "parsing" / "fixtures" / name
                    output = temporary / f"{name}.csv"
                    normalize_records(
                        fixture / "input", output, fields, id_field
                    )
                    self.assertEqual(
                        read_csv(output),
                        read_csv(fixture / "expected.csv"),
                    )

    def test_malformed_record_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            temporary = Path(temporary)
            input_dir = temporary / "input"
            input_dir.mkdir()
            (input_dir / "bad.json").write_text(
                json.dumps({"cell_id": "bad"}), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "missing fields"):
                normalize_records(
                    input_dir,
                    temporary / "out.csv",
                    parse_inference_e2e.FIELDS,
                    "cell_id",
                )


if __name__ == "__main__":
    unittest.main()
