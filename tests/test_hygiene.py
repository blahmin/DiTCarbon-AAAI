from __future__ import annotations

import ast
import re
import unittest
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIRS = (PACKAGE_ROOT / "ditcarbon", PACKAGE_ROOT / "experiments")
PRIVATE_PATH_PATTERNS = (
    re.compile(r"(?i)(?<![A-Za-z0-9])[A-Z]:\\"),
    re.compile(r"(?<![\w:])/(?:home|Users|mnt|tmp|var|opt|srv|raid|scratch|root|cpfs)/"),
)


def source_files() -> list[Path]:
    files = [PACKAGE_ROOT / "run_all.py"]
    for directory in (*SOURCE_DIRS, PACKAGE_ROOT / "tests"):
        files.extend(directory.glob("*.py"))
    return sorted(files)


class HygieneTests(unittest.TestCase):
    def test_release_structure_and_references(self) -> None:
        required = {
            "README.md",
            "LICENSE",
            "LICENSE-DATA",
            "THIRD_PARTY_NOTICES.md",
            "CITATION.cff",
            "requirements.txt",
            "run_all.py",
            "ditcarbon",
            "experiments",
            "configs",
            "data",
            "reference",
            "tests",
            "collection",
            "parsing",
        }
        present = {path.name for path in PACKAGE_ROOT.iterdir()}
        self.assertTrue(required <= present)
        self.assertTrue(present <= required | {"results", "figures", ".git"})
        self.assertEqual(
            {path.name for path in (PACKAGE_ROOT / "reference").iterdir()},
            {
                "README.md",
                "expected_metrics.json",
                "primary_predictions.csv",
                "baseline_predictions.csv",
            },
        )
        for name in (".pytest_cache", ".env"):
            self.assertFalse((PACKAGE_ROOT / name).exists())

    def test_runtime_import_boundary(self) -> None:
        forbidden = {
            "collection",
            "parsing",
            "requests",
            "urllib",
            "http",
            "socket",
            "huggingface_hub",
        }
        for path in source_files():
            if path.parent.name == "tests":
                continue
            roots = set()
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Import):
                    roots.update(alias.name.split(".")[0] for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    roots.add(node.module.split(".")[0])
            self.assertFalse(roots & forbidden, str(path))

        calculation_source = "\n".join(
            path.read_text(encoding="utf-8")
            for path in (PACKAGE_ROOT / "ditcarbon").glob("*.py")
        ).lower()
        self.assertNotIn("reference_dir", calculation_source)
        self.assertNotIn("/reference", calculation_source)
        self.assertNotIn("\\reference", calculation_source)
        self.assertNotIn("measured_runtime", calculation_source)
        self.assertNotIn("measured_energy", calculation_source)

    def test_reference_scope(self) -> None:
        aggregate_only = (
            "ablation.py",
            "quantization.py",
            "parallel_training.py",
            "case_study.py",
            "heldout_families.py",
            "heldout_baselines.py",
            "a100_training.py",
        )
        for name in aggregate_only:
            source = (PACKAGE_ROOT / "experiments" / name).read_text(encoding="utf-8")
            self.assertNotIn("REFERENCE_DIR", source)
            self.assertNotIn("expected_metrics", source)
        run_source = (PACKAGE_ROOT / "run_all.py").read_text(encoding="utf-8")
        self.assertLess(
            run_source.index("compare_expected()"),
            run_source.index("metrics comparison"),
        )

    def test_source_formatting(self) -> None:
        controls = re.compile(rb"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
        for path in source_files():
            raw = path.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), str(path))
            self.assertNotIn(b"\r", raw, str(path))
            self.assertIsNone(controls.search(raw), str(path))
            text = raw.decode("utf-8")
            if text:
                self.assertFalse(text.startswith("\n"), str(path))
            self.assertNotIn("\n\n\n\n", text, str(path))
            for line in text.splitlines():
                self.assertEqual(line, line.rstrip(), str(path))

            longest = current = 0
            for line in text.splitlines():
                if line.lstrip().startswith("#"):
                    current += 1
                    longest = max(longest, current)
                else:
                    current = 0
            self.assertLessEqual(longest, 4, str(path))

    def test_cpfs_path_is_private(self) -> None:
        text = '{"cache_dir": "/cpfs/project/checkpoints"}'
        self.assertTrue(any(pattern.search(text) for pattern in PRIVATE_PATH_PATTERNS))

    def test_artifact_hygiene(self) -> None:
        email_pattern = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
        excluded = {Path(__file__).resolve()}
        email_allowed = {
            (PACKAGE_ROOT / "CITATION.cff").resolve(),
            (PACKAGE_ROOT / "README.md").resolve(),
        }
        text_suffixes = {".py", ".md", ".txt", ".json", ".csv", ".yaml", ".cff"}
        forbidden_names = {
            ".git",
            ".pytest_cache",
            "__pycache__",
            ".ipynb_checkpoints",
            ".env",
        }
        forbidden_suffixes = {".pyc", ".pyo", ".log", ".tmp", ".bak"}
        for path in PACKAGE_ROOT.rglob("*"):
            if path.relative_to(PACKAGE_ROOT).parts[0] == ".git":
                continue
            self.assertNotIn(path.name.lower(), forbidden_names, str(path))
            if not path.is_file():
                continue
            self.assertNotIn(path.suffix.lower(), forbidden_suffixes, str(path))
            if path.resolve() in excluded or path.suffix.lower() not in text_suffixes:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            for pattern in PRIVATE_PATH_PATTERNS:
                self.assertIsNone(pattern.search(text), str(path))
            if path.resolve() not in email_allowed and path.suffix.lower() in {".py", ".json", ".csv", ".yaml"}:
                self.assertIsNone(email_pattern.search(text), str(path))


if __name__ == "__main__":
    unittest.main()
