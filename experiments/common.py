from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any, Iterable


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PACKAGE_ROOT / "data"
REFERENCE_DIR = PACKAGE_ROOT / "reference"
RESULTS_DIR = PACKAGE_ROOT / "results"
FIGURES_DIR = PACKAGE_ROOT / "figures"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or (list(rows[0]) if rows else [])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def metric(
    rows: Iterable[dict],
    *,
    measured_key: str,
    midpoint_key: str,
    lower_key: str | None = None,
    upper_key: str | None = None,
) -> dict[str, float | int]:
    rows = list(rows)
    measured = [float(row[measured_key]) for row in rows]
    midpoint = [float(row[midpoint_key]) for row in rows]
    ratios = [predicted / actual for predicted, actual in zip(midpoint, measured)]
    result: dict[str, float | int] = {
        "count": len(rows),
        "mape_percent": statistics.fmean(abs(ratio - 1.0) * 100.0 for ratio in ratios),
        "median_ape_percent": statistics.median(
            abs(ratio - 1.0) * 100.0 for ratio in ratios
        ),
        "bias_percent": statistics.fmean((ratio - 1.0) * 100.0 for ratio in ratios),
        "log_rmse": math.sqrt(
            statistics.fmean(math.log(ratio) ** 2 for ratio in ratios)
        ),
    }
    if lower_key and upper_key:
        lower = [float(row[lower_key]) for row in rows]
        upper = [float(row[upper_key]) for row in rows]
        result["coverage_percent"] = 100.0 * statistics.fmean(
            lo <= actual <= hi for lo, actual, hi in zip(lower, measured, upper)
        )
        result["median_half_width_factor"] = statistics.median(
            math.sqrt(hi / lo) for lo, hi in zip(lower, upper)
        )
    return result


def compare_rows(
    generated: list[dict],
    reference: list[dict],
    *,
    id_key: str,
    fields: Iterable[str],
    relative_tolerance: float = 1e-12,
    absolute_tolerance: float = 1e-14,
) -> list[str]:
    expected = {str(row[id_key]): row for row in reference}
    differences = []
    if len(generated) != len(reference):
        differences.append(f"row count {len(generated)} != {len(reference)}")
    for row in generated:
        row_id = str(row[id_key])
        if row_id not in expected:
            differences.append(f"unexpected row {row_id}")
            continue
        for field in fields:
            actual = float(row[field])
            target = float(expected[row_id][field])
            if not math.isclose(
                actual,
                target,
                rel_tol=relative_tolerance,
                abs_tol=absolute_tolerance,
            ):
                differences.append(f"{row_id} {field}: {actual:.17g} != {target:.17g}")
    return differences
