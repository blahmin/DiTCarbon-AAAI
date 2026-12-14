from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def normalize_records(
    input_dir: Path,
    output_file: Path,
    fields: tuple[str, ...],
    id_field: str | tuple[str, ...],
) -> None:
    if not input_dir.is_dir():
        raise FileNotFoundError(input_dir)
    sources = sorted(input_dir.glob("*.json"))
    if not sources:
        raise FileNotFoundError(f"no JSON records in {input_dir}")
    rows = []
    for source in sources:
        payload = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"{source.name} must contain one JSON object")
        missing = [field for field in fields if field not in payload]
        if missing:
            raise ValueError(f"{source.name} is missing fields: {missing}")
        if any(payload[field] is None for field in fields):
            raise ValueError(f"{source.name} contains a null required field")
        rows.append({field: payload[field] for field in fields})
    keys = (id_field,) if isinstance(id_field, str) else id_field

    def identifier(row):
        return tuple(str(row[key]) for key in keys)

    identifiers = [identifier(row) for row in rows]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError(f"duplicate {id_field} values")
    rows.sort(key=identifier)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_parser(
    fields: tuple[str, ...],
    id_field: str | tuple[str, ...],
    argv: list[str] | None = None,
) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("output_file", type=Path)
    args = parser.parse_args(argv)
    normalize_records(args.input_dir, args.output_file, fields, id_field)
    return 0
