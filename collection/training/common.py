from __future__ import annotations

import csv
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

SUPPORT_DIR = Path(__file__).resolve().parents[1] / "support"
if str(SUPPORT_DIR) not in sys.path:
    sys.path.insert(0, str(SUPPORT_DIR))

from ditcarbon.training.config_io import (  # noqa: E402
    load_all_configs, load_yaml, resolve_out_dir, ensure_dir,
)


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def add_common_args(parser) -> None:
    parser.add_argument("--dry_run", action="store_true",
                        help="Validate and print plan without writing outputs or using a GPU.")
    parser.add_argument("--scratch-root", default=None,
                        help="Override the output root configured in paths.yaml.")
    parser.add_argument("--out-dir", default=None,
                        help="Explicit output directory (overrides output root and subdir).")
    parser.add_argument("--config-dir", default=None,
                        help="Directory of training configs (default: collection/training/configs).")


def load_configs(args) -> dict:
    if getattr(args, "config_dir", None):
        d = Path(args.config_dir)
        return {
            "models": load_yaml(d.resolve() / "models.yaml"),
            "workloads": load_yaml(d.resolve() / "workloads.yaml"),
            "hardware": load_yaml(d.resolve() / "hardware_v100.yaml"),
            "fsdp": load_yaml(d.resolve() / "fsdp_defaults.yaml"),
            "matrix": load_yaml(d.resolve() / "matrix.json"),
            "paths": load_yaml(d.resolve() / "paths.yaml"),
        }
    return load_all_configs()


def out_dir_for(args, configs: dict, subdir_key: str) -> Path:
    return resolve_out_dir(
        configs["paths"], subdir_key,
        scratch_override=getattr(args, "scratch_root", None),
        out_dir_override=getattr(args, "out_dir", None),
    )


def write_jsonl(rows, path, dry_run: bool = False) -> Path:
    path = Path(path)
    if dry_run:
        return path
    ensure_dir(path.parent, dry_run=False)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, default=str) + "\n")
    return path


def append_jsonl(row, path, dry_run: bool = False) -> Path:
    path = Path(path)
    if dry_run:
        return path
    ensure_dir(path.parent, dry_run=False)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, default=str) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    return path


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_csv(rows, path, dry_run: bool = False) -> Path:
    path = Path(path)
    if dry_run:
        return path
    ensure_dir(path.parent, dry_run=False)
    if not rows:
        path.write_text("", encoding="utf-8")
        return path
    # Union of keys, stable order: first-seen.
    fields: list[str] = []
    seen = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                fields.append(k)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _csv_val(v) for k, v in r.items()})
    return path


def _csv_val(v):
    if isinstance(v, (dict, list, tuple)):
        return json.dumps(v, default=str)
    return v


def provenance(configs: dict) -> dict:
    return {"generated_at": utc_timestamp()}
