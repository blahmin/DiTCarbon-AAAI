from __future__ import annotations

from pathlib import Path

import yaml


COLLECTION_ROOT = Path(__file__).resolve().parents[3]
PACKAGE_ROOT = COLLECTION_ROOT.parent
REPO_ROOT = PACKAGE_ROOT
CONFIG_DIR = COLLECTION_ROOT / "training" / "configs"


def load_yaml(path) -> dict:
    source = Path(path)
    if not source.is_absolute():
        source = CONFIG_DIR / source
    if not source.is_file():
        raise FileNotFoundError(source)
    with source.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def load_all_configs(
    models="models.yaml",
    workloads="workloads.yaml",
    hardware="hardware_v100.yaml",
    fsdp="fsdp_defaults.yaml",
    matrix="matrix.json",
    paths="paths.yaml",
) -> dict:
    return {
        "models": load_yaml(models),
        "workloads": load_yaml(workloads),
        "hardware": load_yaml(hardware),
        "fsdp": load_yaml(fsdp),
        "matrix": load_yaml(matrix),
        "paths": load_yaml(paths),
    }


def resolve_scratch_root(paths_cfg: dict, override: str | None = None) -> Path:
    value = override or paths_cfg["output_root"]
    path = Path(value)
    return path if path.is_absolute() else PACKAGE_ROOT / path


def resolve_out_dir(
    paths_cfg: dict,
    subdir_key: str,
    scratch_override: str | None = None,
    out_dir_override: str | None = None,
) -> Path:
    if out_dir_override:
        return Path(out_dir_override)
    root = resolve_scratch_root(paths_cfg, scratch_override)
    subdir = paths_cfg["subdirs"].get(subdir_key, subdir_key)
    return root / subdir


def ensure_dir(path, dry_run: bool = False) -> Path:
    output = Path(path)
    if not dry_run:
        output.mkdir(parents=True, exist_ok=True)
    return output
