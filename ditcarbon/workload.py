"""Configuration-derived workload and FLOP construction for DiTCarbon.
Implements Section 3.1 and Equations (1)-(2) of the main paper.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Mapping


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
MODEL_CONFIG_DIR = PACKAGE_ROOT / "configs" / "models"
EXACT_STAGE_INPUT_PATH = PACKAGE_ROOT / "data" / "exact_stage_inputs.csv"
VAE_FULL_PARAMETERS = 84_000_000


def load_model_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def model_configs(directory: Path = MODEL_CONFIG_DIR) -> list[dict[str, Any]]:
    return [load_model_config(path) for path in sorted(directory.glob("*.json"))]


def parameter_breakdown(model: Mapping[str, Any]) -> dict[str, int]:
    terms = model["parameter_terms"]
    return {name: int(value) for name, value in terms.items()}


def parameter_count(model: Mapping[str, Any]) -> int:
    return sum(parameter_breakdown(model).values())


def token_count(
    height: int,
    width: int,
    frames: int,
    *,
    spatial_downsample: int,
    temporal_downsample: int,
    patch_size: int | list[int],
) -> int:
    if isinstance(patch_size, int):
        patch_t, patch_h, patch_w = 1, patch_size, patch_size
    else:
        values = list(patch_size)
        if len(values) == 2:
            patch_t, patch_h, patch_w = 1, values[0], values[1]
        elif len(values) == 3:
            patch_t, patch_h, patch_w = values
        else:
            raise ValueError("patch_size must have one, two, or three dimensions")
    spatial = math.floor(height / (spatial_downsample * patch_h))
    spatial *= math.floor(width / (spatial_downsample * patch_w))
    # Causal VAE retains the anchor frame before temporal downsampling.
    temporal = (
        frames if temporal_downsample == 1 else 1 + (frames - 1) // temporal_downsample
    )
    return (temporal // patch_t) * spatial


def expand_operators(workload: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [dict(operator) for operator in workload["operators"]]


def load_exact_stage_inputs(
    path: Path = EXACT_STAGE_INPUT_PATH,
) -> dict[str, dict[str, Any]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    records = {}
    for row in rows:
        workload_id = row["workload_id"]
        if workload_id in records:
            raise ValueError(f"duplicate exact-stage workload: {workload_id}")
        records[workload_id] = {
            **row,
            "exact_text_flops_per_encode": int(row["exact_text_flops_per_encode"]),
            "prompt_encode_count": int(row["prompt_encode_count"]),
            "exact_total_text_flops": int(row["exact_total_text_flops"]),
            "exact_vae_decoder_flops_per_sample": int(
                row["exact_vae_decoder_flops_per_sample"]
            ),
            "batch_size": int(row["batch_size"]),
        }
    return records


def graph_stage_input(workload: Mapping[str, Any]) -> dict[str, Any]:
    if "graph_stage_inputs" in workload:
        record = dict(workload["graph_stage_inputs"])
    else:
        workload_id = str(workload.get("workload_id", ""))
        records = load_exact_stage_inputs()
        if workload_id not in records:
            raise KeyError(f"missing exact stage input for workload_id {workload_id!r}")
        record = records[workload_id]
    batch = record["batch_size"]
    if batch != workload["batch_size"] or batch <= 0:
        raise ValueError("Graph-stage batch mismatch")
    text = record["exact_total_text_flops"]
    vae = record["exact_vae_decoder_flops_per_sample"]
    has_text = workload["text_encoder_parameters"] > 0 or workload.get("text_tokens", 0) > 0
    if not (math.isfinite(vae) and vae > 0 and math.isfinite(text) and text >= 0):
        raise ValueError("Invalid one-shot stage FLOPs")
    if (text > 0) != has_text:
        raise ValueError("Text FLOPs inconsistent with text encoding")
    if "exact_text_flops_per_encode" in record or "prompt_encode_count" in record:
        per_encode = record.get("exact_text_flops_per_encode", -1)
        count = record.get("prompt_encode_count", -1)
        if (per_encode < 0 or count < 0 or per_encode * count * batch != text
                or (not has_text and (per_encode or count))):
            raise ValueError("Graph-derived text-stage total mismatch")
    return record


def flop_breakdown(
    workload: Mapping[str, Any],
    stage_record: Mapping[str, Any] | None = None,
) -> dict[str, float]:
    denoiser = sum(
        float(op["F"]) * int(op["count"]) for op in expand_operators(workload)
    )
    record = dict(stage_record) if stage_record is not None else graph_stage_input(workload)
    text = float(record["exact_total_text_flops"])
    vae = float(record["exact_vae_decoder_flops_per_sample"] * record["batch_size"])
    return {
        "text_encoder": text,
        "denoiser": denoiser,
        "vae": vae,
        "total": text + denoiser + vae,
    }


def memory_traffic_breakdown(workload: Mapping[str, Any]) -> dict[str, float]:
    width = 2 if workload["dtype"] in {"fp16", "bf16"} else 4
    denoiser = sum(
        float(op["Q"]) * int(op["count"]) for op in expand_operators(workload)
    )
    text = width * float(workload["text_encoder_parameters"])
    latent_pixels = (
        (int(workload["height"]) // 8)
        * (int(workload["width"]) // 8)
        * 3
        * int(workload["frames"])
    )
    vae = width * (VAE_FULL_PARAMETERS + latent_pixels) * int(workload["batch_size"])
    return {
        "text_encoder": text,
        "denoiser": denoiser,
        "vae": vae,
        "total": text + denoiser + vae,
    }
