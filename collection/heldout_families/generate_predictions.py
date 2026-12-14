"""Generate predictions from meta-graph workload inputs for held-out families."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import gc
import math
import os
import statistics
import sys
import traceback
from tempfile import TemporaryDirectory
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
import diffusers
import torch
import transformers
from accelerate import init_empty_weights
from huggingface_hub import snapshot_download

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from ditcarbon import pipeline as engine
from ditcarbon import runtime as runtime_engine
from ditcarbon.carbon import lifecycle_carbon
from ditcarbon.energy import predict_device_energy
from ditcarbon.power_regime import assign_power_regime
from ditcarbon.workload import VAE_FULL_PARAMETERS

from common import ROOT, atomic_json, digest, prepare_configs, read_json, source_hashes, utc
from make_plan import build_plan
from meta_operators import trace_transformer
from prediction_inputs import build_shape_pipeline, capture_step, summarize
from text_flops import compute_text_encoder_stack_flops, extract_encoder_dims
from trace_prediction_graphs import trace_vae


def text_inputs(calls):
    records = []
    for call in calls:
        dims = extract_encoder_dims(call["config"])
        dims.update(seq_len=call["seq_len"], component=call["component"])
        if call["batch"] != 1:
            raise ValueError("Account for non-unit encoder batch explicitly")
        records.append(dims)
    return records


def encoder_parameters(folder):
    index = read_json(folder / "model_index.json")
    counts = {}
    for name, component in index.items():
        if not name.startswith("text_encoder") or not component[1]:
            continue
        cls = getattr(transformers, component[1])
        cfg = transformers.AutoConfig.from_pretrained(folder / name, local_files_only=True)
        if component[1] in {"CLIPTextModel", "CLIPTextModelWithProjection"} and hasattr(cfg, "text_config"):
            cfg = cfg.text_config
        with init_empty_weights(include_buffers=True):
            encoder = cls(cfg)
        counts[name] = sum(p.numel() for p in encoder.parameters())
        del encoder
    return counts


def predict_workload(workload, vae):
    hardware = engine.load_hardware("L40S-48GB-PCIe")
    ranges = engine.load_ranges()
    result = engine.predict(workload, hardware=hardware)
    if workload["vae_dtype"] == "fp32":
        latent_pixels = (
            (workload["height"] // 8)
            * (workload["width"] // 8)
            * 3
            * workload["frames"]
        )
        kwargs = dict(
            flops=vae["flops"],
            traffic=4 * (VAE_FULL_PARAMETERS + latent_pixels),
            kernels=60,
            band=ranges["runtime"]["vae"],
            workload=dict(workload, dtype="fp32"),
            launch_band=ranges["runtime"]["launch_seconds"]["eager"],
            variant="full",
        )
        fast = runtime_engine._one_shot(
            **kwargs,
            hardware=dict(hardware, tensor_throughput_fp32_fp32acc_flops_per_s=183e12),
            fast=True,
        )
        slow = runtime_engine._one_shot(
            **kwargs,
            hardware=dict(hardware, tensor_throughput_fp32_fp32acc_flops_per_s=91.6e12),
            fast=False,
        )
        result["runtime"]["vae"] = dict(
            lower=fast.total,
            upper=slow.total,
            midpoint=math.sqrt(fast.total * slow.total),
            fast_components=fast,
            slow_components=slow,
        )
        result["runtime"]["e2e"] = {
            q: sum(result["runtime"][s][q] for s in ("text_encoder", "denoiser", "vae"))
            for q in ("lower", "midpoint", "upper")
        }
        result["energy"] = predict_device_energy(
            result["runtime"], hardware, assign_power_regime(hardware, ranges["power"])
        )
    result["carbon"] = {
        q: lifecycle_carbon(
            result["runtime"]["e2e"][q],
            result["energy"]["e2e"][q],
            hardware,
            ranges["carbon"],
            pue=1.1,
            grid_intensity_g_per_kwh=397.0,
        )
        for q in ("lower", "midpoint", "upper")
    }
    for stage in ("text_encoder", "denoiser", "vae"):
        for name in ("fast_components", "slow_components"):
            result["runtime"][stage][name] = asdict(result["runtime"][stage][name])
    return result


def main(config_dir):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--out", default=str(ROOT / "predictions"))
    args = ap.parse_args()
    if diffusers.__version__ != "0.39.0" or transformers.__version__ != "5.13.0" or not torch.__version__.startswith("2.11.0"):
        raise RuntimeError("Use PyTorch 2.11.0, Diffusers 0.39.0, and Transformers 5.13.0 for graph tracing")
    plan = build_plan()
    out = Path(args.out)
    cache = {}
    for model in plan["models"]:
        key = model["key"]
        if args.models and key not in args.models:
            continue
        cells = [c for c in plan["cells"] if c["model_key"] == key]
        manifest = read_json(ROOT / "prediction_configs" / key / "manifest.json")
        snapshot = snapshot_download(model["repo"], revision=manifest["revision"], local_files_only=True)
        folder = config_dir / key
        prepare_configs(manifest, Path(snapshot), folder)
        pipe, calls = build_shape_pipeline(model, folder, manifest["revision"])
        params = encoder_parameters(folder)
        cfg = read_json(folder / "transformer/config.json")
        head_dim = (
            cfg.get(
                "attention_head_dim",
                cfg.get("hidden_size", cfg.get("dim", 0))
                // cfg.get("num_attention_heads", cfg.get("n_heads", 1)),
            )
            or 64
        )
        for cell in cells:
            geometry = (key, cell["height"], cell["width"], cell["frames"], cell["vae_tiling"])
            if geometry not in cache:
                vae = trace_vae(key, cell, folder)
                samples = []
                for prompt_index, prompt in enumerate(plan["prompts"]):
                    te, den = capture_step(pipe, model, cell, prompt, calls)
                    ops, ignored = trace_transformer(pipe.transformer, den)
                    encoders = text_inputs(te)
                    samples.append(
                        dict(
                            prompt_index=prompt_index,
                            encoders=encoders,
                            operators_per_step=ops,
                            transformer_calls_per_step=len(den),
                            input_shapes=summarize(den),
                            ignored_layout_ops=ignored,
                        )
                    )
                cache[geometry] = (vae, samples)
            vae, samples = cache[geometry]
            predictions = []
            for sample in samples:
                ops = [dict(op, count=op["count"] * cell["steps"]) for op in sample["operators_per_step"]]
                workload = dict(
                    workload_id=cell["cell_id"],
                    model=model["name"],
                    height=cell["height"],
                    width=cell["width"],
                    frames=cell["frames"],
                    steps=cell["steps"],
                    batch_size=1,
                    dtype="bf16",
                    vae_dtype=cell["vae_dtype"],
                    hardware_id="L40S-48GB-PCIe",
                    head_dim=head_dim,
                    text_encoder_parameters=sum(params.values()),
                    operators=ops,
                    graph_stage_inputs=dict(
                        batch_size=1,
                        exact_total_text_flops=compute_text_encoder_stack_flops(sample["encoders"]),
                        exact_vae_decoder_flops_per_sample=vae["flops"],
                    ),
                )
                pred = predict_workload(workload, vae)
                predictions.append(
                    dict(
                        prompt_index=sample["prompt_index"],
                        seed=cell["seeds"][sample["prompt_index"]],
                        **pred,
                    )
                )
            medians = {
                metric: {
                    q: statistics.median(p[metric]["e2e"][q] for p in predictions)
                    for q in ("lower", "midpoint", "upper")
                }
                for metric in ("runtime", "energy")
            }
            record = dict(
                status="ok",
                cell_config=cell,
                cell_config_sha256=digest(cell),
                model_revision=manifest["revision"],
                per_prompt=predictions,
                median_predictions=medians,
                vae_graph=vae,
                text_encoder_parameters=params,
                graph_inputs=samples,
            )
            atomic_json(out / "cells" / (cell["cell_id"] + ".json"), record)
            print(cell["cell_id"], f"{medians['runtime']['midpoint']:.2f}s {medians['energy']['midpoint']:.4f}Wh", flush=True)
            gc.collect()
        del pipe
    export(plan, out)


def export(plan, out):
    records = []
    rows = []
    for cell in plan["cells"]:
        path = out / "cells" / (cell["cell_id"] + ".json")
        record = read_json(path) if path.exists() else dict(status="pending", cell_config=cell)
        records.append(record)
        row = dict(
            cell_id=cell["cell_id"],
            model=cell["model"],
            status=record["status"],
            height=cell["height"],
            width=cell["width"],
            frames=cell["frames"],
            steps=cell["steps"],
        )
        for metric, unit in (("runtime", "s"), ("energy", "Wh")):
            for q in ("lower", "midpoint", "upper"):
                row[f"{metric}_{q}_{unit}"] = record.get("median_predictions", {}).get(metric, {}).get(q)
        rows.append(row)
    artifact = dict(
        created_utc=utc(),
        plan_sha256=digest(plan),
        source_hashes=source_hashes(),
        cells=records,
    )
    atomic_json(out / "predictions.json", artifact)
    with (out / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        main(Path(directory))
