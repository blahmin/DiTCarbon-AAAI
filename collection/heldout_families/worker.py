"""Isolated GPU measurement worker for held-out DiT families on L40S."""
from __future__ import annotations

import argparse
import gc
import importlib.metadata as metadata
import math
import os
import socket
import statistics
import sys
import time
import traceback
from pathlib import Path

from common import CORE_PINS, atomic_json, read_json, result_path, utc, verify_freeze
import harness_lib as H
from adaptive_replay import measure_adaptive_replay
import adapters as A
from instrument import StageInstrument, partition_window, validate_output


def deny_network():
    def blocked(*args, **kwargs):
        raise RuntimeError("Network access attempted in offline GPU worker.")
    socket.socket.connect = blocked
    socket.socket.connect_ex = blocked
    socket.create_connection = blocked


def host_check():
    import torch

    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("Use Python 3.12 to match the L40S environment")
    versions = {name: metadata.version(name) for name in CORE_PINS}
    if versions != CORE_PINS:
        raise RuntimeError(f"Pinned environment mismatch: {versions} expected {CORE_PINS}")
    n_nvml = H.nvml()
    n_nvml.nvmlInit()
    if n_nvml.nvmlDeviceGetCount() != 1:
        raise RuntimeError("Exactly one NVML-visible GPU is required")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one visible CUDA GPU is required")
    dev = H.NvmlDevice()
    H.verify_device(dev, "L40S-48GB-PCIe")
    if not dev.verified:
        raise RuntimeError("CUDA and NVML UUIDs could not be matched")
    if torch.cuda.get_device_properties(0).total_memory < 45e9:
        raise RuntimeError("L40S 48GB-class memory is required")
    limit = dev.N.nvmlDeviceGetPowerManagementLimit(dev.handle) / 1000
    if abs(limit - 350) > 1:
        raise RuntimeError(f"Expected 350W power limit, got {limit}W")
    if dev.energy_mj() is None:
        raise RuntimeError("NVML total-energy counter is unavailable")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    return dev


def clear_memory():
    import torch

    gc.collect()
    torch.cuda.empty_cache()


def energy(segment, *, allow_zero=False):
    value = segment.get("energy_counter_J") if segment else None
    if value is None or not math.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        raise RuntimeError("Invalid NVML counter energy for a required stage")
    return value


def summarize(samples):
    totals = [sum(energy(s[k], allow_zero=k == "vae_decode") for k in ("text_encoder", "denoiser", "vae_decode")) for s in samples]
    return dict(
        n_samples=len(samples),
        e2e_energy_J_all_samples=totals,
        e2e_energy_J_median=statistics.median(totals),
        e2e_energy_Wh_median=statistics.median(totals) / 3600,
        per_stage={
            key: dict(
                energy_J_median=statistics.median(energy(s[key], allow_zero=key == "vae_decode") for s in samples),
                time_s_median=statistics.median(s[key]["window_s"] for s in samples),
            )
            for key in ("text_encoder", "denoiser", "vae_decode")
        },
    )


def warmup(pipe, model, cell, plan, instrument):
    import torch

    warm_cell = dict(cell, steps=cell["warmup_steps"])
    with torch.inference_mode():
        cond = A.encode(pipe, model, warm_cell, plan["prompts"][0], plan["negative_prompt"])
        kwargs = A.call_kwargs(pipe, model, warm_cell, cond, cell["warmup_seed"])
        output = pipe(**kwargs)
        shape = validate_output(output, cell)
        info = dict(steps=warm_cell["steps"], output_shape=shape, **instrument.metadata())
    del output, kwargs, cond
    clear_memory()
    if info["transformer_calls"] == 0 or info["decode_calls"] != 1 or info["postprocess_calls"] == 0:
        raise RuntimeError(f"Stage instrumentation did not capture a full generation: {info}")
    return info


def measure(pipe, model, cell, plan, dev, instrument, index):
    import torch

    prompt = plan["prompts"][index]
    cond = None
    with torch.inference_mode():
        start = time.perf_counter()
        cond = A.encode(pipe, model, cell, prompt, plan["negative_prompt"])
        torch.cuda.synchronize()
        hint = max(1, min(4096, math.ceil(1.25 / max(time.perf_counter() - start, 1e-6))))
        cond = None

        def text_window(repeats):
            nonlocal cond
            with H.EnergyWindow(dev) as window:
                for _ in range(repeats):
                    cond = None
                    cond = A.encode(pipe, model, cell, prompt, plan["negative_prompt"])
            return window.result()

        text = measure_adaptive_replay(text_window, hint, stage_name="text_encoder")
        kwargs = A.call_kwargs(pipe, model, cell, cond, cell["seeds"][index])
        instrument.reset()
        torch.cuda.reset_peak_memory_stats()
        try:
            with H.EnergyWindow(dev) as generation:
                instrument.window = generation
                output = pipe(**kwargs)
        finally:
            instrument.window = None
        parts = partition_window(generation)
        if instrument.decode_calls != 1 or not instrument.postprocess_calls or not instrument.transformer_calls:
            raise RuntimeError("Missing/ambiguous stage boundaries")
        if instrument.text_calls_in_generation:
            raise RuntimeError("A text encoder reran inside generation")
        peak_allocated = torch.cuda.max_memory_allocated()
        peak_reserved = torch.cuda.max_memory_reserved()
        shape = validate_output(output, cell)
        energy(parts["denoiser"])
        # A short decoder interval can fall between two NVML counter refreshes.
        unresolved = energy(parts["vae_decode"], allow_zero=True) == 0
        energy(text)
        result = dict(
            energy_quality={
                "primary": "text plus combined denoiser/VAE counter energy",
                "short_stage_energy_not_independently_resolved": ["vae_decode"] if unresolved else [],
            },
            i_sample=index,
            seed=cell["seeds"][index],
            prompt_index=index,
            text_encoder=text,
            **parts,
            generation_window=generation.result(),
            output_shape=shape,
            peak_vram_bytes=peak_allocated,
            peak_reserved_vram_bytes=peak_reserved,
            **instrument.metadata(),
        )
        del cond, kwargs, output
    gc.collect()
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["host", "measure"], required=True)
    ap.add_argument("--cell")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.mode == "measure":
        deny_network()
    out = Path(args.out)
    freeze = read_json(args.freeze)
    verify_freeze(freeze)
    plan = freeze["payload"]["plan"]
    cell = next((c for c in plan["cells"] if c["cell_id"] == args.cell), None)
    model = next((m for m in plan["models"] if cell and m["key"] == cell["model_key"]), None)
    if args.mode == "measure" and (not cell or not model):
        ap.error("Select an evaluated cell with --cell")
    from make_plan import build_freeze, build_plan
    if freeze != build_freeze(build_plan()):
        raise ValueError("Plan or revisions differ from the published configuration")
    if args.dry_run:
        if model:
            print(cell["cell_id"], model["repo"], freeze["payload"]["revisions"][model["key"]]["sha"], cell["seeds"])
        return
    target = out / "host.json" if args.mode == "host" else result_path(out, cell)
    payload = dict(status="running", mode=args.mode, freeze_sha256=freeze["sha256"], started_utc=utc(), cell_config=cell, samples=[])
    phase, pipe, instrument = "host", None, StageInstrument()
    try:
        dev = host_check()
        if args.mode == "host":
            lock_log = H.lock_clocks("L40S-48GB-PCIe")
            with H.EnergyWindow(dev) as window:
                H.warm(2.0, dev)
            energy(window.result())
            payload.update(
                status="ok",
                conditions=H.conditions_block(dev, "L40S-48GB-PCIe", extra={"clock_lock_log": lock_log}),
                probe=window.result(),
            )
        else:
            phase = "load"
            revision = freeze["payload"]["revisions"][model["key"]]["sha"]
            pipe = A.load_pipeline(model, revision, Path(os.environ["HF_HUB_CACHE"]), offline=True)
            phase = "configure"
            A.configure(pipe, model, cell)
            payload["inventory"] = A.inventory(pipe)
            instrument.install(pipe)
            H.warm(3.0, dev)
            phase = "warmup"
            payload["warmup"] = warmup(pipe, model, cell, plan, instrument)
            phase = "measure"
            samples_dir = out / "samples" / cell["cell_id"]
            for index in range(cell["samples_planned"]):
                sample = measure(pipe, model, cell, plan, dev, instrument, index)
                atomic_json(samples_dir / f"{index}.json", dict(freeze_sha256=freeze["sha256"], sample=sample))
                payload["samples"].append(sample)
            payload["aggregates"] = summarize(payload["samples"])
            payload["status"] = "ok"
    except Exception as exc:
        payload.update(
            status="failed",
            phase=phase,
            reason=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc(),
        )
    finally:
        instrument.uninstall()
        payload["finished_utc"] = utc()
        atomic_json(target, payload)
    return 0 if payload["status"] == "ok" else 2


if __name__ == "__main__":
    sys.exit(main())
