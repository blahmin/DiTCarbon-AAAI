#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import json
import time
import sys
import traceback

import common
from ditcarbon.training.registries import get_model, resolve_workload, Cell
from ditcarbon.training.timing import PhaseTimer, StepTiming, steady_state_stats

SYNCHRONIZED_PROTOCOLS = ("synchronized", "synchronized_v1")
MEASUREMENT_PROTOCOLS = ("standard", *SYNCHRONIZED_PROTOCOLS)

RUN_MODES = {
    "steady": {"warmup": 40, "measured": 300},
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="FSDP training-trace harness.")
    common.add_common_args(p)
    p.add_argument("--model", required=True, help="Backbone name (registry key).")
    p.add_argument("--workload", required=True, choices=["S", "L"])
    p.add_argument("--nproc", type=int, default=None,
                   help="World size (default: env WORLD_SIZE / SLURM).")
    p.add_argument("--checkpointing", choices=["on", "off"], default="off")
    p.add_argument("--regime", choices=["fsdp"], default="fsdp")
    p.add_argument("--run-mode", choices=["steady"], default="steady")
    p.add_argument("--warmup", type=int, default=None, help="Override warmup steps (30-50 typical).")
    p.add_argument("--measured", type=int, default=None, help="Override measured steps.")
    p.add_argument("--batch-per-gpu", type=int, default=None,
                   help="Override per-GPU batch (default: workload S/L batch).")
    p.add_argument("--sample-hz", type=int, default=100,
                   help="Power-sampling rate for the NVML fallback.")
    p.add_argument("--basename", default=None)
    p.add_argument("--measurement-protocol", choices=MEASUREMENT_PROTOCOLS, default="standard")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--require-total-energy-counter", action="store_true")
    p.add_argument("--campaign-metadata", default=None, help="Immutable campaign/task binding JSON.")
    p.add_argument("--workload-contract", choices=["released", "v100_training"], default="released",
                   help="Synthetic-token contract for training workloads (released default or V100 video contract).")
    return p.parse_args(argv)


def _world_size(args) -> int:
    if args.nproc:
        return args.nproc
    for key in ("WORLD_SIZE", "SLURM_NTASKS", "SLURM_NPROCS"):
        if os.environ.get(key):
            return int(os.environ[key])
    return 1


def _make_cell(args, configs, world_size) -> Cell:
    spec = get_model(configs["models"], args.model)
    wl = resolve_workload(spec, configs["workloads"], args.workload)
    bpg = args.batch_per_gpu if args.batch_per_gpu is not None else wl.batch_per_gpu
    return Cell(
        experiment="run_trace", model=args.model, workload=args.workload, nproc=world_size,
        checkpointing=(args.checkpointing == "on"), regime=args.regime,
        run_mode=args.run_mode, batch_per_gpu=bpg, global_batch=bpg * world_size,
    )


def _resolved_training_workload(args, spec, configs):
    wl = resolve_workload(spec, configs["workloads"], args.workload)
    if args.workload_contract == "v100_training" and spec.get("media") == "video":
        # The V100 video training S configuration uses three synthetic latent frames.
        if args.model not in ("Wan2.1-1.3B", "CogVideoX-2B") or args.workload != "S":
            raise ValueError("v100_training video contract is restricted to Wan2.1-1.3B and CogVideoX-2B workload S")
        if (wl.height, wl.width, wl.frames, wl.spatial_latent_tokens, wl.latent_frames) != (256, 256, 8, 256, 3):
            raise ValueError("v100_training video workload geometry mismatch")
        if wl.latent_tokens != 768:
            raise ValueError("Unexpected video latent token count")
    return wl


def _steps(args):
    base = RUN_MODES[args.run_mode]
    warmup = args.warmup if args.warmup is not None else base["warmup"]
    measured = args.measured if args.measured is not None else base["measured"]
    return warmup, measured


def train_loop(model, make_batch, optimizer, training_loss_fn, n_warmup, n_measured,
               energy_meter=None, use_cuda=False, device=None,
               measurement_protocol="standard", synchronize=None, barrier=None,
               record_losses=False):
    if measurement_protocol not in MEASUREMENT_PROTOCOLS:
        raise ValueError(f"Unknown measurement protocol: {measurement_protocol!r}")
    synchronized = measurement_protocol in SYNCHRONIZED_PROTOCOLS
    if use_cuda:
        import torch

    # Warmup (discarded) before opening the energy measurement window.
    for _ in range(n_warmup):
        _one_step(model, make_batch, optimizer, training_loss_fn, use_cuda, device)

    if synchronized:
        synchronize = synchronize or (lambda: torch.cuda.synchronize(device))
        synchronize()
        if barrier is not None:
            barrier()
        synchronize()

    # Open the energy window at the steady-state boundary (counter_before).
    if energy_meter is not None:
        energy_meter.start()

    per_step = []
    losses = []
    for step in range(n_measured):
        timer = PhaseTimer(use_cuda=use_cuda)
        with timer.phase("dataload"):
            batch = make_batch()
        with timer.phase("forward"):
            out = model(*batch)
            loss = training_loss_fn(out)
        with timer.phase("backward"):
            loss.backward()
        with timer.phase("optimizer"):
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        phases = timer.results()
        if record_losses:
            # Retain scalars without synchronizing/copying them during the window.
            losses.append(loss.detach())

        total_ms = sum(phases.values())
        st = StepTiming(
            total_ms=total_ms,
            forward_ms=phases.get("forward", 0.0),
            backward_ms=phases.get("backward", 0.0),
            optimizer_ms=phases.get("optimizer", 0.0),
            dataload_ms=phases.get("dataload", 0.0),
        )
        # Upper bound on exposed communication/synchronization residual.
        residual = total_ms - (st.forward_ms + st.backward_ms + st.optimizer_ms + st.dataload_ms)
        st.comm_ms = max(residual, 0.0) if use_cuda else None
        row = st.as_row()
        row["step"] = step
        per_step.append(row)

    # Close the energy measurement window.
    if synchronized:
        synchronize()
    energy_result = energy_meter.stop() if energy_meter else None
    step_times = [r["total_ms"] for r in per_step]
    summary = {"steady_state_ms": steady_state_stats(step_times)}
    if record_losses:
        summary["finite_losses"] = bool(torch.isfinite(torch.stack(losses)).all().item())
        summary["loss_values"] = [float(v) for v in torch.stack(losses).cpu().tolist()]
    if energy_result is not None:
        window_j = energy_result.energy_joules
        j_per_step = window_j / n_measured if n_measured > 0 else 0.0
        summary["energy_method"] = energy_result.method            # nvml_total_energy_counter | nvml_power_sampling | unavailable
        summary["energy_window_j"] = window_j
        summary["j_per_step_window"] = j_per_step
        summary["energy_raw"] = energy_result.as_dict()
        for r in per_step:
            r["energy_j_step"] = j_per_step
            r["energy_method"] = energy_result.method
    return per_step, summary


def _one_step(model, make_batch, optimizer, training_loss_fn, use_cuda, device):
    batch = make_batch()
    out = model(*batch)
    loss = training_loss_fn(out)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def main(argv=None) -> int:
    args = parse_args(argv)
    configs = common.load_configs(args)
    world_size = _world_size(args)
    cell = _make_cell(args, configs, world_size)
    warmup, measured = _steps(args)
    if warmup < 0 or measured < 1:
        raise ValueError("Invalid step counts")
    spec = get_model(configs["models"], args.model)
    wl = _resolved_training_workload(args, spec, configs)

    basename = args.basename or cell.cell_id().replace("|", "__").replace("/", "-")
    print(f"[run_trace] cell: {cell.cell_id()}")
    print(f"[run_trace] latent_tokens={wl.latent_tokens} text_tokens={wl.text_tokens} "
          f"bpg={cell.batch_per_gpu} global_batch={cell.global_batch} "
          f"HxW={wl.height}x{wl.width} frames={wl.frames}")
    print(f"[run_trace] warmup={warmup} measured={measured} regime={args.regime} "
          f"checkpointing={args.checkpointing} (dry_run={args.dry_run})")

    if args.dry_run:
        print(f"[run_trace] energy boundary: GPU-only NVML "
              f"(prefer total-energy counter; fallback power-sample @ {args.sample_hz}Hz)")
        print(f"[run_trace] would write traces under subdir 'traces' basename '{basename}'")
        print("[run_trace] DRY RUN — no CUDA, no distributed, nothing written.")
        return 0

    try:
        import torch
        import torch.distributed as dist
    except Exception as e:
        raise RuntimeError(f"run_trace.py real run requires torch: {e}")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "run_trace.py real run requires CUDA. No GPU detected. Use --dry_run "
            "for a plan, or launch on collection host via torchrun."
        )

    from torch.distributed.fsdp import (
        FullyShardedDataParallel as FSDP, ShardingStrategy, MixedPrecision,
    )
    from torch.distributed.fsdp.wrap import ModuleWrapPolicy
    from ditcarbon.training.model_builder import (
        build_model, synthetic_batch, training_loss, transformer_block_classes,
    )
    from ditcarbon.training.nvml_energy import EnergyMeter
    from ditcarbon.training.distributed import (
        init_distributed, require_process_group, cleanup_distributed,
    )

    # Initialize the process group before FSDP wrapping (required even at world_size=1).
    rank, _ws, local_rank = init_distributed()
    if _ws != world_size:
        raise RuntimeError("Configured world size differs from initialized process group")
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.reset_peak_memory_stats(device)

    if args.seed is not None:
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
    model = build_model(spec).to(device)
    actual_parameters = sum(p.numel() for p in model.parameters())
    mp = MixedPrecision(param_dtype=torch.float16, reduce_dtype=torch.float16,
                        buffer_dtype=torch.float16)
    require_process_group()
    policy = ModuleWrapPolicy(set(transformer_block_classes()))
    model = FSDP(model, sharding_strategy=ShardingStrategy.FULL_SHARD,
                 mixed_precision=mp, auto_wrap_policy=policy, device_id=local_rank,
                 use_orig_params=True)
    if args.checkpointing == "on":
        from preflight_fit import _apply_checkpointing
        _apply_checkpointing(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    input_seed = None if args.seed is None else 100000 + 100 * args.seed + rank
    if input_seed is not None:
        torch.manual_seed(input_seed)
        torch.cuda.manual_seed(input_seed)
    out_dir = common.out_dir_for(args, configs, "traces")
    out_dir.mkdir(parents=True, exist_ok=True)
    binding = {}
    if args.campaign_metadata:
        with open(args.campaign_metadata, encoding="utf-8") as f:
            binding = json.load(f)
    runtime_metadata = {
        "workload_contract": args.workload_contract,
        "released_resolver_latent_tokens": resolve_workload(spec, configs["workloads"], args.workload).latent_tokens,
        "measurement_protocol": args.measurement_protocol, "model_seed": args.seed,
        "input_seed": input_seed, "actual_parameters": actual_parameters,
        "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
        "nccl_version": torch.cuda.nccl.version(), "rank": rank, "world_size": _ws,
        "effective_sharding_strategy": str(getattr(model, "sharding_strategy", "none")),
        "backward_prefetch": str(getattr(model, "backward_prefetch", None)),
        "forward_prefetch": getattr(model, "forward_prefetch", None),
        "limit_all_gathers": getattr(model, "limit_all_gathers", None),
        "optimizer_defaults": {k: str(v) for k, v in optimizer.defaults.items()},
        "transport": {k: os.environ.get(k) for k in ("NCCL_IB_DISABLE", "NCCL_P2P_DISABLE", "NCCL_DEBUG", "DITCARBON_DIST_TIMEOUT_SEC")},
        "campaign": binding,
    }

    def make_batch():
        return synthetic_batch(spec, max(1, cell.batch_per_gpu), wl.latent_tokens,
                               wl.text_tokens, device=device, dtype=torch.float16)

    try:
        train_uuid = str(torch.cuda.get_device_properties(local_rank).uuid)
    except Exception as error:
        raise RuntimeError("could not resolve the training GPU UUID") from error
    meter = EnergyMeter(
        device_indices=[local_rank],
        device_uuids=[train_uuid],
        sample_hz=args.sample_hz,
        require=True,
    )
    if args.require_total_energy_counter and not meter.supports_per_step:
        raise RuntimeError("Campaign requires the cumulative NVML energy counter")
    rep = meter.metering_report()
    metered_uuid = (rep["metered_uuid"].get(local_rank, "") or "").lower()
    want_uuid = train_uuid.replace("GPU-", "").strip().lower()
    energy_gpu_verified = (
        metered_uuid == want_uuid and rep["resolution"] == "uuid"
    )
    if not energy_gpu_verified:
        raise RuntimeError(
            f"energy GPU UUID verification failed: requested {want_uuid}, "
            f"metered {metered_uuid or '?'}"
        )
    util = meter.read_utilization()

    per_step, summary = train_loop(
        model, make_batch, optimizer, training_loss, warmup, measured,
        energy_meter=meter, use_cuda=True, device=device,
        measurement_protocol=args.measurement_protocol,
        barrier=dist.barrier if world_size > 1 else None,
        record_losses=(args.campaign_metadata is not None),
    )

    peak_alloc = torch.cuda.max_memory_allocated(device) / 1e6
    peak_reserved = torch.cuda.max_memory_reserved(device) / 1e6
    util_end = meter.read_utilization()

    rank_record = {
        **cell.as_row(), **runtime_metadata, "energy_raw": summary.get("energy_raw"),
        "steady_state": summary["steady_state_ms"], "finite_losses": summary.get("finite_losses", True),
        "loss_values": summary.get("loss_values"), "warmup_steps": warmup, "measured_steps": measured,
        "energy_train_uuid": want_uuid, "energy_metered_uuid": metered_uuid,
        "energy_gpu_verified": energy_gpu_verified, "peak_allocated_mb": peak_alloc,
        "peak_reserved_mb": peak_reserved, "available_memory_bytes": torch.cuda.get_device_properties(local_rank).total_memory,
        "height": wl.height, "width": wl.width, "frames": wl.frames,
        "latent_tokens": wl.latent_tokens, "text_tokens": wl.text_tokens,
    }
    common.write_jsonl(per_step, out_dir / f"{basename}.rank{rank}.steps.jsonl")
    common.write_jsonl([rank_record], out_dir / f"{basename}.rank{rank}.summary.jsonl")

    # Sum GPU-only energy across ranks (J/step), then J/sample.
    local_window_j = summary.get("energy_window_j", 0.0) or 0.0
    if world_size > 1:
        t = torch.tensor([local_window_j], device=device, dtype=torch.float64 if args.campaign_metadata else torch.float32)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        total_window_j = float(t.item())
    else:
        total_window_j = local_window_j
    j_per_step = total_window_j / max(1, measured)
    j_per_sample = j_per_step / max(1, cell.global_batch)

    if rank == 0:
        out_dir = common.out_dir_for(args, configs, "traces")
        prov = common.provenance(configs)
        run_summary = {
            **cell.as_row(),
            **runtime_metadata,
            "warmup_steps": warmup, "measured_steps": measured,
            "latent_tokens": wl.latent_tokens, "text_tokens": wl.text_tokens,
            "height": wl.height, "width": wl.width, "frames": wl.frames,
            "energy_method": summary.get("energy_method"),
            "energy_boundary": "gpu_only_nvml",
            "energy_window_j_total_all_ranks": total_window_j,
            "j_per_step": j_per_step, "j_per_sample": j_per_sample,
            "energy_metering_resolution": rep["resolution"],
            "energy_train_uuid": want_uuid,
            "energy_metered_uuid": metered_uuid,
            "energy_gpu_verified": energy_gpu_verified,
            "peak_allocated_mb_rank0": peak_alloc, "peak_reserved_mb_rank0": peak_reserved,
            "sm_util_pct_start": (util or {}).get("sm_util_pct"),
            "sm_util_pct_end": (util_end or {}).get("sm_util_pct"),
            "mem_util_pct_end": (util_end or {}).get("mem_util_pct"),
            "steady_state": summary.get("steady_state_ms"),
            "random_init_systems_trace": True,
            **prov,
        }
        common.write_jsonl(per_step, out_dir / f"{basename}.steps.jsonl")
        common.write_jsonl([run_summary], out_dir / f"{basename}.summary.jsonl")
        common.write_csv(per_step, out_dir / f"{basename}.steps.csv")
        print(f"[run_trace] energy_method={run_summary['energy_method']} "
              f"J/step={j_per_step:.2f} J/sample={j_per_sample:.3f} "
              f"CV={summary['steady_state_ms']['cv']:.4f}")
        print(f"[run_trace] wrote traces to {out_dir} (basename {basename})")

    meter.shutdown()
    cleanup_distributed()
    return 0 if summary.get("finite_losses", True) else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        # Persist rank-specific failures even when a collective or allocation fails.
        try:
            failure_args = parse_args()
            failure_configs = common.load_configs(failure_args)
            failure_dir = common.out_dir_for(failure_args, failure_configs, "traces")
            common.write_jsonl([{"error_type": type(error).__name__, "message": str(error),
                                 "traceback": traceback.format_exc(), "unix_s": time.time(),
                                 "rank": int(os.environ.get("RANK", 0))}],
                                failure_dir / f"failure.rank{os.environ.get('RANK', '0')}.jsonl")
        except Exception:
            pass
        raise
