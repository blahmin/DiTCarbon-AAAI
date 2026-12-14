#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os

import common
from ditcarbon.training.registries import get_model, resolve_workload, Cell
from ditcarbon.training.timing import PhaseTimer, StepTiming, steady_state_stats

RUN_MODES = {"steady": {"warmup": 40, "measured": 300}}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="DDP training-trace harness (records exposed comm).")
    common.add_common_args(p)
    p.add_argument("--model", required=True, help="Backbone name (registry key).")
    p.add_argument("--workload", required=True, choices=["S", "L", "M"])
    p.add_argument("--nproc", type=int, default=None,
                   help="World size (default: env WORLD_SIZE / SLURM).")
    p.add_argument("--checkpointing", choices=["on", "off"], default="off")
    p.add_argument("--run-mode", choices=["steady"], default="steady")
    p.add_argument("--warmup", type=int, default=None)
    p.add_argument("--measured", type=int, default=None)
    p.add_argument("--batch-per-gpu", type=int, default=None)
    p.add_argument("--sample-hz", type=int, default=100)
    p.add_argument("--basename", default=None)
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
    return Cell(experiment="run_ddp_trace", model=args.model, workload=args.workload,
                nproc=world_size, checkpointing=(args.checkpointing == "on"),
                regime="ddp", run_mode=args.run_mode,
                batch_per_gpu=bpg, global_batch=bpg * world_size)


def _steps(args):
    base = RUN_MODES[args.run_mode]
    return (args.warmup if args.warmup is not None else base["warmup"],
            args.measured if args.measured is not None else base["measured"])


def _run_window(model, make_batch, optimizer, loss_fn, n_steps, *, sync, ddp_model,
                use_cuda, device, energy_meter):
    import contextlib
    if energy_meter is not None:
        energy_meter.start()
    per_step = []
    for step in range(n_steps):
        timer = PhaseTimer(use_cuda=use_cuda)
        with timer.phase("dataload"):
            batch = make_batch()
        cm = (ddp_model.no_sync() if (ddp_model is not None and not sync)
              else contextlib.nullcontext())
        with cm:                                    # wraps forward and backward
            with timer.phase("forward"):
                out = model(*batch)
                loss = loss_fn(out)
            with timer.phase("backward"):
                loss.backward()
        with timer.phase("optimizer"):              # optimizer step never all-reduces
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        phases = timer.results()
        total_ms = sum(phases.values())
        st = StepTiming(total_ms=total_ms, forward_ms=phases.get("forward", 0.0),
                        backward_ms=phases.get("backward", 0.0),
                        optimizer_ms=phases.get("optimizer", 0.0),
                        dataload_ms=phases.get("dataload", 0.0))
        row = st.as_row()
        row["step"] = step
        row["sync"] = bool(sync)
        per_step.append(row)
    energy = energy_meter.stop() if energy_meter else None
    totals = [r["total_ms"] for r in per_step]
    mean_total = sum(totals) / len(totals) if totals else 0.0
    return per_step, mean_total, (energy.energy_joules if energy else 0.0), \
        (energy.method if energy else "unavailable")


def main(argv=None) -> int:
    args = parse_args(argv)
    configs = common.load_configs(args)
    world_size = _world_size(args)
    cell = _make_cell(args, configs, world_size)
    warmup, measured = _steps(args)
    spec = get_model(configs["models"], args.model)
    wl = resolve_workload(spec, configs["workloads"], args.workload)

    basename = args.basename or cell.cell_id().replace("|", "__").replace("/", "-")
    print(f"[run_ddp_trace] cell: {cell.cell_id()}")
    print(f"[run_ddp_trace] latent_tokens={wl.latent_tokens} bpg={cell.batch_per_gpu} "
          f"global_batch={cell.global_batch} HxW={wl.height}x{wl.width} frames={wl.frames}")
    print(f"[run_ddp_trace] warmup={warmup} measured={measured} regime=ddp "
          f"checkpointing={args.checkpointing} world_size={world_size} (dry_run={args.dry_run})")
    print("[run_ddp_trace] comm measurement = no_sync() differential "
          "(exposed_comm = T_step[sync] - T_step[no_sync])")

    if args.dry_run:
        print("[run_ddp_trace] DRY RUN — no CUDA, no distributed, nothing written.")
        print(f"[run_ddp_trace] would write traces under subdir 'traces' basename '{basename}'")
        return 0

    try:
        import torch
        import torch.distributed as dist
    except Exception as e:
        raise RuntimeError(f"run_ddp_trace.py real run requires torch: {e}")
    if not torch.cuda.is_available():
        raise RuntimeError("run_ddp_trace.py real run requires CUDA. Use --dry_run for a plan.")

    from ditcarbon.training.model_builder import (
        build_model, synthetic_batch, training_loss,
    )
    from ditcarbon.training.nvml_energy import EnergyMeter
    from ditcarbon.training.distributed import (
        init_distributed, require_process_group, cleanup_distributed,
    )

    rank, _ws, local_rank = init_distributed()
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.reset_peak_memory_stats(device)

    model = build_model(spec).to(device).half()         # DDP: fp16 replica (no FSDP MixedPrecision)
    require_process_group()
    ddp_model = None
    if world_size > 1:
        from torch.nn.parallel import DistributedDataParallel as DDP
        ddp_model = DDP(model, device_ids=[local_rank],
                        gradient_as_bucket_view=True)
        run_model = ddp_model
    else:
        run_model = model
    if args.checkpointing == "on":
        from preflight_fit import _apply_checkpointing
        _apply_checkpointing(model)
    optimizer = torch.optim.AdamW(run_model.parameters(), lr=1e-4)

    def make_batch():
        return synthetic_batch(spec, max(1, cell.batch_per_gpu), wl.latent_tokens,
                               wl.text_tokens, device=device, dtype=torch.float16)

    # warmup (sync) — counter windows open after this.
    for _ in range(warmup):
        b = make_batch(); loss = training_loss(run_model(*b)); loss.backward()
        optimizer.step(); optimizer.zero_grad(set_to_none=True)

    # Resolve the NVML meter by training GPU UUID so non-exclusive SLURM remapping
    # meters the physical compute device.
    try:
        train_uuid = str(torch.cuda.get_device_properties(local_rank).uuid)
    except Exception as error:
        raise RuntimeError("could not resolve the training GPU UUID") from error
    meterA = EnergyMeter(device_indices=[local_rank], device_uuids=[train_uuid],
                         sample_hz=args.sample_hz, require=True)
    rep = meterA.metering_report()
    metered_busid = (rep["metered_busid"].get(local_rank, "") or "").lower()
    metered_uuid = (rep["metered_uuid"].get(local_rank, "") or "").lower()
    # Verify that the NVML handle reports the same physical GPU UUID as PyTorch.
    want_uuid = train_uuid.replace("GPU-", "").strip().lower()
    energy_gpu_verified = metered_uuid == want_uuid and rep["resolution"] == "uuid"
    print(f"[run_ddp_trace][energy] rank={rank} local_rank={local_rank} "
          f"resolution={rep['resolution']} train_uuid={want_uuid or '?'} "
          f"metered_uuid={metered_uuid or '?'} metered_busid={metered_busid or '?'} "
          f"energy_gpu_verified={energy_gpu_verified}")
    if not energy_gpu_verified:
        raise RuntimeError(
            f"energy GPU UUID verification failed: requested {want_uuid}, "
            f"metered {metered_uuid or '?'}"
        )
    util = meterA.read_utilization()
    # Window A: no_sync (compute-only, all-reduce disabled).
    stepsA, meanA, jA, methodA = _run_window(
        run_model, make_batch, optimizer, training_loss, measured,
        sync=False, ddp_model=ddp_model, use_cuda=True, device=device, energy_meter=meterA)
    # Window B: sync (all-reduce enabled, exposed-communication path).
    meterB = EnergyMeter(device_indices=[local_rank], device_uuids=[train_uuid],
                         sample_hz=args.sample_hz, require=True)
    rep_b = meterB.metering_report()
    metered_uuid_b = (rep_b["metered_uuid"].get(local_rank, "") or "").lower()
    if rep_b["resolution"] != "uuid" or metered_uuid_b != want_uuid:
        raise RuntimeError(
            f"energy GPU UUID verification failed: requested {want_uuid}, "
            f"metered {metered_uuid_b or '?'}"
        )
    stepsB, meanB, jB, methodB = _run_window(
        run_model, make_batch, optimizer, training_loss, measured,
        sync=True, ddp_model=ddp_model, use_cuda=True, device=device, energy_meter=meterB)

    exposed_comm_ms = max(meanB - meanA, 0.0)
    comm_fraction = exposed_comm_ms / meanB if meanB > 0 else 0.0
    peak_alloc = torch.cuda.max_memory_allocated(device) / 1e6
    peak_reserved = torch.cuda.max_memory_reserved(device) / 1e6
    util_end = meterB.read_utilization()

    # Sum GPU-only energy across ranks for the sync window.
    def _allsum(x):
        if world_size > 1:
            t = torch.tensor([x], device=device); dist.all_reduce(t, op=dist.ReduceOp.SUM)
            return float(t.item())
        return x
    jB_all = _allsum(jB); jA_all = _allsum(jA)
    j_per_step = jB_all / max(1, measured)
    j_per_step_nosync = jA_all / max(1, measured)
    j_per_sample = j_per_step / max(1, cell.global_batch)

    if rank == 0:
        out_dir = common.out_dir_for(args, configs, "traces")
        prov = common.provenance(configs)
        # Attach measured exposed communication to each per-step sync row.
        for r in stepsB:
            r["comm_ms"] = exposed_comm_ms
            r["comm_fraction"] = comm_fraction
            r["comm_method"] = "ddp_no_sync_differential"
            r["energy_j_step"] = j_per_step
            r["energy_method"] = methodB
        run_summary = {
            **cell.as_row(),
            "warmup_steps": warmup, "measured_steps": measured,
            "latent_tokens": wl.latent_tokens, "text_tokens": wl.text_tokens,
            "height": wl.height, "width": wl.width, "frames": wl.frames,
            "energy_method": methodB, "energy_boundary": "gpu_only_nvml",
            "energy_window_j_total_all_ranks": jB_all,
            "j_per_step": j_per_step, "j_per_step_nosync": j_per_step_nosync,
            "j_per_sample": j_per_sample,
            "comm_method": "ddp_no_sync_differential",
            "mean_step_ms_sync": meanB, "mean_step_ms_nosync": meanA,
            "exposed_comm_ms": exposed_comm_ms, "comm_fraction": comm_fraction,
            "eta_measured_n": (meanA / meanB) if meanB > 0 else 1.0,  # T_comp/T_step
            # energy-meter verification (which physical GPU was metered)
            "energy_metering_resolution": rep["resolution"],
            "energy_train_uuid": want_uuid, "energy_metered_uuid": metered_uuid,
            "energy_metered_busid": metered_busid,
            "energy_gpu_verified": energy_gpu_verified,
            "peak_allocated_mb_rank0": peak_alloc, "peak_reserved_mb_rank0": peak_reserved,
            "sm_util_pct_start": (util or {}).get("sm_util_pct"),
            "sm_util_pct_end": (util_end or {}).get("sm_util_pct"),
            "steady_state_sync": steady_state_stats([r["total_ms"] for r in stepsB]),
            "steady_state_nosync": steady_state_stats([r["total_ms"] for r in stepsA]),
            "random_init_systems_trace": True,
            **prov,
        }
        common.write_jsonl(stepsB, out_dir / f"{basename}.steps.jsonl")
        common.write_jsonl(stepsA, out_dir / f"{basename}.steps_nosync.jsonl")
        common.write_jsonl([run_summary], out_dir / f"{basename}.summary.jsonl")
        common.write_csv(stepsB, out_dir / f"{basename}.steps.csv")
        print(f"[run_ddp_trace] mean_step sync={meanB:.3f}ms nosync={meanA:.3f}ms "
              f"-> exposed_comm={exposed_comm_ms:.3f}ms ({comm_fraction*100:.1f}%) "
              f"eta={run_summary['eta_measured_n']:.4f}")
        print(f"[run_ddp_trace] energy_method={methodB} J/step={j_per_step:.2f} "
              f"J/sample={j_per_sample:.3f}")
        print(f"[run_ddp_trace] wrote traces to {out_dir} (basename {basename})")

    meterA.shutdown(); meterB.shutdown()
    cleanup_distributed()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
