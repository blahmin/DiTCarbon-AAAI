from __future__ import annotations

import argparse
import gc
import math
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "trt"))
sys.path.insert(0, str(HERE.parent / "inference_e2e"))
sys.path.insert(0, str(HERE.parent / "support"))

import harness_lib as H

PACKAGE_ROOT = HERE.parents[1]
ONNX_DIR = HERE / "onnx"
ENG_DIR = HERE / "engines"
LOG_DIR = HERE / "logs"

WORKLOADS = {
    "dit512": dict(family="dit", eager="dit"),
    "pixart512": dict(family="pixart", eager="pixart512"),
    "pixart1024": dict(family="pixart", eager="pixart1024"),
    "latteB": dict(family="latte", eager="latte"),
    "cog5b": dict(family="cog", eager="cog"),
    "cog2b": dict(family="cog", eager="cog2b"),
}
ENGINE_SUFFIX = {"fp16": "fp16", "w8a8_mlp_only": "mlp",
                 "w8a8_all_linears": "all"}
BUILD_MODE = {"fp16": "fp16", "mlp": "mlp", "all": "linear"}


def workload_of(cell) -> str:
    w = cell["config_id"].split("_")[0]
    if w not in WORKLOADS:
        raise KeyError(f"config_id {cell['config_id']} has unknown workload {w!r}")
    return w


def ensure_onnx(workload: str, log_f) -> Path:
    p = ONNX_DIR / f"{workload}.onnx"
    if p.exists():
        return p
    ONNX_DIR.mkdir(exist_ok=True)
    cmd = [sys.executable, str(HERE / "trt" / "export_onnx_a100.py"),
           workload, str(p)]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(HERE))
    log_f.write_text(f"$ {' '.join(cmd)}\n{r.stdout}\n{r.stderr}")
    if r.returncode != 0 or not p.exists():
        raise RuntimeError(f"ONNX export failed for {workload} "
                           f"(rc={r.returncode}; log: {log_f.name})")
    return p


def ensure_engine(workload: str, suffix: str, skip_build: bool) -> Path:
    plan = ENG_DIR / f"{workload}_{suffix}.plan"
    if plan.exists():
        return plan
    if skip_build:
        raise RuntimeError(f"engine {plan.name} missing and --skip-trt-build set")
    ENG_DIR.mkdir(exist_ok=True)
    LOG_DIR.mkdir(exist_ok=True)
    onnx = ensure_onnx(workload, LOG_DIR / f"export_{workload}.log")
    fam = WORKLOADS[workload]["family"]
    ws_gb = 24
    cmd = [sys.executable, str(HERE / "trt" / "build_int8_forced.py"),
           str(onnx), str(plan), fam, BUILD_MODE[suffix], str(ws_gb)]
    log_f = LOG_DIR / f"build_{workload}_{suffix}.log"
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(HERE))
    log_f.write_text(f"$ {' '.join(cmd)}\n{r.stdout}\n{r.stderr}")
    if r.returncode != 0 or not plan.exists():
        raise RuntimeError(f"engine build failed for {plan.name} "
                           f"(rc={r.returncode}; log: {log_f.name})")
    return plan


def measure_trt_cell(cell, dev) -> dict:
    import trt_common as T
    import verify_dispatch as V
    suffix = ENGINE_SUFFIX[cell["precision_path"]]
    workload = workload_of(cell)
    plan = ENG_DIR / f"{workload}_{suffix}.plan"
    S = cell["steps"]

    H.warm(3.0, dev)
    runtime, engine = T.load_engine(str(plan))

    # Verify TensorRT dispatch before timing so INT8 engines do not silently fall back to FP16.
    layers_json = str(plan) + ".layers.json"
    disp = V.verify(layers_json)
    if suffix != "fp16" and disp["verdict"].startswith("RED"):
        raise RuntimeError(
            f"dispatch RED for {plan.name}: no INT8 kernels detected; refusing "
            f"silent FP16 fallback (layer json: {layers_json})")

    # Scale warmup and iteration counts from an untimed latency probe.
    probe = T.time_engine(engine, warmup=2, iters=3)
    lat_est = probe["latency_median_ms"] / 1000.0
    warmup = max(5, min(50, int(2.0 / max(lat_est, 1e-4))))
    iters = max(20, min(300, int(20.0 / max(lat_est, 1e-4))))
    tstats = T.time_engine(engine, warmup=warmup, iters=iters)
    lat_ms = tstats["latency_median_ms"]

    # Energy window: >=200 inferences or >=2 s of work, capped at ~60 s for slow engines.
    context = engine.create_execution_context()
    bufs = T.alloc_io(engine, context)   # noqa: F841 kept alive
    lat_s = lat_ms / 1000.0
    n_energy = min(max(200, math.ceil(2.0 / lat_s)),
                   max(3, math.ceil(60.0 / lat_s)))
    with H.EnergyWindow(dev) as ew:
        T.run_n(engine, context, bufs, n_energy)
    en = ew.result()
    e_J = en["energy_counter_J"] or en["energy_trapezoid_J"]
    e_per_inf = (e_J / n_energy) if e_J else None
    power_w = en["mean_power_w"]

    denoise_s = lat_s * S
    denoise_J = (e_per_inf * S) if e_per_inf else None
    wh = (denoise_J / 3600.0) if denoise_J else None
    return {
        "executor": "TensorRT",
        "engine": plan.name,
        "engine_size_mb": T.engine_size_mb(str(plan)),
        "latency_median_ms": lat_ms,
        "latency_mean_ms": tstats["latency_mean_ms"],
        "latency_p99_ms": tstats["latency_p99_ms"],
        "warmup": warmup, "iters": iters,
        "denoise_loop_s": denoise_s,
        "energy_per_inference_J": e_per_inf,
        "denoise_loop_energy_J": denoise_J,
        "denoise_loop_energy_Wh": wh,
        "boundary": "denoise_loop (engine inference x steps)",
        "power_w": power_w,
        "alpha_vs_tdp": (power_w / cell["tdp_w"]) if power_w else None,
        "energy_window": en,
        "n_energy_inferences": n_energy,
        "dispatch": disp,
        "layers_json": layers_json,
    }


def _load_eager_pipe(kind: str):
    import torch
    if kind == "dit":
        from diffusers import DiTPipeline, DPMSolverMultistepScheduler
        pipe = DiTPipeline.from_pretrained("facebook/DiT-XL-2-512",
                                           torch_dtype=torch.float16)
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            pipe.scheduler.config)
    elif kind == "pixart512":
        from diffusers import PixArtSigmaPipeline
        try:
            pipe = PixArtSigmaPipeline.from_pretrained(
                "PixArt-alpha/PixArt-Sigma-XL-2-512-MS", torch_dtype=torch.float16)
        except Exception as error:
            raise RuntimeError(
                "failed to load requested PixArt-Sigma checkpoint "
                "PixArt-alpha/PixArt-Sigma-XL-2-512-MS"
            ) from error
    elif kind == "pixart1024":
        from diffusers import PixArtSigmaPipeline
        pipe = PixArtSigmaPipeline.from_pretrained(
            "PixArt-alpha/PixArt-Sigma-XL-2-1024-MS", torch_dtype=torch.float16)
    elif kind == "cog":
        from diffusers import CogVideoXPipeline
        pipe = CogVideoXPipeline.from_pretrained("THUDM/CogVideoX-5b",
                                                 torch_dtype=torch.float16)
        try:
            pipe.vae.enable_tiling()
        except Exception as error:
            raise RuntimeError("collection operation failed") from error
    elif kind == "cog2b":
        from diffusers import CogVideoXPipeline
        pipe = CogVideoXPipeline.from_pretrained("THUDM/CogVideoX-2b",
                                                 torch_dtype=torch.float16)
        try:
            pipe.vae.enable_tiling()
        except Exception as error:
            raise RuntimeError("collection operation failed") from error
    else:
        raise KeyError(kind)
    pipe.set_progress_bar_config(disable=True)
    return pipe.to("cuda")


def _eager_gen_fn(kind, pipe, cell):
    import torch
    S = cell["steps"]
    if kind == "dit":
        def gen(seed):
            g = torch.Generator("cuda").manual_seed(seed)
            pipe(class_labels=[207], num_inference_steps=S, guidance_scale=4.0,
                 generator=g, output_type="np")
    elif kind in ("pixart512", "pixart1024"):
        size = 512 if kind == "pixart512" else 1024
        m_tok = cell["m_text_tokens"]
        def gen(seed):
            g = torch.Generator("cuda").manual_seed(seed)
            pipe("A photograph of a lighthouse on a rocky coast at sunset",
                 num_inference_steps=S, guidance_scale=4.5, height=size,
                 width=size, generator=g, output_type="pt",
                 max_sequence_length=m_tok)
    elif kind in ("cog", "cog2b"):
        def gen(seed, steps=None):
            g = torch.Generator("cuda").manual_seed(seed)
            pipe(prompt="A lighthouse on a rocky coast at sunset, waves",
                 negative_prompt="", height=480, width=720, num_frames=49,
                 num_inference_steps=(steps or S), guidance_scale=6.0,
                 generator=g, output_type="pt")
    else:
        raise KeyError(kind)
    return gen


class _LatteBare:
    def __init__(self):
        import torch
        sys.path.insert(0, str(HERE.parent / "support"))
        from ditcarbon.training.model_builder import LatteModel
        SPEC = dict(num_attention_heads=12, attention_head_dim=64, depth=12,
                    f=4, time_embed_dim=768,
                    latte_token_split={4096: [16, 256]})
        self.model = LatteModel(SPEC).to("cuda").half().eval()
        self.transformer = self.model
        d = 768
        self.hs = torch.randn(2, 4096, d, dtype=torch.float16, device="cuda")
        self.te = torch.randn(2, d, dtype=torch.float16, device="cuda")

    def gen_fn(self, cell):
        import torch
        S = cell["steps"]
        def gen(seed, steps=None):
            with torch.no_grad():
                for _ in range(steps or S):
                    self.model(self.hs, self.te)
        return gen


def measure_eager_condition(gen_fn, transformer, dev, is_video) -> dict:
    import torch
    import quant_modules as Q
    H.warm(3.0, dev)
    for s in range(1 if is_video else 2):
        gen_fn(1000 + s)
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    min_gens = 1 if is_video else 3
    denoise_times = []
    with H.EnergyWindow(dev) as ew:
        with Q.TimedTransformer(transformer) as tt:
            cum, i = 0.0, 0
            while (cum < 12.0 or i < min_gens) and i < 8:
                tt.reset()
                gen_fn(2000 + i)
                dt_ = tt.total()
                denoise_times.append(dt_)
                cum += dt_
                i += 1
    en = ew.result()
    med = float(statistics.median(denoise_times))
    power_w = en["mean_power_w"]
    return {
        "n_gens": len(denoise_times),
        "denoise_s_per_gen": denoise_times,
        "med_denoise_s": med,
        "power_w": power_w,
        "energy_denoise_J": (med * power_w) if power_w else None,
        "energy_window_J": en["energy_counter_J"],
        "energy_window_s": en["window_s"],
        "sm_mhz_mean": en["sm_mhz_mean"], "sm_mhz_min": en["sm_mhz_min"],
        "peak_mem_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1),
        "protocol": (
            f"TimedTransformer targets 12 s of denoising with a minimum of "
            f"{min_gens} and a maximum of 8 outputs"
        ),
    }


def dispatch_pass(gen_fn, is_video) -> dict:
    import quant_modules as Q
    with Q.OpCounter() as oc:
        if is_video:
            try:
                gen_fn(9999, steps=2)   # fingerprint presence, not count
            except TypeError:
                gen_fn(9999)
        else:
            gen_fn(9999)
    fp = oc.fingerprint()
    fp["note"] = "separate untimed pass; video fingerprint at 2 steps"
    return fp


def measure_eager_cell(cell, dev, store) -> dict:
    import torch
    import quant_modules as Q
    workload = workload_of(cell)
    kind = WORKLOADS[workload]["eager"]
    is_video = kind in ("cog", "cog2b")
    path = cell["precision_path"]     # weight_only_w8a16 | int8_w8a8
    S = cell["steps"]

    # aux eager-fp16 baseline once per (workload, steps)
    aux_id = cell["fp16_control"]
    aux_path = store.path(aux_id)

    if kind == "latte":
        bare = _LatteBare()
        gen_fn = bare.gen_fn(cell)
        transformer = bare.transformer
        pipe = None
    else:
        pipe = _load_eager_pipe(kind)
        gen_fn = _eager_gen_fn(kind, pipe, cell)
        transformer = pipe.transformer

    try:
        if not aux_path.exists():
            fp16_res = measure_eager_condition(gen_fn, transformer, dev, is_video)
            fp16_res["dispatch"] = dispatch_pass(gen_fn, is_video)
            store.write(aux_id, {
                "aux": "eager fp16 baseline", "workload": workload, "steps": S,
                "kind": kind, "result": fp16_res, "utc": H.utcstamp()})

        targets = (Q.TARGETS_LATTE if kind == "latte" else Q.TARGETS_DIFFUSERS)
        if path == "weight_only_w8a16":
            swapped = Q.swap_linears_w8a16(transformer, targets)
        elif path == "int8_w8a8":
            swapped = Q.swap_linears_w8a8(transformer, targets)
        else:
            raise ValueError(f"unexpected eager precision_path {path}")
        if not swapped:
            raise RuntimeError(f"0 linears swapped for {path} (targets "
                               f"{targets}) — module naming drift; refusing "
                               f"to measure an unswapped model as quantized")

        res = measure_eager_condition(gen_fn, transformer, dev, is_video)
        res["dispatch"] = dispatch_pass(gen_fn, is_video)
        res["n_swapped"] = len(swapped)
        res["swapped_sample"] = swapped[:6]
        res["executor"] = "eager-torch"
        res["boundary"] = "denoise_loop (TimedTransformer sum)"
        res["aux_fp16_baseline_ref"] = aux_id + ".json"
        wh = (res["energy_denoise_J"] / 3600.0) if res["energy_denoise_J"] else None
        res["denoise_loop_energy_Wh"] = wh
        return res
    finally:
        if pipe is not None:
            del pipe
        gc.collect()
        try:
            torch.cuda.empty_cache()
        except Exception as error:
            raise RuntimeError("collection operation failed") from error


def run_cell(cell, dev, store, conditions_ref):
    cid = cell["config_id"]
    try:
        if cell["executor"] == "TensorRT":
            suffix = ENGINE_SUFFIX[cell["precision_path"]]
            ensure_engine(workload_of(cell), suffix,
                          skip_build=run_cell.skip_trt_build)
            res = measure_trt_cell(cell, dev)
        else:
            res = measure_eager_cell(cell, dev, store)
    except BaseException as e:
        if isinstance(e, KeyboardInterrupt):
            raise
        store.write(cid, H.could_not_run(cell, "measure", e, conditions_ref))
        return "could_not_run"
    payload = {
        "cell_id": cid,
        "campaign": run_cell.campaign,
        "status": "ok",
        "cell_config": cell,
        "conditions_ref": conditions_ref,
        "result": res,
        "utc": H.utcstamp(),
    }
    store.write(cid, payload)
    return "ok"


run_cell.skip_trt_build = False
run_cell.campaign = "campaign_quant_a100"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Quantization collection")
    ap.add_argument("--runplan", default=str(HERE / "runplan_quant_a100.json"))
    ap.add_argument("--results-dir", default=str(HERE / "results"))
    ap.add_argument("--cells", default=None,
                    help="substring filter on config_id (comma-separated)")
    ap.add_argument("--max-cells", type=int, default=None)
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--skip-trt-build", action="store_true",
                    help="fail cells whose engines are not pre-built")
    ap.add_argument("--no-lock", action="store_true")
    ap.add_argument("--force-device", action="store_true")
    ap.add_argument("--device", default=None,
                    help="run-plan device key (default: from the runplan cells' "
                         "device field, else A100-80GB-PCIe)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    run_cell.skip_trt_build = args.skip_trt_build

    plan = H.load_runplan(args.runplan)
    run_cell.campaign = plan["campaign"]
    controls = {a["raw_id"] for a in plan["auxiliary_controls"]}
    if controls != {c["fp16_control"] for c in plan["cells"] if c["executor"] == "eager-torch"}:
        raise ValueError("Incorrect FP16 control roster")
    if args.dry_run:
        for cell in plan["cells"]:
            print(cell["config_id"], workload_of(cell), cell.get("fp16_control", ""))
        return 0
    dev = H.NvmlDevice()
    # Resolve the target device key from the runplan unless overridden with --device.
    plan_devices = sorted({c.get("device") for c in plan["cells"] if c.get("device")})
    device_key = args.device or (plan_devices[0] if len(plan_devices) == 1
                                 else "A100-80GB-PCIe")
    H.verify_device(dev, device_key, force=args.force_device)

    cells = list(plan["cells"])
    if args.cells:
        subs = [s.strip() for s in args.cells.split(",") if s.strip()]
        cells = [c for c in cells if any(s in c["config_id"] for s in subs)]
    store = H.ResultsStore(Path(args.results_dir), plan["campaign"])
    done = store.completed()
    if args.retry_failed:
        done -= store.failed_ids()
    queue = [c for c in cells if c["config_id"] not in done]
    if args.max_cells:
        queue = queue[:args.max_cells]

    lock_log = [] if args.no_lock else H.lock_clocks(device_key)
    conditions = H.conditions_block(dev, device_key, extra={
        "campaign": plan["campaign"],
        "runplan": Path(args.runplan).name,
        **H.source_plan_provenance(plan),
        "clock_lock_log": lock_log,
        "clock_lock_skipped": args.no_lock,
    })
    cref = f"_conditions_{conditions['utc']}.json"
    store.write(cref[:-5], conditions)

    print(f"[run_quant] device={device_key} ({dev.name()}) "
          f"uuid_verified={dev.verified}")
    print(f"[run_quant] {len(cells)} cells; {len(done)} done; "
          f"{len(queue)} to run; results -> {store.dir}")

    board = H.ProgressBoard(cells, done)
    for idx, cell in enumerate(queue):
        board.cell_start(cell, idx)
        try:
            status = run_cell(cell, dev, store, cref)
        except KeyboardInterrupt:
            print(f"\n[run_quant] interrupted at {cell['config_id']} — "
                  f"completed cells are on disk; re-run to resume.")
            return 130
        board.cell_done(status)

    print(f"\n[run_quant] Done: results in {store.dir}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
