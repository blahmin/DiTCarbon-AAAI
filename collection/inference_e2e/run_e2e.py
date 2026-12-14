from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import harness_lib as H
import models_e2e as M
from adaptive_replay import measure_adaptive_replay


class StageInstrument:
    """Hook denoiser, VAE decode, and postprocess boundaries without per-step syncs."""

    def __init__(self):
        self.window = None
        self._orig = []
        self.reset()

    def reset(self):
        self.tf_calls = 0
        self.tf_batch_first = None
        self.latent_shape = None
        self.decode_calls = 0
        self.pp_fired = False

    def install(self, pipe):
        inst = self

        tr = getattr(pipe, "transformer", None)
        if tr is not None and hasattr(tr, "forward"):
            orig_tf = tr.forward

            def tf_fwd(*a, **k):
                inst.tf_calls += 1
                if inst.tf_batch_first is None:
                    hs = k.get("hidden_states", a[0] if a else None)
                    shp = getattr(hs, "shape", None)
                    if shp:
                        inst.tf_batch_first = int(shp[0])
                return orig_tf(*a, **k)
            tr.forward = tf_fwd
            self._orig.append((tr, "forward", orig_tf))

        vae = getattr(pipe, "vae", None)
        if vae is not None and hasattr(vae, "decode"):
            orig_dec = vae.decode

            def dec(*a, **k):
                if inst.decode_calls == 0:
                    if inst.window is not None:
                        inst.window.mark("denoiser_end")
                    z = k.get("z", a[0] if a else None)
                    shp = getattr(z, "shape", None)
                    if shp:
                        inst.latent_shape = [int(x) for x in shp]
                inst.decode_calls += 1
                return orig_dec(*a, **k)
            vae.decode = dec
            self._orig.append((vae, "decode", orig_dec))

        for proc_attr, meth in (("image_processor", "postprocess"),
                                ("video_processor", "postprocess_video")):
            proc = getattr(pipe, proc_attr, None)
            if proc is None or not hasattr(proc, meth):
                continue
            orig_pp = getattr(proc, meth)

            def make_pp(orig):
                def pp(*a, **k):
                    if not inst.pp_fired and inst.window is not None:
                        inst.window.mark("vae_end")
                    inst.pp_fired = True     # reset() re-arms per generation
                    return orig(*a, **k)
                return pp
            setattr(proc, meth, make_pp(orig_pp))
            self._orig.append((proc, meth, orig_pp))

    def uninstall(self):
        for obj, attr, orig in reversed(self._orig):
            try:
                setattr(obj, attr, orig)
            except Exception as error:
                raise RuntimeError("collection operation failed") from error
        self._orig = []


def _is_oom(exc: BaseException) -> bool:
    return isinstance(exc, MemoryError) or "out of memory" in str(exc).lower()


def _stage_segments(window: H.EnergyWindow, instrument: StageInstrument):
    segs = window.segments()
    notes = []
    if "denoiser_end" in segs:
        den = segs["denoiser_end"]
        if "vae_end" in segs:
            vae = segs["vae_end"]
            tail = segs.get("_tail")
        else:
            vae = segs.get("_tail")
            tail = None
            notes.append("no postprocess hook fired: vae segment runs to "
                         "window end (includes output normalization)")
    else:
        den = segs.get("_tail")
        vae = None
        tail = None
        notes.append("vae.decode never called inside the window "
                     "(no denoiser/vae split — flagged)")
    return den, vae, tail, notes


def _seg_energy(seg) -> float | None:
    if seg is None:
        return None
    return (seg.get("energy_counter_J")
            if seg.get("energy_counter_J") is not None
            else seg.get("energy_trapezoid_J"))


def measure_sample(adapter, pipe, cell, dev, i_sample, instrument,
                   text_reps=1, force_tiling_retry=True):
    t = H.torch_mod()
    prompt_indices = cell.get("measured_prompt_indices") or list(range(len(M.PROMPTS)))
    prompt_index = int(prompt_indices[i_sample % len(prompt_indices)])
    prompt = M.PROMPTS[prompt_index]
    seed_schedule = cell.get("measured_seed_schedule") or [2000 + i for i in range(5)]
    seed = int(seed_schedule[i_sample])
    deviations = []
    import torch
    generator = torch.Generator(device="cuda").manual_seed(seed)

    # Stage 1: text encoder (own window); DiT (text_tokens=0) has no text stage.
    text_seg = None
    n_encodes = 0
    if cell.get("text_tokens", 0) > 0:
        def measure_text_window(replay_count):
            nonlocal cond, n_encodes
            with H.EnergyWindow(dev) as w_text:
                for _ in range(replay_count):
                    cond, n_encodes = adapter.encode(pipe, cell, prompt, "cuda")
            return w_text.result()

        text_seg = measure_adaptive_replay(
            measure_text_window, text_reps, stage_name="text_encoder",
            minimum_window_s=1.0, target_window_s=1.25,
            max_attempts=5, max_replay_count=65536)
    else:
        cond, n_encodes = adapter.encode(pipe, cell, prompt, "cuda")

    # Stages 2+3: one pipeline call, split at the decode boundary.
    def gen_call():
        instrument.reset()
        try:
            t.cuda.reset_peak_memory_stats()
        except Exception as error:
            raise RuntimeError("collection operation failed") from error
        with H.EnergyWindow(dev) as w_gen:
            instrument.window = w_gen
            try:
                kwargs = adapter.call_kwargs(cell, cond, generator,
                                             adapter.output_type())
                allowed = inspect.signature(pipe.__call__).parameters
                dropped = [k for k in kwargs if k not in allowed]
                if dropped:
                    if cell.get("strict_pipeline_kwargs"):
                        raise RuntimeError(
                            f"required pipeline kwargs not accepted: {dropped}")
                    deviations.append(f"kwargs not accepted by pipeline "
                                      f"and dropped: {dropped}")
                pipe(**{k: v for k, v in kwargs.items() if k in allowed})
            finally:
                instrument.window = None
        return w_gen

    try:
        w_gen = gen_call()
    except BaseException as e:
        # On OOM during VAE decode after denoising completes, retry once with VAE tiling.
        if (_is_oom(e) and force_tiling_retry and not cell.get("vae_tiling")
                and instrument.decode_calls > 0):
            try:
                pipe.vae.enable_tiling()
                deviations.append("vae_tiling_fallback: decode exceeded memory "
                                  "with tiling disabled; retried with tiling enabled "
                                  "(recorded measurement-config deviation)")
                gc.collect()
                t.cuda.empty_cache()
                w_gen = gen_call()
            except BaseException:
                raise e
        else:
            raise

    den_seg, vae_seg, tail_seg, seg_notes = _stage_segments(w_gen, instrument)
    deviations.extend(seg_notes)
    try:
        peak_gb = t.cuda.max_memory_allocated() / 1e9
    except Exception:
        peak_gb = None
    try:
        peak_reserved_gb = t.cuda.max_memory_reserved() / 1e9
    except Exception:
        peak_reserved_gb = None

    return {
        "i_sample": i_sample, "seed": seed,
        "prompt_index": prompt_index,
        "n_text_encodes": n_encodes,
        "text_encoder": text_seg,
        "denoiser": den_seg,
        "vae_decode": vae_seg,
        "generation_window": w_gen.result(),
        "post_tail": tail_seg,
        "transformer_calls": instrument.tf_calls,
        "transformer_batch_first": instrument.tf_batch_first,
        "vae_decode_calls": instrument.decode_calls,
        "latent_shape_at_decode": instrument.latent_shape,
        "peak_vram_gb": round(peak_gb, 2) if peak_gb else None,
        "peak_reserved_vram_gb": round(peak_reserved_gb, 2) if peak_reserved_gb else None,
        "deviations": deviations,
    }


def aggregate(cell, samples):
    stages = ("text_encoder", "denoiser", "vae_decode")
    agg = {}
    e2e_per_sample = []
    for s in samples:
        tot = 0.0
        for st in stages:
            e = _seg_energy(s.get(st))
            if e:
                tot += e
        e2e_per_sample.append(tot)
    for st in stages:
        es = [_seg_energy(s.get(st)) for s in samples]
        es = [e for e in es if e is not None]
        ts = [s[st]["window_s"] for s in samples if s.get(st)]
        ps = [s[st]["mean_power_w"] for s in samples
              if s.get(st) and s[st].get("mean_power_w")]
        if not es:
            agg[st] = None
            continue
        agg[st] = {
            "energy_J_median": statistics.median(es),
            "energy_J_mean": sum(es) / len(es),
            "energy_Wh_median": statistics.median(es) / 3600.0,
            "time_s_median": statistics.median(ts) if ts else None,
            "mean_power_w": (sum(ps) / len(ps)) if ps else None,
            "alpha_vs_tdp": ((sum(ps) / len(ps)) / cell["tdp_watts"]
                             if ps and cell.get("tdp_watts") else None),
            "n_samples": len(es),
        }
    e2e_J_med = statistics.median(e2e_per_sample) if e2e_per_sample else None
    out = {"per_stage": agg}
    if e2e_J_med is not None:
        wh = e2e_J_med / 3600.0
        out.update({
            "e2e_energy_J_median": e2e_J_med,
            "e2e_energy_Wh_median": wh,
            "e2e_energy_J_all_samples": e2e_per_sample,
        })
        if cell.get("pue") is not None and cell.get("ci_g_per_kwh") is not None:
            out.update({
                "carbon_operational_g_median": (wh / 1000.0) * cell["pue"]
                                               * cell["ci_g_per_kwh"],
                "carbon_formula": "E_kWh * PUE * CI (measured energy)",
            })
        else:
            out.update({
                "carbon_operational_g_median": None,
                "carbon_formula": (
                    "not computed: PUE and grid carbon intensity not specified "
                    "in cell config"),
            })
    return out


def geometry_check(cell, samples) -> dict:
    seen = next((s["latent_shape_at_decode"] for s in samples
                 if s.get("latent_shape_at_decode")), None)
    exp = cell.get("expected_vae_latent_shape")
    calls = [s["transformer_calls"] for s in samples if s.get("transformer_calls")]
    batch = next((s["transformer_batch_first"] for s in samples
                  if s.get("transformer_batch_first")), None)
    exp_items = (cell.get("denoiser_effective_batch") or 1) * cell["steps"]
    got_items = (calls[0] * batch) if (calls and batch) else None
    return {
        "expected_vae_latent_shape": exp,
        "latent_shape_at_decode": seen,
        "expected_forward_batch_items": exp_items,
        "measured_forward_batch_items": got_items,
        "transformer_calls_per_sample": calls[:3],
        "note": "warn-only config verification; batch items = calls x batch "
                "(covers both batched-CFG and two-pass-CFG pipelines)",
    }


def run_cell(cell, dev, store, board, conditions_ref, samples_override=None):
    adapter = M.get_adapter(cell["model"])
    cid = cell["cell_id"]
    n_samples = samples_override or cell["samples_planned"]
    t = H.torch_mod()
    pipe = None
    instrument = StageInstrument()
    try:
        try:
            pipe = adapter.load(cell)
        except BaseException as e:
            if isinstance(e, KeyboardInterrupt):
                raise
            store.write(cid, H.could_not_run(cell, "load", e, conditions_ref))
            return "could_not_run(load)"

        H.warm(3.0, dev)
        instrument.install(pipe)

        # Untimed short-step warmup to initialize kernels/allocator and inspect shapes.
        warmup_info = {}
        text_reps = 1
        try:
            wcell = dict(cell)
            wcell["steps"] = (cell["steps"] if cell.get("full_warmup")
                              else min(3, cell["steps"]))
            t0 = time.perf_counter()
            cond, _ = adapter.encode(pipe, wcell, M.PROMPTS[0], "cuda")
            try:
                t.cuda.synchronize()
            except Exception as error:
                raise RuntimeError("collection operation failed") from error
            t_enc = time.perf_counter() - t0
            if cell.get("text_tokens", 0) > 0:
                # Target 1.25 s so timing variation still clears the 1.0 s minimum
                # energy-window duration. The adaptive loop adjusts up to 65,536 repeats.
                text_reps = min(
                    4096, max(1, math.ceil(1.25 / max(t_enc, 1e-6))))
            instrument.reset()
            import torch
            g = torch.Generator(device="cuda").manual_seed(
                int(cell.get("warmup_seed", 999)))
            kwargs = adapter.call_kwargs(wcell, cond, g, adapter.output_type())
            allowed = inspect.signature(pipe.__call__).parameters
            pipe(**{k: v for k, v in kwargs.items() if k in allowed})
            warmup_info = {"steps": wcell["steps"],
                           "wall_s": round(time.perf_counter() - t0, 2),
                           "transformer_calls": instrument.tf_calls,
                           "latent_shape": instrument.latent_shape,
                           "text_encode_s_est": round(t_enc, 4),
                           "text_reps": text_reps}
        except BaseException as e:
            if isinstance(e, KeyboardInterrupt):
                raise
            store.write(cid, H.could_not_run(
                cell, "warmup_generation", e, conditions_ref,
                extra={"note": "cell cannot execute at this configuration "
                               "(capability result, not a crash)"}))
            return "could_not_run(warmup)"

        # Release warmup tensors before sample 0 so weight-heavy pipelines (e.g., FLUX)
        # do not hold two sets of conditioning buffers concurrently in CUDA memory.
        cond = g = kwargs = None
        gc.collect()
        try:
            t.cuda.empty_cache()
        except Exception as error:
            raise RuntimeError("collection operation failed") from error

        samples = []
        for i in range(n_samples):
            try:
                s = measure_sample(adapter, pipe, cell, dev, i, instrument,
                                   text_reps=text_reps,
                                   force_tiling_retry=bool(
                                       cell.get("allow_vae_tiling_fallback", True)))
                samples.append(s)
                if s.get("text_encoder"):
                    text_reps = int(s["text_encoder"]["actual_replay_count"])
            except BaseException as e:
                if isinstance(e, KeyboardInterrupt):
                    raise
                if not samples:
                    store.write(cid, H.could_not_run(
                        cell, f"sample_{i}", e, conditions_ref,
                        extra={"warmup": warmup_info}))
                    return f"could_not_run(sample {i})"
                samples.append({"i_sample": i, "status": "sample_failed",
                                "reason": f"{type(e).__name__}: {e}"})
                break     # keep completed samples and stop further runs on this GPU
            board.sample_done(i, n_samples)

        ok_samples = [s for s in samples if s.get("denoiser")]
        payload = {
            "cell_id": cid,
            "campaign": cell.get("campaign", "inference_e2e"),
            "status": "ok" if len(ok_samples) == n_samples else "partial",
            "cell_config": cell,
            "conditions_ref": conditions_ref,
            "scheduler": getattr(pipe, "_harness_scheduler_note", "stock"),
            "variant": getattr(pipe, "_harness_variant", None),
            "lora": getattr(pipe, "_harness_lora", None),
            "warmup": warmup_info,
            "samples": samples,
            "aggregates": aggregate(cell, ok_samples),
            "geometry_check": geometry_check(cell, ok_samples),
            "utc": H.utcstamp(),
        }
        store.write(cid, payload)
        return payload["status"]
    finally:
        instrument.uninstall()
        if pipe is not None:
            del pipe
        gc.collect()
        try:
            t.cuda.empty_cache()
        except Exception as error:
            raise RuntimeError("collection operation failed") from error


def detect_device_key(dev: H.NvmlDevice, plan_devices: list[str]):
    name = dev.name()
    for key in plan_devices:
        if H.DEVICE_NAME_PATTERNS[key].search(name):
            return key
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description="End-to-end inference collection")
    ap.add_argument("--runplan", default=str(HERE / "runplan_a100.json"))
    ap.add_argument("--results-dir", default=str(HERE / "results"))
    ap.add_argument("--device", default=None,
                    help="run-plan device key (default: auto-detect from NVML)")
    ap.add_argument("--force-device", action="store_true")
    ap.add_argument("--cells", default=None,
                    help="substring filter on cell_id (comma-separated any-match)")
    ap.add_argument("--max-cells", type=int, default=None)
    ap.add_argument("--samples", type=int, default=None,
                    help="override planned samples per cell")
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--no-lock", action="store_true",
                    help="skip clock lock (enabled by default)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    plan = H.load_runplan(args.runplan)
    if args.dry_run:
        for cell in plan["cells"]:
            M.get_adapter(cell["model"])
            print(cell["cell_id"], cell["samples_planned"])
        return 0
    dev = H.NvmlDevice()
    plan_devices = sorted({c["device"] for c in plan["cells"]})
    device_key = args.device or detect_device_key(dev, plan_devices)
    if device_key is None:
        raise SystemExit(f"GPU '{dev.name()}' matches no runplan device "
                         f"{plan_devices}; pass --device explicitly.")
    H.verify_device(dev, device_key, force=args.force_device)

    cells = [c for c in plan["cells"] if c["device"] == device_key]
    if args.cells:
        subs = [s.strip() for s in args.cells.split(",") if s.strip()]
        cells = [c for c in cells if any(s in c["cell_id"] for s in subs)]
    store = H.ResultsStore(Path(args.results_dir), plan["campaign"])

    done = store.completed()
    if args.retry_failed:
        done -= store.failed_ids()
    queue = [c for c in cells if c["cell_id"] not in done]
    if args.max_cells:
        queue = queue[:args.max_cells]

    lock_log = [] if args.no_lock else H.lock_clocks(device_key)
    lgc_ok = H.lgc_applied(lock_log)
    sm_target = H.DEVICE_CLOCKS[device_key]["sm_mhz"]
    clock_policy = (
        f"SM clock locked at {sm_target} MHz (rated boost) via nvidia-smi -lgc."
        if lgc_ok else
        f"SM clock lock unavailable (nvidia-smi -lgc {sm_target} failed); "
        f"clocks are boost-managed and per-window sm_mhz_mean is recorded "
        f"in each energy segment.")
    conditions = H.conditions_block(dev, device_key, extra={
        "campaign": plan["campaign"],
        "runplan": Path(args.runplan).name,
        **H.source_plan_provenance(plan),
        "clock_lock_log": lock_log,
        "clock_lock_applied": lgc_ok,
        "clock_policy": clock_policy,
        "clock_lock_skipped": args.no_lock,
        # Allocator settings affect fragmentation near the VRAM ceiling.
        "pytorch_cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        "warmup_tensor_flush": ("warmup cond/generator/kwargs released + "
                                "empty_cache before sample 0"),
    })
    cref = f"_conditions_{conditions['utc']}.json"
    store.write(cref[:-5], conditions)

    print(f"[run_e2e] device={device_key} ({dev.name()}) "
          f"uuid_verified={dev.verified}")
    print(f"[run_e2e] {len(cells)} cells for this device; {len(done)} already "
          f"done; {len(queue)} to run; results -> {store.dir}")
    if not dev.verified:
        raise RuntimeError("NVML handle is not UUID-verified")
    if not lgc_ok and not args.no_lock:
        print(f"[run_e2e][WARN] nvidia-smi -lgc {sm_target} failed "
              f"(insufficient permissions); clocks are boost-managed and "
              f"per-window sm_mhz_mean is recorded.")

    board = H.ProgressBoard(cells, done)
    for idx, cell in enumerate(queue):
        board.cell_start(cell, idx)
        try:
            status = run_cell(cell, dev, store, board, cref,
                              samples_override=args.samples)
        except KeyboardInterrupt:
            print(f"\n[run_e2e] interrupted at {cell['cell_id']} — completed "
                  f"cells are on disk; re-run to resume.")
            return 130
        board.cell_done(status)

    n_ok = len([1 for p in store.dir.glob('*.json')
                if not p.name.startswith('_')
                and json.loads(p.read_text()).get('status') == 'ok'])
    print(f"\n[run_e2e] Done: {n_ok} ok results in {store.dir}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
