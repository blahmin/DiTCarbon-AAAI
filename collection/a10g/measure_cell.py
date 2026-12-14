#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, math, statistics, subprocess, time, contextlib, os
# Require cached weights offline to avoid network activity during measurement; run prewarm_weights.py first.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # cut fragmentation
from pathlib import Path
import torch, pynvml
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
SUPPORT_DIR = Path(__file__).resolve().parents[1] / "support"
import sys; sys.path.insert(0, str(SUPPORT_DIR))
from ditcarbon.flop_model import compute_denoiser_flops          # noqa: E402
from ditcarbon.architectures import get_architecture            # noqa: E402
from ditcarbon.model_catalog import MODEL_CONFIGS                # noqa: E402
from ditcarbon.zeroshot_operator import _canonical              # noqa: E402

NVML_PERIOD_S = 0.100            # measured counter update period (~100 ms)
ENERGY_WINDOW_S = 1.0            # target per-stage energy window (10x period)
LOCK_GR, LOCK_MEM = 1710, 6251
DEVICE_IDX = 0
PREDICTIONS_PATH = Path(__file__).resolve().parent / "predictions_a10g.jsonl"


@contextlib.contextmanager
def clock_lock():
    def smi(*a): return subprocess.run(["sudo", "-n", "nvidia-smi", *a],
                                       capture_output=True, text=True)
    smi("-pm", "1")
    r1 = smi("-lgc", f"{LOCK_GR},{LOCK_GR}")
    r2 = smi("-lmc", f"{LOCK_MEM}")
    info = {"requested_gr": LOCK_GR, "requested_mem": LOCK_MEM,
            "lgc_cmd_ok": r1.returncode == 0, "lmc_cmd_ok": r2.returncode == 0}
    try:
        yield info               # under-load verdict filled in by measure()
    finally:
        smi("-rgc"); smi("-rmc")


def _q(field):
    return subprocess.run(["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits"],
                          capture_output=True, text=True).stdout.strip().split("\n")[0].strip()


class Nvml:
    def __init__(self):
        pynvml.nvmlInit()
        self.h = pynvml.nvmlDeviceGetHandleByIndex(DEVICE_IDX)
        raw_uuid = pynvml.nvmlDeviceGetUUID(self.h)
        raw_uuid = raw_uuid.decode() if isinstance(raw_uuid, bytes) else raw_uuid
        metered_uuid = raw_uuid.replace("GPU-", "").strip().lower()
        try:
            cuda_uuid = str(
                torch.cuda.get_device_properties(DEVICE_IDX).uuid
            ).replace("GPU-", "").strip().lower()
        except Exception as error:
            raise RuntimeError("could not resolve the CUDA device UUID") from error
        if metered_uuid != cuda_uuid:
            raise RuntimeError(
                f"NVML index {DEVICE_IDX} UUID does not match the CUDA device"
            )
    def energy_mj(self): return pynvml.nvmlDeviceGetTotalEnergyConsumption(self.h)
    def used_mem_gb(self): return pynvml.nvmlDeviceGetMemoryInfo(self.h).used / 1024**3
    def sample(self):
        return {"temp_c": pynvml.nvmlDeviceGetTemperature(self.h, pynvml.NVML_TEMPERATURE_GPU),
                "sm_clock_mhz": pynvml.nvmlDeviceGetClockInfo(self.h, pynvml.NVML_CLOCK_SM),
                "mem_clock_mhz": pynvml.nvmlDeviceGetClockInfo(self.h, pynvml.NVML_CLOCK_MEM),
                "power_w": pynvml.nvmlDeviceGetPowerUsage(self.h) / 1000.0,
                "util_pct": pynvml.nvmlDeviceGetUtilizationRates(self.h).gpu}


def gpu_energy_j(nvml, fn, target_window=ENERGY_WINDOW_S):
    torch.cuda.synchronize()
    t0 = time.perf_counter(); fn(); torch.cuda.synchronize()
    one = time.perf_counter() - t0
    M = max(1, math.ceil(target_window / max(one, 1e-4)))
    torch.cuda.synchronize(); e0 = nvml.energy_mj(); w0 = time.perf_counter()
    for _ in range(M): fn()
    torch.cuda.synchronize(); e1 = nvml.energy_mj(); window = time.perf_counter() - w0
    return (e1 - e0) / 1000.0 / M, M, window     # J per call


class Timer:
    def __init__(self, obj, name):
        self.obj, self.name, self.orig = obj, name, getattr(obj, name, None)
        self.ms = 0.0; self.n = 0; self.last = None
    def __enter__(self):
        if self.orig is None:
            return self                      # method absent -> no-op timer (stage = 0)
        def wrapper(*a, **k):
            self.last = (a, k)
            s, e = torch.cuda.Event(True), torch.cuda.Event(True)
            s.record(); out = self.orig(*a, **k); e.record(); torch.cuda.synchronize()
            self.ms += s.elapsed_time(e); self.n += 1
            return out
        setattr(self.obj, self.name, wrapper); return self
    def __exit__(self, *x):
        if self.orig is not None: setattr(self.obj, self.name, self.orig)
    def replay(self): return self.orig(*self.last[0], **self.last[1]) if self.last else None


PROMPT = "a cinematic photo of a snowy mountain at sunrise, ultra detailed"

def load_pixart(dtype):
    from diffusers import PixArtAlphaPipeline
    p = PixArtAlphaPipeline.from_pretrained("PixArt-alpha/PixArt-XL-2-512x512",
                                            torch_dtype=dtype, low_cpu_mem_usage=True)
    return p.to("cuda")


def load_dit(dtype):
    # DiT-XL/2-512: class-conditional, no text encoder (encode_prompt absent -> text stage 0).
    from diffusers import DiTPipeline
    return DiTPipeline.from_pretrained("facebook/DiT-XL-2-512", torch_dtype=dtype).to("cuda")


def _load_sd3(repo, dtype):
    from diffusers import StableDiffusion3Pipeline
    from huggingface_hub import snapshot_download
    # Resolve repo ID → local snapshot path so from_pretrained works in offline mode
    # (passing repo ID string causes a config.json lookup that fails when HF_HUB_OFFLINE=1).
    snapshot_dir = snapshot_download(repo, local_files_only=True)
    p = StableDiffusion3Pipeline.from_pretrained(snapshot_dir, torch_dtype=dtype, low_cpu_mem_usage=True)
    return p.to("cuda")

def load_sd3medium(dtype):  return _load_sd3("stabilityai/stable-diffusion-3-medium-diffusers", dtype)
def load_sd35medium(dtype): return _load_sd3("stabilityai/stable-diffusion-3.5-medium", dtype)


def measure(spec, lock_info=None, reps=5, warmups=2, pipe=None):
    nvml = Nvml()
    if pipe is None:
        print(f"[load] {spec['model']} ...", flush=True)
        pipe = spec["load"](spec["dtype"])
        pipe.set_progress_bar_config(disable=True)
    def run():
        torch.cuda.empty_cache()    # clean slate per generation (no cross-run accumulation)
        return pipe(**spec["kw"], generator=torch.Generator("cuda").manual_seed(0))

    # Verify Flash/Efficient SDPA dispatch without math fallback.
    gate = {"backend_forced": ["FLASH_ATTENTION", "EFFICIENT_ATTENTION"]}
    try:
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
            run()
        gate["status"] = "green"; gate["math_fallback"] = False
    except Exception as ex:
        gate["status"] = "failed"; gate["math_fallback"] = True; gate["error"] = str(ex)[:200]
    gate.update(torch_version=torch.__version__, cuda=torch.version.cuda,
                driver=_q("driver_version"), dtype=str(spec["dtype"]))

    for _ in range(warmups): run()

    # Timed repetitions: per-stage CUDA event timing and pipeline wall time.
    reps_data = []
    for r in range(reps):
        torch.cuda.reset_peak_memory_stats()
        mem_used_before = nvml.used_mem_gb()
        with Timer(pipe, "encode_prompt") as te, Timer(pipe.transformer, "forward") as den, \
             Timer(pipe.vae, "decode") as vae:
            torch.cuda.synchronize(); t0 = time.perf_counter()
            run()
            torch.cuda.synchronize(); wall = time.perf_counter() - t0
            smp = nvml.sample()
            reps_data.append(dict(
                text_ms=te.ms, den_ms=den.ms, den_forwards=den.n, vae_ms=vae.ms,
                e2e_gpu_active_ms=te.ms + den.ms + vae.ms, pipeline_wall_ms=wall * 1e3,
                max_alloc_gb=torch.cuda.max_memory_allocated() / 1024**3,
                max_reserved_gb=torch.cuda.max_memory_reserved() / 1024**3,
                nvml_used_before_gb=mem_used_before, nvml_used_after_gb=nvml.used_mem_gb(),
                **smp))

    def med(k): return statistics.median(d[k] for d in reps_data)
    def cv(k):
        xs = [d[k] for d in reps_data]; m = statistics.mean(xs)
        return (statistics.pstdev(xs) / m) if m else 0.0

    # Verify clock lock from under-load SM clock rather than idle clock.
    sm_under = med("sm_clock_mhz")
    held = sm_under >= LOCK_GR - 30
    theta = 70e12 if held else 70e12 * sm_under / LOCK_GR
    if lock_info is not None:
        lock_info.update(locked_sm_clock_under_load_mhz=sm_under, held=held,
                         theta_peak_flops=theta, temp_under_load_c=med("temp_c"),
                         power_under_load_w=med("power_w"))
        if not held:
            lock_info["note"] = "1710 MHz not sustained under load; Theta_eff scaled by observed SM clock"

    # Per-stage energy via sync-bracketed replay over an >=1 s window.
    with Timer(pipe, "encode_prompt") as te, Timer(pipe.transformer, "forward") as den, \
         Timer(pipe.vae, "decode") as vae:
        run()   # populate .last for replay
        text_J, M_text = gpu_energy_j(nvml, te.replay)[:2] if te.last else (0.0, 0)
        vae_J, M_vae = gpu_energy_j(nvml, vae.replay)[:2] if vae.last else (0.0, 0)  # skipped if VAE not run
        # FLOP check: FlopCounterMode (dispatch-level, SDPA-aware) on one denoiser forward
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            den.replay()
        fwd_flops_measured = fc.get_total_flops()
    # denoiser energy: bracket the whole denoise loop (>1s) inside one pipe() call
    den_e = {"e0": None, "e1": None}
    orig_fwd = pipe.transformer.forward
    def fwd_energy(*a, **k):
        torch.cuda.synchronize()
        if den_e["e0"] is None: den_e["e0"] = nvml.energy_mj()
        out = orig_fwd(*a, **k); torch.cuda.synchronize(); den_e["e1"] = nvml.energy_mj()
        return out
    pipe.transformer.forward = fwd_energy
    run()
    pipe.transformer.forward = orig_fwd
    den_J = (den_e["e1"] - den_e["e0"]) / 1000.0

    # Compare single-forward FlopCounterMode against analytic FLOPs at the observed
    # forward batch (pipelines may batch CFG as g*B or issue separate passes of size B).
    cfg = MODEL_CONFIGS[_canonical(spec["model"])]; arch = get_architecture(spec["model"])
    g = spec["gen"]
    a_, k_ = den.last
    hs = k_.get("hidden_states", a_[0] if a_ else None)
    fwd_batch = int(hs.shape[0])
    expected_doubled = g["cfg_passes"] * g["batch_size"]
    analytic_fwd = compute_denoiser_flops(cfg, arch, {**g, "cfg_passes": 1, "steps": 1,
                                          "batch_size": fwd_batch})
    ratio = fwd_flops_measured / analytic_fwd if analytic_fwd else None
    flop = {"analytic_per_forward_pf": analytic_fwd / 1e15,
            "flopcounter_per_forward_pf": fwd_flops_measured / 1e15,
            "ratio_measured_over_analytic": ratio,
            "zero_offset_within_2pct": (abs(ratio - 1) < 0.02) if ratio else None,
            "actual_forward_batch": fwd_batch,
            "cfg_execution": "batch_doubled" if fwd_batch == expected_doubled else "separate_forwards",
            "cfg_matches_batched_cfg": fwd_batch == expected_doubled,
            "note": "total denoiser FLOPs are invariant to batched vs. sequential CFG forwards"}

    rec = build_record(spec, reps_data, med, cv, text_J, vae_J, den_J,
                       dict(text=M_text, vae=M_vae), gate, flop, theta)
    rec["clock_lock"] = lock_info
    return rec


def build_record(spec, reps, med, cv, text_J, vae_J, den_J, M, gate, flop, THETA=70e12):
    g = spec["gen"]
    den_s = med("den_ms") / 1e3
    cfg = MODEL_CONFIGS[_canonical(spec["model"])]; arch = get_architecture(spec["model"])
    den_flops = compute_denoiser_flops(cfg, arch, g)
    mu = den_flops / (den_s * THETA) if den_s else None
    flags = ["high_cv:" + k for k in ("text_ms", "den_ms", "vae_ms") if cv(k) > 0.05]
    if gate["status"] != "green": flags.append("backend_" + gate["status"])
    return {
        "cell_id": spec["cell_id"], "model": spec["model"], "phase": "measurement",
        "clocks": {"gpu_active_den_ms": med("den_ms"), "stage_bracket_e2e_gpu_active_ms": med("e2e_gpu_active_ms"),
                   "pipeline_wall_ms": med("pipeline_wall_ms"),
                   "locked_sm_clock_mhz": med("sm_clock_mhz"), "mem_clock_mhz": med("mem_clock_mhz"),
                   "temp_c": med("temp_c"), "power_w": med("power_w"), "util_pct": med("util_pct")},
        "measured": {
            "runtime_s": {"text": med("text_ms")/1e3, "denoiser": den_s, "vae": med("vae_ms")/1e3,
                          "e2e_gpu_active": med("e2e_gpu_active_ms")/1e3},
            "energy_wh": {"text": text_J/3600, "denoiser": den_J/3600, "vae": vae_J/3600,
                          "e2e": (text_J+den_J+vae_J)/3600},
            "energy_inner_M": M,
            "mu_denoiser": mu, "denoiser_forwards": int(med("den_forwards")),
            "memory_gb": {"max_allocated": med("max_alloc_gb"), "max_reserved": med("max_reserved_gb"),
                          "nvml_used_after": med("nvml_used_after_gb")},
        },
        "cv": {k: round(cv(k), 4) for k in ("text_ms", "den_ms", "vae_ms", "pipeline_wall_ms")},
        "sdpa_gate": gate, "flop_check": flop, "failure_flags": flags,
        "execution_note": spec.get("exec_note"),
        "n_reps": len(reps),
    }


def join_to_predictions(rec):
    pred = None
    for line in PREDICTIONS_PATH.read_text().splitlines():
        row = json.loads(line)
        if row.get("cell_id") == rec["cell_id"]:
            pred = row; break
    if not pred: return {"joined": False, "reason": "cell_id not found in predictions_a10g.jsonl"}
    out = {"joined": True}
    for stage in ("text", "denoiser", "vae"):
        p = pred["layers"]["runtime_s"][stage]
        m = rec["measured"]["runtime_s"][stage]
        if m <= 0:   # skip stages absent in this pipeline (e.g., text encoder for DiT-XL/2)
            out[f"{stage}_time"] = {"measured": m, "skipped": True}
            continue
        out[f"{stage}_time"] = {"pred_mid": p["mid"], "pred_lo": p["lo"], "pred_hi": p["hi"],
                                "measured": m, "in_interval": p["lo"] <= m <= p["hi"]}
    pm = pred["layers"]["mu_denoiser"]; mm = rec["measured"]["mu_denoiser"]
    out["mu_denoiser"] = {"pred_mid": pm["mid"], "pred_lo": pm["lo"], "pred_hi": pm["hi"],
                          "measured": mm, "in_interval": (mm is not None and pm["lo"] <= mm <= pm["hi"])}
    pv = pred["layers"]["peak_vram_gb"]
    out["peak_vram_gb"] = {"pred_mid": pv["mid"], "pred_hi": pv["hi"],
                           "measured_max_alloc": rec["measured"]["memory_gb"]["max_allocated"]}
    return out
