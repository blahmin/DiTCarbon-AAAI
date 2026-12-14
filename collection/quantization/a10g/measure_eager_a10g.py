from __future__ import annotations
import gc
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import a10g_quant_lib as Q

MODEL = sys.argv[1] if len(sys.argv) > 1 else "dit512"
RAW = HERE / "measure" / "eager"
RAW.mkdir(parents=True, exist_ok=True)
S = 20; GUIDANCE = 4.0; CLASS = 207
TARGET_DENOISE_S = 12.0; MAX_IMG = 8; MIN_IMG = 3
TARGETS = ["to_q", "to_k", "to_v", "to_out.0", "ff.net.0.proj", "ff.net.2"]
MODEL_ID = "facebook/DiT-XL-2-512"; MKEY = "DiT-XL/2-512"; L = 1024


def load_pipe():
    from diffusers import DiTPipeline, DPMSolverMultistepScheduler
    pipe = DiTPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.float16)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    return pipe.to("cuda")


def gen_one(pipe, seed):
    g = torch.Generator("cuda").manual_seed(seed)
    return pipe(class_labels=[CLASS], num_inference_steps=S, guidance_scale=GUIDANCE,
                generator=g, output_type="np").images[0]


def measure_condition(pipe, label):
    tr = pipe.transformer
    clk = Q.warm(3.0)
    for s in range(2): gen_one(pipe, 1000 + s)
    torch.cuda.synchronize(); gc.collect(); torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    denoise_times, freqs = [], []
    with Q.NvmlEnergySampler(period_s=0.02) as es:
        with Q.TimedTransformer(tr) as tt:
            cum = 0.0; i = 0
            while (cum < TARGET_DENOISE_S or i < MIN_IMG) and i < MAX_IMG:
                tt.reset()
                gen_one(pipe, 2000 + i)
                dt = tt.total(); denoise_times.append(dt)
                freqs.append(Q.clock_state().get("sm_mhz", -1)); cum += dt; i += 1
    en = es.result()
    peak_mb = torch.cuda.max_memory_allocated() / 1e6
    med = float(np.median(denoise_times))
    power_w = en["mean_power_w"]
    F = Q.composed_flops(MKEY, 1, L, 2, S)
    res = dict(label=label, n_images=i, med_denoise_s=med, denoise_ms_step=med / S * 1000.0,
               peak_mem_mb=round(peak_mb, 1), sm_mhz=freqs, power_w=power_w,
               alpha=(power_w / Q.TDP_WATTS) if power_w else None,
               energy_denoise_J=(med * power_w if power_w else None),
               energy_window_J=en["energy_counter_J"], energy_window_s=en["window_s"],
               F_total=F, mu_fp16peak=F / (med * Q.THETA_FP16), mu_int8peak=F / (med * Q.THETA_INT8))
    return res


def dispatch_pass(pipe, label):
    with Q.OpCounter() as oc:
        gen_one(pipe, 9999)
    c = oc.c
    key = lambda s: sum(v for k, v in c.items() if s in k)
    return dict(label=label, n_int_mm=key("_int_mm"), n_mm=c.get("aten.mm.default", 0),
                n_addmm=c.get("aten.addmm.default", 0), n_scaled_mm=key("_scaled_mm"))


def main():
    out = dict(cell="dit_xl2_512_eager", model=MODEL_ID, steps=S, l=L, g=2,
               conditions=Q.conditions_block(), results={})
    pipe = load_pipe()

    print("=== FP16 baseline (eager) ===", flush=True)
    fp16 = measure_condition(pipe, "fp16")
    out["results"]["fp16"] = fp16 | dict(dispatch=dispatch_pass(pipe, "fp16"))
    print(f"FP16 eager denoise={fp16['med_denoise_s']:.3f}s E={fp16['energy_denoise_J']:.1f}J "
          f"P={fp16['power_w']:.1f}W mem={fp16['peak_mem_mb']}MB mu={fp16['mu_fp16peak']:.3f}", flush=True)

    print("=== W8A16 control ===", flush=True)
    sw = Q.swap_linears_w8a16(pipe.transformer, TARGETS)
    w16 = measure_condition(pipe, "w8a16")
    d16 = dispatch_pass(pipe, "w8a16")
    out["results"]["w8a16"] = w16 | dict(dispatch=d16, n_swapped=len(sw))
    delta = (w16["med_denoise_s"] - fp16["med_denoise_s"]) / fp16["med_denoise_s"]
    print(f"W8A16 denoise={w16['med_denoise_s']:.3f}s ({delta*100:+.1f}% vs fp16) E={w16['energy_denoise_J']:.1f}J "
          f"mem={w16['peak_mem_mb']}MB int_mm={d16['n_int_mm']} (0 expected) mu={w16['mu_fp16peak']:.3f}", flush=True)

    # reload clean pipe for eager W8A8 (avoid double-swap)
    del pipe; gc.collect(); torch.cuda.empty_cache()
    pipe = load_pipe()
    print("=== eager W8A8 (_int_mm) ===", flush=True)
    sw8 = Q.swap_linears_w8a8(pipe.transformer, TARGETS)
    w8 = measure_condition(pipe, "eager_w8a8")
    d8 = dispatch_pass(pipe, "eager_w8a8")
    out["results"]["eager_w8a8"] = w8 | dict(dispatch=d8, n_swapped=len(sw8))
    spd = fp16["med_denoise_s"] / w8["med_denoise_s"]
    print(f"eager W8A8 denoise={w8['med_denoise_s']:.3f}s ({spd:.2f}x fp16) E={w8['energy_denoise_J']:.1f}J "
          f"int_mm={d8['n_int_mm']} mu_i8={w8['mu_int8peak']:.3f}", flush=True)

    rawp = RAW / f"measured_dit_eager_{Q.utcstamp()}.json"
    rawp.write_text(json.dumps(out, indent=2, default=str))
    print(f"WROTE {rawp}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except torch.cuda.OutOfMemoryError as e:
        print("OOM:", e); sys.exit(2)
