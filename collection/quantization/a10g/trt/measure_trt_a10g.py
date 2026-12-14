import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMMON_TRT_DIR = HERE.parents[1] / "trt"
sys.path.insert(0, str(COMMON_TRT_DIR))
sys.path.insert(0, str(HERE.parent))
import trt_common as T
import verify_dispatch as V
import a10g_quant_lib as Q
import reformat_aware_predict_a10g as R

ENG = sys.argv[1]; LABEL = sys.argv[2]; FAMILY = sys.argv[3]
MKEY = sys.argv[4]; L = int(sys.argv[5]); S = int(sys.argv[6])
G = 2
MEAS = HERE.parent / "measure"; LOGS = HERE.parent / "logs"
MEAS.mkdir(exist_ok=True); LOGS.mkdir(exist_ok=True)


def f_total():
    if FAMILY == "latte":
        return R.predict_latte(MKEY, 1, L, G, S, "fp16")["F_total"]
    return Q.composed_flops(MKEY, 1, L, G, S)


def main():
    clk = Q.warm(3.0)   # heat to locked boost; returns under-load clock/power
    runtime, engine = T.load_engine(ENG)

    # CUDA-event timing (one inference equals one CFG-batch forward pass).
    tstats = T.time_engine(engine, warmup=50, iters=300)
    lat_ms = tstats["latency_median_ms"]

    # Energy window: dense batch of N inferences bracketed by NVML energy counter.
    context = engine.create_execution_context()
    bufs = T.alloc_io(engine, context)  # noqa: F841 (kept alive)
    n_energy = max(200, int(2.0 / (lat_ms / 1000.0)))   # window >= ~2s
    with Q.NvmlEnergySampler(period_s=0.02) as es:
        T.run_n(engine, context, bufs, n_energy)
    en = es.result()
    e_per_inf = (en["energy_counter_J"] / n_energy) if en["energy_counter_J"] else None
    power_w = en["mean_power_w"]

    # Export per-layer dispatch JSON and verify INT8 execution.
    lp = str(LOGS / f"{LABEL}.layers.json")
    try:
        info = T.layer_info_json(engine, context)
        Path(lp).write_text(info if isinstance(info, str) else json.dumps(info))
        disp = V.verify(lp)
    except Exception as e:
        disp = dict(verdict=f"dispatch-dump-error: {type(e).__name__}", execution_mode="?", n_reformat=None)

    F = f_total()
    denoise_s = (lat_ms / 1000.0) * S
    denoise_energy_J = (e_per_inf * S) if e_per_inf else None
    res = dict(
        label=LABEL, engine=ENG, family=FAMILY, model=MKEY, l=L, g=G, S=S,
        latency_median_ms=lat_ms, latency_mean_ms=tstats["latency_mean_ms"],
        latency_p99_ms=tstats["latency_p99_ms"], iters=tstats["iters"],
        denoise_loop_s=denoise_s,
        energy_per_inference_J=e_per_inf, denoise_loop_energy_J=denoise_energy_J,
        power_w=power_w, alpha=(power_w / Q.TDP_WATTS) if power_w else None,
        energy_window_s=en["window_s"], energy_window_J=en["energy_counter_J"],
        n_energy_inferences=n_energy, sampled_mean_power_w=en["sampled_mean_power_w"],
        clock_under_load=clk, sm_mhz=clk.get("sm_mhz"),
        engine_size_mb=T.engine_size_mb(ENG),
        F_total=F, mu_fp16peak=(F / (denoise_s * Q.THETA_FP16) if denoise_s else None),
        mu_int8peak=(F / (denoise_s * Q.THETA_INT8) if denoise_s else None),
        dispatch=disp, layers_json=lp)
    outp = MEAS / f"{LABEL}_{Q.utcstamp()}.json"
    outp.write_text(json.dumps(res, indent=2, default=str))
    print(f"{LABEL}: lat_med={lat_ms:.3f}ms -> denoise({S})={denoise_s:.3f}s  "
          f"E={denoise_energy_J:.1f}J  P={power_w:.1f}W (alpha={res['alpha']:.2f})  sm={clk.get('sm_mhz')}MHz")
    print(f"  DISPATCH: {disp.get('verdict')}  MODE: {disp.get('execution_mode')}  R={disp.get('n_reformat')}  "
          f"size={res['engine_size_mb']}MB  mu_int8={res['mu_int8peak']:.3f}")
    print(f"  WROTE {outp}")


if __name__ == "__main__":
    main()
