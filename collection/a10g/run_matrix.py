#!/usr/bin/env python3
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import argparse
import gc, json, random, time, traceback
from pathlib import Path
import torch

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
SUPPORT_DIR = Path(__file__).resolve().parents[1] / "support"
import sys; sys.path.insert(0, str(SUPPORT_DIR))
import measure_cell as mc
import generate_matrix as gm

OUT = PACKAGE_ROOT / "collection_outputs" / "a10g" / "measured"
P = mc.PROMPT


def _img_kw(gs):
    return lambda s: dict(prompt=P, height=s["height"], width=s["width"],
                          num_inference_steps=s["steps"], guidance_scale=gs,
                          num_images_per_prompt=s["batch"])

def _pixart_kw(s):
    # Disable resolution binning to run the exact requested HxW.
    return dict(prompt=P, height=s["height"], width=s["width"], num_inference_steps=s["steps"],
                guidance_scale=4.5, num_images_per_prompt=s["batch"], use_resolution_binning=False)

def _dit_kw(s):
    return dict(class_labels=[207] * s["batch"], num_inference_steps=s["steps"], guidance_scale=4.0)

FAM = {
    "DiT-XL/2":     dict(load=mc.load_dit,        dtype=torch.bfloat16, kw=_dit_kw,
                         native_res=512, note="class-conditional; fixed 512x512 pos-embed"),
    "PixArt-alpha": dict(load=mc.load_pixart,     dtype=torch.bfloat16, kw=_pixart_kw),
    "SD3-Medium":   dict(load=mc.load_sd3medium,  dtype=torch.bfloat16, kw=_img_kw(7.0)),
    "SD3.5-Medium": dict(load=mc.load_sd35medium, dtype=torch.bfloat16, kw=_img_kw(7.0)),
}
FAMILY_ORDER = ["DiT-XL/2", "PixArt-alpha", "SD3-Medium", "SD3.5-Medium"]


def _gen(s):
    return dict(height=s["height"], width=s["width"], frames=s["frames"], steps=s["steps"],
                cfg_passes=s["cfg_passes"], text_token_length=s["text_tokens"], batch_size=s["batch"])

def _fname(cid): return OUT / (cid.replace("/", "_") + ".json")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run the A10G inference matrix.")
    parser.add_argument(
        "--results-dir",
        default=str(OUT),
        help="Directory for per-cell measurement records.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    global OUT
    args = parse_args(argv)
    OUT = Path(args.results_dir)
    OUT.mkdir(parents=True, exist_ok=True)
    cells = [c for c in gm.build_cells() if c["status"] == "run"]
    by_fam = {}
    for c in cells: by_fam.setdefault(c["family"], []).append(c)
    print(f"[run_matrix] {len(cells)} RUN cells; families {FAMILY_ORDER}", flush=True)
    done = skipped = 0

    for fam in FAMILY_ORDER:
        fcells = by_fam.get(fam, [])
        cfg = FAM[fam]
        todo = [c for c in fcells if not _fname(c["cell_id"]).exists()]
        if not todo:
            skipped += len(fcells)
            print(f"[run_matrix] {fam}: nothing to do ({len(fcells)} cached)", flush=True)
            continue

        random.seed(0); random.shuffle(todo)
        print(f"[run_matrix] LOAD {fam} -> {len(todo)} cells", flush=True)
        try:
            with mc.clock_lock() as lock0:
                pipe = cfg["load"](cfg["dtype"]); pipe.set_progress_bar_config(disable=True)
                for c in todo:
                    out = _fname(c["cell_id"])
                    if out.exists(): continue
                    cid = c["cell_id"]; t0 = time.perf_counter()
                    cspec = dict(cell_id=cid, model=fam, load=cfg["load"], dtype=cfg["dtype"],
                                 kw=cfg["kw"](c["schema"]), gen=_gen(c["schema"]),
                                 exec_note=cfg.get("note"))
                    try:
                        lock = dict(lock0)
                        rec = mc.measure(cspec, lock_info=lock, reps=5, pipe=pipe)
                        if max((rec["cv"].get(k, 0) for k in ("den_ms", "text_ms", "vae_ms")), default=0) > 0.05:
                            lock = dict(lock0)
                            rec = mc.measure(cspec, lock_info=lock, reps=7, pipe=pipe)
                            rec["reran_for_high_cv"] = True
                        rec["join_to_predictions"] = mc.join_to_predictions(rec)
                        rec.setdefault("status", "run")
                        rec["archetype"] = c["archetype"]; rec["regime"] = c["regime"]; rec["x1"] = c["x1"]
                        rec["workload_id"] = c["workload_id"]
                    except torch.cuda.OutOfMemoryError as e:
                        torch.cuda.empty_cache()
                        rec = {"cell_id": cid, "model": fam, "status": "oom",
                               "reason": "CUDA out of memory",
                               "predicted_peak_vram_gb_hi": c["layers"]["peak_vram_gb"]["hi"],
                               "error": str(e)[:200]}
                    except Exception as e:
                        torch.cuda.empty_cache()
                        rec = {"cell_id": cid, "model": fam, "status": "error",
                               "error": str(e)[:300], "tb": traceback.format_exc()[-900:]}
                    out.write_text(json.dumps(rec, indent=2, default=str))
                    done += 1
                    print(f"[run_matrix] {cid}: {rec.get('status')} "
                          f"({time.perf_counter()-t0:.0f}s) [{done} done]", flush=True)
                del pipe; gc.collect(); torch.cuda.empty_cache()
        except Exception as e:
            print(f"[run_matrix] FAMILY {fam} FAILED: {type(e).__name__}: {str(e)[:200]}", flush=True)
            traceback.print_exc()

    print(f"[run_matrix] COMPLETE: {done} measured this run, {skipped} pre-cached. JSONs in {OUT}", flush=True)


if __name__ == "__main__":
    main()
