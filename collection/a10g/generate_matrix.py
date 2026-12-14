#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
SUPPORT_DIR = Path(__file__).resolve().parents[1] / "support"
import sys
sys.path.insert(0, str(SUPPORT_DIR))

from ditcarbon.architectures import get_architecture            # noqa: E402
from ditcarbon.model_catalog import MODEL_CONFIGS                # noqa: E402
from ditcarbon.param_model import predict_params                 # noqa: E402
from ditcarbon.flop_model import (compute_denoiser_flops,        # noqa: E402
                                  compute_text_encoder_flops,
                                  compute_vae_decoder_flops,
                                  compute_token_length)
from ditcarbon.zeroshot_operator import (predict_cell, block_operators,  # noqa: E402
                                         STAGE_BANDS, CLOCK_POLICY,
                                         T0_BAND_BY_EXEC_MODE, _canonical)
from ditcarbon.hardware_config import HARDWARE_SPECS             # noqa: E402

DEVICE = "A10G"
DTYPE = "bf16"
THETA = HARDWARE_SPECS[DEVICE]["peak_flops_bf16"]      # 70e12 (nominal, 1710 MHz)
VRAM_CEILING_GB = 24
PF = 1e15

EPS_MID = math.sqrt(STAGE_BANDS["denoiser"]["eps"][0] * STAGE_BANDS["denoiser"]["eps"][1])
T0_MID = math.sqrt(T0_BAND_BY_EXEC_MODE["eager"][0] * T0_BAND_BY_EXEC_MODE["eager"][1])
X1_PRODUCTION_THRESHOLD = 10.0   # production ⟺ denoiser-forward compute ≥ 10x its launch overhead

ARCHETYPES = {
    "DiT-XL/2": "self", "PixArt-alpha": "cross",
    "SD3-Medium": "mmdit_joint", "SD3.5-Medium": "mmdit_joint_dualattn",
}


def pt(x):
    return {"lo": x, "mid": x, "hi": x}


def iv(lo, hi):
    return {"lo": lo, "mid": math.sqrt(lo * hi), "hi": hi}


def x1_of(model, gen, bd_eff):
    arch = get_architecture(model)
    dims = MODEL_CONFIGS[_canonical(model)]
    N = dims["num_layers"]
    l = compute_token_length(gen["height"], gen["width"], gen.get("frames", 1), arch)
    m = gen.get("text_token_length", 0)
    ops = block_operators(model, bd_eff, l, m, 2)        # bf16 bytes=2
    f_fwd = N * sum(op["F"] for op in ops)
    n_ops = N * len(ops)
    compute_t = f_fwd / (EPS_MID * THETA)
    launch_t = n_ops * T0_MID
    return compute_t / launch_t


def make_cell(model, archetype, steps, ttoks, h, w, frames, batch, workload_id):
    cid = f"{model}@{h}x{w}" + (f"_f{frames}" if frames > 1 else "") + \
          (f"_s{steps}" if frames > 1 else "") + f"_b{batch}"
    gen = dict(workload_id=workload_id, height=h, width=w, frames=frames, steps=steps, cfg_passes=2,
               text_token_length=ttoks, batch_size=batch, model=model)
    arch = get_architecture(model)
    cfg = MODEL_CONFIGS[_canonical(model)]

    pred = predict_cell(DEVICE, model, gen, dtype=DTYPE, exec_mode="eager",
                        fused_attention=True, text_encoder_resident=True)
    bd_eff = pred["denoiser_effective_batch"]

    f_text = compute_text_encoder_flops(arch, gen, model_name=model) * batch
    f_den = compute_denoiser_flops(cfg, arch, gen)
    f_vae = compute_vae_decoder_flops(gen, model_name=model) * batch
    f_e2e = f_text + f_den + f_vae

    params = predict_params(cfg, arch, t=arch.get("time_embed_dim"),
                            n_ada=arch.get("n_adaln_per_block", 1))

    dt = pred["denoiser"]["time_s"]
    mu = iv(f_den / (dt["hi"] * THETA), f_den / (dt["lo"] * THETA))

    x1 = x1_of(model, gen, bd_eff)
    regime = "production" if x1 >= X1_PRODUCTION_THRESHOLD else "sub_production"

    vram = pred["peak_vram_gb"]
    return {
        "cell_id": cid, "workload_id": workload_id, "family": model,
        "archetype": archetype, "status": "run",
        "regime": regime, "x1": round(x1, 3),
        "schema": {
            "exec_mode": pred["exec_mode"], "locked_clock_mhz": CLOCK_POLICY["locked_graphics_mhz"],
            "fused_attention": pred["fused_attention"], "vae_tiling": pred["vae_tiling"],
            "text_encoder_resident": pred["text_encoder_resident"],
            "cfg_passes": 2, "cfg_batch_doubled": pred["cfg_batch_doubled"],
            "denoiser_effective_batch": bd_eff, "dtype": DTYPE,
            "height": h, "width": w, "frames": frames, "batch": batch, "steps": steps,
            "seq_latent_tokens": pred["latent_tokens"], "text_tokens": ttoks,
        },
        "layers": {
            "param_count": pt(params),
            "peak_vram_gb": {**vram, "ceiling_gb": VRAM_CEILING_GB},
            "flops_pf": {"text": pt(f_text / PF), "denoiser": pt(f_den / PF),
                         "vae": pt(f_vae / PF), "e2e": pt(f_e2e / PF)},
            "runtime_s": {"text": pred["text_encoder"]["time_s"],
                          "denoiser": pred["denoiser"]["time_s"],
                          "vae": pred["vae"]["time_s"], "e2e": pred["e2e"]["time_s"]},
            "mu_denoiser": mu,
            "energy_wh": {"text": pred["text_encoder"]["energy_wh"],
                          "denoiser": pred["denoiser"]["energy_wh"],
                          "vae": pred["vae"]["energy_wh"], "e2e": pred["e2e"]["energy_wh"]},
        },
    }


def build_cells():
    data = PACKAGE_ROOT / "data"
    workloads = json.loads((data / "workload_operators.json").read_text(encoding="utf-8"))
    cells = []
    with (data / "primary_measurements.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["device"] != DEVICE:
                continue
            wid = row["workload_id"]
            work = workloads[wid]
            model = row["model"]
            cells.append(make_cell(model, ARCHETYPES[model], work["steps"], work["text_tokens"],
                                   work["height"], work["width"], work["frames"],
                                   work["batch_size"], wid))
    if len(cells) != 25 or len({c["cell_id"] for c in cells}) != 25:
        raise ValueError("Expected 25 distinct A10G workloads")
    return cells


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parent / "predictions_a10g.jsonl"),
    )
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    cells = build_cells()
    for cell in cells:
        print(cell["workload_id"], cell["cell_id"])
    if args.dry_run:
        print("[matrix] DRY RUN — nothing written.")
        return 0
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        fh.write(json.dumps({"_meta": {"device": DEVICE, "n_cells": len(cells)}}) + "\n")
        for c in cells:
            fh.write(json.dumps(c) + "\n")
    print(f"[matrix] wrote {len(cells)} cells -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
