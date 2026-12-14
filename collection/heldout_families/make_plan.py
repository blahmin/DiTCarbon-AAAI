"""Configuration-only 15-cell plan across six held-out DiT families on L40S."""
from __future__ import annotations

import argparse
from common import ROOT, atomic_json, digest, freeze_payload, read_json

PROMPTS = [
    "A cinematic photograph of a weathered lighthouse on a rocky coastline at golden hour, crashing waves, volumetric light, ultra detailed",
    "An astronaut riding a horse across a desert of glass under two moons, photorealistic, dramatic shadows, 8k",
    "A bustling night market in a rain-soaked cyberpunk alley, neon reflections, steam rising from food stalls, shallow depth of field",
]

MODELS = [
    dict(key="aura", name="AuraFlow-v0.3", repo="fal/AuraFlow-v0.3", pipeline="AuraFlowPipeline", guidance=3.5, tokens=256),
    dict(key="zimage", name="Z-Image-base", repo="Tongyi-MAI/Z-Image", pipeline="ZImagePipeline", guidance=5.0, tokens=512, extra={"cfg_truncation": 1.0, "cfg_normalization": False}),
    dict(key="ernie", name="ERNIE-Image", repo="baidu/ERNIE-Image", pipeline="ErnieImagePipeline", guidance=4.0, tokens=None, extra={"use_pe": False}),
    dict(key="allegro", name="Allegro-40x360P", repo="rhymes-ai/Allegro-T2V-40x360P", pipeline="AllegroPipeline", guidance=7.5, tokens=512, vae_dtype="fp32", vae_tiling=True, extra={"clean_caption": True}),
    dict(key="kandinsky5", name="Kandinsky-5.0-2B-T2V", repo="kandinskylab/Kandinsky-5.0-T2V-Lite-sft-5s-Diffusers", pipeline="Kandinsky5T2VPipeline", guidance=5.0, tokens=512),
    dict(key="easyanimate", name="EasyAnimate-V5.1-7B", repo="alibaba-pai/EasyAnimateV5.1-7b-zh-diffusers", pipeline="EasyAnimatePipeline", guidance=5.0, tokens=256),
]

CELL_SHAPES = {
    "aura": [(512, 512, 1, 25), (1024, 1024, 1, 25), (1024, 1024, 1, 50)],
    "zimage": [(1024, 1024, 1, 30), (1024, 1024, 1, 50), (2048, 2048, 1, 30)],
    "ernie": [(1024, 1024, 1, 25), (1024, 1024, 1, 50), (2048, 2048, 1, 25)],
    "allegro": [(368, 640, 40, 25), (368, 640, 40, 50)],
    "kandinsky5": [(512, 768, 49, 25), (512, 768, 49, 50)],
    "easyanimate": [(512, 512, 49, 25), (512, 512, 49, 50)],
}


def build_plan():
    cells = []
    for model in MODELS:
        key = model["key"]
        for h, w, f, steps in CELL_SHAPES[key]:
            media = "video" if f > 1 else "image"
            cid = f"{key}_{h}x{w}_f{f}_s{steps}"
            cell = dict(
                cell_id=cid,
                model_key=key,
                model=model["name"],
                media=media,
                height=h,
                width=w,
                frames=f,
                steps=steps,
                samples_planned=3,
                batch=1,
                dtype="bf16",
                vae_dtype=model.get("vae_dtype", "bf16"),
                vae_tiling=model.get("vae_tiling", False),
                guidance_scale=model["guidance"],
                text_tokens=model["tokens"],
                pipeline_kwargs=model.get("extra", {}),
                seeds=[2000, 2001, 2002],
                warmup_steps=3,
                warmup_seed=999,
                scheduler="checkpoint_stock",
                offload=False,
                compile=False,
                quantization=False,
            )
            cells.append(cell)
    return dict(
        schema=1,
        campaign="l40s_heldout_families",
        device="L40S-48GB-PCIe",
        power_limit_w=350,
        models=MODELS,
        prompts=PROMPTS,
        negative_prompt="",
        cells=cells,
    )


def build_freeze(plan):
    revisions = {}
    for model in plan["models"]:
        key = model["key"]
        folder = ROOT / "prediction_configs" / key
        manifest = read_json(folder / "manifest.json")
        if manifest["repo"] != model["repo"] or manifest["model_key"] != key:
            raise ValueError(f"Model mismatch for {key}")
        revisions[key] = {"repo": model["repo"], "sha": manifest["revision"]}
    payload = freeze_payload(plan, revisions)
    return {"payload": payload, "sha256": digest(payload)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=str(ROOT / "runplan.json"))
    ap.add_argument("--freeze", help="Write a worker freeze alongside the plan")
    args = ap.parse_args()
    plan = build_plan()
    atomic_json(args.output, plan)
    if args.freeze:
        atomic_json(args.freeze, build_freeze(plan))
    print(f"Wrote {len(plan['models'])} models, {len(plan['cells'])} cells to {args.output}")
