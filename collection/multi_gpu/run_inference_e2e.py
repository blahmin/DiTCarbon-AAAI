#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import time
import sys
from pathlib import Path

TRAINING_DIR = Path(__file__).resolve().parents[1] / "training"
SUPPORT_DIR = Path(__file__).resolve().parents[1] / "support"
sys.path.insert(0, str(TRAINING_DIR))
sys.path.insert(0, str(SUPPORT_DIR))
import common

# arch key -> (pipeline class, hf checkpoint, kind, default steps, guidance, is_video)
PIPELINES = {
    "DiT-XL/2-512": ("DiTPipeline", "facebook/DiT-XL-2-512", "class", 20, 4.0, False),
    "PixArt-alpha": ("PixArtAlphaPipeline", "PixArt-alpha/PixArt-XL-2-512x512", "pixart", 20, 4.5, False),
    "SD3-Medium": ("StableDiffusion3Pipeline", "stabilityai/stable-diffusion-3-medium-diffusers", "sd3", 28, 7.0, False),
    "SD3.5-Medium": ("StableDiffusion3Pipeline", "stabilityai/stable-diffusion-3.5-medium", "sd3", 28, 7.0, False),
    "CogVideoX-2B": ("CogVideoXPipeline", "THUDM/CogVideoX-2b", "cog", 50, 6.0, True),
    "Wan2.1-1.3B": ("WanPipeline", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "wan", 50, 5.0, True),
}
DIT_CLASS = 207  # golden retriever


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Real E2E inference trace (replica / CFG-parallel).")
    common.add_common_args(p)
    p.add_argument("--model", required=True, choices=list(PIPELINES))
    p.add_argument("--mode", required=True, choices=["replica", "cfg"])
    p.add_argument("--nproc", type=int, default=None)
    p.add_argument("--batch", type=int, default=1, help="images/videos per output stream (1/4/8).")
    p.add_argument("--height", type=int, default=None)
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--frames", type=int, default=13, help="video only (latent-frame count maps via VAE).")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--guidance", type=float, default=None)
    p.add_argument("--gens", type=int, default=4, help="full generations to time (per rank).")
    p.add_argument("--warmup-gens", type=int, default=1)
    p.add_argument("--embeds", default=None, help="cached-embedding file (text models); from encode_prompts.py.")
    p.add_argument("--sample-hz", type=int, default=100)
    p.add_argument("--basename", default=None)
    return p.parse_args(argv)


def _world_size(args):
    if args.nproc:
        return args.nproc
    for k in ("WORLD_SIZE", "SLURM_NTASKS", "SLURM_NPROCS"):
        if os.environ.get(k):
            return int(os.environ[k])
    return 1


def _default_hw(arch, args):
    if args.height and args.width:
        return args.height, args.width
    return (512, 512) if not PIPELINES[arch][5] else (480, 720)


class ShardedTransformer:
    def __init__(self, transformer, rank, world):
        self.t = transformer
        self.orig = transformer.forward
        self.rank, self.world = rank, world
        self.comm_times = []
        self.sharded = 0
        self.fellback = 0
        self.no_tensor_calls = 0     # hs extraction failed (neither sharded nor fellback)
        self._diag_printed = False

    def __enter__(self):
        import torch
        import torch.distributed as dist

        def fwd(*args, **kwargs):
            hs = kwargs.get("hidden_states", args[0] if args else None)
            if hs is None or not torch.is_tensor(hs):
                self.no_tensor_calls += 1
                if not self._diag_printed:
                    self._diag_printed = True
                    print(f"[ShardedTransformer][diag] hidden_states extraction FAILED — "
                          f"args_types={[type(a).__name__ for a in args]} "
                          f"kwargs_keys={list(kwargs.keys())} "
                          f"kwargs_types={ {k: type(v).__name__ for k, v in kwargs.items()} } "
                          f"(hook expects hidden_states as kwarg or args[0])")
                return self.orig(*args, **kwargs)
            Bf = hs.shape[0]
            if self.world <= 1 or Bf % self.world != 0:
                self.fellback += 1
                if not self._diag_printed:
                    self._diag_printed = True
                    print(f"[ShardedTransformer][diag] fell back — Bf={Bf} world={self.world} "
                          f"(Bf % world = {Bf % self.world if self.world else 'n/a'})")
                return self.orig(*args, **kwargs)
            per = Bf // self.world
            sl = slice(self.rank * per, (self.rank + 1) * per)

            def shard(x):
                if torch.is_tensor(x) and x.dim() >= 1 and x.shape[0] == Bf:
                    return x[sl].contiguous()
                return x
            out = self.orig(*[shard(a) for a in args], **{k: shard(v) for k, v in kwargs.items()})
            sample = out.sample if hasattr(out, "sample") else (out[0] if isinstance(out, (tuple, list)) else out)
            ev0 = torch.cuda.Event(enable_timing=True); ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            gathered = [torch.empty_like(sample) for _ in range(self.world)]
            dist.all_gather(gathered, sample.contiguous())
            full = torch.cat(gathered, dim=0)
            ev1.record(); torch.cuda.synchronize()
            self.comm_times.append(ev0.elapsed_time(ev1) / 1000.0)
            self.sharded += 1
            if hasattr(out, "sample"):
                out.sample = full; return out
            if isinstance(out, (tuple, list)):
                return (full,) + tuple(out[1:])
            return full
        self.t.forward = fwd
        return self

    def __exit__(self, *a):
        self.t.forward = self.orig


class _Timer:

    def __init__(self, obj, attr):
        self.obj, self.attr = obj, attr
        self.orig = getattr(obj, attr)
        self.times = []

    def __enter__(self):
        import torch

        def wrapped(*a, **k):
            s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
            s.record(); out = self.orig(*a, **k); e.record(); torch.cuda.synchronize()
            self.times.append(s.elapsed_time(e) / 1000.0)
            return out
        setattr(self.obj, self.attr, wrapped)
        return self

    def __exit__(self, *a):
        setattr(self.obj, self.attr, self.orig)

    def total(self):
        return float(sum(self.times))

    def reset(self):
        self.times = []


def load_pipeline(arch, embeds, device):
    import torch
    import diffusers
    cls_name, hf_id, kind, _, _, is_video = PIPELINES[arch]
    Cls = getattr(diffusers, cls_name)
    if kind == "class":
        pipe = Cls.from_pretrained(hf_id, torch_dtype=torch.float16)
        pipe = pipe.to(device)
    else:
        # cached-embedding-edge: drop the text encoder(s) + tokenizer entirely.
        kw = dict(torch_dtype=torch.float16, low_cpu_mem_usage=True, text_encoder=None, tokenizer=None)
        if kind == "sd3":
            kw.update(text_encoder_2=None, tokenizer_2=None, text_encoder_3=None, tokenizer_3=None)
        pipe = Cls.from_pretrained(hf_id, **kw)
        pipe.transformer.to(device)
        pipe.vae.to(device)
    try:
        from diffusers import DPMSolverMultistepScheduler
        if kind in ("class", "pixart"):
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    except Exception as error:
        raise RuntimeError("collection operation failed") from error
    if is_video:
        try:
            pipe.vae.enable_tiling()
        except Exception as error:
            raise RuntimeError("collection operation failed") from error
    return pipe, kind, is_video


def _repeat_to_batch(t, batch):
    import torch
    if not torch.is_tensor(t) or t.shape[0] == batch:
        return t
    if t.shape[0] != 1:
        return t          # not a batch=1 cached tensor — leave alone (unexpected case)
    return t.repeat(batch, *([1] * (t.dim() - 1)))


def _embed_kwargs(kind, embeds, device, idx, batch):
    c = embeds["cached"][idx % len(embeds["cached"])]

    def g(d):
        return {k: _repeat_to_batch(v.to(device).half(), batch) for k, v in d.items()}
    kw = {}
    kw.update(g(c["pos"])); kw.update(g(c["neg"]))
    return kw


def generate(pipe, arch, kind, is_video, batch, steps, guidance, H, W, frames,
             embeds, device, seed, output_type):
    import torch
    g = torch.Generator(device=device).manual_seed(seed)
    if kind == "class":
        return pipe(class_labels=[DIT_CLASS] * batch, num_inference_steps=steps,
                    guidance_scale=guidance, generator=g, output_type=output_type)
    ekw = _embed_kwargs(kind, embeds, device, seed, batch)
    common_kw = dict(num_inference_steps=steps, guidance_scale=guidance, generator=g,
                     output_type=output_type)
    # Cached embeddings are already expanded to the requested batch. Keep the
    # pipeline multiplier at one so the latent and embedding batches match.
    if kind == "pixart":
        return pipe(prompt=None, negative_prompt=None, height=H, width=W,
                    num_images_per_prompt=1, **ekw, **common_kw)
    if kind == "sd3":
        return pipe(prompt=None, height=H, width=W, num_images_per_prompt=1, **ekw, **common_kw)
    if kind in ("cog", "wan"):
        return pipe(prompt=None, num_frames=frames, num_videos_per_prompt=1, **ekw, **common_kw)
    raise ValueError(kind)


def main(argv=None):
    args = parse_args(argv)
    configs = common.load_configs(args)
    world = _world_size(args)
    arch = args.model
    _, hf_id, kind, dsteps, dguid, is_video = PIPELINES[arch]
    steps = args.steps or dsteps
    guidance = args.guidance if args.guidance is not None else dguid
    H, W = _default_hw(arch, args)
    frames = args.frames if is_video else 1
    basename = args.basename or (f"run_infer_e2e__{arch.replace('/', '-')}__{args.mode}"
                                 f"__b{args.batch}__n{world}__r{H}")

    print(f"[infer_e2e] model={arch} ({hf_id}) kind={kind} mode={args.mode} n={world} "
          f"batch={args.batch} steps={steps} guidance={guidance} HxW={H}x{W} frames={frames}")
    boundary = "full_e2e" if kind == "class" else "cached_embedding_edge"
    print(f"[infer_e2e] boundary={boundary} (denoiser+VAE" +
          ("" if kind == "class" else "; text encoder cached+excluded") + ")")
    if kind != "class" and not args.embeds:
        print("[infer_e2e] NOTE: text model needs --embeds (run encode_prompts.py first).")

    if args.dry_run:
        print(f"[infer_e2e] DRY RUN — no CUDA/weights. would write basename '{basename}'.")
        return 0

    import torch
    import torch.distributed as dist
    if not torch.cuda.is_available():
        raise RuntimeError("run_inference_e2e.py real run requires CUDA. Use --dry_run.")
    from ditcarbon.training.nvml_energy import EnergyMeter
    from ditcarbon.training.distributed import init_distributed, cleanup_distributed

    rank, _ws, local_rank = init_distributed()
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.reset_peak_memory_stats(device)

    embeds = None
    if kind != "class":
        if not args.embeds:
            raise RuntimeError(f"{arch} is text-conditional; pass --embeds (encode_prompts.py output).")
        embeds = torch.load(args.embeds, map_location="cpu")

    pipe, kind, is_video = load_pipeline(arch, embeds, device)
    cfg_mode = (args.mode == "cfg")
    out_type = "latent" if cfg_mode else ("np" if not is_video else "pt")

    for s in range(args.warmup_gens):
        _ = generate(pipe, arch, kind, is_video, args.batch, steps, guidance, H, W, frames,
                     embeds, device, 1000 + s, out_type)
    torch.cuda.synchronize()

    try:
        train_uuid = str(torch.cuda.get_device_properties(local_rank).uuid)
    except Exception as error:
        raise RuntimeError("could not resolve the inference GPU UUID") from error
    meter = EnergyMeter(device_indices=[local_rank],
                        device_uuids=[train_uuid],
                        sample_hz=args.sample_hz, require=True)
    rep = meter.metering_report()
    metered_uuid = (rep["metered_uuid"].get(local_rank, "") or "").lower()
    want_uuid = train_uuid.replace("GPU-", "").strip().lower()
    energy_gpu_verified = metered_uuid == want_uuid and rep["resolution"] == "uuid"
    print(f"[infer_e2e][energy] rank={rank} resolution={rep['resolution']} verified={energy_gpu_verified}")
    if not energy_gpu_verified:
        raise RuntimeError(
            f"energy GPU UUID verification failed: requested {want_uuid}, "
            f"metered {metered_uuid or '?'}"
        )

    # Enter the sharding wrapper before constructing the timer so timing wraps
    # the sharded forward method.
    sharded = None
    vae_timer = _Timer(pipe.vae, "decode")
    walls, denoise_times, vae_times = [], [], []
    meter.start()
    ctx_cfg = (ShardedTransformer(pipe.transformer, rank, world) if cfg_mode else None)
    if ctx_cfg is not None:
        sharded = ctx_cfg.__enter__()
    den_timer = _Timer(pipe.transformer, "forward")
    den_timer.__enter__(); vae_timer.__enter__()
    latents_last = None
    for i in range(args.gens):
        den_timer.reset(); vae_timer.reset()
        w0 = time.perf_counter()
        res = generate(pipe, arch, kind, is_video, args.batch, steps, guidance, H, W, frames,
                       embeds, device, 2000 + i, out_type)
        torch.cuda.synchronize()
        walls.append(time.perf_counter() - w0)
        denoise_times.append(den_timer.total())
        vae_times.append(vae_timer.total())
        if cfg_mode:
            latents_last = res
    vae_timer.__exit__(); den_timer.__exit__()
    cfg_final_vae_s = 0.0
    if ctx_cfg is not None:
        ctx_cfg.__exit__()
        # In CFG mode the pipeline returns latents without calling vae.decode();
        # time one final decode on rank 0 using CUDA events.
        if rank == 0 and latents_last is not None:
            try:
                lat = latents_last.images if hasattr(latents_last, "images") else latents_last
                if torch.is_tensor(lat):
                    ev0 = torch.cuda.Event(enable_timing=True); ev1 = torch.cuda.Event(enable_timing=True)
                    ev0.record()
                    with torch.no_grad():
                        _ = pipe.vae.decode(lat[: args.batch].to(device) /
                                            getattr(pipe.vae.config, "scaling_factor", 1.0))
                    ev1.record(); torch.cuda.synchronize()
                    cfg_final_vae_s = ev0.elapsed_time(ev1) / 1000.0
            except Exception as e:
                print(f"[infer_e2e] rank0 VAE decode note: {e}")
    energy = meter.stop()

    mean_wall = sum(walls) / len(walls)
    mean_den = sum(denoise_times) / len(denoise_times)
    # In CFG mode VAE decode runs once per window rather than once per generation.
    mean_vae = cfg_final_vae_s if cfg_mode else (sum(vae_times) / len(vae_times))
    comm_ms = (sum(sharded.comm_times) / max(1, len(sharded.comm_times)) * 1e3) if sharded else 0.0
    j_this = energy.energy_joules
    peak_mb = torch.cuda.max_memory_allocated(device) / 1e6

    def _allsum(x):
        if world > 1:
            t = torch.tensor([x], device=device); dist.all_reduce(t, op=dist.ReduceOp.SUM)
            return float(t.item())
        return x
    j_all = _allsum(j_this)
    # outputs produced in the window: replica -> n*gens*batch (each rank independent);
    # cfg -> gens*batch (one guided stream over n ranks).
    outputs = (world * args.gens * args.batch) if not cfg_mode else (args.gens * args.batch)
    j_per_output = j_all / max(1, outputs)
    w_per_gpu = (j_this / max(1, args.gens)) / mean_wall if mean_wall > 0 else 0.0

    if rank == 0:
        out_dir = common.out_dir_for(args, configs, "traces")
        prov = common.provenance(configs)
        summary = {
            "experiment": "run_inference_e2e", "model": arch, "hf_checkpoint": hf_id, "kind": kind,
            "mode": args.mode, "boundary": boundary, "nproc": world, "batch": args.batch,
            "media": ("video" if is_video else "image"), "height": H, "width": W, "frames": frames,
            "steps": steps, "guidance": guidance, "gens": args.gens,
            "energy_method": energy.method, "energy_boundary": "gpu_only_nvml",
            "energy_window_j_total_all_ranks": j_all,
            "mean_wall_s": mean_wall, "mean_denoise_loop_s": mean_den, "mean_vae_decode_s": mean_vae,
            "mean_cfg_comm_ms_per_step": comm_ms,
            "cfg_sharded_calls": (sharded.sharded if sharded else 0),
            "cfg_fellback_calls": (sharded.fellback if sharded else 0),
            "cfg_no_tensor_calls": (sharded.no_tensor_calls if sharded else 0),
            "j_per_output": j_per_output, "outputs_in_window": outputs, "w_per_gpu": w_per_gpu,
            "peak_allocated_mb_rank0": peak_mb,
            "energy_metering_resolution": rep["resolution"], "energy_metered_uuid": metered_uuid,
            "energy_train_uuid": want_uuid, "energy_gpu_verified": energy_gpu_verified,
            "real_checkpoint": True, "real_generation": True,
            "cached_embedding_edge": (kind != "class"),
            **prov,
        }
        common.write_jsonl([summary], out_dir / f"{basename}.summary.jsonl")
        common.write_jsonl(
            [{"gen": i, "wall_s": walls[i], "denoise_s": denoise_times[i], "vae_s": vae_times[i]}
             for i in range(len(walls))], out_dir / f"{basename}.gens.jsonl")
        print(f"[infer_e2e] wall={mean_wall:.3f}s denoise={mean_den:.3f}s vae={mean_vae:.3f}s "
              f"cfg_comm={comm_ms:.4f}ms/step")
        print(f"[infer_e2e] J/output={j_per_output:.1f} W/GPU={w_per_gpu:.0f} verified={energy_gpu_verified} "
              f"peak={peak_mb:.0f}MB")
        print(f"[infer_e2e] wrote traces to {out_dir} (basename {basename})")

    meter.shutdown()
    cleanup_distributed()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
