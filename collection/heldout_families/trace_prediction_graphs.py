"""Config-only meta-graph VAE FLOP tracing without checkpoint weights."""
from __future__ import annotations

import torch
import diffusers
from accelerate import init_empty_weights
from torch.utils.flop_counter import FlopCounterMode

from common import read_json


def meta(*shape, dtype=torch.bfloat16):
    return torch.empty(shape, device="meta", dtype=dtype)


def instantiate(config):
    cls = getattr(diffusers, config["_class_name"])
    with init_empty_weights(include_buffers=True):
        model = cls.from_config(config)
    return model.eval()


def vae_shape(key, cfg, cell):
    h, w, f = cell["height"], cell["width"], cell["frames"]
    c = cfg.get("latent_channels", cfg.get("z_dim"))
    if key == "allegro":
        return (1, c, f // 4, h // 8, w // 8)
    if key in ("kandinsky5", "easyanimate"):
        return (1, c, (f - 1) // 4 + 1, h // 8, w // 8)
    return (1, c, h // 8, w // 8)


def trace_vae(key, cell, folder):
    cfg = read_json(folder / "vae/config.json")
    model = instantiate(cfg)
    dtype = torch.float32 if cell["vae_dtype"] == "fp32" else torch.bfloat16
    model.to(dtype=dtype)
    shape = vae_shape(key, cfg, cell)
    if cell["vae_tiling"]:
        model.enable_tiling()
    else:
        model.disable_tiling()
    if key == "allegro":
        model.kernel = (24, 256, 256)
        model.stride = (16, 112, 192)
        model.tile_overlap_t, model.tile_overlap_h, model.tile_overlap_w = (8, 144, 64)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        result = model.decode(meta(*shape, dtype=dtype), return_dict=False)[0]
    count = int(fc.get_total_flops())
    if count <= 0:
        raise ValueError("No VAE arithmetic counted")
    return dict(
        flops=count,
        latent_shape=shape,
        output_shape=list(result.shape),
        dtype=cell["vae_dtype"],
        tiled=cell["vae_tiling"],
        parameters=sum(p.numel() for p in model.parameters()),
        counted_ops={str(k): int(v) for k, v in fc.get_flop_counts()["Global"].items()},
    )
