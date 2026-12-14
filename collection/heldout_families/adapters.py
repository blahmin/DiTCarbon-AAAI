"""Pipeline adapters for the six held-out DiT families (Diffusers 0.39.0)."""
from __future__ import annotations

import inspect
import json

MASK_ORDER = ("prompt_embeds", "prompt_attention_mask", "negative_prompt_embeds", "negative_prompt_attention_mask")
EASY_ORDER = ("prompt_embeds", "negative_prompt_embeds", "prompt_attention_mask", "negative_prompt_attention_mask")


def checked_kwargs(fn, kwargs):
    params = inspect.signature(fn).parameters
    unknown = set(kwargs) - set(params)
    if unknown:
        raise TypeError(f"Unsupported arguments for {fn.__qualname__}: {sorted(unknown)}")
    return kwargs


def load_pipeline(model, revision, cache_dir, offline):
    import diffusers
    import torch

    cls = getattr(diffusers, model["pipeline"])
    options = dict(
        revision=revision,
        cache_dir=str(cache_dir),
        local_files_only=offline,
        torch_dtype=torch.bfloat16,
        use_safetensors=True,
    )
    if model["key"] == "ernie":
        options.update(pe=None, pe_tokenizer=None)
    if model["key"] == "allegro":
        # Load FP32 VAE weights directly to preserve Allegro's FP32 decoder policy.
        options["vae"] = diffusers.AutoencoderKLAllegro.from_pretrained(
            model["repo"],
            subfolder="vae",
            revision=revision,
            cache_dir=str(cache_dir),
            local_files_only=offline,
            torch_dtype=torch.float32,
            use_safetensors=True,
        )
    return cls.from_pretrained(model["repo"], **options)


def configure(pipe, model, cell):
    import torch

    pipe.set_progress_bar_config(disable=True)
    pipe.to("cuda")
    pipe.vae.to(dtype={"bf16": torch.bfloat16, "fp32": torch.float32}[cell["vae_dtype"]])
    if cell["vae_tiling"]:
        if not hasattr(pipe.vae, "enable_tiling"):
            raise RuntimeError("Requested VAE tiling is unsupported by this decoder")
        pipe.vae.enable_tiling()
    elif hasattr(pipe.vae, "disable_tiling"):
        pipe.vae.disable_tiling()
    if hasattr(pipe.vae, "disable_slicing"):
        pipe.vae.disable_slicing()
    if model["key"] == "allegro":
        # Explicit 256px tiling windows cover 368x640 cleanly.
        pipe.vae.kernel = (24, 256, 256)
        pipe.vae.tile_overlap_t = 8
        pipe.vae.tile_overlap_h = 144
        pipe.vae.tile_overlap_w = 64
        pipe.vae.stride = (16, 112, 192)
    for name in ("transformer", "text_encoder", "text_encoder_2", "vae"):
        module = getattr(pipe, name, None)
        if module is not None:
            module.eval()
            if any(p.device.type != "cuda" for p in module.parameters()):
                raise RuntimeError(f"{name} is not fully CUDA resident")
    return pipe


def inventory(pipe):
    result = {"pipeline": type(pipe).__name__, "components": {}}
    for name, component in pipe.components.items():
        info = {"class": type(component).__name__}
        config = getattr(component, "config", None)
        if config is not None:
            info["config"] = dict(config) if hasattr(config, "items") else config.to_dict()
        if hasattr(component, "parameters"):
            info["parameter_count"] = sum(p.numel() for p in component.parameters())
            info["dtypes"] = sorted({str(p.dtype) for p in component.parameters()})
        processors = getattr(component, "attn_processors", None)
        if processors is not None:
            info["attention_processors"] = sorted({type(p).__name__ for p in processors.values()})
        result["components"][name] = info
    vae = pipe.vae
    result["vae_runtime"] = {
        k: getattr(vae, k, None)
        for k in ("use_tiling", "use_slicing", "kernel", "stride", "tile_overlap_t", "tile_overlap_h", "tile_overlap_w")
    }
    return json.loads(json.dumps(result, default=str))


def encode(pipe, model, cell, prompt, negative="", device="cuda"):
    import torch

    key = model["key"]
    common = dict(prompt=prompt, device=device)
    if key == "ernie":
        pe = pipe.encode_prompt(**common, num_images_per_prompt=1)
        ne = pipe.encode_prompt(prompt=negative, device=device, num_images_per_prompt=1)
        return dict(prompt_embeds=pe, negative_prompt_embeds=ne)
    if key == "kandinsky5":
        kw = dict(device=device, dtype=torch.bfloat16, max_sequence_length=cell["text_tokens"])
        p = pipe.encode_prompt(prompt=prompt, **kw)
        n = pipe.encode_prompt(prompt=negative, **kw)
        return dict(
            prompt_embeds_qwen=p[0],
            prompt_embeds_clip=p[1],
            prompt_cu_seqlens=p[2],
            negative_prompt_embeds_qwen=n[0],
            negative_prompt_embeds_clip=n[1],
            negative_prompt_cu_seqlens=n[2],
        )
    common.update(negative_prompt=negative, do_classifier_free_guidance=cell["guidance_scale"] > 1)
    common["max_sequence_length"] = cell["text_tokens"]
    if key == "allegro":
        common["clean_caption"] = cell["pipeline_kwargs"]["clean_caption"]
    values = pipe.encode_prompt(**checked_kwargs(pipe.encode_prompt, common))
    names = (
        EASY_ORDER
        if key == "easyanimate"
        else MASK_ORDER
        if key in ("aura", "allegro")
        else ("prompt_embeds", "negative_prompt_embeds")
    )
    return dict(zip(names, values, strict=True))


def call_kwargs(pipe, model, cell, conditioning, seed, device="cuda"):
    import torch

    kw = dict(
        prompt=None,
        negative_prompt=None,
        height=cell["height"],
        width=cell["width"],
        num_inference_steps=cell["steps"],
        guidance_scale=cell["guidance_scale"],
        generator=torch.Generator(device=device).manual_seed(seed),
        output_type="pt",
        **conditioning,
        **cell["pipeline_kwargs"],
    )
    if cell["media"] == "video":
        kw["num_frames"] = cell["frames"]
    if model["key"] not in ("ernie", "easyanimate"):
        kw["max_sequence_length"] = cell["text_tokens"]
    return checked_kwargs(pipe.__call__, kw)
