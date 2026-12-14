from __future__ import annotations

import inspect
import os
import time

import harness_lib as H

PROMPTS = [
    "A cinematic photograph of a weathered lighthouse on a rocky coastline at "
    "golden hour, crashing waves, volumetric light, ultra detailed",
    "An astronaut riding a horse across a desert of glass under two moons, "
    "photorealistic, dramatic shadows, 8k",
    "A bustling night market in a rain-soaked cyberpunk alley, neon "
    "reflections, steam rising from food stalls, shallow depth of field",
    "A macro shot of a dew-covered dragonfly perched on a fern frond in "
    "morning fog, crystal sharp, natural bokeh",
    "A grand library carved inside a giant sequoia tree, spiral staircases, "
    "dust motes in sunbeams, fantasy concept art",
]
NEGATIVE = ""
DIT_CLASS = 207  # ImageNet class 207 (golden retriever)

HF_REPOS = {
    "PixArt-Sigma": "PixArt-alpha/PixArt-Sigma-XL-2-1024-MS",
    "SD3.5-Medium": "stabilityai/stable-diffusion-3.5-medium",
    "FLUX.1-schnell": "black-forest-labs/FLUX.1-schnell",
    "SANA-1.6B": "Efficient-Large-Model/Sana_1600M_1024px_diffusers",
    "DiT-XL/2": "facebook/DiT-XL-2-512",
    "CogVideoX-5B": "THUDM/CogVideoX-5b",
    "Wan2.1-1.3B": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
    "Latte": "maxin-cn/Latte-1",
    "LTX-Video": "Lightricks/LTX-Video",
    "Mochi-1": "genmo/mochi-1-preview",
    "UltraWan-4K": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
}
ULTRAWAN_LORA_REPO = "APRIL-AIGC/UltraWan"
ULTRAWAN_LORA_FILE = "ultrawan-4k.ckpt"
ULTRAWAN_LORA_SCALE = 0.5          # README: infer.py --mode lora --lora_alpha 0.5

GUIDANCE = {   # stock defaults, recorded per cell; FLUX schnell is distilled (0)
    "PixArt-Sigma": 4.5, "SD3.5-Medium": 7.0, "FLUX.1-schnell": 0.0,
    "SANA-1.6B": 4.5, "DiT-XL/2": 4.0, "CogVideoX-5B": 6.0,
    "Wan2.1-1.3B": 5.0, "Latte": 7.5, "LTX-Video": 3.0, "Mochi-1": 4.5,
    "UltraWan-4K": 5.0,
}


def _torch():
    return H.torch_mod()


def _dtype(cell):
    import torch
    return {"bf16": torch.bfloat16, "fp16": torch.float16}[cell.get("dtype", "bf16")]


def _filter_kwargs(fn, kw: dict) -> dict:
    params = inspect.signature(fn).parameters
    return {k: v for k, v in kw.items() if k in params}


def _try_variants(cls, repo, dtype, variants=("bf16", "fp16", None), **kw):
    last = None
    for v in variants:
        try:
            if v:
                return cls.from_pretrained(repo, torch_dtype=dtype, variant=v, **kw), v
            return cls.from_pretrained(repo, torch_dtype=dtype, **kw), None
        except Exception as e:      # missing variant → try next
            last = e
    raise last


def _finish_load(pipe, cell, scheduler_swap=False):
    pipe.set_progress_bar_config(disable=True)   # disable tqdm inside energy windows
    pipe = pipe.to("cuda")
    sched = type(pipe.scheduler).__name__
    if scheduler_swap:
        try:
            from diffusers import DPMSolverMultistepScheduler
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                pipe.scheduler.config)
            sched = "DPMSolverMultistepScheduler"
        except Exception as e:
            sched = f"{sched} (DPMSolver swap failed: {type(e).__name__})"
    if cell.get("vae_tiling"):
        try:
            pipe.vae.enable_tiling()
        except Exception as error:
            raise RuntimeError("collection operation failed") from error
    pipe._harness_scheduler_note = sched
    return pipe


class Adapter:
    model: str
    is_video = False
    scheduler_swap = False

    def load(self, cell):
        raise NotImplementedError

    def encode(self, pipe, cell, prompt, device):
        raise NotImplementedError

    def call_kwargs(self, cell, cond, generator, output_type):
        kw = dict(num_inference_steps=cell["steps"],
                  guidance_scale=GUIDANCE[self.model],
                  generator=generator, output_type=output_type)
        kw.update(cond)
        if cell.get("media") == "image" and self.model != "DiT-XL/2":
            kw.update(height=cell["height"], width=cell["width"])
        return kw

    def output_type(self):
        return "pt"


class PixArtAdapter(Adapter):
    model = "PixArt-Sigma"
    scheduler_swap = True

    def load(self, cell):
        from diffusers import PixArtSigmaPipeline
        pipe, _ = _try_variants(PixArtSigmaPipeline, HF_REPOS[self.model],
                                _dtype(cell), variants=(None,))
        return _finish_load(pipe, cell, self.scheduler_swap)

    def encode(self, pipe, cell, prompt, device):
        pe, pam, ne, nam = pipe.encode_prompt(
            prompt, do_classifier_free_guidance=True, negative_prompt=NEGATIVE,
            device=device, max_sequence_length=cell["text_tokens"])
        return dict(prompt=None, negative_prompt=None, prompt_embeds=pe,
                    prompt_attention_mask=pam, negative_prompt_embeds=ne,
                    negative_prompt_attention_mask=nam,
                    use_resolution_binning=False), 2


class SD35Adapter(Adapter):
    model = "SD3.5-Medium"

    def load(self, cell):
        from diffusers import StableDiffusion3Pipeline
        pipe, _ = _try_variants(StableDiffusion3Pipeline, HF_REPOS[self.model],
                                _dtype(cell), variants=(None,))
        return _finish_load(pipe, cell)

    def encode(self, pipe, cell, prompt, device):
        pe, ne, pool, npool = pipe.encode_prompt(
            prompt=prompt, prompt_2=None, prompt_3=None, device=device,
            num_images_per_prompt=1, do_classifier_free_guidance=True,
            negative_prompt=NEGATIVE)
        return dict(prompt=None, prompt_embeds=pe, negative_prompt_embeds=ne,
                    pooled_prompt_embeds=pool,
                    negative_pooled_prompt_embeds=npool), 2


class FluxAdapter(Adapter):
    model = "FLUX.1-schnell"

    def load(self, cell):
        from diffusers import FluxPipeline
        pipe, _ = _try_variants(FluxPipeline, HF_REPOS[self.model],
                                _dtype(cell), variants=(None,))
        return _finish_load(pipe, cell)

    def encode(self, pipe, cell, prompt, device):
        pe, pool, _ids = pipe.encode_prompt(
            prompt=prompt, prompt_2=None, device=device,
            max_sequence_length=cell["text_tokens"])
        return dict(prompt=None, prompt_embeds=pe,
                    pooled_prompt_embeds=pool), 1


class SanaAdapter(Adapter):
    model = "SANA-1.6B"

    def load(self, cell):
        from diffusers import SanaPipeline
        pipe, variant = _try_variants(SanaPipeline, HF_REPOS[self.model],
                                      _dtype(cell))
        pipe._harness_variant = variant
        return _finish_load(pipe, cell)

    def encode(self, pipe, cell, prompt, device):
        pe, pam, ne, nam = pipe.encode_prompt(
            prompt, do_classifier_free_guidance=True, negative_prompt=NEGATIVE,
            device=device, max_sequence_length=cell["text_tokens"])
        return dict(prompt=None, negative_prompt=None, prompt_embeds=pe,
                    prompt_attention_mask=pam, negative_prompt_embeds=ne,
                    negative_prompt_attention_mask=nam,
                    use_resolution_binning=False), 2


class DiTAdapter(Adapter):
    model = "DiT-XL/2"
    scheduler_swap = True

    def load(self, cell):
        from diffusers import DiTPipeline
        pipe, _ = _try_variants(DiTPipeline, HF_REPOS[self.model],
                                _dtype(cell), variants=(None,))
        return _finish_load(pipe, cell, self.scheduler_swap)

    def encode(self, pipe, cell, prompt, device):
        return None, 0            # class-conditional: no text stage

    def call_kwargs(self, cell, cond, generator, output_type):
        return dict(class_labels=[DIT_CLASS] * cell["batch"],
                    num_inference_steps=cell["steps"],
                    guidance_scale=GUIDANCE[self.model],
                    generator=generator, output_type=output_type)

    def output_type(self):
        return "np"               # DiTPipeline has no "pt" postprocess path


class CogAdapter(Adapter):
    model = "CogVideoX-5B"
    is_video = True

    def load(self, cell):
        from diffusers import CogVideoXPipeline
        pipe, _ = _try_variants(CogVideoXPipeline, HF_REPOS[self.model],
                                _dtype(cell), variants=(None,))
        return _finish_load(pipe, cell)

    def encode(self, pipe, cell, prompt, device):
        pe, ne = pipe.encode_prompt(
            prompt=prompt, negative_prompt=NEGATIVE,
            do_classifier_free_guidance=True, num_videos_per_prompt=1,
            max_sequence_length=cell["text_tokens"], device=device)
        return dict(prompt=None, prompt_embeds=pe,
                    negative_prompt_embeds=ne), 2

    def call_kwargs(self, cell, cond, generator, output_type):
        kw = super().call_kwargs(cell, cond, generator, output_type)
        kw.update(height=cell["height"], width=cell["width"],
                  num_frames=cell["frames"], use_dynamic_cfg=False)
        return kw


class WanAdapter(Adapter):
    model = "Wan2.1-1.3B"
    is_video = True

    def load(self, cell):
        from diffusers import WanPipeline
        pipe, _ = _try_variants(WanPipeline, HF_REPOS[self.model],
                                _dtype(cell), variants=(None,))
        return _finish_load(pipe, cell)

    def encode(self, pipe, cell, prompt, device):
        pe, ne = pipe.encode_prompt(
            prompt=prompt, negative_prompt=NEGATIVE,
            do_classifier_free_guidance=True,
            max_sequence_length=cell["text_tokens"], device=device)
        return dict(prompt=None, prompt_embeds=pe,
                    negative_prompt_embeds=ne), 2

    def call_kwargs(self, cell, cond, generator, output_type):
        kw = super().call_kwargs(cell, cond, generator, output_type)
        kw.update(height=cell["height"], width=cell["width"],
                  num_frames=cell["frames"])
        return kw


class UltraWanAdapter(WanAdapter):
    model = "UltraWan-4K"

    def load(self, cell):
        pipe = super().load(cell)
        info = self._merge_lora(pipe)
        pipe._harness_lora = info
        return pipe

    @staticmethod
    def _merge_lora(pipe):
        import torch
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(ULTRAWAN_LORA_REPO, ULTRAWAN_LORA_FILE)
        sd = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        n_pairs = sum(1 for k in sd if "lora_A" in k or "lora_down" in k)
        try:
            pipe.load_lora_weights(sd, adapter_name="ultrawan4k")
            pipe.fuse_lora(lora_scale=ULTRAWAN_LORA_SCALE)
            pipe.unload_lora_weights()
            return {"method": "diffusers load_lora_weights+fuse_lora",
                    "lora_scale": ULTRAWAN_LORA_SCALE, "n_lora_A": n_pairs,
                    "file": ULTRAWAN_LORA_FILE}
        except Exception as e:
            note = f"diffusers loader failed ({type(e).__name__}: {e}); manual merge"
        # manual merge: native Wan naming -> diffusers module naming
        name_map = [("self_attn.q", "attn1.to_q"), ("self_attn.k", "attn1.to_k"),
                    ("self_attn.v", "attn1.to_v"), ("self_attn.o", "attn1.to_out.0"),
                    ("cross_attn.q", "attn2.to_q"), ("cross_attn.k", "attn2.to_k"),
                    ("cross_attn.v", "attn2.to_v"), ("cross_attn.o", "attn2.to_out.0"),
                    ("ffn.0", "ffn.net.0.proj"), ("ffn.2", "ffn.net.2")]
        params = dict(pipe.transformer.named_parameters())
        merged = 0
        for k in list(sd.keys()):
            if "lora_A" not in k:
                continue
            kb = k.replace("lora_A", "lora_B")
            base = k.split(".lora_A")[0]
            for src, dst in name_map:
                base = base.replace(src, dst)
            base = base.removeprefix("diffusion_model.").removeprefix("transformer.")
            w_key = f"{base}.weight"
            if w_key in params and kb in sd:
                A = sd[k].to(torch.float32)
                B = sd[kb].to(torch.float32)
                delta = (B @ A) * ULTRAWAN_LORA_SCALE
                p = params[w_key]
                if tuple(delta.shape) == tuple(p.shape):
                    with torch.no_grad():
                        p.add_(delta.to(p.dtype).to(p.device))
                    merged += 1
        if merged == 0:
            raise RuntimeError(
                f"UltraWan LoRA merge failed: 0/{n_pairs} pairs merged "
                f"({note}) — refusing to measure an un-merged 4K cell as if "
                f"it were UltraWan")
        return {"method": f"manual merge ({note})",
                "lora_scale": ULTRAWAN_LORA_SCALE,
                "n_lora_A": n_pairs, "merged_pairs": merged,
                "file": ULTRAWAN_LORA_FILE}


class LatteAdapter(Adapter):
    model = "Latte"
    is_video = True

    def load(self, cell):
        from diffusers import LattePipeline
        pipe, _ = _try_variants(LattePipeline, HF_REPOS[self.model],
                                _dtype(cell), variants=(None,))
        return _finish_load(pipe, cell)

    def encode(self, pipe, cell, prompt, device):
        pe, ne = pipe.encode_prompt(
            prompt, do_classifier_free_guidance=True, negative_prompt=NEGATIVE,
            num_images_per_prompt=1, device=device)
        return dict(prompt=None, negative_prompt=None, prompt_embeds=pe,
                    negative_prompt_embeds=ne), 2

    def call_kwargs(self, cell, cond, generator, output_type):
        kw = super().call_kwargs(cell, cond, generator, output_type)
        kw.update(height=cell["height"], width=cell["width"],
                  video_length=cell["frames"], enable_temporal_attentions=True)
        return kw


class LTXAdapter(Adapter):
    model = "LTX-Video"
    is_video = True

    def load(self, cell):
        from diffusers import LTXPipeline
        pipe, _ = _try_variants(LTXPipeline, HF_REPOS[self.model],
                                _dtype(cell), variants=(None,))
        return _finish_load(pipe, cell)

    def encode(self, pipe, cell, prompt, device):
        pe, pam, ne, nam = pipe.encode_prompt(
            prompt=prompt, negative_prompt=NEGATIVE,
            do_classifier_free_guidance=True, num_videos_per_prompt=1,
            max_sequence_length=cell["text_tokens"], device=device)
        return dict(prompt=None, negative_prompt=None, prompt_embeds=pe,
                    prompt_attention_mask=pam, negative_prompt_embeds=ne,
                    negative_prompt_attention_mask=nam), 2

    def call_kwargs(self, cell, cond, generator, output_type):
        kw = super().call_kwargs(cell, cond, generator, output_type)
        kw.update(height=cell["height"], width=cell["width"],
                  num_frames=cell["frames"], frame_rate=25)
        return kw


class MochiAdapter(Adapter):
    model = "Mochi-1"
    is_video = True

    def load(self, cell):
        from diffusers import MochiPipeline
        pipe, variant = _try_variants(MochiPipeline, HF_REPOS[self.model],
                                      _dtype(cell))
        pipe._harness_variant = variant
        return _finish_load(pipe, cell)

    def encode(self, pipe, cell, prompt, device):
        pe, pam, ne, nam = pipe.encode_prompt(
            prompt=prompt, negative_prompt=NEGATIVE,
            do_classifier_free_guidance=True, num_videos_per_prompt=1,
            max_sequence_length=cell["text_tokens"], device=device)
        return dict(prompt=None, negative_prompt=None, prompt_embeds=pe,
                    prompt_attention_mask=pam, negative_prompt_embeds=ne,
                    negative_prompt_attention_mask=nam), 2

    def call_kwargs(self, cell, cond, generator, output_type):
        kw = super().call_kwargs(cell, cond, generator, output_type)
        kw.update(height=cell["height"], width=cell["width"],
                  num_frames=cell["frames"])
        return kw


ADAPTERS = {a.model: a for a in [
    PixArtAdapter(), SD35Adapter(), FluxAdapter(), SanaAdapter(), DiTAdapter(),
    CogAdapter(), WanAdapter(), UltraWanAdapter(), LatteAdapter(), LTXAdapter(),
    MochiAdapter(),
]}


def get_adapter(model: str) -> Adapter:
    if model not in ADAPTERS:
        raise KeyError(f"no adapter for model {model!r}")
    return ADAPTERS[model]
