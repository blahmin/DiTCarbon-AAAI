#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path


MODELS = {
    "PixArt-alpha": (
        "pixart",
        "PixArt-alpha/PixArt-XL-2-512x512",
        120,
    ),
    "SD3-Medium": (
        "sd3",
        "stabilityai/stable-diffusion-3-medium-diffusers",
        256,
    ),
    "SD3.5-Medium": (
        "sd3",
        "stabilityai/stable-diffusion-3.5-medium",
        256,
    ),
    "CogVideoX-2B": ("cog", "THUDM/CogVideoX-2b", 226),
    "Wan2.1-1.3B": (
        "wan",
        "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        512,
    ),
}
PROMPTS = [
    "a photo of a golden retriever in a sunny park",
    "an oil painting of a lighthouse on a rocky coast at dusk",
    "a futuristic city skyline with flying cars, highly detailed",
]
DEVICE = "cuda"


def encode_pixart(checkpoint: str, max_length: int) -> list[dict]:
    import torch
    from transformers import T5EncoderModel, T5Tokenizer

    encoder = T5EncoderModel.from_pretrained(
        checkpoint,
        subfolder="text_encoder",
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    ).to(DEVICE).eval()
    tokenizer = T5Tokenizer.from_pretrained(
        checkpoint,
        subfolder="tokenizer",
    )

    def encode_one(prompt: str, negative: bool = False) -> dict:
        tokens = tokenizer(
            prompt,
            padding="max_length",
            max_length=max_length,
            truncation=True,
            add_special_tokens=True,
            return_tensors="pt",
        )
        embedding = encoder(
            tokens.input_ids.to(DEVICE),
            attention_mask=tokens.attention_mask.to(DEVICE),
        )[0]
        if negative:
            return {
                "negative_prompt_embeds": embedding.cpu(),
                "negative_prompt_attention_mask": tokens.attention_mask.cpu(),
            }
        return {
            "prompt_embeds": embedding.cpu(),
            "prompt_attention_mask": tokens.attention_mask.cpu(),
        }

    with torch.no_grad():
        return [
            {
                "pos": encode_one(prompt),
                "neg": encode_one("", negative=True),
            }
            for prompt in PROMPTS
        ]


def encode_sd3(checkpoint: str, max_length: int) -> list[dict]:
    import torch
    from diffusers import StableDiffusion3Pipeline

    pipeline = StableDiffusion3Pipeline.from_pretrained(
        checkpoint,
        transformer=None,
        vae=None,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    pipeline.to(DEVICE)
    cached = []
    with torch.no_grad():
        for prompt in PROMPTS:
            positive, negative, pooled, negative_pooled = pipeline.encode_prompt(
                prompt=prompt,
                prompt_2=prompt,
                prompt_3=prompt,
                negative_prompt="",
                device=DEVICE,
                num_images_per_prompt=1,
                do_classifier_free_guidance=True,
                max_sequence_length=max_length,
            )
            cached.append({
                "pos": {
                    "prompt_embeds": positive.cpu(),
                    "pooled_prompt_embeds": pooled.cpu(),
                },
                "neg": {
                    "negative_prompt_embeds": negative.cpu(),
                    "negative_pooled_prompt_embeds": negative_pooled.cpu(),
                },
            })
    return cached


def encode_cog(checkpoint: str, max_length: int) -> list[dict]:
    import torch
    from diffusers import CogVideoXPipeline

    pipeline = CogVideoXPipeline.from_pretrained(
        checkpoint,
        transformer=None,
        vae=None,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    pipeline.to(DEVICE)
    cached = []
    with torch.no_grad():
        for prompt in PROMPTS:
            positive, negative = pipeline.encode_prompt(
                prompt=prompt,
                negative_prompt="",
                device=DEVICE,
                do_classifier_free_guidance=True,
                num_videos_per_prompt=1,
                max_sequence_length=max_length,
            )
            cached.append({
                "pos": {"prompt_embeds": positive.cpu()},
                "neg": {"negative_prompt_embeds": negative.cpu()},
            })
    return cached


def encode_wan(checkpoint: str, max_length: int) -> list[dict]:
    import torch
    from diffusers import WanPipeline

    pipeline = WanPipeline.from_pretrained(
        checkpoint,
        transformer=None,
        vae=None,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    pipeline.to(DEVICE)
    cached = []
    with torch.no_grad():
        for prompt in PROMPTS:
            positive, negative = pipeline.encode_prompt(
                prompt=prompt,
                negative_prompt="",
                device=DEVICE,
                do_classifier_free_guidance=True,
                num_videos_per_prompt=1,
                max_sequence_length=max_length,
            )
            cached.append({
                "pos": {"prompt_embeds": positive.cpu()},
                "neg": {"negative_prompt_embeds": negative.cpu()},
            })
    return cached


ENCODERS = {
    "pixart": encode_pixart,
    "sd3": encode_sd3,
    "cog": encode_cog,
    "wan": encode_wan,
}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Cache prompt embeddings for the V100 inference campaign."
    )
    parser.add_argument("--model", required=True, choices=list(MODELS))
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    import torch

    kind, checkpoint, max_length = MODELS[args.model]
    cached = ENCODERS[kind](checkpoint, max_length)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": args.model,
            "kind": kind,
            "checkpoint": checkpoint,
            "max_seq": max_length,
            "prompts": PROMPTS,
            "cached": cached,
        },
        output,
    )
    print(
        f"encoded {args.model}: {len(cached)} prompts, max_seq={max_length}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
