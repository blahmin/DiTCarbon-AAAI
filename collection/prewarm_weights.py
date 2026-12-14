#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPOS = {
    "DiT-XL/2": "facebook/DiT-XL-2-512",
    "PixArt-alpha": "PixArt-alpha/PixArt-XL-2-512x512",
    "SD3-Medium": "stabilityai/stable-diffusion-3-medium-diffusers",
    "SD3.5-Medium": "stabilityai/stable-diffusion-3.5-medium",
    "CogVideoX-2B": "THUDM/CogVideoX-2b",
    "Wan2.1-1.3B": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
}


def cached(repo: str) -> bool:
    from huggingface_hub import snapshot_download

    try:
        snapshot = Path(snapshot_download(repo, local_files_only=True))
    except Exception:
        return False
    return any(snapshot.rglob("*.safetensors")) or any(snapshot.rglob("*.bin"))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Populate the model cache before offline collection."
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=list(REPOS),
        help="model keys or repository identifiers (default: all six)",
    )
    parser.add_argument("--heldout", action="store_true", help="Cache only the six pinned held-out snapshots")
    args = parser.parse_args(argv)

    from huggingface_hub import snapshot_download

    if args.heldout:
        configs = Path(__file__).resolve().parent / "heldout_families" / "prediction_configs"
        for path in sorted(configs.glob("*/manifest.json")):
            manifest = json.loads(path.read_text(encoding="utf-8"))
            snapshot_download(manifest["repo"], revision=manifest["revision"],
                              ignore_patterns=["pe/*", "pe_tokenizer/*", "aura_flow_0.3.safetensors"])
        return 0

    return_code = 0
    for key in args.models:
        repo = REPOS.get(key, key)
        if cached(repo):
            print(f"[prewarm] cached {key}", flush=True)
            continue
        print(f"[prewarm] fetching {key}", flush=True)
        try:
            snapshot_download(repo)
            print(f"[prewarm] complete {key}", flush=True)
        except Exception as error:
            return_code = 1
            print(
                f"[prewarm] failed {key}: {type(error).__name__}: "
                f"{str(error)[:160]}",
                flush=True,
            )
    return return_code


if __name__ == "__main__":
    sys.exit(main())
