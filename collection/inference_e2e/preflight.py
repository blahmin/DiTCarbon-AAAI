from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import harness_lib as H

# SD3.5-Medium is license-gated (requires an HF token with the license accepted);
# FLUX.1-schnell is public (Apache-2.0) and also checked for reachability.
GATED_REPOS = ["stabilityai/stable-diffusion-3.5-medium",
               "black-forest-labs/FLUX.1-schnell"]

RESULTS = []


def check(name, fn, warn_only=False):
    try:
        detail = fn()
        RESULTS.append(("PASS", name, detail if isinstance(detail, str) else ""))
        return True
    except Exception as e:
        tag = "WARN" if warn_only else "FAIL"
        RESULTS.append((tag, name, f"{type(e).__name__}: {e}"))
        return warn_only


def env_checks(args):
    def _torch():
        import torch
        assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
        return (f"torch {torch.__version__} cuda {torch.version.cuda} "
                f"dev {torch.cuda.get_device_name(0)}")
    check("torch + CUDA", _torch)

    def _diffusers():
        import diffusers
        import transformers
        maj, mino = (int(x) for x in diffusers.__version__.split(".")[:2])
        assert (maj, mino) >= (0, 33), \
            f"diffusers {diffusers.__version__} < 0.33 (Sana/LTX/Wan need >=0.33)"
        return (f"diffusers {diffusers.__version__} "
                f"transformers {transformers.__version__}")
    check("diffusers >= 0.33 + transformers", _diffusers)

    def _nvml():
        dev = H.NvmlDevice()
        e = dev.energy_mj()
        assert e is not None, "NVML total-energy counter unavailable"
        p = dev.power_w()
        assert p > 0, "NVML power read is 0"
        return (f"{dev.name()} | energy counter {e} mJ | power {p:.0f} W | "
                f"uuid resolution={dev.resolution} verified={dev.verified}")
    check("NVML + energy counter + UUID", _nvml)

    def _clock_capability():
        info = H.power_cap_info()
        cap = info.get("power_limit_w") or info.get("enforced_limit_w")
        dflt = info.get("default_limit_w")
        return (f"power cap: current={cap} W default={dflt} W max="
                f"{info.get('max_limit_w')} W")
    check("power cap query (nvidia-smi -q -d POWER)", _clock_capability)

    def _disk():
        free_gb = shutil.disk_usage(Path.home()).free / 1e9
        # Approximate Hugging Face checkpoint sizes in GB for disk checks (default 42 GB).
        WEIGHT_GB = {
            "PixArt-Sigma": 18, "SD3.5-Medium": 18, "FLUX.1-schnell": 35,
            "SANA-1.6B": 13, "DiT-XL/2": 3, "Wan2.1-1.3B": 20,
            "LTX-Video": 15, "Latte": 13,
            "CogVideoX-5B": 22, "Mochi-1": 42, "UltraWan-4K": 20,
        }
        try:
            plan = H.load_runplan(args.runplan)
            models = sorted({c["model"] for c in plan["cells"]})
        except Exception:
            models = sorted(WEIGHT_GB)  # no runplan -> assume full roster
        weights = sum(WEIGHT_GB.get(m, 42) for m in models)
        need = round(weights * 1.2)  # +20% for tokenizers/configs/transient temp
        brk = " + ".join(f"{m} {WEIGHT_GB.get(m, 42)}G" for m in models)
        assert free_gb > need, (
            f"only {free_gb:.0f} GB free; the {len(models)}-model roster in "
            f"{Path(args.runplan).name} needs ~{need} GB ({weights} GB weights "
            f"x1.2 overhead: {brk}). Consider running a subset with --cells "
            f"and clearing cached weights between runs.")
        return (f"{free_gb:.0f} GB free; ~{need} GB needed for the "
                f"{len(models)}-model {Path(args.runplan).name} roster")
    check("disk space", _disk)

    def _hf_auth():
        from huggingface_hub import model_info
        for r in GATED_REPOS:
            model_info(r)      # raises GatedRepoError/401 without accepted license
        return f"gated repos reachable: {GATED_REPOS}"
    check("HF auth for gated repos (SD3.5 / FLUX)", _hf_auth)


def model_checks(args):
    import models_e2e as M
    from huggingface_hub import hf_hub_download

    def make_cfg_check(model, repo):
        def _c():
            hf_hub_download(repo, "model_index.json")
            return repo
        return _c

    plan = H.load_runplan(args.runplan)
    models = sorted({c["model"] for c in plan["cells"]})
    for m in models:
        repo = M.HF_REPOS[m]
        check(f"repo reachable: {m}", make_cfg_check(m, repo))

    if "UltraWan-4K" in models:
        def _ultrawan():
            p = hf_hub_download(M.ULTRAWAN_LORA_REPO, M.ULTRAWAN_LORA_FILE)
            sz = Path(p).stat().st_size / 1e6
            assert sz > 100, f"ultrawan-4k.ckpt suspiciously small ({sz:.0f} MB)"
            return f"{M.ULTRAWAN_LORA_FILE} cached ({sz:.0f} MB)"
        check("UltraWan 4K LoRA download", _ultrawan)

    if args.download or args.load:
        for m in models:
            def make_load(mm):
                def _l():
                    cell = next(c for c in plan["cells"] if c["model"] == mm)
                    adapter = M.get_adapter(mm)
                    pipe = adapter.load(cell)
                    del pipe
                    import gc
                    import torch
                    gc.collect()
                    torch.cuda.empty_cache()
                    return "loaded to GPU and freed"
                return _l
            check(f"full load: {m}", make_load(m))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", choices=["e2e"], default="e2e")
    ap.add_argument("--runplan", default=str(HERE / "runplan_a100.json"))
    ap.add_argument("--download", action="store_true",
                    help="also fully download+load every roster model")
    ap.add_argument("--load", action="store_true", help="alias of --download")
    args = ap.parse_args(argv)

    env_checks(args)
    model_checks(args)

    print("\nPreflight report:")
    n_fail = 0
    for tag, name, detail in RESULTS:
        print(f"  [{tag}] {name}" + (f" — {detail}" if detail else ""))
        n_fail += (tag == "FAIL")
    print(f"Preflight status: {'GO' if n_fail == 0 else f'NO-GO ({n_fail} FAIL)'}")
    (HERE / "logs").mkdir(exist_ok=True)
    (HERE / "logs" / f"preflight_{args.campaign}_{H.utcstamp()}.json").write_text(
        json.dumps([{"tag": t, "name": n, "detail": d} for t, n, d in RESULTS],
                   indent=1))
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
