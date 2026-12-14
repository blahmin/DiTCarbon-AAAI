from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict

from ditcarbon.flop_model import compute_token_length
from ditcarbon.param_model import predict_params


def hidden_dim(spec: dict) -> int:
    return int(spec["num_attention_heads"]) * int(spec["attention_head_dim"])


def _arch_flags(spec: dict) -> dict:
    return {
        "s": int(spec.get("s", 0)),
        "c": int(spec.get("c", 0)),
        "a": int(spec.get("a", 1)),
        "f": spec.get("f", 4),
        "joint_attn": int(spec.get("joint_attn", 0)),
        "patch_size": int(spec.get("patch_size", 2)),
        "vae_spatial_downsample": int(spec.get("vae_spatial_downsample", 8)),
        "vae_temporal_downsample": int(spec.get("vae_temporal_downsample", 1)),
        "text_encoder_params": spec.get("text_encoder_params", 0),
    }


def _model_config(spec: dict) -> dict:
    return {
        "num_layers": int(spec["depth"]),
        "num_attention_heads": int(spec["num_attention_heads"]),
        "attention_head_dim": int(spec["attention_head_dim"]),
        "mlp_ratio": spec.get("f", 4),
    }


def model_params(spec: dict) -> tuple[int, str]:
    cfg = _model_config(spec)
    flags = _arch_flags(spec)
    analytic = predict_params(
        cfg, flags,
        t=spec.get("time_embed_dim"),
        n_ada=int(spec.get("n_adaln_per_block", 1)),
    )
    nonstandard = spec.get("attn_type", "softmax") in ("linear", "full3d")
    ref = spec.get("params_ref")
    if ref and spec.get("params_from_ref"):
        return int(ref), "params_ref(primary_source)"
    if ref and (spec.get("verify") or nonstandard):
        return int(ref), "params_ref(flagged)"
    return int(analytic), "analytic"


def list_models(models_cfg: dict, roster_only: bool = False) -> list[str]:
    out = []
    for name, spec in models_cfg["models"].items():
        if roster_only and not spec.get("roster", False):
            continue
        out.append(name)
    return out


def get_model(models_cfg: dict, name: str) -> dict:
    if name not in models_cfg["models"]:
        raise KeyError(
            f"Unknown model '{name}'. Known: {sorted(models_cfg['models'].keys())}"
        )
    return dict(models_cfg["models"][name])


@dataclass(frozen=True)
class ResolvedWorkload:
    name: str                 # "S" or "L"
    media: str                # "image" or "video"
    height: int
    width: int
    frames: int               # output frames (1 for image)
    latent_tokens: int        # achieved l (the quantity the workload is keyed on)
    spatial_latent_tokens: int
    latent_frames: int
    batch_per_gpu: int
    text_tokens: int
    target_latent_tokens: int
    rel_token_error: float    # |achieved - target| / target


def _nearest_resolution(target_spatial_tokens: int, v_s: int, p: int) -> int:
    side = max(1, round(math.sqrt(target_spatial_tokens)))
    return side * (v_s * p)


def resolve_workload(model_spec: dict, workloads_cfg: dict, name: str) -> ResolvedWorkload:
    media = model_spec.get("media", "image")
    v_s = int(model_spec.get("vae_spatial_downsample", 8))
    v_t = int(model_spec.get("vae_temporal_downsample", 1))
    p = int(model_spec.get("patch_size", 2))
    default_text = int(model_spec.get("text_tokens", 0))

    if media == "video":
        wl = workloads_cfg["video"][name]
        target_spatial = int(wl["spatial_latent_tokens"])
        latent_frames = int(wl["latent_frames"])
        res = _nearest_resolution(target_spatial, v_s, p)
        # frames such that T_latent = 1 + frames//v_t == latent_frames
        frames = max(1, (latent_frames - 1) * v_t)
        arch = {"patch_size": p, "vae_spatial_downsample": v_s, "vae_temporal_downsample": v_t}
        # Synthetic training builds these latent tensors directly, without a VAE.
        spatial_tokens = (res // (v_s * p)) ** 2
        latent_tokens = spatial_tokens * latent_frames
        target_total = target_spatial * latent_frames
        text_tokens = wl.get("text_tokens") or default_text
        batch = int(wl["batch_per_gpu"])
    else:
        wl = workloads_cfg["image"][name]
        target_total = int(wl["target_latent_tokens"])
        res = _nearest_resolution(target_total, v_s, p)
        frames = 1
        arch = {"patch_size": p, "vae_spatial_downsample": v_s, "vae_temporal_downsample": v_t}
        latent_tokens = compute_token_length(res, res, frames, arch)
        spatial_tokens = latent_tokens
        latent_frames = 1
        text_tokens = wl.get("text_tokens") or default_text
        batch = int(wl["batch_per_gpu"])

    rel_err = abs(latent_tokens - target_total) / target_total if target_total else 0.0
    return ResolvedWorkload(
        name=name, media=media, height=res, width=res, frames=frames,
        latent_tokens=int(latent_tokens), spatial_latent_tokens=int(spatial_tokens),
        latent_frames=int(latent_frames), batch_per_gpu=batch,
        text_tokens=int(text_tokens), target_latent_tokens=int(target_total),
        rel_token_error=float(rel_err),
    )


@dataclass
class Cell:
    experiment: str
    model: str
    workload: str            # "S" or "L"
    nproc: int               # 1 = FSDP single-process
    checkpointing: bool
    regime: str              # "fsdp" or "ddp"
    run_mode: str
    batch_per_gpu: int
    global_batch: int
    extra: dict = field(default_factory=dict)

    def cell_id(self) -> str:
        ck = "ckpt" if self.checkpointing else "nockpt"
        mdl = self.model.replace("/", "-")
        return f"{self.experiment}|{mdl}|{self.workload}|n{self.nproc}|{ck}|{self.regime}|{self.run_mode}"

    def as_row(self) -> dict:
        d = asdict(self)
        d["cell_id"] = self.cell_id()
        d["extra"] = dict(self.extra)
        return d
