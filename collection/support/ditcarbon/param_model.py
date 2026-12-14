from ditcarbon.architectures import get_architecture, HF_MODEL_MAP

# Frequency dimension of the sinusoidal timestep featurizer feeding every
# diffusers TimestepEmbedding in the DiT family (Timesteps(num_channels=256)
# in CombinedTimestepLabelEmbeddings, CombinedTimestepTextProjEmbeddings and
# PixArtAlphaCombinedTimestepSizeEmbeddings). A structural constant of the
# reference implementation, not a fit parameter.
_TIMESTEP_FREQ_DIM = 256


def predict_params(config: dict, architecture_flags: dict,
                   t: int | None = None, n_ada: int = 1) -> int:
    N = _get_num_layers(config)
    d = _get_hidden_dim(config)
    f = architecture_flags.get("f", config.get("mlp_ratio", 4))
    s = architecture_flags["s"]
    c = architecture_flags["c"]
    a = architecture_flags.get("a", 1)

    if t is None:
        t = d
    # adaLN-Zero contributes 6 modulation parameters (shift, scale, gate for
    # both attention and MLP residuals). Each is produced by a Linear(t, d).
    # Per-block parameter count is 6 * t * d, normalized to d^2 by the (t/d)
    # factor and multiplied by n_ada when the block has multiple adaLN modules.
    adaln_coeff = 6 * a * n_ada * (t / d)
    P = ((2 * f + 4 + adaln_coeff) * (1 + s) + 4 * c) * N * d * d

    # Dual-attention blocks (SD3.5-Medium MMDiT-X) add an extra image-stream
    # self-attention (QKV + O = 4*d^2 parameters per block).
    dual = architecture_flags.get("dual_attention_layers", [])
    n_dual = len(dual) if isinstance(dual, (list, tuple)) else int(dual)
    P += n_dual * 4 * d * d

    return int(P)


def predict_params_breakdown(config: dict, architecture_flags: dict,
                             t: int | None = None, n_ada: int = 1) -> dict:
    N = _get_num_layers(config)
    d = _get_hidden_dim(config)
    f = architecture_flags.get("f", config.get("mlp_ratio", 4))
    s = architecture_flags["s"]
    c = architecture_flags["c"]
    a = architecture_flags.get("a", 1)
    if t is None:
        t = d

    dual = architecture_flags.get("dual_attention_layers", [])
    n_dual = len(dual) if isinstance(dual, (list, tuple)) else int(dual or 0)
    cpo = int(architecture_flags.get("context_pre_only", 0))
    # Second-stream (context) hidden width. Symmetric MMDiT: d_c == d.
    # Mochi AsymmDiT: d_c = pooled_projection_dim (1536) — add_q/k/v are
    # Linear(d_c, d), to_add_out is Linear(d, d_c), ff_context runs at d_c.
    d_c = int(architecture_flags.get("context_dim") or d)
    # Modulation chunks per adaLN linear (6 = AdaLayerNormZero,
    # 4 = MochiRMSNormZero). The context_pre_only block's reduced context
    # norm emits 2 chunks in the LayerNorm world (AdaLayerNormContinuous:
    # shift+scale) but only 1 in the RMS world (MochiLayerNormContinuous:
    # scale) — keyed to the chunk family, both named modules.
    chunks = int(architecture_flags.get("adaln_chunks", 6))
    pre_chunks = 2 if chunks == 6 else 1
    shift_only = int(architecture_flags.get("adaln_shift_only", 0))
    ffn_type = architecture_flags.get("ffn_type")
    temporal = int(architecture_flags.get("factorized_temporal_blocks", 0))
    skip_flag = int(architecture_flags.get("skip_connections", 0))
    pool_cond = architecture_flags.get("attn_pool_cond")

    norm_type = config.get("norm_type")
    patch = config.get("patch_size", architecture_flags.get("patch_size"))
    # Patchify volume = product of the patch dims. 2D image models store a
    # scalar p (volume p^2); 3D video models store a list
    # [p_t, p_h, p_w] and patchify with a Conv3d of that volume. Both reduce
    # to the same c_in * volume * d + d expression; scalar p^2 is unchanged.
    if isinstance(patch, (list, tuple)):
        patch_vol = 1
        for _p in patch:
            patch_vol *= int(_p)
    else:
        patch_vol = int(patch) * int(patch) if patch else 0
    c_in = config.get("in_channels")
    # diffusers convention: out_channels falls back to in_channels when None.
    c_out = config.get("out_channels") or c_in
    if config.get("learn_sigma") and not config.get("out_channels"):
        c_out = 2 * c_in
    # Explicit cross-attention KV width: defaults to d when caption_projection matches d.
    kv_dim = config.get("cross_attention_dim") or d

    # Visual self-attention: 4*d^2 (3 QKV + output proj) per block.
    # Dual-stream context projections (s=1): add_q/k/v Linear(d_c, d) +
    # to_add_out Linear(d, d_c) = 4*d*d_c per block; the context_pre_only
    # last block has no to_add_out (-d*d_c).
    # Explicit cross-attention (c=1): to_q/to_out at d^2 each + to_k/to_v at
    # d*kv_dim each. +4*d^2 per SD3.5 dual-attention block (MMDiT-X attn2).
    # Latte factorized stack: a second set of N self-attentions (4*d^2).
    attention = 4 * N * d * d
    attention += s * (4 * N * d * d_c - cpo * d * d_c)
    attention += c * N * (2 * d * d + 2 * d * kv_dim)
    attention += n_dual * 4 * d * d
    attention += temporal * 4 * N * d * d

    # Optional projection biases for architectures with bias=True (e.g., SD3Transformer2DModel):
    # 4d visual, 3d+d_c context (no to_add_out on context_pre_only block), 4d per dual block.
    if architecture_flags.get("attention_bias"):
        attention += N * 4 * d
        attention += s * (N * (3 * d + d_c) - cpo * d_c)
        attention += n_dual * 4 * d
        # QK RMSNorm weights (head_dim per norm) when exact projection-bias accounting is enabled.
        if architecture_flags.get("qk_norm"):
            hd = int(config["attention_head_dim"])
            attention += N * 2 * hd * (1 + s) + n_dual * 2 * hd

    # Standard FFN: 2*f*d^2 (fc1 d->fd, fc2 fd->d). Mochi's SwiGLU uses
    # inner = (4*d*2)//3 with a doubled fc1 (value+gate): 3*d*inner = 8*d^2
    # — numerically identical to the f=4 term, so no flag is needed.
    # SANA Mix-FFN (GLUMBConv): conv_inverted Conv1x1(d, 2fd) w+b +
    # conv_depth DW-Conv3x3(2fd) w+b + conv_point Conv1x1(fd, d) no-bias
    # = 3*f*d^2 + 22*f*d per block.
    if ffn_type == "glu_mbconv":
        ffn_visual = 3 * f * d * d + 22 * f * d
    else:
        ffn_visual = 2 * f * d * d
    mlp = N * ffn_visual
    mlp += s * (2 * f * N * d_c * d_c - cpo * 2 * f * d_c * d_c)
    mlp += temporal * N * ffn_visual
    if architecture_flags.get("ffn_bias") and ffn_type != "glu_mbconv":
        # FeedForward's biased up/down Linears: (f+1)*d per stream; the
        # context_pre_only block has no ff_context. Class-schema gated like
        # attention_bias.
        mlp += N * (f + 1) * d
        mlp += s * (N - cpo) * (f + 1) * d_c

    # Config-driven via num_single_layers (FluxTransformer2DModel: 38 after
    # the 19 dual blocks). Per FluxSingleTransformerBlock:
    #   attn:     to_q/k/v only, 3*d^2 — no to_out (output is fused below);
    #   proj_mlp: Linear(d, f*d) — the FFN's single up-projection;
    #   proj_out: Linear(d + f*d, d) with bias — fuses attention output and
    #             MLP activation in one matrix, grouped under final_layer;
    #   norm:     AdaLayerNormZeroSingle — Linear(t, 3d) with bias
    #             (shift/scale/gate for the single fused residual).
    n_single = int(config.get("num_single_layers") or 0)
    attention += n_single * 3 * d * d
    mlp += n_single * f * d * d
    single_proj_out = n_single * ((f + 1) * d * d + d)
    single_norm = n_single * (3 * t * d + 3 * d)

    modulation = 0.0
    freq = _TIMESTEP_FREQ_DIM
    # Shared timestep embedder (diffusers TimestepEmbedding: Linear(256, t)
    # + Linear(t, t), both with bias).
    timestep_embedder = (freq * t + t) + (t * t + t)
    if shift_only:
        # Per-block Linear(t, d) single shift + elementwise-affine norms + final continuous norm.
        modulation += N * (t * d + d + 6 * d)
        modulation += timestep_embedder
        modulation += 2 * t * d + 2 * d
    elif a == 1:
        # Per-block adaLN linear, visual stream: Linear(t, chunks*d) with
        # bias, n_ada modules per block (CogVideoX-2B: 2).
        modulation += n_ada * N * (chunks * t * d + chunks * d)
        # Dual-stream context modulation: Linear(t, chunks*d_c); the
        # context_pre_only last block keeps only pre_chunks of them
        # (AdaLayerNormContinuous / MochiLayerNormContinuous).
        modulation += s * (n_ada * N * (chunks * t * d_c + chunks * d_c)
                           - cpo * (chunks - pre_chunks) * (t * d_c + d_c))
        # SD3.5-Medium dual-attention blocks use SD35AdaLayerNormZeroX:
        # Linear(t, 9d) instead of Linear(t, 6d) -> +3*t*d + 3*d each.
        modulation += n_dual * (3 * t * d + 3 * d)
        modulation += timestep_embedder
        if config.get("num_embeds_ada_norm") is not None and norm_type == "ada_norm_zero":
            # Class-conditional DiT: LabelEmbedding table of
            # (num_classes + 1) rows (the +1 is the CFG dropout row,
            # class_dropout_prob=0.1 in CombinedTimestepLabelEmbeddings).
            # shared across blocks.
            modulation += (config["num_embeds_ada_norm"] + 1) * t
        if config.get("pooled_projection_dim") and pool_cond is None:
            # SD3-style pooled-text embedder (Linear(pooled, t) + Linear(t, t)).
            modulation += (config["pooled_projection_dim"] * t + t) + (t * t + t)
        if s == 1:
            # Final AdaLayerNormContinuous (norm_out.linear:
            # Linear(t, 2d) with bias).
            modulation += 2 * t * d + 2 * d
        if config.get("guidance_embeds"):
            modulation += timestep_embedder
    else:
        # ada_norm_single (PixArt / SANA / LTX / Latte): one shared
        # AdaLayerNormSingle (timestep embedder + Linear(t, 6d) with bias),
        # a 6*d scale_shift_table per block (both stacks for Latte), and a
        # final 2*d scale_shift_table.
        modulation += timestep_embedder
        modulation += 6 * t * d + 6 * d
        modulation += 6 * d * N * (1 + temporal)
        modulation += 2 * d
    # Single-stream stack norms (FLUX AdaLayerNormZeroSingle).
    modulation += single_norm

    # Attention-pooled text conditioning head (Mochi), grouped under modulation.
    if pool_cond == "mochi":
        # Mochi time_embed: MochiAttentionPool over T5 tokens at
        # te = text_embed_dim (to_kv te->2te, to_q te->te, to_out te->t)
        # plus caption_proj Linear(te, d_c) feeding the context stream.
        te = config["text_embed_dim"]
        modulation += (te * 2 * te + 2 * te) + (te * te + te) + (te * t + t)
        modulation += te * d_c + d_c                           # caption_proj

    skip_fusion = 0
    if skip_flag:
        n_skip = N // 2 - 1
        skip_fusion = n_skip * (2 * d * d + d + 4 * d)

    # LTX has no in-model patchify (patch_size=1): proj_in Linear(c_in, d)
    # — the same c_in*vol*d + d expression with vol=1. Wan uses a Conv3d of
    # volume p_t*p_h*p_w.
    patch_pos = 0
    if patch and c_in:
        patch_pos = c_in * patch_vol * d + d

    # proj_out: Linear(d, vol * c_out) with bias (all models). DiT
    # (ada_norm_zero) additionally has proj_out_1: Linear(d, 2d) — the final
    # shift/scale modulation of its norm_out.
    final = 0
    if patch and c_out:
        final = d * patch_vol * c_out + patch_vol * c_out
    if norm_type == "ada_norm_zero" and config.get("num_embeds_ada_norm") is not None:
        final += 2 * d * d + 2 * d
    # FLUX single-block fused proj_out names land in final_layer, so the
    # prediction follows the module structure.
    final += single_proj_out

    # SD3-style context_embedder and PixArt-style caption_projection.
    text_proj = 0
    if config.get("joint_attention_dim"):
        cpd = config.get("caption_projection_dim", d)
        text_proj += config["joint_attention_dim"] * cpd + cpd
    elif config.get("caption_channels") or config.get("text_dim"):
        tc = config.get("caption_channels") or config["text_dim"]
        text_proj += (tc * d + d) + (d * d + d)

    components = {
        "attention_qkvo": int(round(attention)),
        "mlp_ffn": int(round(mlp)),
        "modulation_adaln": int(round(modulation)),
        "patch_pos_embed": int(round(patch_pos)),
        "final_layer": int(round(final)),
        "text_projection": int(round(text_proj)),
        "skip_fusion": int(round(skip_fusion)),
    }
    components["total"] = sum(components.values())
    return components


def _get_num_layers(config: dict) -> int:
    for key in ("num_layers", "num_blocks", "depth", "num_hidden_layers"):
        if key in config:
            return config[key]
    raise KeyError(
        f"Cannot find layer count in config. Tried: num_layers, num_blocks, depth, "
        f"num_hidden_layers. Available keys: {list(config.keys())}"
    )


def _get_hidden_dim(config: dict) -> int:
    if "num_attention_heads" not in config:
        raise KeyError(
            f"'num_attention_heads' not found in config. Available keys: {list(config.keys())}"
        )
    if "attention_head_dim" not in config:
        raise KeyError(
            f"'attention_head_dim' not found in config. Available keys: {list(config.keys())}"
        )
    return config["num_attention_heads"] * config["attention_head_dim"]


def load_architecture_flags(model_name: str) -> dict:
    return get_architecture(model_name)


def verify_against_actual(model_name: str, predicted: int, actual: int) -> dict:
    abs_error = abs(predicted - actual)
    rel_error_pct = (abs_error / actual) * 100.0

    return {
        "model_name": model_name,
        "predicted": predicted,
        "actual": actual,
        "abs_error": abs_error,
        "rel_error_pct": rel_error_pct,
    }
