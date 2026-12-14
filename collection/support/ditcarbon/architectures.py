# T5-XXL encoder parameter count.
_T5_XXL_PARAMS = 4_700_000_000

# umT5-XXL encoder parameter count (~5.7B from bf16 encoder checkpoint; Wan2.1 model card).
_UMT5_XXL_PARAMS = 5_700_000_000

ARCHITECTURE_TABLE = {
    "DiT-XL/2": {
        "s": 0,
        "c": 0,
        "a": 1,
        "f": 4,
        "patch_size": 2,
        "vae_spatial_downsample": 8,
        "vae_temporal_downsample": 1,
        "text_encoder_params": 0,           # class-conditional, no text encoder
    },
    # DiT-XL/2-512 shares the DiT-XL/2 transformer architecture (trained at 512x512).
    "DiT-XL/2-512": {
        "s": 0,
        "c": 0,
        "a": 1,
        "f": 4,
        "patch_size": 2,
        "vae_spatial_downsample": 8,
        "vae_temporal_downsample": 1,
        "text_encoder_params": 0,
    },
    "PixArt-alpha": {
        "s": 0,
        "c": 1,
        "a": 0,
        "f": 4,
        "patch_size": 2,
        "vae_spatial_downsample": 8,
        "vae_temporal_downsample": 1,
        "text_encoder_params": _T5_XXL_PARAMS,
    },
    # PixArt-Sigma shares PixArt-alpha's transformer layout (N=28, d=1152,
    # single-stream cross-attention, ada_norm_single) with 300 T5 tokens.
    "PixArt-Sigma": {
        "s": 0,
        "c": 1,
        "a": 0,
        "f": 4,
        "patch_size": 2,
        "vae_spatial_downsample": 8,
        "vae_temporal_downsample": 1,
        "text_encoder_params": _T5_XXL_PARAMS,
    },
    "SD3-Medium": {
        "s": 1,
        "c": 0,
        "a": 1,
        "f": 4,
        # Biased attention and FFN projections match diffusers SD3Transformer2DModel.
        "attention_bias": True,
        "ffn_bias": True,
        # diffusers SD3Transformer2DModel builds its last JointTransformerBlock
        # with context_pre_only=True (transformer_sd3.py: `context_pre_only=
        # i == num_layers - 1`): that block has no ff_context, no to_add_out,
        # and a 2d-wide AdaLayerNormContinuous context norm instead of the 6d
        # adaLN-Zero linear, read by predict_params_breakdown.
        "context_pre_only": 1,
        "patch_size": 2,
        "vae_spatial_downsample": 8,
        "vae_temporal_downsample": 1,
        "text_encoder_params": _T5_XXL_PARAMS,
    },
    # SD3.5-Medium (SD3Transformer2DModel): dual-stream MMDiT (s=1) with
    # dual_attention_layers [0..12] (MMDiT-X), adding image-stream self-attention
    # on 13 of 24 blocks.
    "SD3.5-Medium": {
        "s": 1,
        "c": 0,
        "a": 1,
        "f": 4,
        "dual_attention_layers": list(range(13)),   # blocks 0-12 (MMDiT-X dual attention)
        "qk_norm": "rms_norm",                      # from SD3.5-Medium config
        "attention_bias": True,                     # SD3Transformer2DModel class structure
        "ffn_bias": True,
        "context_pre_only": 1,                      # last block, same as SD3-Medium
        "patch_size": 2,
        "vae_spatial_downsample": 8,
        "vae_temporal_downsample": 1,
        "text_encoder_params": _T5_XXL_PARAMS,
    },
    # CogVideoX-2B uses joint attention: text + spatial tokens are
    # concatenated and run through a shared set of QKV/output/MLP
    # projections. There is no separate cross-attention sublayer (so c=0)
    # and no parameter duplication for two streams (so s=0). The joint_attn
    # flag tells the FLOP model to use (l + m) for self-attention and MLP
    # sequence length, which is the only way the joint-attention compute
    # cost is captured under s=0.
    "CogVideoX-2B": {
        "s": 0,
        "c": 0,
        "a": 1,
        "f": 4,
        "joint_attn": 1,
        # CogVideoXBlock uses Attention(qk_norm="layer_norm") —
        # one fused LayerNorm kernel per q/k call (runtime multiset only).
        "qk_norm": "layer_norm",
        # CogVideoX-2B's adaLN-Zero is fed by a 512-dim time embedding (vs
        # the 1920-dim hidden state) and runs twice per block — once before
        # the joint attention and once before the FFN. The parameter formula
        # uses these two fields to scale the adaLN coefficient correctly.
        "time_embed_dim": 512,
        "n_adaln_per_block": 2,
        "patch_size": 2,
        "vae_spatial_downsample": 8,
        "vae_temporal_downsample": 4,
        "text_encoder_params": _T5_XXL_PARAMS,
    },
    # FLUX: 19 dual-stream MMDiT blocks + 38 single-stream fused blocks.
    # The single stack (attn qkv + proj_mlp + fused proj_out + 3-chunk
    # AdaLayerNormZeroSingle) is config-driven in predict_params_breakdown
    # via num_single_layers; no flag is needed here. FLUX has no
    # context_pre_only block (context flows through all dual blocks), and
    # its transformer config declares patch_size=1 (packed latents), which
    # overrides the pipeline-level patch_size below in the breakdown model.
    "FLUX": {
        "s": 1,
        "c": 0,
        "a": 1,
        "f": 4,
        # FluxAttention applies QK RMSNorm in both dual and single stacks (runtime model).
        "qk_norm": "rms_norm",
        "patch_size": 2,
        "vae_spatial_downsample": 8,
        "vae_temporal_downsample": 1,
        "text_encoder_params": _T5_XXL_PARAMS,
    },
    # Wan2.1-1.3B (WanTransformer3DModel + AutoencoderKLWan): single-stream (s=0)
    # video DiT with cross-attention (c=1) to umT5-XXL and shared adaLN-single
    # modulation (a=0) plus per-block scale_shift_table. Patch size [1,2,2];
    # AutoencoderKLWan uses 8x spatial and 4x temporal downsampling.
    "Wan2.1-1.3B": {
        "s": 0,
        "c": 1,
        "a": 0,
        "f": 8960 / 1536,                 # ffn_dim / dim = 5.833 (Wan2.1 FFN width)
        "qk_norm": "rms_norm_across_heads",  # from Wan2.1 config
        "joint_attn": 0,
        "patch_size": 2,                  # transformer patch_size [1,2,2] -> spatial 2
        "vae_spatial_downsample": 8,      # AutoencoderKLWan dim_mult [1,2,4,4]
        "vae_temporal_downsample": 4,     # AutoencoderKLWan temporal_downsample [F,T,T]
        "text_encoder_params": _UMT5_XXL_PARAMS,
    },
    # SANA-1.6B (SanaTransformer2DModel): single-stream cross-attention (c=1 to
    # Gemma-2-2b), ada_norm_single (a=0), ReLU linear attention, GLUMBConv Mix-FFN
    # (f=2.5), and DC-AE F32 VAE (32x spatial, patch 1). Text-encoder parameter
    # count is used by the runtime stage and VRAM estimate (FLOPs use
    # data/exact_stage_inputs.csv).
    "SANA-1.6B": {
        "s": 0,
        "c": 1,
        "a": 0,
        "f": 2.5,                          # mlp_ratio (GLUMBConv expand)
        "attn_type": "linear",             # SanaLinearAttnProcessor
        "ffn_type": "glu_mbconv",          # Mix-FFN
        "patch_size": 1,
        "vae_spatial_downsample": 32,      # AutoencoderDC, 6 conv stages
        "vae_temporal_downsample": 1,
        "text_encoder_params": 2_610_000_000,   # Gemma-2-2b (model card)
    },
    # Latte (LatteTransformer3DModel, maxin-cn/Latte-1): factorized video DiT —
    # N spatial blocks plus N temporal blocks; cross-attention to T5-XXL
    # in the spatial blocks only; ada_norm_single (a=0). 2D per-frame VAE:
    # 8x spatial, no temporal compression (v_t=1 -> T_latent = frames).
    "Latte": {
        "s": 0,
        "c": 1,
        "a": 0,
        "f": 4,
        "factorized_temporal_blocks": 1,   # factorized composition
        "patch_size": 2,
        "vae_spatial_downsample": 8,
        "vae_temporal_downsample": 1,      # 2D per-frame VAE (no anchor frame)
        "text_encoder_params": _T5_XXL_PARAMS,
    },
    # LTX-Video (LTXVideoTransformer3DModel): single-stream cross-attention video
    # DiT (a=0 ada_norm_single). VAE: 32x spatial, 8x temporal; patch 1.
    "LTX-Video": {
        "s": 0,
        "c": 1,
        "a": 0,
        "f": 4,
        "qk_norm": "rms_norm_across_heads",  # from LTX-Video config
        "patch_size": 1,
        "vae_spatial_downsample": 32,      # AutoencoderKLLTXVideo (patch 4 x 2^3)
        "vae_temporal_downsample": 8,
        "text_encoder_params": _T5_XXL_PARAMS,
    },
    # Mochi-1 (MochiTransformer3DModel, genmo/mochi-1-preview): AsymmDiT —
    # dual-stream MMDiT with the context stream at d_c = context_dim (1536)
    # instead of d (3072); joint attention at inner dim d over (l+m)
    # This reduces exactly to symmetric s=1 when d_c = d.
    # adaln_chunks / attn_pool_cond / context_pre_only are param-breakdown
    # flags, inert in the runtime/FLOP paths. VAE: 8x spatial, 6x temporal.
    "Mochi-1": {
        "s": 1,
        "c": 0,
        "a": 1,
        "f": 4,
        "qk_norm": "rms_norm",             # MochiAttention norm_q/norm_k (source structure)
        "context_dim": 1536,               # AsymmDiT context stream width
        "context_pre_only": 1,
        "adaln_chunks": 4,
        "attn_pool_cond": "mochi",
        "patch_size": 2,
        "vae_spatial_downsample": 8,
        "vae_temporal_downsample": 6,      # AutoencoderKLMochi temporal_expansions [1,2,3]
        "text_encoder_params": _T5_XXL_PARAMS,
    },
}

# Mapping from HuggingFace model IDs to architecture names
HF_MODEL_MAP = {
    "facebook/DiT-XL-2-512": "DiT-XL/2-512",
    "PixArt-alpha/PixArt-XL-2-512x512": "PixArt-alpha",
    "PixArt-alpha/PixArt-Sigma-XL-2-512-MS": "PixArt-Sigma",
    "PixArt-alpha/PixArt-Sigma-XL-2-1024-MS": "PixArt-Sigma",
    "stabilityai/stable-diffusion-3-medium-diffusers": "SD3-Medium",
    "stabilityai/stable-diffusion-3.5-medium": "SD3.5-Medium",
    "THUDM/CogVideoX-2b": "CogVideoX-2B",
    "black-forest-labs/FLUX.1-schnell": "FLUX",
    "Wan-AI/Wan2.1-T2V-1.3B-Diffusers": "Wan2.1-1.3B",
    "Wan-AI/Wan2.1-T2V-1.3B": "Wan2.1-1.3B",
    "Efficient-Large-Model/Sana_1600M_1024px_diffusers": "SANA-1.6B",
    "maxin-cn/Latte-1": "Latte",
    "Lightricks/LTX-Video": "LTX-Video",
    "genmo/mochi-1-preview": "Mochi-1",
}


def get_architecture(model_name: str) -> dict:
    if model_name in ARCHITECTURE_TABLE:
        return ARCHITECTURE_TABLE[model_name].copy()

    if model_name in HF_MODEL_MAP:
        arch_name = HF_MODEL_MAP[model_name]
        return ARCHITECTURE_TABLE[arch_name].copy()

    known = sorted(set(list(ARCHITECTURE_TABLE.keys()) + list(HF_MODEL_MAP.keys())))
    raise KeyError(
        f"Unknown architecture: '{model_name}'. "
        f"Known models: {known}"
    )
