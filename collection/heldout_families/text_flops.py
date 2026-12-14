"""Config-derived text-encoder FLOP calculation helpers."""

def compute_text_encoder_stack_flops(encoders: list) -> int:
    """Compute text-encoder stack FLOPs from each encoder's config.

    Standard transformer forward at the encoder's declared sequence length,
    2*MAC convention, per layer:
        q/o projections:  4 * L * d * (n_heads * head_dim)
        k/v projections:  4 * L * d * (n_kv_heads * head_dim)   (GQA-aware)
        scores + values:  4 * L^2 * (n_heads * head_dim)
        FFN:              2 * ffn_mats * L * d * d_ff
            ffn_mats = 2 (plain MLP: CLIP, Bert, original T5) or
                       3 (gated: T5 v1.1 GeGLU, umT5, Gemma-2, Qwen SwiGLU)
    Embedding lookups and final norms/projections are lower-order and
    omitted (same convention as the denoiser rows). Decoder-only LMs used
    as prompt encoders (Gemma-2, Qwen2.5-VL) run one forward over the
    prompt and are counted with the same formula; the score term keeps the
    full-matmul convention.

    Args:
        encoders: list of dicts with num_layers, d_model, d_ff, num_heads,
            num_kv_heads, head_dim, ffn_mats, seq_len extracted from encoder configs.

    Returns:
        Summed FLOPs for one encode pass across all encoders in the stack.
    """
    total = 0
    for enc in encoders:
        L = int(enc["seq_len"])
        d = int(enc["d_model"])
        inner = int(enc["num_heads"]) * int(enc["head_dim"])
        inner_kv = int(enc["num_kv_heads"]) * int(enc["head_dim"])
        per_layer = (
            4 * L * d * inner          # q + o projections
            + 4 * L * d * inner_kv     # k + v projections
            + 4 * L * L * inner        # scores + values
            + 2 * int(enc["ffn_mats"]) * L * d * int(enc["d_ff"])
        )
        total += int(enc["num_layers"]) * per_layer
    return total

def extract_encoder_dims(cfg: dict) -> dict:
    """Extract standard transformer dims from an encoder config (handles
    T5/umT5, CLIP text, Bert, Gemma-2, Qwen2.5-VL nested text_config)."""
    if "text_config" in cfg:  # Qwen2.5-VL: LLM dims nested; vision tower unused
        cfg = {**cfg, **cfg["text_config"]}
    d = cfg.get("d_model") or cfg.get("hidden_size")
    layers = cfg.get("num_layers") or cfg.get("num_hidden_layers")
    d_ff = cfg.get("d_ff") or cfg.get("intermediate_size")
    heads = cfg.get("num_heads") or cfg.get("num_attention_heads")
    kv_heads = cfg.get("num_key_value_heads") or heads
    head_dim = cfg.get("d_kv") or cfg.get("head_dim") or (d // heads)
    # Gated FFNs use 3 matrices (gate+up+down): T5 v1.1 "gated-gelu",
    # Gemma-2 GeGLU, Qwen SwiGLU. Plain MLPs (CLIP quick_gelu, Bert gelu,
    # original T5 relu): 2. "silu" in an LLM config is SwiGLU (gated);
    # gemma/qwen model types are gated GeGLU/SwiGLU regardless of act name.
    act = str(cfg.get("feed_forward_proj") or cfg.get("hidden_act")
              or cfg.get("dense_act_fn") or "")
    mt = str(cfg.get("model_type") or "")
    gated = ("gated" in act) or (act in ("silu", "swiglu")
                                 or mt.startswith(("gemma", "qwen")))
    return {
        "model_type": cfg.get("model_type"),
        "num_layers": int(layers), "d_model": int(d), "d_ff": int(d_ff),
        "num_heads": int(heads), "num_kv_heads": int(kv_heads),
        "head_dim": int(head_dim), "ffn_mats": 3 if gated else 2,
        "activation": act,
    }
