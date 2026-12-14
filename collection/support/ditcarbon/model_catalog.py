from ditcarbon.architectures import HF_MODEL_MAP, get_architecture


MODEL_CONFIGS = {
    "DiT-XL/2": {
        "num_layers": 28,
        "num_attention_heads": 16,
        "attention_head_dim": 72,
    },
    "DiT-XL/2-512": {
        "num_layers": 28,
        "num_attention_heads": 16,
        "attention_head_dim": 72,
    },
    "PixArt-alpha": {
        "num_layers": 28,
        "num_attention_heads": 16,
        "attention_head_dim": 72,
    },
    "PixArt-Sigma": {
        "num_layers": 28,
        "num_attention_heads": 16,
        "attention_head_dim": 72,
    },
    "SD3-Medium": {
        "num_layers": 24,
        "num_attention_heads": 24,
        "attention_head_dim": 64,
    },
    "SD3.5-Medium": {
        "num_layers": 24,
        "num_attention_heads": 24,
        "attention_head_dim": 64,
    },
    "CogVideoX-2B": {
        "num_layers": 30,
        "num_attention_heads": 30,
        "attention_head_dim": 64,
    },
    "Wan2.1-1.3B": {
        "num_layers": 30,
        "num_attention_heads": 12,
        "attention_head_dim": 128,
    },
    "FLUX": {
        "num_layers": 19,
        "num_attention_heads": 24,
        "attention_head_dim": 128,
        "num_single_layers": 38,
    },
    "SANA-1.6B": {
        "num_layers": 20,
        "num_attention_heads": 70,
        "attention_head_dim": 32,
    },
    "Latte": {
        "num_layers": 28,
        "num_attention_heads": 16,
        "attention_head_dim": 72,
    },
    "LTX-Video": {
        "num_layers": 28,
        "num_attention_heads": 32,
        "attention_head_dim": 64,
    },
    "Mochi-1": {
        "num_layers": 48,
        "num_attention_heads": 24,
        "attention_head_dim": 128,
    },
}


def _resolve_model(model_name: str) -> tuple[dict, dict]:
    architecture = get_architecture(model_name)
    if model_name in MODEL_CONFIGS:
        return architecture, MODEL_CONFIGS[model_name].copy()
    if model_name in HF_MODEL_MAP:
        canonical = HF_MODEL_MAP[model_name]
        if canonical in MODEL_CONFIGS:
            return architecture, MODEL_CONFIGS[canonical].copy()
    raise KeyError(
        f"No transformer config for {model_name!r}. "
        f"Known models: {sorted(MODEL_CONFIGS)}"
    )
