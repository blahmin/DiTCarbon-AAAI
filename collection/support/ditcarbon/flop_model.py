import csv
import json
from functools import lru_cache
from pathlib import Path


RELEASE_ROOT = Path(__file__).resolve().parents[3]
STAGE_INPUT_PATH = RELEASE_ROOT / "data" / "exact_stage_inputs.csv"
OPERATOR_LEDGER_PATH = RELEASE_ROOT / "data" / "workload_operators.json"


@lru_cache(maxsize=1)
def _released_stage_rows() -> list[dict]:
    with STAGE_INPUT_PATH.open(newline="", encoding="utf-8-sig") as handle:
        stage_rows = {
            row["workload_id"]: row for row in csv.DictReader(handle)
        }
    with OPERATOR_LEDGER_PATH.open(encoding="utf-8") as handle:
        workloads = json.load(handle)
    return [
        {**row, "workload": workloads[workload_id]}
        for workload_id, row in stage_rows.items()
    ]


def _released_stage_value(
    model_name: str,
    generation_config: dict,
    field: str,
) -> int:
    aliases = {"FLUX": "FLUX.1-schnell"}
    model_name = aliases.get(model_name, model_name)
    candidates = [
        row
        for row in _released_stage_rows()
        if row["workload"]["model"] == model_name
    ]
    if "workload_id" in generation_config:
        candidates = [row for row in candidates
                      if row["workload_id"] == generation_config["workload_id"]
                      and int(row["batch_size"]) == generation_config["batch_size"]]
    if field == "exact_text_flops_per_sample":
        text_tokens = int(generation_config.get("text_token_length", 0))
        candidates = [
            row
            for row in candidates
            if int(row["workload"]["text_tokens"]) == text_tokens
        ]
        values = {
            int(row["exact_total_text_flops"]) // int(row["batch_size"])
            for row in candidates
        }
    else:
        candidates = [
            row
            for row in candidates
            if int(row["workload"]["height"])
            == int(generation_config["height"])
            and int(row["workload"]["width"])
            == int(generation_config["width"])
            and int(row["workload"]["frames"])
            == int(generation_config.get("frames", 1))
        ]
        values = {int(row[field]) for row in candidates}
    if len(values) != 1:
        raise KeyError(
            "released graph-derived stage input is unavailable or ambiguous "
            f"for {model_name!r}: {field}"
        )
    return values.pop()


def compute_token_length(height: int, width: int, frames: int, arch: dict) -> int:
    p = arch["patch_size"]
    if isinstance(p, (list, tuple)):
        p_t, p_h, p_w = int(p[0]), int(p[1]), int(p[2])
    else:
        p_t, p_h, p_w = 1, int(p), int(p)
    v_s = arch["vae_spatial_downsample"]
    v_t = arch.get("vae_temporal_downsample", 1)

    spatial_h = height // (v_s * p_h)
    spatial_w = width // (v_s * p_w)
    spatial_tokens = spatial_h * spatial_w

    if frames <= 1:
        return spatial_tokens

    if v_t == 1:
        temporal_factor = frames
    else:
        temporal_factor = 1 + (frames - 1) // v_t
    return (temporal_factor // p_t) * spatial_tokens


def compute_block_flops(d: int, l: int, m: int, f: int, s: int, c: int,
                        a: int = 1, j: int = 0, dual_attn: int = 0,
                        context_pre_only: int = 0,
                        exact_mmdit_graph: bool = True) -> int:
    flops = 0

    if s == 0:
        # Single-stream. With joint-attention (j=1), self-attention and the
        # FFN both operate over the concatenated (l + m) sequence — same
        # token count that MMDiT (s=1) sees, but achieved with one set of
        # shared QKV/MLP projections (so the parameter count stays in the
        # s=0 family).
        seq = (l + m) if j == 1 else l
        flops += 8 * seq * d * d + 4 * seq * seq * d
        flops += 4 * f * seq * d * d
        # adaLN-Zero (single): only when a=1 (per-block modulation)
        # When a=0 (ada_norm_single), modulation is shared across blocks
        # and per-block cost is negligible.
        if a == 1:
            flops += 12 * d * d
    else:
        # Dual-stream (MMDiT) self-attention: joint over (l+m) tokens
        lm = l + m
        flops += 8 * lm * d * d + 4 * lm * lm * d
        # Dual-stream MLP
        flops += 4 * f * lm * d * d
        # adaLN-Zero (dual): only when a=1. The context_pre_only last block
        # keeps the visual 6-chunk linear (12d^2) but its context norm is the
        # 2-chunk AdaLayerNormContinuous (4d^2): 16d^2 instead of 24d^2.
        if a == 1:
            flops += (16 if context_pre_only and exact_mmdit_graph else 24) * d * d
        if context_pre_only and exact_mmdit_graph:
            # The final block still projects context Q/K/V into the joint
            # attention, but has no context output projection (to_add_out,
            # 2*m*d^2) and no context FFN (4*f*m*d^2).
            flops -= 2 * m * d * d
            flops -= 4 * f * m * d * d

    if c == 1:
        # Explicit cross-attention sublayer (separate from self-attention).
        flops += 4 * l * d * d + 4 * m * d * d + 4 * l * m * d

    if dual_attn == 1:
        # SD3.5-Medium (MMDiT-X) dual attention: extra image-stream self-attention
        # over l tokens: QKV (6*l*d^2) + scores/values (4*l^2*d) + O-proj (2*l*d^2).
        flops += 8 * l * d * d + 4 * l * l * d
        # SD35AdaLayerNormZeroX widens the visual modulation Linear(d, 6d)
        # to Linear(d, 9d): +6*d^2 (GEMM MACs).
        if exact_mmdit_graph:
            flops += 6 * d * d

    return flops


def compute_text_encoder_stack_flops(encoders: list) -> int:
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


def compute_text_encoder_flops(
    arch_flags: dict,
    generation_config: dict,
    model_name: str | None = None,
) -> int:
    del arch_flags
    model_name = model_name or generation_config.get("model")
    if not model_name:
        raise ValueError(
            "model_name is required for graph-derived text-stage FLOPs"
        )
    return _released_stage_value(
        str(model_name),
        generation_config,
        "exact_text_flops_per_sample",
    )


def compute_vae_decoder_flops(
    generation_config: dict,
    model_name: str | None = None,
) -> int:
    model_name = model_name or generation_config.get("model")
    if not model_name:
        raise ValueError(
            "model_name is required for graph-derived VAE-stage FLOPs"
        )
    return _released_stage_value(
        str(model_name),
        generation_config,
        "exact_vae_decoder_flops_per_sample",
    )


def compute_denoiser_flops(config: dict, arch_flags: dict,
                           generation_config: dict) -> int:
    N = _get_num_layers(config)
    d = config["num_attention_heads"] * config["attention_head_dim"]
    f = arch_flags.get("f", config.get("mlp_ratio", 4))
    s = arch_flags["s"]
    c = arch_flags["c"]
    a = arch_flags.get("a", 1)
    j = arch_flags.get("joint_attn", 0)

    height = generation_config["height"]
    width = generation_config["width"]
    frames = generation_config.get("frames", 1)
    steps = generation_config["steps"]
    cfg_passes = generation_config.get("cfg_passes", 2)
    m = generation_config.get("text_token_length", 77)
    batch_size = generation_config.get("batch_size", 1)

    l = compute_token_length(height, width, frames, arch_flags)
    block_flops = compute_block_flops(d, l, m, f, s, c, a, j)

    # Asymmetric dual-stream MMDiT (e.g., Mochi-1, context width d_c != d);
    # reduces identically to symmetric dual-stream attention when d_c == d:
    #   projections: visual 8*l*d^2, context 8*m*d*d_c;
    #   joint attention over (l+m) at width d: 4*(l+m)^2*d;
    #   FFNs: visual 4*f*l*d^2, context 4*f*m*d_c^2;
    #   leading-order dual-stream adaLN: 24*d^2.
    d_ctx = arch_flags.get("context_dim")
    if s == 1 and d_ctx and int(d_ctx) != d:
        d_c = int(d_ctx)
        lm = l + m
        block = (
            8 * l * d * d + 8 * m * d * d_c
            + 4 * lm * lm * d
            + 4 * f * l * d * d + 4 * f * m * d_c * d_c
            + (24 * d * d if a == 1 else 0)
        )
        return batch_size * cfg_passes * steps * (N * block)

    # SANA structural rows: both are flag-gated and apply only to the
    # SANA family (attn_type/ffn_type absent everywhere else).
    #   Linear attention (SanaLinearAttnProcessor, ReLU kernel): there is no
    #   l^2 softmax score matrix. Projections stay 8*l*d^2; the per-head
    #   aggregation (k^T v outer product + q-side contraction, each
    #   2*l*hd^2 per head across d/hd heads) costs 4*l*d*hd, hd =
    #   attention_head_dim (32).
    #   Mix-FFN (GLUMBConv): conv_inverted 1x1 (d -> 2fd): 4*f*l*d^2;
    #   depthwise 3x3 over 2fd channels: 2*9*(2fd)*l = 36*f*l*d — scales
    #   with tokens and d, not d^2; conv_point 1x1 (fd -> d): 2*f*l*d^2.
    #   Total 6*f*l*d^2 + 36*f*l*d (vs 4*f*l*d^2 for a 2-matrix MLP).
    attn_type = arch_flags.get("attn_type")
    ffn_type = arch_flags.get("ffn_type")
    if attn_type == "linear" or ffn_type == "glu_mbconv":
        head_dim = int(config["attention_head_dim"])
        if attn_type == "linear":
            attn = 8 * l * d * d + 4 * l * d * head_dim
        else:
            attn = 8 * l * d * d + 4 * l * l * d
        if ffn_type == "glu_mbconv":
            ffn = 6 * f * l * d * d + 36 * f * l * d
        else:
            ffn = 4 * f * l * d * d
        cross = (4 * l * d * d + 4 * m * d * d + 4 * l * m * d) if c == 1 else 0
        adaln = 12 * d * d if a == 1 else 0
        block = attn + ffn + cross + adaln
        return batch_size * cfg_passes * steps * (N * block)

    # Latte factorized spatial/temporal stacks. The model runs N
    # spatial blocks (transformer_blocks) and N temporal blocks
    # (temporal_transformer_blocks). Projections and FFNs are token-wise
    # over all l = T*S tokens, with a factorized attention axis:
    #   spatial block:  scores over S tokens within each of T frames
    #                   -> 4*T*S^2*d = 4*l*S*d  (not 4*l^2*d);
    #                   + cross-attn to text with KV projected per frame
    #                   sequence: 4*l*d^2 + 4*T*m*d^2 + 4*l*m*d;
    #   temporal block: scores over T frames at each of S positions
    #                   -> 4*S*T^2*d = 4*l*T*d; self-attn + FFN only.
    # Shared modulation (a=0, ada_norm_single) has negligible per-block FLOPs.
    if arch_flags.get("factorized_temporal_blocks"):
        S = compute_token_length(height, width, 1, arch_flags)
        T = l // S
        spatial_block = (
            8 * l * d * d + 4 * l * S * d          # self-attn, per-frame scores
            + 4 * f * l * d * d                    # FFN
            + (4 * l * d * d + 4 * T * m * d * d + 4 * l * m * d if c == 1 else 0)
        )
        temporal_block = (
            8 * l * d * d + 4 * l * T * d          # self-attn, per-position scores
            + 4 * f * l * d * d                    # FFN
        )
        total_blocks = N * (spatial_block + temporal_block)
        return batch_size * cfg_passes * steps * total_blocks

    # Apply dual_attention_layers at declared block indices and context_pre_only
    # on the final block (index N-1).
    dual = arch_flags.get("dual_attention_layers", [])
    if isinstance(dual, (list, tuple)):
        dual_indices = {int(i) for i in dual}
    else:
        dual_indices = set(range(int(dual or 0)))
    # An explicit False restores the historical SD3.5 FLOP convention.
    exact_mmdit_graph = bool(arch_flags.get("exact_mmdit_graph", True))
    cpo = exact_mmdit_graph and bool(arch_flags.get("context_pre_only")) and s == 1
    if dual_indices or cpo:
        total_blocks = sum(
            compute_block_flops(
                d, l, m, f, s, c, a, j,
                dual_attn=int(i in dual_indices),
                context_pre_only=int(cpo and i == N - 1),
                exact_mmdit_graph=exact_mmdit_graph,
            )
            for i in range(N)
        )
    else:
        total_blocks = N * block_flops

    # FLUX-style single-stream fused stack, config-driven via
    # num_single_layers, the same field the parameter model uses. Per
    # FluxSingleTransformerBlock, over the full concatenated (l+m) sequence:
    #   attn to_q/k/v (no to_out): 6*(l+m)*d^2; scores+values: 4*(l+m)^2*d;
    #   proj_mlp Linear(d, 4d):    8*(l+m)*d^2;
    #   fused proj_out Linear(5d, d): 10*(l+m)*d^2;
    #   AdaLayerNormZeroSingle Linear(d, 3d): 6*d^2.
    # Total 24*(l+m)*d^2 + 4*(l+m)^2*d + 6*d^2.
    n_single = int(arch_flags.get("num_single_layers", config.get("num_single_layers")) or 0)
    if n_single:
        lm = l + m
        single_block = 24 * lm * d * d + 4 * lm * lm * d + 6 * d * d
        total_blocks += n_single * single_block

    return batch_size * cfg_passes * steps * total_blocks


def compute_total_flops(
    config: dict,
    arch_flags: dict,
    generation_config: dict,
    *,
    text_encoder_stack: list | None = None,
    prompt_encodes_per_generation: int = 1,
    vae_decode_flops: int | None = None,
) -> int:
    from_param_output = "_flags" in arch_flags
    if from_param_output:
        arch_flags = arch_flags["_flags"]

    if from_param_output and (text_encoder_stack is None or vae_decode_flops is None):
        raise ValueError(
            "config-derived total FLOPs require explicit text_encoder_stack and "
            "vae_decode_flops; use [] for a class-conditional/no-encoder stack"
        )

    # Campaign-supplied graph stages can be passed explicitly. Otherwise the
    # released graph-derived stage ledger is required.
    if text_encoder_stack is not None or vae_decode_flops is not None:
        return compute_flop_breakdown(
            config,
            arch_flags,
            generation_config,
            text_encoder_stack=text_encoder_stack,
            prompt_encodes_per_generation=prompt_encodes_per_generation,
            vae_decode_flops=vae_decode_flops,
        )["total"]

    batch_size = generation_config.get("batch_size", 1)
    f_text = compute_text_encoder_flops(arch_flags, generation_config)
    f_vae = compute_vae_decoder_flops(generation_config)
    denoiser = compute_denoiser_flops(config, arch_flags, generation_config)

    # The denoiser already includes the batch_size multiplier; F_text and
    # F_VAE are per-sample one-shots, so we multiply them by batch_size here.
    return batch_size * (f_text + f_vae) + denoiser


def compute_flop_breakdown(
    config: dict,
    arch_flags: dict,
    generation_config: dict,
    *,
    text_encoder_stack: list | None = None,
    prompt_encodes_per_generation: int = 1,
    vae_decode_flops: int | None = None,
) -> dict:
    if "_flags" in arch_flags:
        arch_flags = arch_flags["_flags"]

    batch_size = generation_config.get("batch_size", 1)
    if text_encoder_stack is None:
        f_text_per_sample = compute_text_encoder_flops(arch_flags, generation_config)
    else:
        f_text_per_sample = (
            int(prompt_encodes_per_generation)
            * compute_text_encoder_stack_flops(text_encoder_stack)
        )

    if vae_decode_flops is None:
        f_vae_per_sample = compute_vae_decoder_flops(generation_config)
    else:
        f_vae_per_sample = int(vae_decode_flops)

    denoiser = compute_denoiser_flops(config, arch_flags, generation_config)
    f_text = batch_size * f_text_per_sample
    f_vae = batch_size * f_vae_per_sample
    return {
        "text_encoder": f_text,
        "denoiser": denoiser,
        "vae_decode": f_vae,
        "total": f_text + denoiser + f_vae,
    }


def _get_num_layers(config: dict) -> int:
    for key in ("num_layers", "num_blocks", "depth", "num_hidden_layers"):
        if key in config:
            return config[key]
    raise KeyError(
        f"Cannot find layer count in config. "
        f"Available keys: {list(config.keys())}"
    )
