from __future__ import annotations

import math

from ditcarbon.architectures import get_architecture
from ditcarbon.flop_model import (
    compute_token_length,
    compute_text_encoder_flops,
    compute_vae_decoder_flops,
)
from ditcarbon.param_model import predict_params
from ditcarbon.model_catalog import MODEL_CONFIGS
from ditcarbon.hardware_config import HARDWARE_SPECS

# Stage-specific roofline efficiency (eps, beta_frac) and board-power fraction
# (alpha = P / TDP) bands. The denoiser uses operator-level roofline ranges;
# one-shot text encoding and VAE decoding use wider stage-level bands.
STAGE_BANDS = {
    "denoiser":     {"eps": (0.45, 0.75), "beta_frac": (0.65, 0.85), "alpha": (0.50, 1.00)},
    "text_encoder": {"eps": (0.35, 0.80), "beta_frac": (0.55, 0.90), "alpha": (0.25, 0.85)},
    "vae":          {"eps": (0.25, 0.80), "beta_frac": (0.55, 0.90), "alpha": (0.30, 0.90)},
}
# Convenience aliases for denoiser roofline and power bands.
EPS_BAND_AMPERE = STAGE_BANDS["denoiser"]["eps"]
BETA_FRAC_BAND = STAGE_BANDS["denoiser"]["beta_frac"]
ALPHA_POWER_BAND = STAGE_BANDS["denoiser"]["alpha"]

# Rated boost clock policy for A10G (1710 MHz corresponds to 70 TFLOP/s dense peak).
CLOCK_POLICY = {
    "headline": "locked_boost",
    "locked_graphics_mhz": 1710,
    "locked_memory_mhz": 6251,
    "theta_peak_flops_at_1710": 70e12,
    "stamp_per_row": ["locked_graphics_mhz", "gpu_temp_c", "sm_clock_mhz",
                      "mem_clock_mhz", "power_w"],
}

# Per-kernel launch and dispatch overhead by execution mode (eager: 5-30 us;
# compiled/CUDA graphs: 1-8 us).
T0_BAND_BY_EXEC_MODE = {
    "eager": (5e-6, 30e-6),
    "compile": (1e-6, 8e-6),
}
DEFAULT_EXEC_MODE = "eager"

# Default to fused SDPA (attention score matrix is not materialized in HBM).
DEFAULT_FUSED_ATTENTION = True

# Count declared dual-attention layers in the runtime operator multiset.
DUAL_ATTENTION_RUNTIME = True

# Model dual-stream MMDiT as the separate modules executed by diffusers.
SPLIT_STREAM_RUNTIME = True

# Inference peak-VRAM estimation constants.
VAE_FULL_PARAMS = 84_000_000           # full SD-style VAE (decoder+encoder) ~83-84M
_ACT_WORKINGSET_K = (8.0, 24.0)        # denoiser activation working set = K * B*seq*d*bytes
_WORKSPACE_OVERHEAD_BYTES = (0.8e9, 2.0e9)  # CUDA ctx + cuBLAS/cuDNN workspace + frag
# VAE decode can dominate peak VRAM for multi-frame video because the decoder
# materializes full-resolution feature maps: peak ~ K_dec * B * C_dec * frames * H * W * bytes.
# Diffusers enables VAE tiling by default for video models, capping the working set to one tile.
# peak_vram = weights + max(denoiser_act, vae_decode) + overhead.
_VAE_DECODE_CHANNELS = 128             # representative widest decoder feature-map channels
_VAE_DECODE_K = (3.0, 6.0)            # live feature maps at the widest decoder stage (lo,hi)
_VAE_TILE_PIXELS = 256 * 256          # spatial tile working set when tiling enabled
_VAE_TILE_FRAMES = 8                  # temporal tile chunk when tiling enabled
_GIB = 1024 ** 3

_DTYPE_BYTES = {"bf16": 2, "fp16": 2, "fp32": 4}
_DTYPE_PEAK_KEY = {"bf16": "peak_flops_bf16", "fp16": "peak_flops_fp16",
                   "fp32": "peak_flops_fp32"}


def _gemm(name, M, K, Nn, b, launches=1):
    op = dict(name=name, F=2 * M * K * Nn, Q=b * (M * K + K * Nn + M * Nn), M=M, N=Nn)
    if launches != 1:
        op["launches"] = launches
    return op


def _mem(name, elems, b, launches=1):
    op = dict(name=name, F=0, Q=b * elems)
    if launches != 1:
        op["launches"] = launches
    return op


def _mem_bytes(name, nbytes, launches=1):
    op = dict(name=name, F=0, Q=int(nbytes))
    if launches != 1:
        op["launches"] = launches
    return op


def _gemm_bias(name, M, K, Nn, b, launches=1):
    op = dict(name=name, F=2 * M * K * Nn, Q=b * (Nn + M * K + K * Nn + M * Nn), M=M, N=Nn)
    if launches != 1:
        op["launches"] = launches
    return op


def _gemm_group(name, M, K, Nn, count, b):
    op = dict(name=name, F=2 * M * K * Nn * count,
              Q=b * count * (Nn + M * K + K * Nn + M * Nn), M=M, N=Nn)
    if count != 1:
        op["launches"] = count
    return op


def _attention_ops(name, nq, nkv, d, h, B, b, fused):
    F_core = 4 * B * nq * nkv * d  # QK^T (2) + softmax(.)V (2)
    if fused:
        Q = b * (B * nq * d + 2 * B * nkv * d + B * nq * d)  # read Q,K,V; write O
        return [dict(name=f"{name}_fused", F=F_core, Q=Q)]
    return [
        dict(name=f"{name}_scores", F=2 * B * nq * nkv * d,
             Q=b * (B * nq * d + B * nkv * d + B * h * nq * nkv)),   # read Q,K; write S
        dict(name=f"{name}_softmax", F=0, Q=b * (2 * B * h * nq * nkv)),  # read+write S
        dict(name=f"{name}_av", F=2 * B * nq * nkv * d,
             Q=b * (B * h * nq * nkv + B * nkv * d + B * nq * d)),   # read S,V; write O
    ]


def _qk_norm_ops(name, Tq, Tk, d, hd, B, b, kind="rms_norm"):
    kind = str(kind)
    norm_dim = d if "across_heads" in kind else hd

    def one(tag, T):
        n = B * T * d
        v = B * T * (d // norm_dim)
        if "layer_norm" in kind:
            return _mem_bytes(f"{tag}_norm", b * (2 * n + 2 * norm_dim) + 8 * v, launches=1)
        if b == 4:
            return _mem_bytes(f"{tag}_norm", 24 * n + 24 * v + 4 * norm_dim, launches=6)
        return _mem_bytes(f"{tag}_norm", 34 * n + 24 * v + 2 * norm_dim, launches=8)

    return [one(f"{name}_q", Tq), one(f"{name}_k", Tk)]


def _layer_norm_op(name, T, d, B, b):
    return _mem_bytes(f"{name}_ln", b * 2 * B * T * d + 8 * B * T, launches=1)


def _mod_apply_ops(name, T, d, B, b):
    return [_mem_bytes(f"{name}_mod",
                       b * (2 * B * d + (2 * B * T * d + B * d) * 2), launches=3)]


def _adaln_emb_ops(name, chunks, d_out, B, b, t):
    return [_mem(f"{name}_silu", 2 * B * t, b),
            _gemm_bias(f"{name}_linear", B, t, chunks * d_out, b)]


def _gate_residual_ops(name, T, d, B, b):
    return [_mem_bytes(f"{name}_gate_resid",
                       b * (5 * B * T * d + B * d), launches=2)]


def _out_projection_ops(name, T, d_in, d_out, B, b):
    if B == 1:
        return [_gemm_bias(name, B * T, d_in, d_out, b)]
    return [
        _gemm(f"{name}_mm", B * T, d_in, d_out, b),
        _mem_bytes(f"{name}_contig_bias",
                   b * (2 * B * T * d_in + 2 * B * T * d_out + d_out), launches=2),
    ]


def _dual_stream_block_ops(B, l, m, d, d_c, f, h, hd, b, fused, *, t=None,
                           qk_norm=False, dual=False, context_pre_only=False,
                           adaln_chunks=6):
    t = d if t is None else t
    fd = int(round(f * d))
    fdc = int(round(f * d_c))
    pre_chunks = 2 if adaln_chunks == 6 else 1
    ops = []
    # image-stream adaLN: SD35AdaLayerNormZeroX emits 9 chunks on dual blocks
    ops += _adaln_emb_ops("adaln_img", adaln_chunks + (3 if dual else 0), d, B, b, t)
    ops.append(_layer_norm_op("img_msa", l, d, B, b))
    ops += _mod_apply_ops("img_msa", l, d, B, b)
    if dual:
        # second scale/shift application of the same LayerNorm output (attn2 input)
        ops += _mod_apply_ops("img_msa2", l, d, B, b)
    # context-stream adaLN (2-chunk AdaLayerNormContinuous on the last block)
    ops += _adaln_emb_ops("adaln_ctx", pre_chunks if context_pre_only else adaln_chunks,
                          d_c, B, b, t)
    ops.append(_layer_norm_op("ctx_msa", m, d_c, B, b))
    ops += _mod_apply_ops("ctx_msa", m, d_c, B, b)
    # joint attention: per-stream q/k/v (3 separate nn.Linear kernels each)
    ops.append(_gemm_group("qkv_img", B * l, d, d, 3, b))
    if qk_norm:
        ops += _qk_norm_ops("img", l, l, d, hd, B, b, kind=qk_norm)
    ops.append(_gemm_group("qkv_ctx", B * m, d_c, d, 3, b))
    if qk_norm:
        ops += _qk_norm_ops("ctx", m, m, d, hd, B, b, kind=qk_norm)
    ops.append(_mem("joint_cat_qkv", 3 * 2 * B * (l + m) * d, b, launches=3))
    ops += _attention_ops("attn", l + m, l + m, d, h, B, b, fused)
    if not context_pre_only:
        ops += _out_projection_ops("o_ctx", m, d, d_c, B, b)
    ops += _out_projection_ops("o_img", l, d, d, B, b)
    ops += _gate_residual_ops("img_attn", l, d, B, b)
    if dual:  # MMDiT-X attn2: extra image-stream self-attention
        ops.append(_gemm_group("dual_qkv", B * l, d, d, 3, b))
        if qk_norm:
            ops += _qk_norm_ops("dual", l, l, d, hd, B, b, kind=qk_norm)
        ops += _attention_ops("dual_attn", l, l, d, h, B, b, fused)
        # attn2's input/output stay contiguous -> single addmm at any batch
        ops.append(_gemm_bias("dual_o", B * l, d, d, b))
        ops += _gate_residual_ops("img_dual", l, d, B, b)
    # image FFN
    ops.append(_layer_norm_op("img_ffn", l, d, B, b))
    ops += _mod_apply_ops("img_ffn", l, d, B, b)
    ops.append(_gemm_bias("mlp_up_img", B * l, d, fd, b))
    ops.append(_mem("gelu_img", 2 * B * l * fd, b))
    ops.append(_gemm_bias("mlp_down_img", B * l, fd, d, b))
    ops += _gate_residual_ops("img_ffn", l, d, B, b)
    # context attn gate/resid + FFN (absent on the context_pre_only block)
    if not context_pre_only:
        ops += _gate_residual_ops("ctx_attn", m, d_c, B, b)
        ops.append(_layer_norm_op("ctx_ffn", m, d_c, B, b))
        ops += _mod_apply_ops("ctx_ffn", m, d_c, B, b)
        ops.append(_gemm_bias("mlp_up_ctx", B * m, d_c, fdc, b))
        ops.append(_mem("gelu_ctx", 2 * B * m * fdc, b))
        ops.append(_gemm_bias("mlp_down_ctx", B * m, fdc, d_c, b))
        ops += _gate_residual_ops("ctx_ffn", m, d_c, B, b)
    return ops


def block_operators(model_name, B, l, m, b, fused=DEFAULT_FUSED_ATTENTION, dual=False,
                    variant=None, latte_axes=None, *, config=None, arch_flags=None,
                    context_pre_only=False):
    # Use explicit config/arch_flags when provided; otherwise resolve from model_name.
    if arch_flags is None:
        flags = get_architecture(model_name)
    else:
        flags = arch_flags
    if config is None:
        dims = MODEL_CONFIGS[_canonical(model_name)]
    else:
        dims = config
    h = dims["num_attention_heads"]
    d = h * dims["attention_head_dim"]
    f = flags.get("f", 4)
    j = flags.get("joint_attn", 0)
    s = flags["s"]
    c = flags["c"]
    a = flags.get("a", 1)
    seq = (l + m) if (j == 1 or s == 1) else l

    if variant == "flux_single":  # config-driven via num_single_layers
        lm = l + m
        ops = [dict(name="adaln_single", F=6 * B * d * d,          # Linear(d, 3d)
                    Q=b * (B * d + 3 * d * d + 3 * B * d)),
               _mem("ln", 2 * B * lm * d, b),
               _gemm("single_qkv", B * lm, d, 3 * d, b,
                     launches=3 if SPLIT_STREAM_RUNTIME else 1)]   # no to_out (fused)
        if SPLIT_STREAM_RUNTIME and flags.get("qk_norm"):
            # FluxAttention also applies QK RMSNorm in single-stream blocks.
            ops += _qk_norm_ops("single", lm, lm, d, dims["attention_head_dim"],
                                B, b, kind=flags.get("qk_norm"))
        ops += _attention_ops("attn", lm, lm, d, h, B, b, fused)
        ops += [_gemm("proj_mlp", B * lm, d, 4 * d, b),            # mlp_ratio fixed 4.0
                _mem("gelu", 2 * B * lm * 4 * d, b),
                _gemm("proj_out_fused", B * lm, 5 * d, d, b),      # Linear(5d, d) on [attn|mlp]
                _mem("resid", 3 * B * lm * d, b)]
        return ops

    if variant in ("latte_spatial", "latte_temporal"):
        S_sp, T = latte_axes
        ops = [_mem("ln1", 2 * B * l * d, b),
               _gemm("qkv", B * l, d, 3 * d, b)]
        if variant == "latte_spatial":
            # scores over S tokens within each of T frames: batch B*T of S-seqs
            ops += _attention_ops("attn_spatial", S_sp, S_sp, d, h, B * T, b, fused)
        else:
            # scores over T frames at each of S positions: batch B*S of T-seqs
            ops += _attention_ops("attn_temporal", T, T, d, h, B * S_sp, b, fused)
        ops += [_gemm("o_proj", B * l, d, d, b),
                _mem("resid1", 3 * B * l * d, b),
                _mem("ln2", 2 * B * l * d, b),
                _gemm("mlp_up", B * l, d, f * d, b),
                _mem("gelu", 2 * B * l * f * d, b),
                _gemm("mlp_down", B * l, f * d, d, b),
                _mem("resid2", 3 * B * l * d, b)]
        if variant == "latte_spatial" and c == 1:
            # cross-attn lives in the spatial blocks; KV projected per frame
            # sequence (T sequences of m text tokens -> 4*T*m*d^2)
            ops += [_mem("x_ln", 2 * B * l * d, b),
                    _gemm("x_q", B * l, d, d, b),
                    _gemm("x_kv", B * T * m, d, 2 * d, b)]
            ops += _attention_ops("x_attn", S_sp, m, d, h, B * T, b, fused)
            ops += [_gemm("x_o", B * l, d, d, b),
                    _mem("x_resid", 3 * B * l * d, b)]
        return ops

    # Dual-stream MMDiT executed-graph operator multiset (separate image/context
    # projections, QK-norm, joint concatenation, gated residuals, dual attention,
    # and context_pre_only last-block reduction).
    if SPLIT_STREAM_RUNTIME and s == 1 and a == 1 and m > 0:
        return _dual_stream_block_ops(
            B, l, m, d, int(flags.get("context_dim") or d), f, h,
            dims["attention_head_dim"], b, fused,
            t=flags.get("time_embed_dim") or d,
            qk_norm=flags.get("qk_norm") or False,
            dual=dual, context_pre_only=context_pre_only,
            adaln_chunks=int(flags.get("adaln_chunks", 6)))

    # Mochi AsymmDiT uses a dual stream with context width d_c.
    d_ctx = flags.get("context_dim")
    if s == 1 and d_ctx and int(d_ctx) != d:
        d_c = int(d_ctx)
        lm = l + m
        ops = []
        if a == 1:
            # Leading-order dual-stream adaLN cost (24*d^2).
            ops.append(dict(name="adaln", F=24 * B * d * d,
                            Q=b * (B * d + 6 * d * d + 6 * B * d)))
        ops.append(_mem("ln1", 2 * B * (l * d + m * d_c), b))
        ops.append(_gemm("qkv", B * l, d, 3 * d, b))               # visual QKV
        ops.append(_gemm("ctx_qkv", B * m, d_c, 3 * d, b))         # add_q/k/v: Linear(d_c, d)
        ops += _attention_ops("attn", lm, lm, d, h, B, b, fused)   # joint, inner dim d
        ops.append(_gemm("o_proj", B * l, d, d, b))                # visual out
        ops.append(_gemm("ctx_o", B * m, d, d_c, b))               # to_add_out: Linear(d, d_c)
        ops.append(_mem("resid1", 3 * B * (l * d + m * d_c), b))
        ops.append(_mem("ln2", 2 * B * (l * d + m * d_c), b))
        ops.append(_gemm("mlp_up", B * l, d, f * d, b))            # visual FFN
        ops.append(_mem("gelu", 2 * B * l * f * d, b))
        ops.append(_gemm("mlp_down", B * l, f * d, d, b))
        ops.append(_gemm("ctx_mlp_up", B * m, d_c, f * d_c, b))    # context FFN at d_c
        ops.append(_mem("ctx_gelu", 2 * B * m * f * d_c, b))
        ops.append(_gemm("ctx_mlp_down", B * m, f * d_c, d_c, b))
        ops.append(_mem("resid2", 3 * B * (l * d + m * d_c), b))
        return ops

    ops = []
    if a == 1:
        ada_F = (24 if s == 1 else 12) * B * d * d
        ops.append(dict(name="adaln", F=ada_F, Q=b * (B * d + 6 * d * d + 6 * B * d)))
    ops.append(_mem("ln1", 2 * B * seq * d, b))
    ops.append(_gemm("qkv", B * seq, d, 3 * d, b))
    # Self-attention QK normalization (Wan, LTX-Video, CogVideoX).
    if SPLIT_STREAM_RUNTIME and flags.get("qk_norm") and flags.get("attn_type") != "linear":
        ops += _qk_norm_ops("self", seq, seq, d, dims["attention_head_dim"],
                            B, b, kind=flags.get("qk_norm"))
    if flags.get("attn_type") == "linear":
        # ReLU linear attention (SanaLinearAttnProcessor).
        # No l^2 score matrix exists; per-head aggregation (k^T v outer product
        # + q-side contraction) = 4*seq*d*head_dim. Bytes = token I/O only
        # (q,k,v reads + o write) — the per-head d x head_dim state is
        # lower-order and never hits HBM at the l^2 scale.
        hd = dims["attention_head_dim"]
        ops.append(dict(name="attn_linear", F=4 * B * seq * d * hd,
                        Q=b * (4 * B * seq * d)))
    else:
        ops += _attention_ops("attn", seq, seq, d, h, B, b, fused)
    ops.append(_gemm("o_proj", B * seq, d, d, b))
    ops.append(_mem("resid1", 3 * B * seq * d, b))
    ops.append(_mem("ln2", 2 * B * seq * d, b))
    if flags.get("ffn_type") == "glu_mbconv":
        # SANA Mix-FFN (GLUMBConv). conv_inverted 1x1
        # (d -> 2fd) 4f*seq*d^2; depthwise 3x3 over 2fd channels 36*f*seq*d
        # (token-linear, not d^2); GLU gate (2fd -> fd, bandwidth-only);
        # conv_point 1x1 (fd -> d) 2f*seq*d^2. Total 6f*seq*d^2 + 36f*seq*d.
        two_fd = int(round(2 * f * d))
        fd = int(round(f * d))
        ops.append(_gemm("ffn_inverted", B * seq, d, two_fd, b))
        ops.append(dict(name="ffn_dw3x3", F=int(round(36 * f * B * seq * d)),
                        Q=b * (2 * B * seq * two_fd + 9 * two_fd)))
        ops.append(_mem("ffn_glu", 3 * B * seq * fd, b))
        ops.append(_gemm("ffn_point", B * seq, fd, d, b))
    else:
        ops.append(_gemm("mlp_up", B * seq, d, f * d, b))
        ops.append(_mem("gelu", 2 * B * seq * f * d, b))
        ops.append(_gemm("mlp_down", B * seq, f * d, d, b))
    ops.append(_mem("resid2", 3 * B * seq * d, b))

    if dual:  # SD3.5 MMDiT-X dual attention over the image stream
        ops.append(_gemm("dual_qkv", B * l, d, 3 * d, b))         # M=B_eff*l, K=d, N=3d
        ops += _attention_ops("dual_attn", l, l, d, h, B, b, fused)
        ops.append(_gemm("dual_o", B * l, d, d, b))              # M=B_eff*l, K=d, N=d

    if c == 1:  # explicit cross-attention sublayer (PixArt-style)
        ops.append(_mem("x_ln", 2 * B * l * d, b))
        ops.append(_gemm("x_q", B * l, d, d, b))
        ops.append(_gemm("x_kv", B * m, d, 2 * d, b))
        if SPLIT_STREAM_RUNTIME and flags.get("qk_norm"):
            # cross-attention carries the same declared qk-norm: q over l image
            # tokens, k over m text tokens (Wan/LTX module graphs).
            ops += _qk_norm_ops("cross", l, m, d, dims["attention_head_dim"],
                                B, b, kind=flags.get("qk_norm"))
        ops += _attention_ops("x_attn", l, m, d, h, B, b, fused)
        ops.append(_gemm("x_o", B * l, d, d, b))
        ops.append(_mem("x_resid", 3 * B * l * d, b))
    return ops


def block_operators_from_config(config, arch_flags, B, l, m, b,
                                fused=DEFAULT_FUSED_ATTENTION, dual=False,
                                variant=None, latte_axes=None,
                                context_pre_only=False):
    return block_operators(
        None, B, l, m, b, fused, dual, variant, latte_axes,
        config=config, arch_flags=arch_flags, context_pre_only=context_pre_only,
    )


def _canonical(model_name):
    if model_name in MODEL_CONFIGS:
        return model_name
    from ditcarbon.architectures import HF_MODEL_MAP
    if model_name in HF_MODEL_MAP and HF_MODEL_MAP[model_name] in MODEL_CONFIGS:
        return HF_MODEL_MAP[model_name]
    raise KeyError(f"No transformer config for '{model_name}'. "
                   f"Known: {sorted(MODEL_CONFIGS)}")


def _op_time(op, eps, beta_eff, theta, t0):
    # Multiply per-kernel launch overhead t0 by the kernel launch count for grouped ops.
    return max(op["F"] / (eps * theta), op["Q"] / beta_eff) + op.get("launches", 1) * t0


def _denoiser_time(model_name, gen, eps, beta_frac, t0, theta, beta_peak, b, fused,
                   *, config=None, arch_flags=None):
    flags = get_architecture(model_name) if arch_flags is None else arch_flags
    dims = MODEL_CONFIGS[_canonical(model_name)] if config is None else config
    N = dims["num_layers"]
    B = gen.get("batch_size", 1)
    g = gen.get("cfg_passes", 2)
    S = gen["steps"]
    m = gen.get("text_token_length", 0)
    l = compute_token_length(gen["height"], gen["width"], gen.get("frames", 1), flags)
    beta_eff = beta_frac * beta_peak

    def t_ops(**kw):
        return sum(_op_time(op, eps, beta_eff, theta, t0)
                   for op in block_operators(model_name, B, l, m, b, fused,
                                             config=dims, arch_flags=flags, **kw))

    # Latte factorized composition mirrors the compute_denoiser_flops
    # factorized_temporal_blocks branch: the model runs N spatial blocks
    # and N temporal blocks per forward. Flag absent everywhere else.
    if flags.get("factorized_temporal_blocks"):
        S_sp = compute_token_length(gen["height"], gen["width"], 1, flags)
        T = l // S_sp
        t_block = (t_ops(variant="latte_spatial", latte_axes=(S_sp, T))
                   + t_ops(variant="latte_temporal", latte_axes=(S_sp, T)))
        return g * S * N * t_block, l

    # Apply dual-attention operators at declared dual_attention_layers indices
    # and context_pre_only on the final block (index N-1).
    dual = flags.get("dual_attention_layers", [])
    if isinstance(dual, (list, tuple)):
        dual_idx = {int(i) for i in dual} if DUAL_ATTENTION_RUNTIME else set()
    else:
        dual_idx = set(range(int(dual or 0))) if DUAL_ATTENTION_RUNTIME else set()
    split = (SPLIT_STREAM_RUNTIME and flags.get("s") == 1
             and flags.get("a", 1) == 1 and m > 0)
    cpo = bool(split and int(flags.get("context_pre_only", 0) or 0))
    if split and (dual_idx or cpo):
        cache = {}

        def t_kind(is_dual, is_cpo):
            key = (is_dual, is_cpo)
            if key not in cache:
                cache[key] = t_ops(dual=is_dual, context_pre_only=is_cpo)
            return cache[key]

        total = g * S * sum(
            t_kind(i in dual_idx, cpo and i == N - 1) for i in range(N))
    elif dual_idx:
        t_block = t_ops()
        total = g * S * ((N - len(dual_idx)) * t_block + len(dual_idx) * t_ops(dual=True))
    else:
        total = g * S * N * t_ops()
    # FLUX single-stream fused stack mirrors the compute_denoiser_flops
    # n_single composition and is config-driven via num_single_layers.
    n_single = int(dims.get("num_single_layers") or 0)
    if n_single:
        total += g * S * n_single * t_ops(variant="flux_single")
    return total, l


def _oneshot_time(F, Q, n_kernels, eps, beta_frac, t0, theta, beta_peak):
    beta_eff = beta_frac * beta_peak
    return max(F / (eps * theta), Q / beta_eff) + n_kernels * t0


def _text_encoder_time(model_name, gen, eps, beta_frac, t0, theta, beta_peak, b):
    flags = get_architecture(model_name)
    te_params = flags.get("text_encoder_params", 0)
    if te_params <= 0:
        return 0.0
    F = compute_text_encoder_flops(flags, gen, model_name)
    Q = b * te_params                                     # weight-read dominated (one-shot)
    return _oneshot_time(F, Q, 220, eps, beta_frac, t0, theta, beta_peak)  # ~T5 layer*8 kernels


def _vae_time(model_name, gen, eps, beta_frac, t0, theta, beta_peak, b):
    F = compute_vae_decoder_flops(gen, model_name)
    latent_pixels = (gen["height"] // 8) * (gen["width"] // 8) * 3 * gen.get("frames", 1)
    Q = b * (VAE_FULL_PARAMS + latent_pixels)            # weights + latent activations
    return _oneshot_time(F, Q, 60, eps, beta_frac, t0, theta, beta_peak)   # decoder conv stack


def _vae_decode_peak_bytes(gen, b, tiling, k_dec, batch=None):
    H, W, frames = gen["height"], gen["width"], gen.get("frames", 1)
    B = gen.get("batch_size", 1) if batch is None else batch
    if tiling:
        px = min(H * W, _VAE_TILE_PIXELS)
        fr = min(frames, _VAE_TILE_FRAMES)
    else:
        px, fr = H * W, frames
    return k_dec * B * _VAE_DECODE_CHANNELS * fr * px * b


def _peak_vram_bytes(model_name, gen, b, offload, k_act, overhead,
                     vae_tiling=True, vae_k=4.0, text_encoder_resident=None,
                     denoiser_batch=None, vae_batch=None):
    flags = get_architecture(model_name)
    dims = MODEL_CONFIGS[_canonical(model_name)]
    denoiser_params = predict_params(dims, flags, t=flags.get("time_embed_dim"),
                                     n_ada=flags.get("n_adaln_per_block", 1))
    te_params = flags.get("text_encoder_params", 0)
    # Include text encoder weights in peak VRAM unless offloaded or text_encoder_resident=False.
    te_resident = (not offload) if text_encoder_resident is None else bool(text_encoder_resident)
    weights = denoiser_params + VAE_FULL_PARAMS + (te_params if te_resident else 0)
    weights_bytes = weights * b
    Bd = gen.get("batch_size", 1) if denoiser_batch is None else denoiser_batch
    Bv = gen.get("batch_size", 1) if vae_batch is None else vae_batch
    m = gen.get("text_token_length", 0)
    l = compute_token_length(gen["height"], gen["width"], gen.get("frames", 1), flags)
    seq = (l + m) if (flags.get("joint_attn", 0) == 1 or flags["s"] == 1) else l
    d = dims["num_attention_heads"] * dims["attention_head_dim"]
    denoiser_act = k_act * Bd * seq * d * b           # denoiser runs at the CFG-doubled batch
    # Denoiser and VAE decode run sequentially; peak = weights + max(phase activations).
    vae_decode_act = _vae_decode_peak_bytes(gen, b, vae_tiling, vae_k, batch=Bv)
    return weights_bytes + max(denoiser_act, vae_decode_act) + overhead


def _interval(lo, hi):
    return {"lo": lo, "mid": math.sqrt(lo * hi), "hi": hi}


def predict_cell(device, model_name, gen, *, dtype="bf16",
                 exec_mode=DEFAULT_EXEC_MODE, fused_attention=DEFAULT_FUSED_ATTENTION,
                 offload=False, vae_tiling=None, text_encoder_resident=None,
                 cfg_batch_doubled=True):
    spec = HARDWARE_SPECS[device]
    theta = spec[_DTYPE_PEAK_KEY[dtype]]
    beta_peak = spec["mem_bandwidth_bytes_per_s"]
    tdp = spec["tdp_watts"]
    b = _DTYPE_BYTES[dtype]

    B = gen.get("batch_size", 1)
    g = gen.get("cfg_passes", 2)
    bd_eff = g * B if cfg_batch_doubled else B          # denoiser effective batch
    den_gen = ({**gen, "batch_size": bd_eff, "cfg_passes": 1}
               if cfg_batch_doubled else gen)

    def corners(stage):
        bd = STAGE_BANDS[stage]
        t0_lo, t0_hi = T0_BAND_BY_EXEC_MODE[exec_mode]
        fast = (bd["eps"][1], bd["beta_frac"][1], t0_lo)   # eps_hi, beta_hi, t0_lo
        slow = (bd["eps"][0], bd["beta_frac"][0], t0_hi)   # eps_lo, beta_lo, t0_hi
        return fast, slow, bd["alpha"]

    te_fast, te_slow, te_a = corners("text_encoder")
    te_lo = _text_encoder_time(model_name, gen, *te_fast, theta, beta_peak, b)
    te_hi = _text_encoder_time(model_name, gen, *te_slow, theta, beta_peak, b)

    den_fast, den_slow, den_a = corners("denoiser")
    den_lo, l = _denoiser_time(model_name, den_gen, *den_fast, theta, beta_peak, b, fused_attention)
    den_hi, _ = _denoiser_time(model_name, den_gen, *den_slow, theta, beta_peak, b, fused_attention)

    # VAE decodes the final B samples (per-sample model x B).
    vae_fast, vae_slow, vae_a = corners("vae")
    vae_lo = _vae_time(model_name, gen, *vae_fast, theta, beta_peak, b) * B
    vae_hi = _vae_time(model_name, gen, *vae_slow, theta, beta_peak, b) * B

    def comp(t_lo, t_hi, alpha):
        a_lo, a_hi = alpha
        return {
            "time_s": _interval(t_lo, t_hi),
            "energy_wh": _interval(t_lo * a_lo * tdp / 3600.0, t_hi * a_hi * tdp / 3600.0),
        }

    te = comp(te_lo, te_hi, te_a)
    den = comp(den_lo, den_hi, den_a)
    vae = comp(vae_lo, vae_hi, vae_a)
    e2e = {
        "time_s": _interval(te_lo + den_lo + vae_lo, te_hi + den_hi + vae_hi),
        "energy_wh": _interval(
            te["energy_wh"]["lo"] + den["energy_wh"]["lo"] + vae["energy_wh"]["lo"],
            te["energy_wh"]["hi"] + den["energy_wh"]["hi"] + vae["energy_wh"]["hi"]),
    }

    # peak VRAM band (feasibility): lo = small activations, hi = larger + workspace.
    # Includes the VAE-decode peak. Video tiles by default (diffusers default
    # for CogVideoX/Wan); declare explicitly via vae_tiling to override.
    tiling = (gen.get("frames", 1) > 1) if vae_tiling is None else vae_tiling
    te_resident = (not offload) if text_encoder_resident is None else bool(text_encoder_resident)
    vram_lo = _peak_vram_bytes(model_name, gen, b, offload,
                               _ACT_WORKINGSET_K[0], _WORKSPACE_OVERHEAD_BYTES[0],
                               tiling, _VAE_DECODE_K[0], te_resident,
                               denoiser_batch=bd_eff, vae_batch=B)
    vram_hi = _peak_vram_bytes(model_name, gen, b, offload,
                               _ACT_WORKINGSET_K[1], _WORKSPACE_OVERHEAD_BYTES[1],
                               tiling, _VAE_DECODE_K[1], te_resident,
                               denoiser_batch=bd_eff, vae_batch=B)

    return {
        "device": device,
        "model": model_name,
        "dtype": dtype,
        "exec_mode": exec_mode,
        "fused_attention": fused_attention,
        "offload": offload,
        "vae_tiling": tiling,
        "text_encoder_resident": te_resident,
        "cfg_batch_doubled": cfg_batch_doubled,
        "denoiser_effective_batch": bd_eff,
        "clock_policy": CLOCK_POLICY["headline"],
        # workload metadata
        "resolution": f"{gen['height']}x{gen['width']}",
        "height": gen["height"], "width": gen["width"],
        "frames": gen.get("frames", 1),
        "batch": gen.get("batch_size", 1),
        "steps": gen["steps"],
        "cfg_passes": gen.get("cfg_passes", 2),
        "text_token_length": gen.get("text_token_length", 0),
        "latent_tokens": l,
        # Stage-specific roofline and power bands used for this prediction.
        "bands": {s: {"eps": list(STAGE_BANDS[s]["eps"]),
                      "beta_frac": list(STAGE_BANDS[s]["beta_frac"]),
                      "alpha_power": list(STAGE_BANDS[s]["alpha"]),
                      "t0_s": list(T0_BAND_BY_EXEC_MODE[exec_mode])}
                  for s in STAGE_BANDS},
        # predictions — every slot carries midpoint + interval
        "text_encoder": te,
        "denoiser": den,
        "vae": vae,
        "e2e": e2e,
        "peak_vram_gb": _interval(vram_lo / _GIB, vram_hi / _GIB),
        "vram_ceiling_gb": spec.get("memory_gb"),
    }
