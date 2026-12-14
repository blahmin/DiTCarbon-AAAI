from __future__ import annotations


THETA_FP16 = 70e12
BETA_PEAK = 600e9
BYTES = 2

EPS_BAND = (0.45, 0.75)
BETA_FRAC_BAND = (0.65, 0.85)
T0_BAND = (5e-6, 30e-6)

MODEL_DIMS = {
    "DiT-XL/2-512": dict(N=28, heads=16, head_dim=72),
    "PixArt-Sigma": dict(N=28, heads=16, head_dim=72),
}

ARCH_FLAGS = {
    "DiT-XL/2-512": dict(s=0, c=0, a=1, j=0, f=4),
    "PixArt-Sigma": dict(s=0, c=1, a=0, j=0, f=4),
}

TEXT_TOKENS = {
    "DiT-XL/2-512": 0,
    "PixArt-Sigma": 120,
}


def block_operators(model: str, B: int, l: int) -> list[dict]:
    dims, flags = MODEL_DIMS[model], ARCH_FLAGS[model]
    d = dims["heads"] * dims["head_dim"]
    h = dims["heads"]
    f = flags["f"]
    m = TEXT_TOKENS[model]
    seq = l + m if flags["j"] == 1 or flags["s"] == 1 else l

    ops = []

    def gemm(name, M, K, Nn):
        ops.append(
            {
                "name": name,
                "F": 2 * M * K * Nn,
                "Q": BYTES * (M * K + K * Nn + M * Nn),
            }
        )

    def mem(name, elems):
        ops.append({"name": name, "F": 0, "Q": BYTES * elems})

    if flags["a"] == 1:
        ada_flops = (24 if flags["s"] == 1 else 12) * B * d * d
        ops.append(
            {
                "name": "adaln",
                "F": ada_flops,
                "Q": BYTES * (B * d + 6 * d * d + 6 * B * d),
            }
        )

    mem("ln1", 2 * B * seq * d)
    gemm("qkv", B * seq, d, 3 * d)
    ops.append(
        {
            "name": "attn_scores",
            "F": 2 * B * seq * seq * d,
            "Q": BYTES * (2 * B * seq * d + B * h * seq * seq),
        }
    )
    mem("softmax", 2 * B * h * seq * seq)
    ops.append(
        {
            "name": "attn_v",
            "F": 2 * B * seq * seq * d,
            "Q": BYTES * (B * h * seq * seq + 2 * B * seq * d),
        }
    )
    gemm("o_proj", B * seq, d, d)
    mem("resid1", 3 * B * seq * d)
    mem("ln2", 2 * B * seq * d)
    gemm("mlp_up", B * seq, d, f * d)
    mem("gelu", 2 * B * seq * f * d)
    gemm("mlp_down", B * seq, f * d, d)
    mem("resid2", 3 * B * seq * d)

    if flags["c"] == 1:
        mem("x_ln", 2 * B * l * d)
        gemm("x_q", B * l, d, d)
        gemm("x_kv", B * m, d, 2 * d)
        ops.append(
            {
                "name": "x_scores",
                "F": 2 * B * l * m * d,
                "Q": BYTES * (B * l * d + B * m * d + B * h * l * m),
            }
        )
        mem("x_softmax", 2 * B * h * l * m)
        ops.append(
            {
                "name": "x_attn_v",
                "F": 2 * B * l * m * d,
                "Q": BYTES * (B * h * l * m + B * m * d + B * l * d),
            }
        )
        gemm("x_o", B * l, d, d)
        mem("x_resid", 3 * B * l * d)

    return ops


def composed_runtime(
    model: str,
    B: int,
    l: int,
    g: int,
    S: int,
    eps: float,
    beta_frac: float,
    t0: float,
) -> float:
    n_blocks = MODEL_DIMS[model]["N"]
    beta_eff = beta_frac * BETA_PEAK
    t_block = sum(
        max(op["F"] / (eps * THETA_FP16), op["Q"] / beta_eff) + t0
        for op in block_operators(model, B, l)
    )
    return g * S * n_blocks * t_block


def composed_flops(model: str, B: int, l: int, g: int, S: int) -> float:
    n_blocks = MODEL_DIMS[model]["N"]
    return g * S * n_blocks * sum(
        op["F"] for op in block_operators(model, B, l)
    )
