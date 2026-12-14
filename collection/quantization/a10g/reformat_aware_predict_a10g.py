from __future__ import annotations

import math

import a10g_quant_lib as Q


THETA_FP16 = Q.THETA_FP16
THETA_INT8 = Q.THETA_INT8
BETA_PEAK = Q.BETA_PEAK
EPS_FP16 = Q.EPS_FP16
EPS_INT8 = Q.EPS_INT8
BETA_FRAC = Q.BETA_FRAC
T0_COMPILE = (1e-6, 8e-6)
T0_EAGER = (5e-6, 3e-5)
BETA_FRAC_REF = (0.15, 0.65)
REFORMAT_BYTES_PER_ELEM = 3

QSET = {
    "all_linears": {
        "qkv",
        "o_proj",
        "mlp_up",
        "mlp_down",
        "x_q",
        "x_kv",
        "x_o",
    },
    "mlp_only": {"mlp_up", "mlp_down"},
}


def _fused_block_ops(model, batch, latent_tokens):
    dims = Q.op_model.MODEL_DIMS[model]
    flags = Q.op_model.ARCH_FLAGS[model]
    hidden = dims["heads"] * dims["head_dim"]
    expansion = flags["f"]
    adaptive = flags.get("a", 1)
    dual_stream = flags.get("s", 0)
    joint = flags.get("j", 0)
    cross = flags.get("c", 0)
    text_tokens = Q.op_model.TEXT_TOKENS.get(model, 0)
    sequence = (
        latent_tokens + text_tokens
        if joint == 1 or dual_stream == 1
        else latent_tokens
    )
    width = 2

    def gemm(name, rows, inner, columns):
        return {
            "name": name,
            "F": 2 * rows * inner * columns,
            "Q": width * (
                rows * inner + inner * columns + rows * columns
            ),
            "MK": rows * inner,
            "MN": rows * columns,
        }

    operators = []
    if adaptive == 1:
        adaptive_outputs = 24 if dual_stream == 1 else 12
        operators.append(
            {
                "name": "adaln",
                "F": adaptive_outputs // 2 * 2 * batch * hidden * hidden,
                "Q": width
                * (
                    batch * hidden
                    + 6 * hidden * hidden
                    + 6 * batch * hidden
                ),
                "MK": batch * hidden,
                "MN": batch * 6 * hidden,
            }
        )
    operators.append(gemm("qkv", batch * sequence, hidden, 3 * hidden))
    operators.append(
        {
            "name": "attn_fused",
            "F": 4 * batch * sequence * sequence * hidden,
            "Q": width * 4 * batch * sequence * hidden,
        }
    )
    operators.append(gemm("o_proj", batch * sequence, hidden, hidden))
    operators.append(
        gemm(
            "mlp_up",
            batch * sequence,
            hidden,
            expansion * hidden,
        )
    )
    operators.append(
        gemm(
            "mlp_down",
            batch * sequence,
            expansion * hidden,
            hidden,
        )
    )
    if cross == 1:
        operators.append(
            gemm("x_q", batch * latent_tokens, hidden, hidden)
        )
        operators.append(
            gemm("x_kv", batch * text_tokens, hidden, 2 * hidden)
        )
        operators.append(
            {
                "name": "x_attn_fused",
                "F": 4
                * batch
                * latent_tokens
                * text_tokens
                * hidden,
                "Q": width
                * (
                    2 * batch * latent_tokens * hidden
                    + 2 * batch * text_tokens * hidden
                ),
            }
        )
        operators.append(
            gemm("x_o", batch * latent_tokens, hidden, hidden)
        )
    return operators


def _annot_ops(model, batch, latent_tokens):
    return _fused_block_ops(model, batch, latent_tokens)


def reformat_boundaries(model, batch, latent_tokens, quantized_set):
    boundaries = []
    for operator in _annot_ops(model, batch, latent_tokens):
        if operator["name"] in quantized_set and operator.get("MK"):
            boundaries.append(("in", operator["MK"]))
            boundaries.append(("out", operator["MN"]))
    return boundaries


def _n_linears_per_block(model):
    cross = Q.op_model.ARCH_FLAGS[model].get("c", 0)
    return 6 + (4 if cross == 1 else 0)


def reformat_count(model, quantized_set_name):
    layers = Q.op_model.MODEL_DIMS[model]["N"]
    if quantized_set_name == "mlp_only":
        return layers, layers + 6
    if quantized_set_name == "all_linears":
        linears = _n_linears_per_block(model)
        return int(linears * layers), int(1.7 * linears * layers)
    raise ValueError(quantized_set_name)


def _op_time_fp16(operator, efficiency, bandwidth, overhead):
    return max(
        operator["F"] / (efficiency * THETA_FP16),
        operator["Q"] / bandwidth,
    ) + overhead


def _op_time_int8(operator, efficiency, bandwidth, overhead):
    return max(
        operator["F"] / (efficiency * THETA_INT8),
        0.5 * operator["Q"] / bandwidth,
    ) + overhead


def _reformat_time(boundaries, bandwidth, overhead):
    total = 0.0
    for kind, elements in boundaries:
        weight = 1.0 if kind == "in" else 0.5
        total += (
            REFORMAT_BYTES_PER_ELEM * weight * elements / bandwidth
            + overhead
        )
    return total


def _corner(
    model,
    batch,
    latent_tokens,
    guidance,
    steps,
    quantized_set,
    fp16_efficiency,
    int8_efficiency,
    bandwidth_fraction,
    overhead,
    reformat_bandwidth_fraction,
):
    layers = Q.op_model.MODEL_DIMS[model]["N"]
    bandwidth = bandwidth_fraction * BETA_PEAK
    block_time = 0.0
    operators = _annot_ops(model, batch, latent_tokens)
    for operator in operators:
        if (
            quantized_set
            and operator["name"] in quantized_set
            and operator["F"] > 0
        ):
            block_time += _op_time_int8(
                operator,
                int8_efficiency,
                bandwidth,
                overhead,
            )
        else:
            block_time += _op_time_fp16(
                operator,
                fp16_efficiency,
                bandwidth,
                overhead,
            )
    if quantized_set:
        reformat_bandwidth = reformat_bandwidth_fraction * BETA_PEAK
        block_time += _reformat_time(
            reformat_boundaries(
                model,
                batch,
                latent_tokens,
                quantized_set,
            ),
            reformat_bandwidth,
            overhead,
        )
    return guidance * steps * layers * block_time


def predict_reformat_aware(
    model,
    batch,
    latent_tokens,
    guidance,
    steps,
    mode,
    exec_world="compile",
    beta_frac_ref=None,
):
    reformat_band = (
        beta_frac_ref if beta_frac_ref is not None else BETA_FRAC_REF
    )
    overhead_band = (
        T0_COMPILE if exec_world == "compile" else T0_EAGER
    )
    total_flops = Q.composed_flops(
        model,
        batch,
        latent_tokens,
        guidance,
        steps,
    )

    if mode in ("fp16", "w8a16"):
        low = _corner(
            model,
            batch,
            latent_tokens,
            guidance,
            steps,
            None,
            EPS_FP16[1],
            None,
            BETA_FRAC[1],
            overhead_band[0],
            None,
        )
        high = _corner(
            model,
            batch,
            latent_tokens,
            guidance,
            steps,
            None,
            EPS_FP16[0],
            None,
            BETA_FRAC[0],
            overhead_band[1],
            None,
        )
        peak = THETA_FP16
    elif mode in ("mlp_only", "all_linears", "eager_w8a8"):
        quantized_set = (
            QSET["all_linears"]
            if mode == "eager_w8a8"
            else QSET[mode]
        )
        low = _corner(
            model,
            batch,
            latent_tokens,
            guidance,
            steps,
            quantized_set,
            EPS_FP16[1],
            EPS_INT8[1],
            BETA_FRAC[1],
            overhead_band[0],
            reformat_band[1],
        )
        high = _corner(
            model,
            batch,
            latent_tokens,
            guidance,
            steps,
            quantized_set,
            EPS_FP16[0],
            EPS_INT8[0],
            BETA_FRAC[0],
            overhead_band[1],
            reformat_band[0],
        )
        peak = THETA_INT8
    else:
        raise ValueError(mode)

    midpoint = math.sqrt(low * high)
    return {
        "F_total": total_flops,
        "pred_lo_s": low,
        "pred_mid_s": midpoint,
        "pred_hi_s": high,
        "theta_peak": peak,
        "interval_width_ratio": high / low,
        "pred_mu_mid": total_flops / (midpoint * peak),
        "pred_ms_step": midpoint / steps * 1000.0,
    }


def INT8_ratio():
    return THETA_INT8 / THETA_FP16


def crossover_ridge():
    fp16_efficiency = math.sqrt(EPS_FP16[0] * EPS_FP16[1])
    int8_efficiency = math.sqrt(EPS_INT8[0] * EPS_INT8[1])
    efficiency_delta = (
        1.0 / fp16_efficiency
        - 1.0 / (INT8_ratio() * int8_efficiency)
    )
    result = {}
    for name, fraction in (
        ("beta_ref_hi", BETA_FRAC_REF[1]),
        ("beta_ref_lo", BETA_FRAC_REF[0]),
    ):
        result[name] = (
            THETA_FP16 / (fraction * BETA_PEAK)
        ) / efficiency_delta
    result["ridge_theta_over_beta"] = THETA_FP16 / BETA_PEAK
    result["c_eps"] = efficiency_delta
    return result


LATTE_SPECS = {
    "Latte-B": {
        "heads": 12,
        "head_dim": 64,
        "depth": 12,
        "f": 4,
        "t_dim": 768,
        "token_split": {
            4096: (16, 256),
        },
    },
}


def _latte_block_ops(spec, batch, latent_tokens):
    hidden = spec["heads"] * spec["head_dim"]
    expansion = spec["f"]
    time_dimension = spec["t_dim"]
    temporal, spatial = spec["token_split"][latent_tokens]
    width = 2

    def gemm(name, rows, inner, columns):
        return {
            "name": name,
            "F": 2 * rows * inner * columns,
            "Q": width
            * (rows * inner + inner * columns + rows * columns),
            "MK": rows * inner,
            "MN": rows * columns,
        }

    operators = []
    for index in range(spec["depth"]):
        spatial_attention = index % 2 == 0
        operators.append(
            {
                "name": "adaln",
                "F": 2 * batch * time_dimension * 6 * hidden,
                "Q": width
                * (
                    batch * time_dimension
                    + time_dimension * 6 * hidden
                    + batch * 6 * hidden
                ),
                "MK": batch * time_dimension,
                "MN": batch * 6 * hidden,
            }
        )
        operators.append(
            gemm("qkv", batch * latent_tokens, hidden, 3 * hidden)
        )
        if spatial_attention:
            attention_flops = (
                4
                * batch
                * temporal
                * spatial
                * spatial
                * hidden
            )
        else:
            attention_flops = (
                4
                * batch
                * spatial
                * temporal
                * temporal
                * hidden
            )
        operators.append(
            {
                "name": "attn_fused",
                "F": attention_flops,
                "Q": width * 4 * batch * latent_tokens * hidden,
            }
        )
        operators.append(
            gemm("o_proj", batch * latent_tokens, hidden, hidden)
        )
        operators.append(
            gemm(
                "mlp_up",
                batch * latent_tokens,
                hidden,
                expansion * hidden,
            )
        )
        operators.append(
            gemm(
                "mlp_down",
                batch * latent_tokens,
                expansion * hidden,
                hidden,
            )
        )
    return operators


def _latte_corner(
    spec,
    batch,
    latent_tokens,
    guidance,
    steps,
    quantized_set,
    fp16_efficiency,
    int8_efficiency,
    bandwidth_fraction,
    overhead,
    reformat_bandwidth_fraction,
):
    bandwidth = bandwidth_fraction * BETA_PEAK
    operators = _latte_block_ops(spec, batch, latent_tokens)
    total = 0.0
    for operator in operators:
        if (
            quantized_set
            and operator["name"] in quantized_set
            and operator["F"] > 0
        ):
            total += _op_time_int8(
                operator,
                int8_efficiency,
                bandwidth,
                overhead,
            )
        else:
            total += _op_time_fp16(
                operator,
                fp16_efficiency,
                bandwidth,
                overhead,
            )
    if quantized_set:
        boundaries = [
            ("in", operator["MK"])
            for operator in operators
            if operator["name"] in quantized_set and operator.get("MK")
        ]
        boundaries.extend(
            ("out", operator["MN"])
            for operator in operators
            if operator["name"] in quantized_set and operator.get("MN")
        )
        total += _reformat_time(
            boundaries,
            reformat_bandwidth_fraction * BETA_PEAK,
            overhead,
        )
    return guidance * steps * total


def latte_reformat_count(spec, quantized_set_name):
    layers = spec["depth"]
    if quantized_set_name == "mlp_only":
        return layers, layers + 6
    if quantized_set_name == "all_linears":
        return 6 * layers, int(1.7 * 6 * layers)
    raise ValueError(quantized_set_name)


def predict_latte(
    spec_name,
    batch,
    latent_tokens,
    guidance,
    steps,
    mode,
    exec_world="compile",
    beta_frac_ref=None,
):
    reformat_band = (
        beta_frac_ref if beta_frac_ref is not None else BETA_FRAC_REF
    )
    spec = LATTE_SPECS[spec_name]
    overhead_band = (
        T0_COMPILE if exec_world == "compile" else T0_EAGER
    )
    total_flops = guidance * steps * sum(
        operator["F"]
        for operator in _latte_block_ops(spec, batch, latent_tokens)
    )
    if mode in ("fp16", "w8a16"):
        peak = THETA_FP16
        low = _latte_corner(
            spec,
            batch,
            latent_tokens,
            guidance,
            steps,
            None,
            EPS_FP16[1],
            None,
            BETA_FRAC[1],
            overhead_band[0],
            None,
        )
        high = _latte_corner(
            spec,
            batch,
            latent_tokens,
            guidance,
            steps,
            None,
            EPS_FP16[0],
            None,
            BETA_FRAC[0],
            overhead_band[1],
            None,
        )
    elif mode in ("mlp_only", "all_linears"):
        peak = THETA_INT8
        quantized_set = QSET[mode]
        low = _latte_corner(
            spec,
            batch,
            latent_tokens,
            guidance,
            steps,
            quantized_set,
            EPS_FP16[1],
            EPS_INT8[1],
            BETA_FRAC[1],
            overhead_band[0],
            reformat_band[1],
        )
        high = _latte_corner(
            spec,
            batch,
            latent_tokens,
            guidance,
            steps,
            quantized_set,
            EPS_FP16[0],
            EPS_INT8[0],
            BETA_FRAC[0],
            overhead_band[1],
            reformat_band[0],
        )
    else:
        raise ValueError(mode)

    midpoint = math.sqrt(low * high)
    return {
        "F_total": total_flops,
        "pred_lo_s": low,
        "pred_mid_s": midpoint,
        "pred_hi_s": high,
        "theta_peak": peak,
        "interval_width_ratio": high / low,
        "pred_mu_mid": total_flops / (midpoint * peak),
        "pred_ms_step": midpoint / steps * 1000.0,
    }
