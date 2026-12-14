"""Step-level training runtime and energy prediction for DiTCarbon.
Implements Section 3.4 of the main paper.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

from .power_regime import assign_power_regime


def _gemm(
    name: str,
    rows: float,
    inner: float,
    columns: float,
    width: int,
) -> dict[str, Any]:
    return {
        "name": name,
        "flops": 2 * rows * inner * columns,
        "bytes": width * (rows * inner + inner * columns + rows * columns),
        "rows": rows,
        "columns": columns,
    }


def _memory(name: str, elements: float, width: int) -> dict[str, Any]:
    return {"name": name, "flops": 0.0, "bytes": width * elements}


def _attention(
    name: str,
    query_tokens: int,
    key_tokens: int,
    hidden_dimension: int,
    attention_heads: int,
    batch: int,
    width: int,
) -> list[dict[str, Any]]:
    return [
        {
            "name": f"{name}_scores",
            "flops": 2 * batch * query_tokens * key_tokens * hidden_dimension,
            "bytes": width
            * (
                batch * query_tokens * hidden_dimension
                + batch * key_tokens * hidden_dimension
                + batch * attention_heads * query_tokens * key_tokens
            ),
        },
        {
            "name": f"{name}_softmax",
            "flops": 0.0,
            "bytes": width * 2 * batch * attention_heads * query_tokens * key_tokens,
        },
        {
            "name": f"{name}_av",
            "flops": 2 * batch * query_tokens * key_tokens * hidden_dimension,
            "bytes": width
            * (
                batch * attention_heads * query_tokens * key_tokens
                + batch * key_tokens * hidden_dimension
                + batch * query_tokens * hidden_dimension
            ),
        },
    ]


def forward_block_operators(
    model: Mapping[str, Any],
    batch: int,
    latent_tokens: int,
    text_tokens: int,
    width: int,
) -> list[dict[str, Any]]:
    """Return the forward operator multiset for one transformer block."""
    heads = int(model["attention_heads"])
    hidden = heads * int(model["head_dimension"])
    mlp_ratio = float(model["mlp_ratio"])
    joint_attention = bool(model["joint_attention"])
    sequence = latent_tokens + text_tokens if joint_attention else latent_tokens

    operators: list[dict[str, Any]] = []
    if bool(model["adaptive_norm"]):
        operators.append(
            {
                "name": "adaptive_norm",
                "flops": 12 * batch * hidden * hidden,
                "bytes": width
                * (batch * hidden + 6 * hidden * hidden + 6 * batch * hidden),
            }
        )

    operators.extend(
        [
            _memory("norm_1", 2 * batch * sequence * hidden, width),
            _gemm("qkv", batch * sequence, hidden, 3 * hidden, width),
        ]
    )
    operators.extend(
        _attention(
            "attention",
            sequence,
            sequence,
            hidden,
            heads,
            batch,
            width,
        )
    )
    operators.extend(
        [
            _gemm("output_projection", batch * sequence, hidden, hidden, width),
            _memory("residual_1", 3 * batch * sequence * hidden, width),
            _memory("norm_2", 2 * batch * sequence * hidden, width),
            _gemm(
                "mlp_up",
                batch * sequence,
                hidden,
                mlp_ratio * hidden,
                width,
            ),
            _memory(
                "gelu",
                2 * batch * sequence * mlp_ratio * hidden,
                width,
            ),
            _gemm(
                "mlp_down",
                batch * sequence,
                mlp_ratio * hidden,
                hidden,
                width,
            ),
            _memory("residual_2", 3 * batch * sequence * hidden, width),
        ]
    )

    if bool(model["cross_attention"]):
        operators.extend(
            [
                _memory("cross_norm", 2 * batch * latent_tokens * hidden, width),
                _gemm(
                    "cross_query",
                    batch * latent_tokens,
                    hidden,
                    hidden,
                    width,
                ),
                _gemm(
                    "cross_key_value",
                    batch * text_tokens,
                    hidden,
                    2 * hidden,
                    width,
                ),
            ]
        )
        operators.extend(
            _attention(
                "cross_attention",
                latent_tokens,
                text_tokens,
                hidden,
                heads,
                batch,
                width,
            )
        )
        operators.extend(
            [
                _gemm(
                    "cross_output",
                    batch * latent_tokens,
                    hidden,
                    hidden,
                    width,
                ),
                _memory(
                    "cross_residual",
                    3 * batch * latent_tokens * hidden,
                    width,
                ),
            ]
        )

    return operators


def backward_operators(
    forward_operators: list[dict[str, Any]],
    *,
    width: int,
    elementwise_multiplier: float,
    attention_multiplier: float,
) -> list[dict[str, Any]]:
    """Expand the forward multiset into backward operators."""
    result: list[dict[str, Any]] = []
    index = 0
    while index < len(forward_operators):
        operator = forward_operators[index]
        name = str(operator["name"])

        # Fused attention backward
        if (
            name.endswith("_scores")
            and index + 2 < len(forward_operators)
            and forward_operators[index + 1]["name"] == name[:-7] + "_softmax"
            and forward_operators[index + 2]["name"] == name[:-7] + "_av"
        ):
            scores = operator
            softmax = forward_operators[index + 1]
            values = forward_operators[index + 2]
            result.append(
                {
                    "name": name[:-7] + "_efficient_backward",
                    "flops": attention_multiplier * (scores["flops"] + values["flops"]),
                    "bytes": attention_multiplier
                    * (scores["bytes"] + softmax["bytes"] + values["bytes"]),
                }
            )
            index += 3
            continue

        flops = float(operator["flops"])
        traffic = float(operator["bytes"])
        rows = operator.get("rows")
        columns = operator.get("columns")
        if flops > 0 and rows is not None:
            inner = flops / (2.0 * float(rows) * float(columns))
            result.extend(
                [
                    {
                        "name": name + "_backward_input",
                        "flops": flops,
                        "bytes": traffic,
                        "rows": rows,
                        "columns": int(round(inner)),
                    },
                    {
                        "name": name + "_backward_weight",
                        "flops": flops,
                        "bytes": traffic,
                        "rows": int(round(inner)),
                        "columns": columns,
                    },
                    {
                        "name": name + "_backward_bias",
                        "flops": 0.0,
                        "bytes": width * float(rows) * float(columns),
                    },
                ]
            )
        elif flops > 0:
            result.extend(
                [
                    {
                        "name": name + "_backward_input",
                        "flops": flops,
                        "bytes": traffic,
                    },
                    {
                        "name": name + "_backward_weight",
                        "flops": flops,
                        "bytes": traffic,
                    },
                ]
            )
        else:
            result.append(
                {
                    "name": name + "_backward",
                    "flops": 0.0,
                    "bytes": traffic * elementwise_multiplier,
                }
            )
        index += 1

    return result


def _price_operators(
    operators: list[dict[str, Any]],
    *,
    efficiency: float,
    bandwidth_fraction: float,
    launch_seconds: float,
    peak_flops: float,
    peak_bandwidth: float,
) -> tuple[float, float, float]:
    compute_seconds = 0.0
    memory_seconds = 0.0
    launch_gap_seconds = 0.0
    effective_bandwidth = bandwidth_fraction * peak_bandwidth

    for operator in operators:
        flops = float(operator["flops"])
        compute_time = flops / (efficiency * peak_flops) if flops > 0 else 0.0
        memory_time = float(operator["bytes"]) / effective_bandwidth
        if compute_time >= memory_time:
            compute_seconds += compute_time
        else:
            memory_seconds += memory_time
        launch_gap_seconds += launch_seconds

    return compute_seconds, memory_seconds, launch_gap_seconds


def _memory_time(
    byte_count: float,
    *,
    bandwidth_fraction: float,
    peak_bandwidth: float,
) -> float:
    return byte_count / (bandwidth_fraction * peak_bandwidth)


def _communication_times(
    *,
    parameters: float,
    process_count: int,
    fsdp_units: int,
    dtype_width: int,
    bandwidth_by_process_count: Mapping[str, Any],
    latency_seconds: float,
) -> tuple[float, float, float]:
    if process_count <= 1:
        return 0.0, 0.0, 0.0

    shard_fraction = (process_count - 1) / process_count
    bandwidth = float(bandwidth_by_process_count[str(process_count)])
    all_gather = shard_fraction * parameters * dtype_width / bandwidth
    reduce_scatter = shard_fraction * parameters * dtype_width / bandwidth
    collective_latency = 3 * fsdp_units * latency_seconds
    return all_gather, reduce_scatter, collective_latency


def _predict_corner(
    configuration: Mapping[str, Any],
    model: Mapping[str, Any],
    settings: Mapping[str, Any],
    *,
    efficiency: float,
    bandwidth_fraction: float,
    launch_seconds: float,
    latency_seconds: float,
    concurrent_backward_collectives: bool,
) -> dict[str, float]:
    hardware = settings["hardware"]
    constants = settings["operator_constants"]
    interconnect = settings["interconnect"]

    width = int(constants["compute_dtype_bytes"])
    peak_flops = float(hardware["tensor_throughput_fp16_fp32acc_flops_per_s"])
    peak_bandwidth = float(hardware["memory_bandwidth_bytes_per_s"])
    batch = int(configuration["batch_per_gpu"])
    latent_tokens = int(configuration["latent_tokens"])
    text_tokens = int(model.get("text_tokens", configuration["text_tokens"]))
    process_count = int(configuration["nproc"])
    checkpointing = bool(configuration["checkpointing"])
    parameters = float(model["parameters"])
    depth = int(model["depth"])

    block_operators = forward_block_operators(
        model,
        batch,
        latent_tokens,
        text_tokens,
        width,
    )
    forward_compute = forward_memory = forward_gap = 0.0
    backward_compute = backward_memory = backward_gap = 0.0
    forward_flops = backward_flops = 0.0

    forward_pricing = _price_operators(
        block_operators,
        efficiency=efficiency,
        bandwidth_fraction=bandwidth_fraction,
        launch_seconds=launch_seconds,
        peak_flops=peak_flops,
        peak_bandwidth=peak_bandwidth,
    )
    forward_compute += forward_pricing[0] * depth
    forward_memory += forward_pricing[1] * depth
    forward_gap += forward_pricing[2] * depth
    forward_flops += sum(float(op["flops"]) for op in block_operators) * depth

    expanded_backward = backward_operators(
        block_operators,
        width=width,
        elementwise_multiplier=float(constants["backward_elementwise_multiplier"]),
        attention_multiplier=float(constants["attention_backward_multiplier"]),
    )
    backward_pricing = _price_operators(
        expanded_backward,
        efficiency=efficiency,
        bandwidth_fraction=bandwidth_fraction,
        launch_seconds=launch_seconds,
        peak_flops=peak_flops,
        peak_bandwidth=peak_bandwidth,
    )
    backward_compute += backward_pricing[0] * depth
    backward_memory += backward_pricing[1] * depth
    backward_gap += backward_pricing[2] * depth
    backward_flops += sum(float(op["flops"]) for op in expanded_backward) * depth

    forward_flops_without_checkpointing = forward_flops
    if checkpointing:
        backward_compute += forward_compute
        backward_memory += forward_memory
        backward_gap += forward_gap
        backward_flops += forward_flops

    hidden = int(model["attention_heads"]) * int(model["head_dimension"])
    loss_bytes = 8.0 * batch * latent_tokens * hidden
    loss_time = _memory_time(
        loss_bytes,
        bandwidth_fraction=bandwidth_fraction,
        peak_bandwidth=peak_bandwidth,
    )
    forward_memory += loss_time
    forward_gap += 2 * launch_seconds
    backward_memory += loss_time
    backward_gap += 2 * launch_seconds

    local_parameter_shard = parameters / max(process_count, 1)
    cast_bytes = float(constants["cast_bytes_per_parameter"]) * local_parameter_shard
    forward_memory += _memory_time(
        cast_bytes,
        bandwidth_fraction=bandwidth_fraction,
        peak_bandwidth=peak_bandwidth,
    )
    forward_gap += depth * launch_seconds
    backward_memory += _memory_time(
        cast_bytes
        + float(constants["cast_bytes_per_parameter"]) * local_parameter_shard,
        bandwidth_fraction=bandwidth_fraction,
        peak_bandwidth=peak_bandwidth,
    )
    backward_gap += 2 * depth * launch_seconds

    all_gather, reduce_scatter, collective_latency = _communication_times(
        parameters=parameters,
        process_count=process_count,
        fsdp_units=depth,
        dtype_width=width,
        bandwidth_by_process_count=interconnect["bandwidth_bytes_per_s"],
        latency_seconds=latency_seconds,
    )
    forward_operator_time = forward_compute + forward_memory + forward_gap
    backward_operator_time = backward_compute + backward_memory + backward_gap
    forward_communication = all_gather + collective_latency / 3.0
    if concurrent_backward_collectives:
        backward_communication = (
            max(all_gather, reduce_scatter) + 2.0 * collective_latency / 3.0
        )
    else:
        backward_communication = (
            all_gather + reduce_scatter + 2.0 * collective_latency / 3.0
        )

    forward_seconds = max(forward_operator_time, forward_communication)
    backward_seconds = max(backward_operator_time, backward_communication)
    exposed_forward_communication = max(
        0.0, forward_communication - forward_operator_time
    )
    exposed_backward_communication = max(
        0.0, backward_communication - backward_operator_time
    )

    optimizer_memory = _memory_time(
        float(constants["optimizer_passes"])
        * float(constants["optimizer_state_bytes"])
        * local_parameter_shard,
        bandwidth_fraction=bandwidth_fraction,
        peak_bandwidth=peak_bandwidth,
    )
    optimizer_gap = int(constants["optimizer_kernels"]) * launch_seconds
    optimizer_seconds = optimizer_memory + optimizer_gap

    return {
        "forward_seconds": forward_seconds,
        "backward_seconds": backward_seconds,
        "optimizer_seconds": optimizer_seconds,
        "step_seconds": forward_seconds + backward_seconds + optimizer_seconds,
        "compute_rail_seconds": forward_compute + backward_compute,
        "memory_rail_seconds": forward_memory + backward_memory + optimizer_memory,
        "gap_rail_seconds": forward_gap + backward_gap + optimizer_gap,
        "communication_rail_seconds": exposed_forward_communication
        + exposed_backward_communication,
        "step_flops": forward_flops + backward_flops,
        "forward_flops": forward_flops_without_checkpointing,
    }


def _geometric_midpoint(lower: float, upper: float) -> float:
    return math.sqrt(lower * upper) if lower > 0 and upper > 0 else 0.0


def _energy_interval(
    fast: Mapping[str, float],
    slow: Mapping[str, float],
    settings: Mapping[str, Any],
) -> tuple[float, float]:
    hardware = settings["hardware"]
    assignment = assign_power_regime(hardware)
    if assignment.busy_power_range is None:
        raise ValueError("the training calculation requires a board-level power range")

    memory_range = settings["power_ranges"]["memory"]
    communication_range = settings["power_ranges"]["communication"]
    gap_range = assignment.gap_power_range
    busy_range = assignment.busy_power_range
    rated_power = float(hardware["board_power_w"])

    lower = rated_power * (
        busy_range[0] * fast["compute_rail_seconds"]
        + float(memory_range[0]) * fast["memory_rail_seconds"]
        + gap_range[0] * fast["gap_rail_seconds"]
        + float(communication_range[0]) * fast["communication_rail_seconds"]
    )
    upper = rated_power * (
        busy_range[1] * slow["compute_rail_seconds"]
        + float(memory_range[1]) * slow["memory_rail_seconds"]
        + gap_range[1] * slow["gap_rail_seconds"]
        + float(communication_range[1]) * slow["communication_rail_seconds"]
    )
    return lower, upper


def predict_training_configuration(
    configuration: Mapping[str, Any],
    settings: Mapping[str, Any],
) -> dict[str, float | str]:
    """Generate one FSDP prediction without using measured runtime or energy."""
    allowed_fields = {
        "configuration_id",
        "model",
        "workload",
        "nproc",
        "checkpointing",
        "batch_per_gpu",
        "latent_tokens",
        "text_tokens",
    }
    unexpected = set(configuration) - allowed_fields
    if unexpected:
        raise ValueError(
            "training predictor received non-feature fields: " f"{sorted(unexpected)}"
        )
    model_name = str(configuration["model"])
    model = settings["models"][model_name]
    ranges = settings["runtime_ranges"]
    latency_ranges = settings["interconnect"]["latency_seconds"]
    process_count = int(configuration["nproc"])
    latency = latency_ranges.get(str(process_count), [0.0, 0.0])

    fast = _predict_corner(
        configuration,
        model,
        settings,
        efficiency=float(ranges["compute_efficiency"][1]),
        bandwidth_fraction=float(ranges["memory_bandwidth_fraction"][1]),
        launch_seconds=float(ranges["launch_seconds"][0]),
        latency_seconds=float(latency[0]),
        concurrent_backward_collectives=True,
    )
    slow = _predict_corner(
        configuration,
        model,
        settings,
        efficiency=float(ranges["compute_efficiency"][0]),
        bandwidth_fraction=float(ranges["memory_bandwidth_fraction"][0]),
        launch_seconds=float(ranges["launch_seconds"][1]),
        latency_seconds=float(latency[1]),
        concurrent_backward_collectives=False,
    )

    energy_lower_per_gpu, energy_upper_per_gpu = _energy_interval(fast, slow, settings)
    total_gpus = process_count
    energy_lower = total_gpus * energy_lower_per_gpu
    energy_upper = total_gpus * energy_upper_per_gpu

    return {
        "configuration_id": str(configuration["configuration_id"]),
        "predicted_step_ms_lower": 1000.0 * fast["step_seconds"],
        "predicted_step_ms": 1000.0
        * _geometric_midpoint(fast["step_seconds"], slow["step_seconds"]),
        "predicted_step_ms_upper": 1000.0 * slow["step_seconds"],
        "predicted_energy_j_lower": energy_lower,
        "predicted_energy_j": _geometric_midpoint(energy_lower, energy_upper),
        "predicted_energy_j_upper": energy_upper,
        "modeled_step_flops": fast["step_flops"],
    }
