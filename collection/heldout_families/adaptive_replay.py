"""Bounded adaptive replay for separately metered short GPU stages."""
from __future__ import annotations

import math
from collections.abc import Callable


def normalize_authoritative_window(
        segment: dict, replay_count: int, calibration_attempts: int,
        calibration_windows: list[dict], minimum_window_s: float) -> dict:
    """Normalize only the final authoritative aggregate measurement."""
    aggregate_s = float(segment["window_s"])
    if aggregate_s < minimum_window_s:
        raise RuntimeError(
            f"authoritative replay window {aggregate_s:.6f}s did not reach "
            f"{minimum_window_s:.6f}s")
    out = dict(segment)
    out.update({
        "actual_replay_count": replay_count,
        "n_encode_repeats": replay_count,
        "replay_window_minimum_s": minimum_window_s,
        "aggregate_measured_duration_s": aggregate_s,
        "raw_window_s": aggregate_s,
        "aggregate_energy_counter_J": segment.get("energy_counter_J"),
        "raw_energy_counter_J": segment.get("energy_counter_J"),
        "aggregate_energy_trapezoid_J": segment.get("energy_trapezoid_J"),
        "calibration_attempts": calibration_attempts,
        "calibration_windows": calibration_windows,
    })
    for key in ("window_s", "energy_counter_J", "energy_trapezoid_J"):
        if out.get(key) is not None:
            out[key] = out[key] / replay_count
    out["per_generation_duration_s"] = out["window_s"]
    out["per_generation_energy_counter_J"] = out.get("energy_counter_J")
    out["per_generation_energy_trapezoid_J"] = out.get("energy_trapezoid_J")
    return out


def measure_adaptive_replay(
        measure_window: Callable[[int], dict], initial_replay_count: int, *,
        stage_name: str, minimum_window_s: float = 1.0,
        target_window_s: float = 1.25, max_attempts: int = 5,
        max_replay_count: int = 65536) -> dict:
    """Increase replay count until a fresh aggregate window clears the floor.

    Each ``measure_window`` call must create a new energy window. Sub-minimum
    calls are calibration attempts and are excluded from returned quantities.
    """
    if minimum_window_s <= 0 or target_window_s < minimum_window_s:
        raise ValueError("invalid replay window thresholds")
    if max_attempts < 1 or max_replay_count < 1:
        raise ValueError("invalid replay bounds")
    replay_count = max(1, int(initial_replay_count))
    if replay_count > max_replay_count:
        raise RuntimeError(
            f"{stage_name} initial replay count {replay_count} exceeds "
            f"bound {max_replay_count}")

    calibration_windows = []
    for attempt in range(max_attempts):
        segment = measure_window(replay_count)
        duration_s = float(segment.get("window_s", 0.0))
        if not math.isfinite(duration_s) or duration_s <= 0:
            raise RuntimeError(
                f"{stage_name} replay attempt {attempt + 1} returned invalid "
                f"duration {duration_s!r}")
        if duration_s >= minimum_window_s:
            return normalize_authoritative_window(
                segment, replay_count, len(calibration_windows),
                calibration_windows, minimum_window_s)

        calibration_windows.append({
            "attempt": attempt + 1,
            "replay_count": replay_count,
            "aggregate_measured_duration_s": duration_s,
        })
        observed_per_replay_s = duration_s / replay_count
        next_count = max(
            replay_count + 1,
            int(math.ceil(target_window_s / observed_per_replay_s)),
        )
        if next_count > max_replay_count:
            raise RuntimeError(
                f"{stage_name} adaptive replay requires {next_count} repeats "
                f"after {attempt + 1} calibration attempts; bound is "
                f"{max_replay_count}")
        replay_count = next_count

    raise RuntimeError(
        f"{stage_name} adaptive replay failed to reach {minimum_window_s:.3f}s "
        f"after {max_attempts} attempts; last replay count was {replay_count}")
