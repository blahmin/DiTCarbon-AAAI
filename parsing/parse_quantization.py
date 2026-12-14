from parsing.records import run_parser


FIELDS = (
    "device", "model", "backend", "batch", "g", "head_dim", "l", "m",
    "measured_energy_J", "measured_runtime_s", "recipe", "steps",
    "workload_key", "fused", "cell_id",
)


if __name__ == "__main__":
    raise SystemExit(run_parser(FIELDS, "cell_id"))
