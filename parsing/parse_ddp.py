from parsing.records import run_parser


FIELDS = (
    "configuration_id", "model", "workload", "nproc", "parameters",
    "measured_compute_ms", "measured_energy_j_per_step",
)


if __name__ == "__main__":
    raise SystemExit(run_parser(FIELDS, "configuration_id"))
