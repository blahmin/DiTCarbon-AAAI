from parsing.records import run_parser


FIELDS = (
    "configuration_id", "arm", "model", "batch", "nproc", "height",
    "measured_energy_j_per_output_n1", "measured_energy_j_per_output_n",
    "workload_n1_id", "workload_n_id",
)


if __name__ == "__main__":
    raise SystemExit(run_parser(FIELDS, "configuration_id"))
