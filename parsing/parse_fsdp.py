from parsing.records import run_parser


FIELDS = (
    "configuration_id", "model", "workload", "nproc", "checkpointing",
    "batch_per_gpu", "latent_tokens", "text_tokens", "measured_step_ms",
    "measured_energy_j_per_step", "energy_boundary",
)


if __name__ == "__main__":
    raise SystemExit(run_parser(FIELDS, "configuration_id"))
