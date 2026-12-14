from parsing.records import run_parser


FIELDS = (
    "configuration_id", "model", "workload", "nproc",
    "checkpointing", "batch_per_gpu", "latent_tokens", "text_tokens",
    "height", "width", "frames", "precision",
    "warmup_steps", "measured_steps", "seed", "actual_parameters",
    "energy_window_j_total", "measured_energy_j_per_step", "measured_step_ms_mean", "measured_step_ms_std",
    "measured_step_ms_median",
)


if __name__ == "__main__":
    raise SystemExit(run_parser(FIELDS, ("configuration_id", "seed")))
