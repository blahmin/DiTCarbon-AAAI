from parsing.records import run_parser


FIELDS = (
    "cell_id", "workload_id", "device", "model", "media", "height", "width",
    "frames", "steps", "batch", "measured_runtime_s",
    "measured_denoiser_runtime_s", "measured_energy_wh",
    "measured_average_power_w",
)


if __name__ == "__main__":
    raise SystemExit(run_parser(FIELDS, "cell_id"))
