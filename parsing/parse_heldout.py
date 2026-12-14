from parsing.records import run_parser


FIELDS = (
    "cell_id", "model", "model_key", "media",
    "height", "width", "frames", "steps",
    "sample", "seed", "runtime_s", "total_energy_J",
    "total_energy_Wh",
)


if __name__ == "__main__":
    raise SystemExit(run_parser(FIELDS, ("cell_id", "sample")))
