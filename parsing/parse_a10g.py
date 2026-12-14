from parsing.parse_inference_e2e import FIELDS
from parsing.records import run_parser


if __name__ == "__main__":
    raise SystemExit(run_parser(FIELDS, "cell_id"))
