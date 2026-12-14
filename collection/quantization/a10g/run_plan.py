"""Run the nine TensorRT cases and one three-condition eager measurement."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
TRT = HERE / "trt"


def commands(plan):
    exported = set()
    for cell in plan["tensorrt"]:
        workload = cell["workload"]
        onnx = TRT / "onnx" / f"{workload}.onnx"
        engine = TRT / "engines" / (cell["cell_id"] + ".plan")
        if workload not in exported:
            yield [TRT / "export_onnx_a10g.py", workload, onnx]
            exported.add(workload)
        yield [TRT / "build_int8_forced_a10g.py", onnx, engine, cell["family"], cell["mode"]]
        yield [TRT / "measure_trt_a10g.py", engine, cell["cell_id"], cell["family"],
               cell["model"], cell["l"], cell["steps"]]
    yield [HERE / "measure_eager_a10g.py", plan["eager"]["workload"]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    plan = json.loads((HERE.parent / "runplan_quant_a10g.json").read_text(encoding="utf-8"))
    if not args.dry_run:
        import a10g_quant_lib as quant
        if any(item["rc"] for item in quant.lock_clocks()):
            raise RuntimeError("A10G clock lock failed")
        (TRT / "engines").mkdir(exist_ok=True)
    for command in commands(plan):
        cmd = [sys.executable, "-B", *map(str, command)]
        print(subprocess.list2cmdline(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
