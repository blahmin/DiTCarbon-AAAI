"""Launch the published V100 cells and their shared single-GPU controls."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def commands(group, out):
    if group == "inference":
        folder = HERE / "multi_gpu"
        cells = json.loads((folder / "runplan.json").read_text(encoding="utf-8"))
        encoded = set()
        for i, cell in enumerate(cells, 1):
            model = cell["model"]
            args = [folder / "run_inference_e2e.py", "--basename", f"inference_{i:02d}"]
            for key in ("model", "mode", "batch", "height", "width", "frames", "steps", "guidance", "gens"):
                args.extend(["--" + key, cell[key]])
            if model != "DiT-XL/2-512":
                embeds = out / (model + ".pt")
                if model not in encoded:
                    yield 0, [folder / "encode_prompts.py", "--model", model, "--out", embeds]
                    encoded.add(model)
                args.extend(["--embeds", embeds])
            yield cell["nproc"], args
    else:
        folder = HERE / "training"
        cells = json.loads((folder / "configs/matrix.json").read_text(encoding="utf-8"))
        for cell in cells:
            if cell["regime"] != group:
                continue
            script = "run_trace.py" if group == "fsdp" else "run_ddp_trace.py"
            args = [folder / script, "--model", cell["model"], "--workload", cell["workload"],
                    "--batch-per-gpu", cell["batch_per_gpu"], "--basename", cell["configuration_id"],
                    "--warmup", cell["warmup_steps"], "--measured", cell["measured_steps"],
                    "--checkpointing", "on" if cell["checkpointing"] else "off"]
            if group == "fsdp":
                args.extend(["--workload-contract", "v100_training"])
            yield cell["nproc"], args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("inference", "fsdp", "ddp"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    out = args.out_dir.resolve()
    for ranks, command in commands(args.group, out):
        cmd = [sys.executable, "-B"]
        if ranks:
            cmd.extend(["-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={ranks}"])
            command.extend(["--nproc", ranks, "--out-dir", out])
        cmd.extend(map(str, command))
        print(subprocess.list2cmdline(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
