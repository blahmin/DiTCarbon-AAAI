"""Local single-GPU A100 PCIe 40 GB training benchmark runner.

Invokes collection/training/run_trace.py for DiT-B/2, DiT-L/2, and CogVideoX-2B
(three seeds each, 40 warmup + 300 measured steps, synchronized protocol).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
COLLECTION_ROOT = HERE.parent
REPO_ROOT = COLLECTION_ROOT.parent
MANIFEST_PATH = HERE / "manifest.json"
TRACE_SCRIPT = COLLECTION_ROOT / "training" / "run_trace.py"


def build_command(cell: dict, seed: int, out_dir: Path, manifest: dict) -> list[str]:
    return [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node=1",
        str(TRACE_SCRIPT),
        "--model",
        cell["model"],
        "--workload",
        cell["workload"],
        "--nproc",
        "1",
        "--checkpointing",
        "off",
        "--regime",
        manifest["regime"],
        "--run-mode",
        "steady",
        "--warmup",
        str(manifest["warmup_steps"]),
        "--measured",
        str(manifest["measured_steps"]),
        "--batch-per-gpu",
        str(cell["batch_per_gpu"]),
        "--measurement-protocol",
        manifest["measurement_protocol"],
        "--workload-contract",
        manifest["workload_contract"],
        "--seed",
        str(seed),
        "--require-total-energy-counter",
        "--out-dir",
        str(out_dir.resolve()),
        "--basename",
        f"{cell['configuration_id']}-primary-{seed}",
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        default="collection_outputs/a100_training",
        help="Output directory for trace summaries and step logs.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without launching GPU measurements.",
    )
    args = parser.parse_args()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    for cell in manifest["cells"]:
        for seed in manifest["seeds"]:
            cmd = build_command(cell, seed, out_dir, manifest)
            if args.dry_run:
                print(" ".join(cmd))
            else:
                out_dir.mkdir(parents=True, exist_ok=True)
                subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
