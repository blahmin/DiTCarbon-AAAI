"""Standard-library utilities for the held-out model-family L40S harness."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CORE_PINS = {
    "torch": "2.11.0+cu128",
    "diffusers": "0.39.0",
    "transformers": "5.13.0",
    "peft": "0.19.1",
    "safetensors": "0.8.0",
}


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def source_hashes():
    paths = [
        *ROOT.glob("*.py"),
        *ROOT.glob("prediction_configs/**/*.json"),
    ]
    return {p.relative_to(ROOT).as_posix(): file_hash(p) for p in sorted(paths)}


def freeze_payload(plan, revisions, sources=None):
    return {
        "plan": plan,
        "revisions": revisions,
        "sources": source_hashes() if sources is None else sources,
    }


def verify_freeze(freeze):
    if digest(freeze["payload"]) != freeze["sha256"]:
        raise ValueError("Freeze content hash mismatch")
    if freeze["payload"]["sources"] != source_hashes():
        raise ValueError("Harness changed after freeze; use a new output directory.")


def result_path(out, cell):
    return Path(out) / "results" / (cell["cell_id"] + ".json")


def prepare_configs(manifest, snapshot, folder):
    """Verify pinned upstream bytes before preparing temporary graph inputs."""
    originals = manifest.get("upstream_sha256_before_sanitization", {})
    for name, expected in manifest["files"].items():
        source = snapshot / name
        if file_hash(source) != originals.get(name, expected):
            raise ValueError(f"Upstream hash mismatch for {manifest['repo']}/{name}")
        target = folder / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if name in originals:
            config = read_json(source)
            del config["_name_or_path"]
            atomic_json(target, config)
        else:
            target.write_bytes(source.read_bytes())
        if file_hash(target) != expected:
            raise ValueError(f"Graph config hash mismatch for {name}")
