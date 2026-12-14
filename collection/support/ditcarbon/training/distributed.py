from __future__ import annotations

from datetime import timedelta
import os


DEFAULT_TIMEOUT_SEC = 90
TIMEOUT_ENV = "DITCARBON_DIST_TIMEOUT_SEC"


def distributed_timeout_seconds() -> int:
    raw = os.environ.get(TIMEOUT_ENV, str(DEFAULT_TIMEOUT_SEC))
    try:
        timeout = int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{TIMEOUT_ENV} must be an integer number of seconds, got {raw!r}") from exc
    if timeout < 1:
        raise RuntimeError(f"{TIMEOUT_ENV} must be >= 1 second, got {timeout}")
    return timeout


def init_distributed(local_rank: int | None = None):
    import torch
    import torch.distributed as dist

    lr = int(os.environ.get("LOCAL_RANK", 0)) if local_rank is None else int(local_rank)
    # Set the device before init so NCCL binds to the correct GPU.
    if torch.cuda.is_available():
        torch.cuda.set_device(lr)

    # Defensive defaults for a direct (non-torchrun) single-process launch.
    # torchrun already exports these; setdefault never overrides them.
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", str(lr))

    if not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        timeout = timedelta(seconds=distributed_timeout_seconds())
        dist.init_process_group(backend=backend, timeout=timeout)
    return dist.get_rank(), dist.get_world_size(), lr


def require_process_group() -> None:
    import torch.distributed as dist
    if not dist.is_initialized():
        raise RuntimeError(
            "FSDP/DDP requires an initialized process group; call init_distributed() "
            "first (the harness does this at process start, before any FSDP wrap)."
        )


def cleanup_distributed() -> None:
    import torch.distributed as dist
    if dist.is_initialized():
        try:
            dist.barrier()
        except Exception as error:
            raise RuntimeError("collection operation failed") from error
        dist.destroy_process_group()
