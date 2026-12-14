from __future__ import annotations
import numpy as np
import tensorrt as trt
import torch

_LOGGER = trt.Logger(trt.Logger.WARNING)

_TRT2TORCH = {
    trt.DataType.FLOAT: torch.float32,
    trt.DataType.HALF: torch.float16,
    trt.DataType.INT8: torch.int8,
    trt.DataType.INT32: torch.int32,
    trt.DataType.BOOL: torch.bool,
}
for _n in ("INT64", "BF16", "UINT8"):
    _d = getattr(trt.DataType, _n, None)
    if _d is not None:
        _TRT2TORCH[_d] = {"INT64": torch.int64, "BF16": torch.bfloat16, "UINT8": torch.uint8}[_n]


def load_engine(path):
    runtime = trt.Runtime(_LOGGER)
    with open(path, "rb") as f:
        engine = runtime.deserialize_cuda_engine(f.read())
    if engine is None:
        raise RuntimeError(f"failed to deserialize engine: {path}")
    return runtime, engine


def _io_names(engine):
    ins, outs = [], []
    for i in range(engine.num_io_tensors):
        n = engine.get_tensor_name(i)
        (ins if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT else outs).append(n)
    return ins, outs


def alloc_io(engine, context):
    bufs = {}
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        shape = tuple(engine.get_tensor_shape(name))
        dtype = _TRT2TORCH[engine.get_tensor_dtype(name)]
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            context.set_input_shape(name, shape)
            if dtype in (torch.float32, torch.float16, torch.bfloat16):
                t = torch.randn(shape, dtype=dtype, device="cuda")
            else:  # int/bool inputs (timestep, class_labels, mask): safe in-range const
                t = torch.ones(shape, dtype=dtype, device="cuda")
        else:
            t = torch.empty(shape, dtype=dtype, device="cuda")
        context.set_tensor_address(name, int(t.data_ptr()))
        bufs[name] = t
    return bufs


def time_engine(engine, warmup=50, iters=300):
    context = engine.create_execution_context()
    bufs = alloc_io(engine, context)  # noqa: F841 (kept alive)
    stream = torch.cuda.current_stream()
    sh = stream.cuda_stream

    for _ in range(warmup):
        context.execute_async_v3(sh)
    torch.cuda.synchronize()

    times_ms = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record(stream)
        context.execute_async_v3(sh)
        e.record(stream)
        torch.cuda.synchronize()
        times_ms.append(s.elapsed_time(e))
    a = np.asarray(times_ms)
    return dict(latency_median_ms=float(np.median(a)), latency_mean_ms=float(a.mean()),
                latency_p99_ms=float(np.percentile(a, 99)), latency_min_ms=float(a.min()),
                iters=iters, warmup=warmup)


def run_n(engine, context, bufs, n):
    sh = torch.cuda.current_stream().cuda_stream
    for _ in range(n):
        context.execute_async_v3(sh)


def layer_info_json(engine, context=None):
    insp = engine.create_engine_inspector()
    if context is not None:
        try:
            insp.execution_context = context
        except Exception as error:
            raise RuntimeError("collection operation failed") from error
    return insp.get_engine_information(trt.LayerInformationFormat.JSON)


def engine_size_mb(path):
    import os
    return round(os.path.getsize(path) / 1e6, 1)
