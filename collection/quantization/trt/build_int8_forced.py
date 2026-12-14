import json
import sys

import numpy as np
import tensorrt as trt

ONNX = sys.argv[1]
OUT = sys.argv[2]
FAMILY = sys.argv[3]
MODE = sys.argv[4] if len(sys.argv) > 4 else "linear"
WS = int(sys.argv[5]) if len(sys.argv) > 5 else 24
SCALE = float(sys.argv[6]) if len(sys.argv) > 6 else 0.05
LOG = trt.Logger(trt.Logger.WARNING)
STRONG = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)

# GEMM name patterns per family (matches the declared quantized layer set:
# linear = proj+MLP == all_linears, mlp = the two MLP GEMMs).
PATTERNS = {
    "dit":    dict(LIN=["to_q", "to_k", "to_v", "to_out", "ff/net.0", "ff/net.2",
                        "ff.net.0", "ff.net.2"],
                   MLP=["ff/net.0", "ff/net.2", "ff.net.0", "ff.net.2"]),
    "pixart": dict(LIN=["to_q", "to_k", "to_v", "to_out", "ff/net.0", "ff/net.2",
                        "ff.net.0", "ff.net.2"],
                   MLP=["ff/net.0", "ff/net.2", "ff.net.0", "ff.net.2"]),
    "latte":  dict(LIN=["qkv", "proj", "fc1", "fc2"], MLP=["fc1", "fc2"]),
}
LIN = PATTERNS[FAMILY]["LIN"]
MLP = PATTERNS[FAMILY]["MLP"]


def is_lin(nm):
    n = nm.lower()
    return any(p.lower() in n for p in LIN)


def is_mlp(nm):
    n = nm.lower()
    return any(p.lower() in n for p in MLP)


builder = trt.Builder(LOG)
network = builder.create_network(STRONG)
parser = trt.OnnxParser(network, LOG)
# parse_from_file resolves external-data tensors relative to the model path
if not parser.parse_from_file(ONNX):
    for i in range(parser.num_errors):
        print("PARSE ERR:", parser.get_error(i))
    sys.exit(1)

MM = trt.LayerType.MATRIX_MULTIPLY
mm_layers = [network.get_layer(i) for i in range(network.num_layers)
             if network.get_layer(i).type == MM]

if MODE == "list":
    print(f"{len(mm_layers)} MATRIX_MULTIPLY layers. sample names:")
    for L in mm_layers[:120]:
        print("   ", L.name)
    sys.exit(0)


def want(nm):
    if MODE == "all":
        return True
    if MODE == "linear":
        return is_lin(nm)
    if MODE == "mlp":
        return is_mlp(nm)
    return False


def qdq(tensor, nm):
    s = network.add_constant((1,), np.array([SCALE], np.float32)).get_output(0)
    q = network.add_quantize(tensor, s, trt.int8)
    q.name = nm + "_Q"
    dq = network.add_dequantize(q.get_output(0), s, tensor.dtype)
    dq.name = nm + "_DQ"
    return dq.get_output(0)


forced = 0
if MODE != "fp16":
    for L in mm_layers:
        if not want(L.name):
            continue
        for idx in range(L.num_inputs):
            src = L.get_input(idx)
            if src is None or src.dtype not in (trt.float16, trt.float32):
                continue
            L.set_input(idx, qdq(src, f"{L.name}_in{idx}"))
        forced += 1
    print(f"forced INT8 Q/DQ on {forced}/{len(mm_layers)} MatMul layers "
          f"(family={FAMILY} mode={MODE})")
    if forced == 0:
        print("WARNING: 0 layers matched — run mode=list and fix PATTERNS "
              "before building INT8 (a 0-forced 'INT8' engine is just fp16).")
        sys.exit(3)
else:
    print(f"FP16 baseline (strongly-typed, no Q/DQ); {len(mm_layers)} MatMul "
          f"layers stay fp16")

config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, WS << 30)
config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
print(f"building {'FP16' if MODE == 'fp16' else 'INT8-' + MODE} engine "
      f"(ws={WS}GB) ...")
ser = builder.build_serialized_network(network, config)
if ser is None:
    print("BUILD FAILED")
    sys.exit(2)
with open(OUT, "wb") as f:
    f.write(ser)
nbytes = ser.nbytes if hasattr(ser, "nbytes") else len(bytes(ser))
print("WROTE engine:", OUT, "size(MB):", round(nbytes / 1e6, 1))

# Export per-layer dispatch metadata JSON.
try:
    rt = trt.Runtime(LOG)
    eng = rt.deserialize_cuda_engine(ser)
    insp = eng.create_engine_inspector()
    info = insp.get_engine_information(trt.LayerInformationFormat.JSON)
    lp = OUT + ".layers.json"
    with open(lp, "w") as f:
        f.write(info if isinstance(info, str) else json.dumps(info))
    print("WROTE layer info:", lp)
except Exception as e:
    print("layer-info dump skipped:", type(e).__name__, e)
