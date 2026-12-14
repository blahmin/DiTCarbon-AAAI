import json
import sys
from collections import Counter


def _dt(io):
    return str(io.get("Datatype", io.get("Format/Datatype", ""))).lower()


def verify(path):
    d = json.loads(open(path).read())
    layers = d.get("Layers", d) if isinstance(d, dict) else d
    n_reformat = 0
    int8_out_tensors = 0
    int8_in_tensors = 0
    int8_compute = 0
    quant_kernels = 0          # myelin cast-to-int8 (the fused quant boundary analog)
    lt_hist = Counter()
    for L in layers:
        if not isinstance(L, dict):
            continue
        lt = str(L.get("LayerType", "")).lower()
        lt_hist[lt] += 1
        tac = str(L.get("TacticName", "") or L.get("Metadata", "")).lower()
        outs = L.get("Outputs", []) or []
        ins = L.get("Inputs", []) or []
        if lt == "reformat":
            n_reformat += 1
        n_i8_out = sum(1 for o in outs if "int8" in _dt(o))
        n_i8_in = sum(1 for x in ins if "int8" in _dt(x))
        int8_out_tensors += n_i8_out
        int8_in_tensors += n_i8_in
        # fused quantize boundary: a kernel that writes an int8 tensor from a non-int8 input
        if n_i8_out and any("int8" not in _dt(x) for x in ins):
            quant_kernels += 1
        # INT8 compute: a gemm/fusion/kgen/cask consuming int8, or an imma/i8 tactic
        is_compute = lt in ("gemm", "fusion", "kgen", "cask", "matrixmultiply", "convolution")
        if is_compute and (n_i8_in or "imma" in tac or "i8" in tac or "int8" in tac):
            int8_compute += 1

    int8_any = int8_out_tensors + int8_in_tensors
    if int8_any == 0 and int8_compute == 0:
        verdict = "RED — no INT8 tensors/kernels (silent FP16 fallback)"
        mode = "FP16 (no int8)"
    else:
        # GREEN once INT8 is clearly the compute path (DiT MLP-only has 56+ INT8
        # GEMMs; Myelin fusion can hide intermediate INT8 tensors, so accept any of
        # the three INT8 signals). YELLOW = INT8 present but sparse (partial quantization).
        green = (int8_any >= 8 or int8_compute >= 6 or quant_kernels >= 6)
        verdict = "GREEN" if green else "YELLOW"
        # I/O-boundary reformats are O(1) even in FP16 baselines; standalone
        # quantization reformats scale with block count, so R <= 4 indicates fused quantization.
        if n_reformat <= 4:
            mode = f"fused (quant fused into myelin; R={n_reformat} I/O-boundary only)"
        else:
            mode = f"standalone_reformat (R={n_reformat})"
    return dict(path=path, n_layers=len(layers), layer_type_hist=dict(lt_hist),
                n_reformat=n_reformat, int8_out_tensors=int8_out_tensors,
                int8_in_tensors=int8_in_tensors, int8_compute_kernels=int8_compute,
                fused_quant_kernels=quant_kernels, verdict=verdict, execution_mode=mode)


if __name__ == "__main__":
    r = verify(sys.argv[1])
    print(f"{r['path']}")
    print(f"  layers={r['n_layers']}  INT8 tensors={r['int8_out_tensors']}out/{r['int8_in_tensors']}in  "
          f"INT8 compute kernels={r['int8_compute_kernels']}  fused-quant kernels={r['fused_quant_kernels']}")
    print(f"  Reformat layers R={r['n_reformat']}")
    print(f"  VERDICT: {r['verdict']}   EXECUTION MODE: {r['execution_mode']}")
    print(f"  LayerType hist: {r['layer_type_hist']}")
