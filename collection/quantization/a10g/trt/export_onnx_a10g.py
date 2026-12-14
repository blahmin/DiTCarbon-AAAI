import sys
from pathlib import Path
import torch

SUPPORT_DIR = Path(__file__).resolve().parents[3] / "support"
MODEL = sys.argv[1]
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(f"onnx/{MODEL}.onnx")
OUT.parent.mkdir(parents=True, exist_ok=True)


def export_dit512():
    from diffusers import DiTPipeline
    pipe = DiTPipeline.from_pretrained("facebook/DiT-XL-2-512", torch_dtype=torch.float16)
    m = pipe.transformer.eval()

    class Wrap(torch.nn.Module):
        def __init__(self, m): super().__init__(); self.m = m
        def forward(self, hidden_states, timestep, class_labels):
            return self.m(hidden_states=hidden_states, timestep=timestep,
                          class_labels=class_labels, return_dict=False)[0]
    w = Wrap(m).eval()
    h = torch.randn(2, 4, 64, 64, dtype=torch.float16)      # 512^2 -> 64x64 latent -> 1024 tokens
    t = torch.tensor([500, 500], dtype=torch.long)
    c = torch.tensor([207, 1000], dtype=torch.long)          # class + null-class
    with torch.no_grad():
        ref = w(h, t, c); print("torch fwd OK:", tuple(ref.shape), ref.dtype)
    torch.onnx.export(w, (h, t, c), str(OUT),
                      input_names=["hidden_states", "timestep", "class_labels"],
                      output_names=["sample"], opset_version=17,
                      do_constant_folding=True, dynamic_axes=None, dynamo=False)


def export_pixart512():
    from diffusers import Transformer2DModel
    checkpoint = "PixArt-alpha/PixArt-Sigma-XL-2-512-MS"
    try:
        tr = Transformer2DModel.from_pretrained(
            checkpoint,
            subfolder="transformer",
            torch_dtype=torch.float16,
        ).to("cuda").eval()
    except Exception as error:
        raise RuntimeError(
            f"failed to load requested PixArt-Sigma checkpoint {checkpoint}"
        ) from error
    print("loaded", checkpoint)

    class Wrap(torch.nn.Module):
        def __init__(self, m): super().__init__(); self.m = m
        def forward(self, hidden_states, encoder_hidden_states, timestep, encoder_attention_mask):
            return self.m(hidden_states=hidden_states, encoder_hidden_states=encoder_hidden_states,
                          timestep=timestep, encoder_attention_mask=encoder_attention_mask,
                          added_cond_kwargs={}, return_dict=False)[0]
    w = Wrap(tr).eval()
    h = torch.randn(2, 4, 64, 64, dtype=torch.float16, device="cuda")
    ehs = torch.randn(2, 120, 4096, dtype=torch.float16, device="cuda")   # 120 text tokens, T5-XXL dim
    t = torch.tensor([500, 500], dtype=torch.long, device="cuda")
    mask = torch.ones(2, 120, dtype=torch.long, device="cuda")
    with torch.no_grad():
        ref = w(h, ehs, t, mask); print("torch fwd OK:", tuple(ref.shape), ref.dtype)
    torch.onnx.export(w, (h, ehs, t, mask), str(OUT),
                      input_names=["hidden_states", "encoder_hidden_states", "timestep", "encoder_attention_mask"],
                      output_names=["sample"], opset_version=17,
                      do_constant_folding=True, dynamic_axes=None, dynamo=False)


def export_latte512(use_dynamo=False):
    sys.path.insert(0, str(SUPPORT_DIR))
    from ditcarbon.training.model_builder import LatteModel
    SPEC = dict(num_attention_heads=12, attention_head_dim=64, depth=12, f=4,
                time_embed_dim=768,
                latte_token_split={4096: [16, 256]})
    d = SPEC["num_attention_heads"] * SPEC["attention_head_dim"]
    L = 4096
    m = LatteModel(SPEC).to("cuda").half().eval()
    m._split = lambda _L: (16, 256)   # pin T=16,S=256 for the static export
    print("built LatteModel Latte-B/2 d=", d, "depth=", SPEC["depth"], "L=", L)

    class Wrap(torch.nn.Module):
        def __init__(s, mm): super().__init__(); s.m = mm
        def forward(s, hidden_states, t_emb): return s.m(hidden_states, t_emb)
    w = Wrap(m).eval()
    hs = torch.randn(2, L, d, dtype=torch.float16, device="cuda")
    te = torch.randn(2, d, dtype=torch.float16, device="cuda")
    with torch.no_grad():
        ref = w(hs, te); print("torch fwd OK:", tuple(ref.shape), ref.dtype)
    kw = dict(input_names=["hidden_states", "t_emb"], output_names=["sample"], opset_version=17)
    if use_dynamo:
        torch.onnx.export(w, (hs, te), str(OUT), dynamo=True, **kw)
    else:
        torch.onnx.export(w, (hs, te), str(OUT), do_constant_folding=True, dynamic_axes=None, dynamo=False, **kw)


if MODEL == "dit512":
    export_dit512()
elif MODEL == "pixart512":
    export_pixart512()
elif MODEL == "latte512":
    try:
        export_latte512(False)
    except Exception as e:
        print("torchscript export failed (%s); retrying dynamo" % type(e).__name__)
        export_latte512(True)
else:
    raise SystemExit("unknown model %r (dit512|pixart512|latte512)" % MODEL)

print("ONNX written:", OUT, "size(MB):", round(OUT.stat().st_size / 1e6, 1))
import onnx
from collections import Counter
mdl = onnx.load(str(OUT))
op = Counter(n.op_type for n in mdl.graph.node)
print("nodes:", len(mdl.graph.node), "MatMul:", op.get("MatMul", 0), "Gemm:", op.get("Gemm", 0))
