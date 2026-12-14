from __future__ import annotations

import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
SUPPORT_DIR = HERE.parents[1] / "support"
sys.path.insert(0, str(SUPPORT_DIR))

WORKLOAD = sys.argv[1]
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE.parent / "onnx" / f"{WORKLOAD}.onnx"
OUT.parent.mkdir(parents=True, exist_ok=True)


def _export(wrap, args, input_names, output_names=("sample",)):
    with torch.no_grad():
        ref = wrap(*args)
        print("torch fwd OK:", tuple(ref.shape), ref.dtype)
    torch.onnx.export(wrap, args, str(OUT), input_names=list(input_names),
                      output_names=list(output_names), opset_version=17,
                      do_constant_folding=True, dynamic_axes=None, dynamo=False)


def export_dit512():
    from diffusers import DiTPipeline
    pipe = DiTPipeline.from_pretrained("facebook/DiT-XL-2-512",
                                       torch_dtype=torch.float16)
    m = pipe.transformer.to("cuda").eval()

    class Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__(); self.m = m
        def forward(self, hidden_states, timestep, class_labels):
            return self.m(hidden_states=hidden_states, timestep=timestep,
                          class_labels=class_labels, return_dict=False)[0]
    h = torch.randn(2, 4, 64, 64, dtype=torch.float16, device="cuda")
    t = torch.tensor([500, 500], dtype=torch.long, device="cuda")
    c = torch.tensor([207, 1000], dtype=torch.long, device="cuda")
    _export(Wrap(m).eval(), (h, t, c),
            ("hidden_states", "timestep", "class_labels"))


def _export_pixart(checkpoint, latent_hw, m_tokens):
    from diffusers import Transformer2DModel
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
        def __init__(self, m):
            super().__init__(); self.m = m
        def forward(self, hidden_states, encoder_hidden_states, timestep,
                    encoder_attention_mask):
            return self.m(hidden_states=hidden_states,
                          encoder_hidden_states=encoder_hidden_states,
                          timestep=timestep,
                          encoder_attention_mask=encoder_attention_mask,
                          added_cond_kwargs={"resolution": None,
                                             "aspect_ratio": None},
                          return_dict=False)[0]
    hw = latent_hw
    h = torch.randn(2, 4, hw, hw, dtype=torch.float16, device="cuda")
    ehs = torch.randn(2, m_tokens, 4096, dtype=torch.float16, device="cuda")
    t = torch.tensor([500, 500], dtype=torch.long, device="cuda")
    mask = torch.ones(2, m_tokens, dtype=torch.long, device="cuda")
    _export(Wrap(tr).eval(), (h, ehs, t, mask),
            ("hidden_states", "encoder_hidden_states", "timestep",
             "encoder_attention_mask"))


def export_pixart512():
    _export_pixart(
        "PixArt-alpha/PixArt-Sigma-XL-2-512-MS",
        64,
        120,
    )


def export_pixart1024():
    _export_pixart(
        "PixArt-alpha/PixArt-Sigma-XL-2-1024-MS",
        128,
        300,
    )


def export_latteB():
    from ditcarbon.training.model_builder import LatteModel
    SPEC = dict(num_attention_heads=12, attention_head_dim=64, depth=12, f=4,
                time_embed_dim=768,
                latte_token_split={4096: [16, 256]})
    d = SPEC["num_attention_heads"] * SPEC["attention_head_dim"]
    L = 4096
    m = LatteModel(SPEC).to("cuda").half().eval()
    m._split = lambda _L: (16, 256)  # Pin static (T=16, S=256) split for ONNX export.

    class Wrap(torch.nn.Module):
        def __init__(s, mm):
            super().__init__(); s.m = mm
        def forward(s, hidden_states, t_emb):
            return s.m(hidden_states, t_emb)
    hs = torch.randn(2, L, d, dtype=torch.float16, device="cuda")
    te = torch.randn(2, d, dtype=torch.float16, device="cuda")
    _export(Wrap(m).eval(), (hs, te), ("hidden_states", "t_emb"))


EXPORTERS = {"dit512": export_dit512, "pixart512": export_pixart512,
             "pixart1024": export_pixart1024, "latteB": export_latteB}

if WORKLOAD not in EXPORTERS:
    raise SystemExit(f"unknown workload {WORKLOAD!r} (choose {list(EXPORTERS)})")
EXPORTERS[WORKLOAD]()

print("ONNX written:", OUT, "size(MB):", round(OUT.stat().st_size / 1e6, 1))
import onnx
from collections import Counter
mdl = onnx.load(str(OUT), load_external_data=False)
op = Counter(n.op_type for n in mdl.graph.node)
print("nodes:", len(mdl.graph.node), "MatMul:", op.get("MatMul", 0),
      "Gemm:", op.get("Gemm", 0))
