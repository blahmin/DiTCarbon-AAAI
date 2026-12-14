from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class _Attention(nn.Module):
    def __init__(self, d, n_heads, head_dim, attn_type="softmax"):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.attn_type = attn_type
        self.qkv = nn.Linear(d, 3 * n_heads * head_dim, bias=True)
        self.proj = nn.Linear(n_heads * head_dim, d, bias=True)

    def forward(self, x):
        B, L, _ = x.shape
        qkv = self.qkv(x).reshape(B, L, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]            # (B, H, L, hd)
        if self.attn_type == "linear":
            # Linear attention: phi(x) = elu(x) + 1; O(L * hd^2) per head.
            qf = F.elu(q) + 1.0
            kf = F.elu(k) + 1.0
            kv = torch.einsum("bhld,bhle->bhde", kf, v)          # (B,H,hd,hd)
            z = 1.0 / (torch.einsum("bhld,bhd->bhl", qf, kf.sum(dim=2)) + 1e-6)
            out = torch.einsum("bhld,bhde,bhl->bhle", qf, kv, z)  # (B,H,L,hd)
        else:
            out = F.scaled_dot_product_attention(q, k, v)        # softmax / full-3D / joint
        out = out.transpose(1, 2).reshape(B, L, self.n_heads * self.head_dim)
        return self.proj(out)


class _CrossAttention(nn.Module):
    def __init__(self, d, n_heads, head_dim):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.q = nn.Linear(d, n_heads * head_dim, bias=True)
        self.kv = nn.Linear(d, 2 * n_heads * head_dim, bias=True)
        self.proj = nn.Linear(n_heads * head_dim, d, bias=True)

    def forward(self, x, context):
        B, L, _ = x.shape
        M = context.shape[1]
        q = self.q(x).reshape(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        kv = self.kv(context).reshape(B, M, 2, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(B, L, self.n_heads * self.head_dim)
        return self.proj(out)


class _MLP(nn.Module):
    def __init__(self, d, f, glu=False):
        super().__init__()
        hidden = int(round(f * d))
        self.glu = glu
        self.fc1 = nn.Linear(d, 2 * hidden if glu else hidden)
        self.fc2 = nn.Linear(hidden, d)
        self.act = nn.SiLU() if glu else nn.GELU()

    def forward(self, x):
        if self.glu:
            value, gate = self.fc1(x).chunk(2, dim=-1)
            return self.fc2(value * self.act(gate))
        return self.fc2(self.act(self.fc1(x)))


class DiTBlock(nn.Module):
    def __init__(self, spec):
        super().__init__()
        d = spec["num_attention_heads"] * spec["attention_head_dim"]
        n_heads = spec["num_attention_heads"]
        head_dim = spec["attention_head_dim"]
        self.d = d
        self.joint = int(spec.get("joint_attn", 0)) == 1
        self.cross = int(spec.get("c", 0)) == 1
        self.adaln = int(spec.get("a", 1)) == 1
        self.t_dim = int(spec.get("time_embed_dim", d))

        self.norm1 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.attn = _Attention(d, n_heads, head_dim, spec.get("attn_type", "softmax"))
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.mlp = _MLP(d, spec.get("f", 4), glu=(spec.get("ffn_type") == "glu"))
        if self.cross:
            self.norm_cross = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
            self.cross_attn = _CrossAttention(d, n_heads, head_dim)
        if self.adaln:
            n_ada = int(spec.get("n_adaln_per_block", 1))
            self.ada = nn.Sequential(nn.SiLU(), nn.Linear(self.t_dim, 6 * d * n_ada))
            self.n_ada = n_ada
        else:
            # ada_norm_single (PixArt): one shared modulation vector per block.
            self.shared_mod = nn.Parameter(torch.zeros(6, d))

    def forward(self, x, t_emb, context=None):
        if self.adaln:
            mod = self.ada(t_emb)[:, : 6 * self.d].reshape(-1, 6, self.d)
            sa_shift, sa_scale, sa_gate, mlp_shift, mlp_scale, mlp_gate = mod.unbind(1)
        else:
            m = self.shared_mod
            sa_shift, sa_scale, sa_gate, mlp_shift, mlp_scale, mlp_gate = (
                m[0].expand(x.shape[0], -1), m[1].expand(x.shape[0], -1),
                m[2].expand(x.shape[0], -1), m[3].expand(x.shape[0], -1),
                m[4].expand(x.shape[0], -1), m[5].expand(x.shape[0], -1),
            )

        h = _modulate(self.norm1(x), sa_shift, sa_scale)
        if self.joint and context is not None:
            # Joint attention: concat text + spatial, attend jointly, split back.
            M = context.shape[1]
            h = torch.cat([context, h], dim=1)
            a = self.attn(h)
            a = a[:, M:, :]
        else:
            a = self.attn(h)
        x = x + sa_gate.unsqueeze(1) * a

        if self.cross and context is not None:
            x = x + self.cross_attn(self.norm_cross(x), context)

        h = _modulate(self.norm2(x), mlp_shift, mlp_scale)
        x = x + mlp_gate.unsqueeze(1) * self.mlp(h)
        return x


class MMDiTBlock(nn.Module):
    def __init__(self, spec, dual_attention=False):
        super().__init__()
        d = spec["num_attention_heads"] * spec["attention_head_dim"]
        self.n_heads = spec["num_attention_heads"]
        self.head_dim = spec["attention_head_dim"]
        self.d = d
        self.t_dim = int(spec.get("time_embed_dim", d))
        self.norm_x = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.norm_c = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        # Separate image and text stream projections (s=1); joint attention operates on concatenated Q, K, V.
        inner = self.n_heads * self.head_dim
        self.qkv_x = nn.Linear(d, 3 * inner)
        self.proj_x = nn.Linear(inner, d)
        self.qkv_c = nn.Linear(d, 3 * inner)
        self.proj_c = nn.Linear(inner, d)
        self.mlp_x = _MLP(d, spec.get("f", 4))
        self.mlp_c = _MLP(d, spec.get("f", 4))
        self.ada_x = nn.Sequential(nn.SiLU(), nn.Linear(self.t_dim, 6 * d))
        self.ada_c = nn.Sequential(nn.SiLU(), nn.Linear(self.t_dim, 6 * d))
        self.dual_attention = dual_attention
        if dual_attention:
            self.norm_x2 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
            self.attn2 = _Attention(d, self.n_heads, self.head_dim, "softmax")  # image-only self-attn
            self.ada_x2 = nn.Sequential(nn.SiLU(), nn.Linear(self.t_dim, 3 * d))

    def _heads(self, t, B, L):
        return t.reshape(B, L, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(self, x, t_emb, context):
        mx = self.ada_x(t_emb).reshape(-1, 6, self.d)
        mc = self.ada_c(t_emb).reshape(-1, 6, self.d)
        xs, xc, xg, mlx_s, mlx_sc, mlx_g = mx.unbind(1)
        cs, cc, cg, mlc_s, mlc_sc, mlc_g = mc.unbind(1)

        hx = _modulate(self.norm_x(x), xs, xc)
        hc = _modulate(self.norm_c(context), cs, cc)
        B, Lx, _ = hx.shape
        Lc = hc.shape[1]
        qx, kx, vx = self.qkv_x(hx).chunk(3, dim=-1)
        qc, kc, vc = self.qkv_c(hc).chunk(3, dim=-1)
        q = torch.cat([self._heads(qx, B, Lx), self._heads(qc, B, Lc)], dim=2)
        k = torch.cat([self._heads(kx, B, Lx), self._heads(kc, B, Lc)], dim=2)
        v = torch.cat([self._heads(vx, B, Lx), self._heads(vc, B, Lc)], dim=2)
        a = F.scaled_dot_product_attention(q, k, v)
        a = a.transpose(1, 2).reshape(B, Lx + Lc, self.n_heads * self.head_dim)
        x = x + xg.unsqueeze(1) * self.proj_x(a[:, :Lx, :])
        context = context + cg.unsqueeze(1) * self.proj_c(a[:, Lx:, :])

        if self.dual_attention:
            s2, c2, g2 = self.ada_x2(t_emb).reshape(-1, 3, self.d).unbind(1)
            x = x + g2.unsqueeze(1) * self.attn2(_modulate(self.norm_x2(x), s2, c2))

        x = x + mlx_g.unsqueeze(1) * self.mlp_x(_modulate(self.norm_x(x), mlx_s, mlx_sc))
        context = context + mlc_g.unsqueeze(1) * self.mlp_c(_modulate(self.norm_c(context), mlc_s, mlc_sc))
        return x, context


class LatteBlock(nn.Module):
    def __init__(self, spec, mode):
        super().__init__()
        assert mode in ("spatial", "temporal")
        d = spec["num_attention_heads"] * spec["attention_head_dim"]
        n_heads = spec["num_attention_heads"]
        head_dim = spec["attention_head_dim"]
        self.d = d
        self.mode = mode
        self.t_dim = int(spec.get("time_embed_dim", d))
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.attn = _Attention(d, n_heads, head_dim, "softmax")
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.mlp = _MLP(d, spec.get("f", 4), glu=(spec.get("ffn_type") == "glu"))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(self.t_dim, 6 * d))

    def forward(self, x, t_emb, T, S):
        B = x.shape[0]
        d = self.d
        mod = self.ada(t_emb).reshape(-1, 6, d)
        sa_shift, sa_scale, sa_gate, mlp_shift, mlp_scale, mlp_gate = mod.unbind(1)

        h = _modulate(self.norm1(x), sa_shift, sa_scale)        # (B, T*S, d)
        if self.mode == "spatial":
            h = h.reshape(B, T, S, d).reshape(B * T, S, d)      # attend within each frame
            a = self.attn(h).reshape(B, T * S, d)
        else:  # temporal
            h = h.reshape(B, T, S, d).permute(0, 2, 1, 3).reshape(B * S, T, d)  # attend across frames
            a = self.attn(h).reshape(B, S, T, d).permute(0, 2, 1, 3).reshape(B, T * S, d)
        x = x + sa_gate.unsqueeze(1) * a

        h = _modulate(self.norm2(x), mlp_shift, mlp_scale)
        x = x + mlp_gate.unsqueeze(1) * self.mlp(h)
        return x


class DiTModel(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        self.d = spec["num_attention_heads"] * spec["attention_head_dim"]
        self.depth = int(spec["depth"])
        self.dual = int(spec.get("s", 0)) == 1
        self.t_dim = int(spec.get("time_embed_dim", self.d))
        self.needs_context = (
            self.dual or int(spec.get("c", 0)) == 1 or int(spec.get("joint_attn", 0)) == 1
        )
        self.t_embed = nn.Sequential(nn.Linear(self.t_dim, self.t_dim), nn.SiLU(),
                                     nn.Linear(self.t_dim, self.t_dim))
        # Learned positional-embedding table (SD3-style PatchEmbed.pos_embed):
        # (1, pos_embed_max_size^2, d). A real, FSDP-sharded parameter — the
        # dominant non-block param for SD3.5-Medium (~227M at 384). Models that
        # use fixed sin-cos pos embeds (DiT) or none simply omit the field.
        pe_max = spec.get("pos_embed_max_size")
        self.pos_embed = (
            nn.Parameter(torch.zeros(1, int(pe_max) ** 2, self.d)) if pe_max else None
        )
        if self.dual:
            # SD3.5-Medium (MMDiT-X): the first dual_attention_layers blocks include extra image-only self-attention.
            n_dual = int(spec.get("dual_attention_layers", 0) or 0)
            self.blocks = nn.ModuleList(
                [MMDiTBlock(spec, dual_attention=(i < n_dual)) for i in range(self.depth)]
            )
        else:
            self.blocks = nn.ModuleList([DiTBlock(spec) for _ in range(self.depth)])
        self.norm_out = nn.LayerNorm(self.d, elementwise_affine=False, eps=1e-6)
        self.head = nn.Linear(self.d, self.d)

    def forward(self, x, t_emb, context=None):
        t = self.t_embed(t_emb)
        if self.pos_embed is not None:
            x = x + self.pos_embed[:, : x.shape[1]]
        if self.dual:
            for blk in self.blocks:
                x, context = blk(x, t, context)
        else:
            for blk in self.blocks:
                x = blk(x, t, context if self.needs_context else None)
        return self.head(self.norm_out(x))


class LatteModel(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        self.d = spec["num_attention_heads"] * spec["attention_head_dim"]
        self.depth = int(spec["depth"])
        self.t_dim = int(spec.get("time_embed_dim", self.d))
        self.needs_context = False
        # {L -> (T, S)} from the spec (str keys in YAML -> int).
        raw = spec.get("latte_token_split", {}) or {}
        self.token_split = {int(k): (int(v[0]), int(v[1])) for k, v in raw.items()}
        self.t_embed = nn.Sequential(nn.Linear(self.t_dim, self.t_dim), nn.SiLU(),
                                     nn.Linear(self.t_dim, self.t_dim))
        # Alternate spatial / temporal blocks (variant-1): even=spatial, odd=temporal.
        self.blocks = nn.ModuleList(
            [LatteBlock(spec, "spatial" if i % 2 == 0 else "temporal") for i in range(self.depth)]
        )
        self.norm_out = nn.LayerNorm(self.d, elementwise_affine=False, eps=1e-6)
        self.head = nn.Linear(self.d, self.d)

    def _split(self, L: int):
        if L in self.token_split:
            return self.token_split[L]
        raise KeyError(
            f"LatteModel: latent token count {L} not in latte_token_split "
            f"{sorted(self.token_split)}. Add the (T,S) split for this workload to "
            f"the model's latte_token_split map.")

    def forward(self, x, t_emb, context=None):
        B, L, _ = x.shape
        T, S = self._split(L)
        t = self.t_embed(t_emb)
        for blk in self.blocks:
            x = blk(x, t, T, S)
        return self.head(self.norm_out(x))


def resolve_spec(spec_or_name) -> dict:
    if isinstance(spec_or_name, str):
        # Lazy imports so CPU-only utilities can resolve specs without importing torch.
        from ditcarbon.training.config_io import load_yaml
        from ditcarbon.training.registries import get_model
        return get_model(load_yaml("models.yaml"), spec_or_name)
    return spec_or_name


def build_model(spec_or_name, dtype=None) -> nn.Module:
    spec = resolve_spec(spec_or_name)
    if spec.get("attn_type") == "latte_factorized":
        model = LatteModel(spec)
    else:
        model = DiTModel(spec)
    if dtype is not None:
        model = model.to(dtype)
    return model


def synthetic_batch(spec_or_name, batch: int, seq_len: int, text_tokens: int,
                    device="cpu", dtype=torch.float32):
    spec = resolve_spec(spec_or_name)
    d = spec["num_attention_heads"] * spec["attention_head_dim"]
    t_dim = int(spec.get("time_embed_dim", d))
    x = torch.randn(batch, seq_len, d, device=device, dtype=dtype)
    t_emb = torch.randn(batch, t_dim, device=device, dtype=dtype)
    needs_ctx = (int(spec.get("s", 0)) == 1 or int(spec.get("c", 0)) == 1
                 or int(spec.get("joint_attn", 0)) == 1)
    context = (torch.randn(batch, max(1, text_tokens), d, device=device, dtype=dtype)
               if needs_ctx else None)
    return x, t_emb, context


def transformer_block_classes():
    return (DiTBlock, MMDiTBlock, LatteBlock)


def training_loss(output: torch.Tensor) -> torch.Tensor:
    return output.float().pow(2).mean()
