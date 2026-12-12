"""GQA attention: reference (repeat_interleave the KV heads, then SDPA) and fast
(SDPA's native `enable_gqa`, no materialised K/V copy).

The model already routes attention through `attn._opt_attention` when it is set,
so the trainer attaches the chosen variant there -- no import-time patching.

Signatures match `experiments.t64_quality.t64cs_hybrid.attention`
(except that the reference here is a copy, so the trainer does not depend on the
model file keeping its private variant).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..registry import Needs, Variant

OPS = "attention"


def _q(attn, qat):
    from experiments.t64_quality.model import fake_quantize_tile_int4
    from experiments.t64_quality.qat_scales import qat_quantizer
    return qat_quantizer(attn, fake_quantize_tile_int4) if qat else (lambda w: w)


def reference(attn, x, cos, sin, qat, kv, gate, mask=None):
    from experiments.t64_quality.model import apply_rotary_pos_emb
    from experiments.t64_quality.qat_scales import qat_quantizer
    from experiments.t64_quality.model import fake_quantize_tile_int4
    b, s, _ = x.shape
    q_fn = qat_quantizer(attn, fake_quantize_tile_int4) if qat else (lambda w: w)
    qq = qat_quantizer(attn.q_proj, q_fn) if qat else q_fn
    qk = qat_quantizer(attn.k_proj, q_fn) if qat else q_fn
    qv = qat_quantizer(attn.v_proj, q_fn) if qat else q_fn
    qo = qat_quantizer(attn.o_proj, q_fn) if qat else q_fn
    q = F.linear(x, qq(attn.q_proj.weight)).view(b, s, attn.n_heads, attn.head_dim).transpose(1, 2)
    if kv is None:
        k = F.linear(x, qk(attn.k_proj.weight)).view(b, s, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
        v = F.linear(x, qv(attn.v_proj.weight)).view(b, s, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
    else:
        k, v = kv
        q, _ = apply_rotary_pos_emb(q, q[:, :1], cos, sin)
    rep = attn.num_kv_groups
    kk, vv = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
    out = (F.scaled_dot_product_attention(q, kk, vv, is_causal=True) if mask is None
           else F.scaled_dot_product_attention(q, kk, vv, attn_mask=mask))
    if gate is not None:
        out = out * torch.sigmoid(gate(x)).transpose(1, 2).unsqueeze(-1)
    out = F.linear(out.transpose(1, 2).contiguous().view(b, s, -1), qo(attn.o_proj.weight))
    return out, (k, v)


def fast(attn, x, cos, sin, qat, kv, gate, mask=None):
    from experiments.t64_quality.model import apply_rotary_pos_emb
    from experiments.t64_quality.qat_scales import qat_quantizer
    from experiments.t64_quality.model import fake_quantize_tile_int4
    b, s, _ = x.shape
    q_fn = qat_quantizer(attn, fake_quantize_tile_int4) if qat else (lambda w: w)
    qq = qat_quantizer(attn.q_proj, q_fn) if qat else q_fn
    qk = qat_quantizer(attn.k_proj, q_fn) if qat else q_fn
    qv = qat_quantizer(attn.v_proj, q_fn) if qat else q_fn
    qo = qat_quantizer(attn.o_proj, q_fn) if qat else q_fn
    q = F.linear(x, qq(attn.q_proj.weight)).view(b, s, attn.n_heads, attn.head_dim).transpose(1, 2)
    if kv is None:
        k = F.linear(x, qk(attn.k_proj.weight)).view(b, s, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
        v = F.linear(x, qv(attn.v_proj.weight)).view(b, s, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
    else:
        k, v = kv
        q, _ = apply_rotary_pos_emb(q, q[:, :1], cos, sin)
    kw = dict(is_causal=True) if mask is None else dict(attn_mask=mask)
    try:
        out = F.scaled_dot_product_attention(q, k, v, enable_gqa=True, **kw)
    except (TypeError, RuntimeError):
        return reference(attn, x, cos, sin, qat, kv, gate, mask)
    if gate is not None:
        out = out * torch.sigmoid(gate(x)).transpose(1, 2).unsqueeze(-1)
    out = F.linear(out.transpose(1, 2).contiguous().view(b, s, -1), qo(attn.o_proj.weight))
    return out, (k, v)


def register(reg):
    reg.add(Variant(OPS, "reference", reference, Needs(), "repeat_interleave KV heads + SDPA"))
    reg.add(Variant(OPS, "sdpa_gqa", fast, Needs(min_torch=(2, 4)),
                    "SDPA enable_gqa, no KV materialisation (mask or causal)"))
