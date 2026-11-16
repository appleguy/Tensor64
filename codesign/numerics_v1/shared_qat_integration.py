"""Opt-in CPU training integration for the shared-C projection/KV subset.

This is not a full ROM emulator: attention reduction, norms, routing and the
head still use the trainer's original arithmetic. Do not use compiled blocks
or another attention optimization while this context is active.
"""
from contextlib import contextmanager
from types import MethodType
from functools import partial

import torch
import torch.nn.functional as F

from codesign.numerics_v1.shared_qat import kv_ste, linear_ste_from_weight
from experiments.t64_quality.model import RMSNorm, T64Q1Attention, apply_rotary_pos_emb
from experiments.t64_quality.t64cs_hybrid import SwiGLU, StreamedExpertPool, T64CSHybrid
from experiments.t64_quality.engram_v2 import EngramV2


def _shared_ffn(self, x, qat=False):
    if not qat:
        raise ValueError('shared-C QAT context requires qat=True')
    gate = linear_ste_from_weight(x, self.gate_proj.weight)
    up = linear_ste_from_weight(x, self.up_proj.weight)
    return linear_ste_from_weight(F.silu(gate) * up, self.down_proj.weight)


def _g3_ffn(self, x, qat=False, *, linear=linear_ste_from_weight):
    from experiments.t64_quality.runtime_qat import runtime_swiglu_reference
    if not qat:
        raise ValueError('shared-C QAT context requires qat=True')
    gate = linear(x, self.gate_proj.weight)
    up = linear(x, self.up_proj.weight)
    return linear(runtime_swiglu_reference(gate, up), self.down_proj.weight)


def _g3_norm(self, x):
    from experiments.t64_quality.runtime_qat import runtime_rmsnorm_reference
    return runtime_rmsnorm_reference(x, self.weight)


def _shared_attention(attn, x, cos, sin, qat, kv, gate):
    if not qat:
        raise ValueError('shared-C QAT context requires qat=True')
    b, s, _ = x.shape
    q = linear_ste_from_weight(x, attn.q_proj.weight).view(b, s, attn.n_heads, attn.head_dim).transpose(1, 2)
    if kv is None:
        k = linear_ste_from_weight(x, attn.k_proj.weight).view(b, s, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
        v = linear_ste_from_weight(x, attn.v_proj.weight).view(b, s, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        # Each row is one head at one token; never mix tokens' scales.
        k = kv_ste(k.reshape(-1, attn.head_dim)).reshape_as(k)
        v = kv_ste(v.reshape(-1, attn.head_dim)).reshape_as(v)
    else:
        k, v = kv
        q, _ = apply_rotary_pos_emb(q, q[:, :1], cos, sin)
    rep = attn.num_kv_groups
    out = F.scaled_dot_product_attention(q, k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1), is_causal=True)
    if gate is not None:
        out = out * torch.sigmoid(gate(x)).transpose(1, 2).unsqueeze(-1)
    out = linear_ste_from_weight(out.transpose(1, 2).contiguous().view(b, s, -1), attn.o_proj.weight)
    return out, (k, v)


def _rom_attention(attn, x, cos, sin, qat, kv, gate, *, linear=linear_ste_from_weight):
    """G3-only eager CPU attention, including the quantized reduction."""
    from experiments.t64_quality.runtime_qat import runtime_attention_reference
    if not qat or gate is not None:
        raise ValueError('G3 attention requires QAT and no head gate')
    b, s, _ = x.shape
    q = linear(x, attn.q_proj.weight).view(b, s, attn.n_heads, attn.head_dim).transpose(1, 2)
    if kv is None:
        k = linear(x, attn.k_proj.weight).view(b, s, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
        v = linear(x, attn.v_proj.weight).view(b, s, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
    else:
        k, v = kv
        q, _ = apply_rotary_pos_emb(q, q[:, :1], cos, sin)
    out = runtime_attention_reference(q, k, v)
    out = linear(out.transpose(1, 2).contiguous().view(b, s, -1), attn.o_proj.weight)
    # Raw K/V are retained for repeated use; the reference quantizes each time.
    return out, (k, v)


def _expert_linear(x, weights, *, linear=linear_ste_from_weight):
    # Each expert owns an independent (input, output) weight matrix.
    return torch.stack([linear(x[i], weights[i].transpose(0, 1))
                        for i in range(x.shape[0])])


@contextmanager
def shared_c_qat(model, *, g3_attention=False, g3_ops=False, g3_head=False, g3_engram_epilogue=False, g3_router=False,
                 _linear=None, _device="cpu"):
    """Temporarily enable projection and KV QAT on hybrid attention/shared FFNs.

    Pass qat=True through the model. The model must not be used concurrently,
    compiled, or contain another installed attention optimization. Nested use
    is rejected. Gradients are dense/identity STEs, not integer derivatives.
    g3_attention also uses the runtime attention reduction, only for G3
    geometry. g3_ops enables shared-C RMSNorm, SwiGLU and engram projections.
    g3_head enables Q6 on the untied low-rank output head. Other operations
    remain unmatched; this is not ROM parity.
    """
    if _linear is None:
        _linear = linear_ste_from_weight
    if any(p.device.type != _device or p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError(f"shared-C QAT requires {_device.upper()} float32 model parameters")
    if _device != "cpu" and not (g3_attention and g3_ops):
        raise ValueError("alternate linear requires G3 attention and operations")
    modules = list(model.modules())
    targets = [(m, '_opt_attention', partial(_rom_attention, linear=_linear) if g3_attention else _shared_attention) for m in modules if isinstance(m, T64Q1Attention)]
    if g3_ops and any(m.eps != 1e-6 for m in modules if isinstance(m, RMSNorm)):
        raise ValueError("G3 RMSNorm requires eps=1e-6")
    targets += [(m, 'forward', MethodType(partial(_g3_ffn, linear=_linear) if g3_ops else _shared_ffn, m)) for m in modules if isinstance(m, SwiGLU)]
    if g3_ops:
        from experiments.t64_quality.runtime_qat import runtime_swiglu_reference
        targets += [(m, 'forward', MethodType(_g3_norm, m)) for m in modules if isinstance(m, RMSNorm)]
        targets += [(m, '_shared_c_swiglu', runtime_swiglu_reference) for m in modules if isinstance(m, StreamedExpertPool)]
        if any(getattr(m, '_shared_c_engram_linear', None) is not None for m in modules if isinstance(m, EngramV2)):
            raise ValueError('engram optimization already installed')
        targets += [(m, '_shared_c_engram_linear', _linear) for m in modules if isinstance(m, EngramV2)]
    if g3_engram_epilogue:
        from experiments.t64_quality.runtime_qat import runtime_engram_epilogue_reference
        engrams = [m for m in modules if isinstance(m, EngramV2)]
        if not g3_ops or not engrams or any(m.h_norm.eps != 1e-6 or m.k_norm.eps != 1e-6 or m.h_norm.weight.numel() != m.k_norm.weight.numel() or m.h_norm.weight.numel() == 0 for m in engrams):
            raise ValueError('G3 engram epilogue requires g3_ops and matching eps=1e-6 engram')
        if any(getattr(m, '_shared_c_engram_epilogue', None) is not None for m in engrams):
            raise ValueError('engram epilogue already installed')
        targets += [(m, '_shared_c_engram_epilogue', runtime_engram_epilogue_reference) for m in engrams]
    targets += [(m, '_shared_c_expert_linear', partial(_expert_linear, linear=_linear)) for m in modules if isinstance(m, StreamedExpertPool)]
    if g3_router:
        from experiments.t64_quality.runtime_qat import runtime_router_reference
        models = [m for m in modules if isinstance(m, T64CSHybrid)]
        if not models or any(not m.cfg.use_moe or m.cfg.top_k != 1 or not m.cfg.moe_top1_raw_gate or m.cfg.moe_top1_st_gate for m in models):
            raise ValueError('G3 router requires raw top-1 MoE')
        if any(getattr(m, '_shared_c_router', None) is not None for m in models):
            raise ValueError('router optimization already installed')
        targets += [(m, '_shared_c_router', runtime_router_reference) for m in models]
    if g3_head:
        heads = [m for m in modules if isinstance(m, T64CSHybrid)]
        if not heads or any(m.cfg.head_rank is None or m.cfg.head_tied_input or m.eval_head_fp16 for m in heads):
            raise ValueError('G3 head requires untied low-rank output head')
        if any(getattr(m, '_shared_c_head_linear', None) is not None for m in heads):
            raise ValueError('head optimization already installed')
        targets += [(m, '_shared_c_head_linear', _linear) for m in heads]
    if any(getattr(m, '_shared_c_expert_linear', None) is not None for m in modules if isinstance(m, StreamedExpertPool)):
        raise ValueError('expert optimization already installed')
    if not targets:
        raise ValueError('no hybrid attention or shared FFN found')
    if any(getattr(m, '_opt_attention', None) is not None
           for m in modules if isinstance(m, T64Q1Attention)):
        raise ValueError('attention optimization already installed')
    if any(m.__dict__.get('_shared_c_qat_active', False) for m, _, _ in targets):
        raise ValueError('shared-C QAT already active')
    saved = []
    try:
        for m, name, value in targets:
            saved.append((m, name, name in m.__dict__, m.__dict__.get(name)))
            setattr(m, name, value)
        for m in {id(m): m for m, _, _ in targets}.values():
            m._shared_c_qat_active = True
        yield model
    finally:
        for m, name, existed, previous in reversed(saved):
            if existed:
                setattr(m, name, previous)
            else:
                delattr(m, name)
        for m in {id(m): m for m, _, _ in targets}.values():
            if m.__dict__.get('_shared_c_qat_active', False):
                delattr(m, '_shared_c_qat_active')
