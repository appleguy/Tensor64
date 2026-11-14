"""Explicit eager CPU KV-only QAT hook and opt-in checkpoint metadata.

No model or checkpoint defaults are changed. Callers must invoke the resume
helper before applying the context and include its field in every save. The
stock trainer integrates this protocol only with its explicit opt-in flag;
other trainers and loaders do not automatically enforce it.
"""
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import inspect

import torch
import torch.nn.functional as F

from codesign.numerics_v1.shared_qat import kv_ste
from experiments.t64_quality import t64cs_hybrid as hybrid
from experiments.t64_quality.model import T64Q1Attention, apply_rotary_pos_emb, fake_quantize_tile_int4
from experiments.t64_quality.qat_scales import qat_quantizer

KEY='b_wza2_kv_qat_mode'
OFF='off'
ON='c_int8_kv_ste_v1'
# The adapter below deliberately mirrors this ordinary attention implementation.
ATTENTION_SHA256='975afbbfde121998cfe94c4ff68f36e66c8d539f57ed8611109826e806769c2b'

@dataclass(frozen=True)
class KVMode:
    name: str
    def __post_init__(self):
        if self.name not in (OFF,ON):raise ValueError('unknown KV QAT mode')
    def checkpoint(self, payload):
        """Return a checkpoint copy with mode set; reject conflicting fields."""
        if not isinstance(payload,Mapping):raise TypeError('checkpoint must be a mapping')
        if KEY in payload and payload[KEY]!=self.name:raise ValueError('checkpoint KV mode conflicts with session')
        return {**payload,KEY:self.name}

def resume_mode(checkpoint, *, enabled, new_branch=False):
    """Validate a checkpoint mode; return the explicit mode for this session.

    None denotes a fresh run; an existing checkpoint lacking the field is off.
    Changing an existing checkpoint's mode needs explicit new_branch=True.
    The caller must use KVMode.checkpoint on every save, and invoke this helper
    on every resume; legacy loaders cannot enforce or infer this metadata.
    """
    if type(enabled) is not bool or type(new_branch) is not bool:raise TypeError('enabled and new_branch must be bool')
    if checkpoint is not None and not isinstance(checkpoint,Mapping):raise TypeError('checkpoint must be a mapping or None')
    target=ON if enabled else OFF
    if checkpoint is not None:
        prior=checkpoint.get(KEY,OFF)
        if prior not in (ON,OFF):raise ValueError('unknown checkpoint KV QAT mode')
        if prior!=target and not new_branch:raise ValueError('checkpoint KV QAT mode mismatch; explicit new branch required')
    return KVMode(target)

def _attention(attn,x,cos,sin,qat,kv,gate):
    b,s,_=x.shape
    q_fn=qat_quantizer(attn,fake_quantize_tile_int4) if qat else (lambda w:w)
    q=F.linear(x,q_fn(attn.q_proj.weight)).view(b,s,attn.n_heads,attn.head_dim).transpose(1,2)
    if kv is None:
        k=F.linear(x,q_fn(attn.k_proj.weight)).view(b,s,attn.n_kv_heads,attn.head_dim).transpose(1,2)
        v=F.linear(x,q_fn(attn.v_proj.weight)).view(b,s,attn.n_kv_heads,attn.head_dim).transpose(1,2)
        q,k=apply_rotary_pos_emb(q,k,cos,sin)
        k=kv_ste(k.reshape(-1,attn.head_dim)).reshape_as(k)
        v=kv_ste(v.reshape(-1,attn.head_dim)).reshape_as(v)
    else:
        k,v=kv
        q,_=apply_rotary_pos_emb(q,q[:,:1],cos,sin)
    rep=attn.num_kv_groups
    out=F.scaled_dot_product_attention(q,k.repeat_interleave(rep,dim=1),v.repeat_interleave(rep,dim=1),is_causal=True)
    if gate is not None:
        out=out*torch.sigmoid(gate(x)).transpose(1,2).unsqueeze(-1)
    out=F.linear(out.transpose(1,2).contiguous().view(b,s,-1),q_fn(attn.o_proj.weight))
    return out,(k,v)

@contextmanager
def kv_only_qat(model, *, mode):
    """Enable only C-style KV fake quantization, for one eager CPU f32 model.

    Keep the context active for forward and backward, including any activation
    recomputation. Shared KV must originate in this context. Model sharing,
    concurrent use, compilation, and other attention overrides are unsupported.
    """
    if not isinstance(mode,KVMode) or mode.name!=ON:raise ValueError('explicit enabled KV mode required')
    if not isinstance(model,hybrid.T64CSHybrid):raise ValueError('expected an unwrapped T64CSHybrid model')
    if getattr(model,'compile_block',False):raise ValueError('compiled blocks are unsupported')
    if hashlib.sha256(inspect.getsource(hybrid.attention).encode()).hexdigest()!=ATTENTION_SHA256:raise ValueError('ordinary attention source changed; audit adapter')
    modules=list(model.modules())
    attns=[m for m in modules if isinstance(m,T64Q1Attention)]
    if not attns or any(a.head_dim!=64 for a in attns):raise ValueError('requires 64-element KV heads')
    if any(p.device.type!='cpu' or p.dtype!=torch.float32 for p in model.parameters()):raise ValueError('requires CPU float32 parameters')
    if any(getattr(a,'_opt_attention',None) is not None for a in attns):raise ValueError('attention optimization already installed')
    # An installed shared-C context also changes FFNs/expert/router/head.
    other_hooks=('_shared_c_qat_active','_shared_c_expert_linear','_shared_c_swiglu','_shared_c_router','_shared_c_head_linear','_shared_c_engram_linear','_shared_c_engram_epilogue')
    if any(any(getattr(m,n,None) is not None for n in other_hooks) for m in modules):raise ValueError('conflicting shared-C optimization')
    saved=[(a,'_opt_attention' in a.__dict__,a.__dict__.get('_opt_attention')) for a in attns]
    try:
        for a in attns:a._opt_attention=_attention
        yield model
    finally:
        for a,existed,old in reversed(saved):
            if existed:a._opt_attention=old
            else:del a._opt_attention
