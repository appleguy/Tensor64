"""Experimental opt-in CUDA QAT hooks; not yet certified against the ROM."""
from contextlib import contextmanager
from types import MethodType
import torch
import torch.nn.functional as F
from codesign.numerics_v1 import cuda_qat
from experiments.t64_quality.model import T64Q1Attention, apply_rotary_pos_emb
from experiments.t64_quality.t64cs_hybrid import SwiGLU, StreamedExpertPool


@contextmanager
def _install(model, linear, kv_fake):
    def ffn(self, x, qat=False):
        if not qat: raise ValueError('QAT required')
        g = linear(x, self.gate_proj.weight)
        u = linear(x, self.up_proj.weight)
        return linear(F.silu(g) * u, self.down_proj.weight)

    def attn_fn(attn, x, cos, sin, qat, kv, gate):
        if not qat: raise ValueError('QAT required')
        b, s, _ = x.shape
        q = linear(x, attn.q_proj.weight).view(b, s, attn.n_heads, attn.head_dim).transpose(1, 2)
        if kv is None:
            k = linear(x, attn.k_proj.weight).view(b, s, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
            v = linear(x, attn.v_proj.weight).view(b, s, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            k, v = kv_fake(k), kv_fake(v)
        else:
            k, v = kv
            q, _ = apply_rotary_pos_emb(q, q[:, :1], cos, sin)
        rep = attn.num_kv_groups
        out = F.scaled_dot_product_attention(q, k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1), is_causal=True)
        if gate is not None:
            out = out * torch.sigmoid(gate(x)).transpose(1, 2).unsqueeze(-1)
        return linear(out.transpose(1, 2).contiguous().view(b, s, -1), attn.o_proj.weight), (k, v)

    def expert(x, w):
        return torch.stack([linear(x[i], w[i].transpose(0, 1)) for i in range(x.shape[0])])

    modules = list(model.modules())
    targets = [(m, '_opt_attention', attn_fn) for m in modules if isinstance(m, T64Q1Attention)]
    targets += [(m, 'forward', MethodType(ffn, m)) for m in modules if isinstance(m, SwiGLU)]
    targets += [(m, '_shared_c_expert_linear', expert) for m in modules if isinstance(m, StreamedExpertPool)]
    if not targets: raise ValueError('no hybrid attention, shared FFN or expert pool found')
    if any(getattr(m, '_shared_c_qat_active', False) for m, _, _ in targets): raise ValueError('QAT already active')
    if any(getattr(m, '_opt_attention', None) is not None for m in modules if isinstance(m, T64Q1Attention)): raise ValueError('attention optimization already installed')
    if any(getattr(m, '_shared_c_expert_linear', None) is not None for m in modules if isinstance(m, StreamedExpertPool)): raise ValueError('expert optimization already installed')
    saved = []
    try:
        for m, name, value in targets:
            saved.append((m, name, name in m.__dict__, m.__dict__.get(name)))
            setattr(m, name, value); m._shared_c_qat_active = True
        yield model
    finally:
        for m, name, existed, value in reversed(saved):
            if existed: setattr(m, name, value)
            else: delattr(m, name)
            delattr(m, '_shared_c_qat_active')


@contextmanager
def experimental_cuda_qat(model, method='batched_fp64'):
    """Install experimental CUDA hooks; no ROM parity/performance guarantee.

    The default is the fastest measured K=512/704 candidate for the tested
    batch-32 projection; other sizes may differ. Call outside torch.compile,
    and do not share the mutated model between
    threads. The context must remain active for the entire compiled execution.
    The existing CPU shared_c_qat API is unchanged.
    """
    methods = {'fp64': cuda_qat.linear_fp64_ste, 'int8': cuda_qat.linear_int8_ste,
               'batched_fp64': cuda_qat.linear_batched_fp64_ste, 'chunk': cuda_qat.linear_chunk_ste}
    if method not in methods: raise ValueError('unknown CUDA QAT method')
    if any(p.device.type != 'cuda' or p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError('experimental CUDA QAT requires CUDA float32 parameters')
    linear = methods[method]
    with _install(model, linear, cuda_qat.kv_ste):
        yield model
