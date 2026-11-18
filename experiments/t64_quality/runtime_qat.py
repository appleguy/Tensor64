"""Reference STE primitives for the G3 CPU/ROM numeric contract.

Not yet connected to the trainer: Q6 tile GEMVs and the attention path must
also be matched before enabling a runtime-matching training mode.
"""
import math

import torch


def _symmetric_codes(x: torch.Tensor, maximum: int):
    if x.dtype != torch.float32 or x.ndim < 1 or x.shape[-1] == 0:
        raise ValueError('expected nonempty float32 vectors')
    # C computes amax/maximum, then inverse and x*inverse, each in float32;
    # division x/scale directly can choose different codes near a half tie.
    scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / float(maximum)
    codes = torch.round(x * scale.reciprocal()).clamp(-maximum, maximum)
    return codes, scale


def act_q13(x: torch.Tensor):
    """t64_quantize_act: per-vector Q13 codes and FP32 scale."""
    torch._assert_async(torch.isfinite(x).all(), "nonfinite activation")
    return _symmetric_codes(x, 8191)


def kv_int8(x: torch.Tensor):
    """t64_kv_store_ctx: per-token, per-head int8 codes and FP32 scale."""
    return _symmetric_codes(x, 127)


def ste_dequant(x: torch.Tensor, codes: torch.Tensor, scale: torch.Tensor):
    """Use dequantized forward values with identity gradient for x."""
    return (codes * scale).detach() + (x - x.detach())


def q6_gemv_codes(act_codes: torch.Tensor, weight_codes: torch.Tensor, scales_q15: torch.Tensor):
    """Reference Q6 integer dot: floor each 64-wide group's product before summing.

    Inputs: act [..., cols], weight [rows, cols], scales [rows//8, cols//64].
    Returns int64, so callers must enforce the C int32 output bound. This is a
    correctness reference, not a production GPU kernel.
    """
    if weight_codes.ndim != 2:
        raise ValueError('expected matrix')
    rows, cols = weight_codes.shape
    if rows % 8 or cols % 64 or act_codes.shape[-1] != cols or scales_q15.shape != (rows // 8, cols // 64):
        raise ValueError('invalid Q6 tile geometry')
    groups = cols // 64
    # All 64 products and their sum are exactly representable in FP64 for
    # Q13 x int4 inputs. Batched GEMM avoids materializing [..., rows, cols].
    a = act_codes.to(torch.float64).reshape(-1, groups, 64).transpose(0, 1)
    w = weight_codes.to(torch.float64).reshape(rows, groups, 64).permute(1, 2, 0)
    dots = torch.bmm(a, w).to(torch.int64)
    scale = scales_q15.to(torch.int64).repeat_interleave(8, dim=0).T[:, None, :]
    result = torch.div(dots * scale, 512, rounding_mode='floor').sum(dim=0)
    return result.reshape(*act_codes.shape[:-1], rows)


def runtime_linear_reference(x: torch.Tensor, weight: torch.Tensor):
    """CPU-oriented reference for Q13/i4-Q15/Q6 linear, with linear STE.

    QAT codes use the *unrounded* tile scale, as in the exporter. Each group
    is floored before accumulation, then the C float32 Q6 epilogue is applied.
    This is intentionally not enabled in model.forward: the eager FP64 batched
    implementation is too expensive for the production GPU workload.
    """
    import torch.nn.functional as F
    from experiments.t64_quality.model import fake_quantize_tile_int4
    if x.dtype != torch.float32 or weight.dtype != torch.float32 or weight.ndim != 2:
        raise ValueError('reference requires float32 input and matrix')
    rows, cols = weight.shape
    if rows % 8 or x.shape[-1] != cols or cols == 0:
        raise ValueError('invalid linear geometry')
    torch._assert_async(torch.isfinite(weight).all(), 'nonfinite matrix')
    padded = ((cols + 63) // 64) * 64
    with torch.no_grad():
        w = F.pad(weight.detach(), (0, padded - cols))
        tiles = w.reshape(rows // 8, 8, padded // 64, 64).permute(0, 2, 1, 3)
        original_scale = (tiles.abs().amax(dim=(-2, -1), keepdim=True) / 7.0).clamp_min(1e-8)
        w_codes = (tiles / original_scale).round().clamp(-8, 7)
        scales = (original_scale.squeeze(-1).squeeze(-1) * 32768).round().clamp(1, 32767)
        w_codes = w_codes.permute(0, 2, 1, 3).contiguous().reshape(rows, padded)
        codes, act_scale = act_q13(x.detach())
        codes = F.pad(codes, (0, padded - cols))
        q6 = q6_gemv_codes(codes, w_codes, scales)
        torch._assert_async(((q6 >= -2147483648) & (q6 <= 2147483647)).all(), 'Q6 int32 overflow')
        result = q6.to(torch.float32) * (act_scale / 64.0)
    # Surrogate gradient uses the trainer's INT4 Q15 weight STE.
    surrogate = F.linear(x, fake_quantize_tile_int4(weight, scale_mode='q15'))
    return result + (surrogate - surrogate.detach())


def runtime_exp_reference(x: torch.Tensor):
    """C t64_expf's FP32 polynomial; deliberately keep each operation separate."""
    under = x < -86.0
    x = x.clamp(-86.0, 87.0)
    y = x * float.fromhex('0x1.715476p+0')
    n = torch.round(y)
    r = (y - n) * float.fromhex('0x1.62e43p-1')
    p = torch.full_like(r, float.fromhex('0x1.a01a02p-13'))
    for c in ('0x1.6c16c2p-10', '0x1.111112p-7', '0x1.555556p-5', '0x1.555556p-3', '0x1p-1', '0x1p+0', '0x1p+0'):
        p = p * r + float.fromhex(c)
    bits = (n.to(torch.int32) + 127) << 23
    return torch.where(under, torch.zeros_like(p), p * bits.view(torch.float32))


def _attention_dot_fp64(lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Exact integer dots for the already clipped G3 attention code ranges."""
    # Largest absolute partial sum is 256 * 32767 * 127 < 2**31.
    # All products and every reduction order are exact in binary64, independent
    # of tiling. Convert once to the same FP32 result as the CPU int64 path.
    return torch.matmul(lhs.to(torch.float64), rhs.to(torch.float64)).to(torch.float32)


def _attention_dot(lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    if lhs.is_cuda:
        return _attention_dot_fp64(lhs, rhs)
    return torch.matmul(lhs, rhs).to(torch.float32)


def runtime_attention_reference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
    """G3 attention arithmetic, causal full sequence, with SDPA STE gradients.

    q is [batch,8,time,64], k and v are [batch,2,time,64], already RoPE'd.
    This reference uses clipped integer codes and a serial FP32 softmax sum.
    CPU uses int64 dots; CUDA uses exact binary64 dots, not a speed kernel.
    """
    import torch.nn.functional as F
    if (q.dtype != torch.float32 or k.dtype != torch.float32 or v.dtype != torch.float32
        or q.ndim != 4 or k.ndim != 4 or v.shape != k.shape or q.shape[0] != k.shape[0]
        or q.shape[1] != 8 or k.shape[1] != 2 or q.shape[-1] != 64 or k.shape[-1] != 64
        or q.shape[-2] != k.shape[-2] or not 1 <= q.shape[-2] <= 256):
        raise ValueError('unsupported G3 attention geometry')
    with torch.no_grad():
        torch._assert_async(torch.isfinite(q).all() & torch.isfinite(k).all() & torch.isfinite(v).all(), 'nonfinite attention input')
        qs = q.abs().amax(-1, keepdim=True).clamp_min(1e-8) / 8191.0
        # Unlike t64_quantize_act, attention divides by its scale directly.
        qc = torch.round(q / qs).clamp(-8191,8191).to(torch.int64)
        kc, ks = kv_int8(k); vc, vs = kv_int8(v)
        kc, ks = kc.repeat_interleave(4, 1).to(torch.int64), ks.repeat_interleave(4, 1)
        vc, vs = vc.repeat_interleave(4, 1).to(torch.int64), vs.repeat_interleave(4, 1)
        scores = _attention_dot(qc, kc.transpose(-1,-2)) * qs
        scores = (scores * ks.transpose(-1,-2)) * 0.125
        n = q.shape[-2]; causal = torch.ones(n,n,dtype=torch.bool,device=q.device).tril()
        scores = scores.masked_fill(~causal, float('-inf'))
        probs = runtime_exp_reference(scores - scores.amax(-1, keepdim=True))
        # C accumulates left to right, not a parallel reduction.
        total = torch.zeros_like(probs[..., :1])
        for t in range(n):
            total = total + probs[..., t:t+1]
        weighted = (probs / total) * vs.transpose(-1,-2)
        ws = (weighted.amax(-1,keepdim=True) / 32767.0).clamp_min(1e-12)
        wc = torch.round(weighted / ws).clamp(0,32767).to(torch.int64)
        dots = _attention_dot(wc, vc)
        actual = dots * ws
    surrogate = F.scaled_dot_product_attention(q, k.repeat_interleave(4,1), v.repeat_interleave(4,1), is_causal=True)
    return actual + (surrogate - surrogate.detach())


def runtime_swiglu_reference(gate: torch.Tensor, up: torch.Tensor):
    """C t64_swiglu forward with ordinary SiLU backward."""
    import torch.nn.functional as F
    if gate.dtype != torch.float32 or up.dtype != torch.float32 or gate.shape != up.shape:
        raise ValueError('expected equal-shaped float32 tensors')
    with torch.no_grad():
        torch._assert_async(torch.isfinite(gate).all() & torch.isfinite(up).all(), 'nonfinite SwiGLU input')
        actual = (gate / (1.0 + runtime_exp_reference(-gate))) * up
    surrogate = F.silu(gate) * up
    return actual + (surrogate - surrogate.detach())


def runtime_attention_block_reference(attn, x, cos, sin):
    """CPU reference for the four projected G3 attention operations, not a trainer mode.

    No KV sharing, head gate or autocast is supported. Norm and RoPE still use
    the caller's implementation, so this alone does not establish ROM parity.
    """
    from experiments.t64_quality.model import apply_rotary_pos_emb
    if x.device.type != 'cpu' or x.dtype != torch.float32:
        raise ValueError('CPU float32 reference only')
    b, s, _ = x.shape
    with torch.autocast(device_type='cpu', enabled=False):
        q = runtime_linear_reference(x, attn.q_proj.weight).view(b, s, attn.n_heads, attn.head_dim).transpose(1, 2)
        k = runtime_linear_reference(x, attn.k_proj.weight).view(b, s, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
        v = runtime_linear_reference(x, attn.v_proj.weight).view(b, s, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        out = runtime_attention_reference(q, k, v)
        out = out.transpose(1, 2).contiguous().view(b, s, -1)
        return runtime_linear_reference(out, attn.o_proj.weight)


def runtime_rmsnorm_reference(x: torch.Tensor, gamma: torch.Tensor):
    """Serial FP32 t64_rmsnorm forward with analytical RMSNorm gradients."""
    if (x.dtype != torch.float32 or gamma.dtype != torch.float32 or gamma.ndim != 1
            or x.shape[-1] != gamma.numel() or gamma.numel() == 0):
        raise ValueError('expected float32 vectors and matching gamma')
    with torch.no_grad():
        torch._assert_async(torch.isfinite(x).all() & torch.isfinite(gamma).all(), 'nonfinite norm input')
        total = torch.zeros_like(x[..., :1])
        for i in range(gamma.numel()):
            total = total + x[..., i:i+1] * x[..., i:i+1]
        inv = 1.0 / torch.sqrt(total / gamma.numel() + 1e-6)
        actual = (x * inv) * gamma
    surrogate = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6) * gamma
    return actual + (surrogate - surrogate.detach())


def runtime_swiglu_block_reference(ffn, x: torch.Tensor):
    """CPU reference for the G3 shared FFN's gate, up and down projections."""
    if x.device.type != 'cpu' or x.dtype != torch.float32:
        raise ValueError('CPU float32 reference only')
    with torch.autocast(device_type='cpu', enabled=False):
        gate = runtime_linear_reference(x, ffn.gate_proj.weight)
        up = runtime_linear_reference(x, ffn.up_proj.weight)
        return runtime_linear_reference(runtime_swiglu_reference(gate, up), ffn.down_proj.weight)


def runtime_engram_epilogue_reference(x, k, v, h_weight, k_weight):
    """G3 engram norm/serial-dot/sigmoid epilogue with a smooth STE."""
    d = x.shape[-1]
    if x.dtype != torch.float32 or k.shape != x.shape or v.shape != x.shape or d == 0:
        raise ValueError('G3 engram epilogue requires nonempty float32 vectors of matching shape')
    if k.dtype != torch.float32 or v.dtype != torch.float32:
        raise ValueError('G3 engram epilogue requires float32 vectors')
    hx = runtime_rmsnorm_reference(x, h_weight)
    kn = runtime_rmsnorm_reference(k, k_weight)
    scale = math.sqrt(d)
    with torch.no_grad():
        dot = torch.zeros_like(x[..., :1])
        for i in range(d):
            dot = dot + hx[..., i:i+1] * kn[..., i:i+1]
        gate = 1.0 / (1.0 + runtime_exp_reference(-(dot / scale)))
        actual = x + gate * v
    smooth_gate = torch.sigmoid((hx * kn).sum(dim=-1, keepdim=True) / scale)
    smooth = x + smooth_gate * v
    return actual + (smooth - smooth.detach()), gate + (smooth_gate - smooth_gate.detach())


def runtime_router_reference(x, weight):
    """G3 serial FP32 router logits and deterministic softmax with STEs."""
    import torch.nn.functional as F
    if (x.dtype != torch.float32 or weight.dtype != torch.float32 or x.ndim != 2
            or weight.ndim != 2 or x.shape[-1] != weight.shape[-1] or weight.shape[0] < 2):
        raise ValueError('expected float32 router rows and weights')
    with torch.no_grad():
        torch._assert_async(torch.isfinite(x).all() & torch.isfinite(weight).all(), 'nonfinite router input')
        logits = torch.zeros(x.shape[0], weight.shape[0], dtype=x.dtype, device=x.device)
        for d in range(x.shape[-1]):
            logits = logits + x[:, d:d+1] * weight[:, d]
        best = logits.amax(-1, keepdim=True)
        torch._assert_async(((logits == best).sum(-1) == 1).all(), 'router tie')
        exps = runtime_exp_reference(logits - best)
        total = torch.zeros_like(best)
        for i in range(weight.shape[0]):
            total = total + exps[:, i:i+1]
        probs = exps / total
    smooth_logits = F.linear(x, weight)
    smooth_probs = smooth_logits.softmax(-1)
    return logits + (smooth_logits - smooth_logits.detach()), probs + (smooth_probs - smooth_probs.detach())
