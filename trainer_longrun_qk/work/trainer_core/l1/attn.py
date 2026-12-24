"""Fused GQA attention for the fixed 128-token training rows (Triton, sm80+).

Replaces, per attention call, the head transposes, ada._rot (forward and inverse),
the QAT q/k/v row fake-quant (qat._fq_kernel) with its autocast bf16 casts, the bool
segment mask and SDPA (cutlass mem-efficient) forward/backward.

Forward: one program per (row, query head, query block). q/k/v are read in their
[B, T, H*64] projection layout and O is written in [B, T, 512], so the o-projection
reads it without a transpose copy. Rounding points match the eager chain: rotary in
fp32 without FMA, bf16 round, fake-quant (bit-exact with _fq_kernel), bf16 round.
Backward (FA2 split): a dQ kernel per (row, query head, query block) walks the causal key
blocks and stores delta = rowsum(dO*O); a dK/dV kernel per (row, kv head, key block)
walks both query heads' causal query blocks, accumulating in fp32 (no atomics). The
quantizers are straight-through; dq/dk are rounded to bf16 before the inverse rotary.
"""
import math
import os

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice as _ld

HEAD = 64
SCALE = 1.0 / math.sqrt(HEAD)
LOG2E = 1.4426950408889634
# fwd BM, warps | dQ BM, BN, warps | dK/dV BN, BM, warps (4090 sweep 12-13; override T64_ATTN_CFG)
CFG = [int(x) for x in os.environ.get("T64_ATTN_CFG", "128,8,64,32,4,128,32,8").split(",")]


@triton.jit
def _pairs(ptr, rows, stride, D: tl.constexpr, M: tl.constexpr):
    x = tl.load(ptr + rows[:, None] * stride + tl.arange(0, D)[None, :]).to(tl.float32)
    return tl.split(tl.reshape(x, [M, D // 2, 2]))


@triton.jit
def _rot(a, z, c, s):
    left = a * c - z * s
    right = z * c + a * s
    return left.to(tl.bfloat16).to(tl.float32), right.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _codes(x, scale, limit, HEADQ: tl.constexpr):
    if HEADQ:
        s = _ld.div_rn(x, scale[:, None])
    else:
        s = x * _ld.div_rn(1.0, scale)[:, None]
    return (tl.minimum(tl.maximum(_ld.rint(s), -limit), limit) + 0.) * scale[:, None]


@triton.jit
def _kv_scale(amax):
    scale = _ld.div_rn(amax, 127.0).to(tl.float16).to(tl.float32)
    scale = tl.maximum(scale, 6.103515625e-05)
    return tl.where(amax == 0, 1.0, scale)


@triton.jit
def _q_enc(Q, C, S, b, h, rows, T: tl.constexpr, HQ: tl.constexpr, D: tl.constexpr,
           M: tl.constexpr, QUANT: tl.constexpr):
    H2: tl.constexpr = D // 2
    hc = tl.arange(0, H2)
    qe, qo = _pairs(Q + b * T * HQ * D + h * D, rows, HQ * D, D, M)
    co = (b * T + rows)[:, None] * H2 + hc[None, :]
    c = tl.load(C + co)
    s = tl.load(S + co)
    qe, qo = _rot(qe, qo, c, s)
    if QUANT:
        amax = tl.maximum(tl.max(tl.abs(qe), 1), tl.max(tl.abs(qo), 1))
        sc = _ld.div_rn(tl.maximum(amax, 1e-8), 8191.0)
        qe = _codes(qe, sc, 8191.0, True)
        qo = _codes(qo, sc, 8191.0, True)
    return qe.to(tl.bfloat16), qo.to(tl.bfloat16), c, s


@triton.jit
def _kv_enc(K, V, C, S, b, kh, keys, T: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
            N: tl.constexpr, QUANT: tl.constexpr):
    H2: tl.constexpr = D // 2
    hc = tl.arange(0, H2)
    base = b * T * HKV * D + kh * D
    ke, ko = _pairs(K + base, keys, HKV * D, D, N)
    co = (b * T + keys)[:, None] * H2 + hc[None, :]
    c = tl.load(C + co)
    s = tl.load(S + co)
    ke, ko = _rot(ke, ko, c, s)
    v = tl.load(V + base + keys[:, None] * (HKV * D) + tl.arange(0, D)[None, :]).to(tl.float32)
    if QUANT:
        sk = _kv_scale(tl.maximum(tl.max(tl.abs(ke), 1), tl.max(tl.abs(ko), 1)))
        ke = _codes(ke, sk, 127.0, False)
        ko = _codes(ko, sk, 127.0, False)
        v = _codes(v, _kv_scale(tl.max(tl.abs(v), 1)), 127.0, False)
    return ke.to(tl.bfloat16), ko.to(tl.bfloat16), v.to(tl.bfloat16), c, s


@triton.jit
def _allowed(rows, keys, sq, sk):
    same = (keys[None, :] <= rows[:, None]) & (sq[:, None] == sk[None, :]) & (sq[:, None] >= 0)
    return same | ((sq[:, None] < 0) & (keys[None, :] == rows[:, None]))


@triton.jit
def _allowed_t(keys, rows, sk, sq):
    same = (keys[:, None] <= rows[None, :]) & (sk[:, None] == sq[None, :]) & (sq[None, :] >= 0)
    return same | ((sq[None, :] < 0) & (keys[:, None] == rows[None, :]))


@triton.jit
def _attn_fwd(Q, K, V, C, S, SEG, O, LSE, scale2,
              T: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
              BM: tl.constexpr, QUANT: tl.constexpr):
    pid = tl.program_id(0)
    NMB: tl.constexpr = T // BM
    mb = pid % NMB
    bh = pid // NMB
    h = bh % HQ
    b = bh // HQ
    kh = h // (HQ // HKV)
    rows = mb * BM + tl.arange(0, BM)
    keys = tl.arange(0, T)
    qe, qo, _c, _s = _q_enc(Q, C, S, b, h, rows, T, HQ, D, BM, QUANT)
    ke, ko, v, _kc, _ks = _kv_enc(K, V, C, S, b, kh, keys, T, HKV, D, T, QUANT)
    s = tl.dot(qe, tl.trans(ke))
    s = tl.dot(qo, tl.trans(ko), s) * scale2
    ok = _allowed(rows, keys, tl.load(SEG + b * T + rows), tl.load(SEG + b * T + keys))
    s = tl.where(ok, s, float("-inf"))
    m = tl.max(s, 1)
    p = tl.math.exp2(s - m[:, None])
    l = tl.sum(p, 1)
    o = tl.dot(p.to(tl.bfloat16), v) / l[:, None]
    dc = tl.arange(0, D)
    tl.store(O + (b * T + rows)[:, None] * (HQ * D) + h * D + dc[None, :], o.to(tl.bfloat16))
    tl.store(LSE + (b * HQ + h) * T + rows, m + tl.math.log2(l))


@triton.jit
def _attn_bwd_dq(Q, K, V, C, S, SEG, O, DO, LSE, DELTA, DQ, scale2, scale,
                 T: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
                 BM: tl.constexpr, BN: tl.constexpr, QUANT: tl.constexpr):
    pid = tl.program_id(0)
    NMB: tl.constexpr = T // BM
    H2: tl.constexpr = D // 2
    mb = pid % NMB
    bh = pid // NMB
    h = bh % HQ
    b = bh // HQ
    kh = h // (HQ // HKV)
    rows = mb * BM + tl.arange(0, BM)
    dc = tl.arange(0, D)
    qe, qo, c, s_ = _q_enc(Q, C, S, b, h, rows, T, HQ, D, BM, QUANT)
    offs = (b * T + rows)[:, None] * (HQ * D) + h * D + dc[None, :]
    do = tl.load(DO + offs)
    delta = tl.sum(do.to(tl.float32) * tl.load(O + offs).to(tl.float32), 1)
    tl.store(DELTA + (b * HQ + h) * T + rows, delta)
    lse = tl.load(LSE + (b * HQ + h) * T + rows)
    sq = tl.load(SEG + b * T + rows)
    dqa = tl.zeros([BM, H2], dtype=tl.float32)
    dqz = tl.zeros([BM, H2], dtype=tl.float32)
    for kb in range(0, ((mb + 1) * BM + BN - 1) // BN):
        keys = kb * BN + tl.arange(0, BN)
        ke, ko, v, _kc, _ks = _kv_enc(K, V, C, S, b, kh, keys, T, HKV, D, BN, QUANT)
        sc = tl.dot(qe, tl.trans(ke))
        sc = tl.dot(qo, tl.trans(ko), sc) * scale2
        ok = _allowed(rows, keys, sq, tl.load(SEG + b * T + keys))
        p = tl.where(ok, tl.math.exp2(sc - lse[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v))
        ds = (p * (dp - delta[:, None]) * scale).to(tl.bfloat16)
        dqa = tl.dot(ds, ke, dqa)
        dqz = tl.dot(ds, ko, dqz)
    a = dqa.to(tl.bfloat16).to(tl.float32)
    z = dqz.to(tl.bfloat16).to(tl.float32)
    tl.store(DQ + offs, tl.reshape(tl.join(a * c + z * s_, z * c - a * s_), [BM, D]).to(tl.bfloat16))


@triton.jit
def _attn_bwd_dkv(Q, K, V, C, S, SEG, DO, LSE, DELTA, DK, DV, scale2, scale,
                  T: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
                  BN: tl.constexpr, BM: tl.constexpr, QUANT: tl.constexpr):
    pid = tl.program_id(0)
    NKB: tl.constexpr = T // BN
    H2: tl.constexpr = D // 2
    G: tl.constexpr = HQ // HKV
    kb = pid % NKB
    bk = pid // NKB
    kh = bk % HKV
    b = bk // HKV
    keys = kb * BN + tl.arange(0, BN)
    dc = tl.arange(0, D)
    ke, ko, v, kc, ks = _kv_enc(K, V, C, S, b, kh, keys, T, HKV, D, BN, QUANT)
    sk = tl.load(SEG + b * T + keys)
    dke = tl.zeros([BN, H2], dtype=tl.float32)
    dko = tl.zeros([BN, H2], dtype=tl.float32)
    dv = tl.zeros([BN, D], dtype=tl.float32)
    for g in tl.static_range(G):
        h = kh * G + g
        for mb in range((kb * BN) // BM, T // BM):
            rows = mb * BM + tl.arange(0, BM)
            qe, qo, _c, _s = _q_enc(Q, C, S, b, h, rows, T, HQ, D, BM, QUANT)
            do = tl.load(DO + (b * T + rows)[:, None] * (HQ * D) + h * D + dc[None, :])
            lse = tl.load(LSE + (b * HQ + h) * T + rows)
            delta = tl.load(DELTA + (b * HQ + h) * T + rows)
            st = tl.dot(ke, tl.trans(qe))
            st = tl.dot(ko, tl.trans(qo), st) * scale2
            ok = _allowed_t(keys, rows, sk, tl.load(SEG + b * T + rows))
            pt = tl.where(ok, tl.math.exp2(st - lse[None, :]), 0.0)
            dv = tl.dot(pt.to(tl.bfloat16), do, dv)
            dpt = tl.dot(v, tl.trans(do))
            dst = (pt * (dpt - delta[None, :]) * scale).to(tl.bfloat16)
            dke = tl.dot(dst, qe, dke)
            dko = tl.dot(dst, qo, dko)
    a = dke.to(tl.bfloat16).to(tl.float32)
    z = dko.to(tl.bfloat16).to(tl.float32)
    koffs = (b * T + keys)[:, None] * (HKV * D) + kh * D + dc[None, :]
    tl.store(DK + koffs, tl.reshape(tl.join(a * kc + z * ks, z * kc - a * ks), [BN, D]).to(tl.bfloat16))
    tl.store(DV + koffs, dv.to(tl.bfloat16))


def _shape(q, k, v, cos, sin, seg):
    b, t, qd = q.shape
    hq, hkv = qd // HEAD, k.shape[-1] // HEAD
    assert q.dtype == k.dtype == v.dtype == torch.bfloat16 and k.shape == v.shape == (b, t, hkv * HEAD)
    assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous() and seg.is_contiguous()
    assert cos.shape == sin.shape == (b, 1, t, HEAD // 2) and cos.is_contiguous() and sin.is_contiguous()
    assert cos.dtype == sin.dtype == torch.float32 and seg.shape == (b, t) and hq % hkv == 0
    assert all(t % x == 0 for x in (CFG[0], CFG[2], CFG[3], CFG[5], CFG[6])) and t & (t - 1) == 0
    return b, t, hq, hkv


class FusedAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, cos, sin, seg, quant):
        b, t, hq, hkv = _shape(q, k, v, cos, sin, seg)
        o = torch.empty_like(q)
        lse = torch.empty((b, hq, t), device=q.device, dtype=torch.float32)
        _attn_fwd[(b * hq * (t // CFG[0]),)](q, k, v, cos, sin, seg, o, lse, SCALE * LOG2E,
                                             t, hq, hkv, HEAD, CFG[0], bool(quant),
                                             num_warps=CFG[1], enable_fp_fusion=False)
        ctx.save_for_backward(q, k, v, cos, sin, seg, o, lse)
        ctx.quant = bool(quant)
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, cos, sin, seg, o, lse = ctx.saved_tensors
        b, t, hq, hkv = _shape(q, k, v, cos, sin, seg)
        do = do.to(torch.bfloat16).contiguous()
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        delta = torch.empty_like(lse)
        _attn_bwd_dq[(b * hq * (t // CFG[2]),)](q, k, v, cos, sin, seg, o, do, lse, delta, dq,
                                                SCALE * LOG2E, SCALE, t, hq, hkv, HEAD, CFG[2], CFG[3],
                                                ctx.quant, num_warps=CFG[4], enable_fp_fusion=False)
        _attn_bwd_dkv[(b * hkv * (t // CFG[5]),)](q, k, v, cos, sin, seg, do, lse, delta, dk, dv,
                                                  SCALE * LOG2E, SCALE, t, hq, hkv, HEAD, CFG[5], CFG[6],
                                                  ctx.quant, num_warps=CFG[7], enable_fp_fusion=False)
        return dq, dk, dv, None, None, None, None


def fused_attention(q, k, v, cos, sin, seg, quant):
    """q [B,T,HQ*64], k/v [B,T,HKV*64] bf16 projections (pre-rotary); seg [B,T] int32; returns [B,T,HQ*64] bf16."""
    return FusedAttention.apply(q.contiguous(), k.contiguous(), v.contiguous(), cos, sin, seg, quant)
