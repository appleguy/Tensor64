"""Ragged Triton expert kernels for many narrow experts (std and half-shared up forms), any top-k.

Rows are sorted by expert and cut into tiles of BM rows; each kernel reads its inputs through the token
index, so nothing is copied or padded. Expert weight gradients are reduced in fp32 straight into .grad
(single process only). Projections back to 512 are written in routed order, so the sum over a token's
routes is a plain reduction. Math order matches the old path: bf16 products, fp32 mix and sum.
"""
import torch
import triton
import triton.language as tl

D = 512
BM = 64


@triton.jit
def _pair(A, B, S, WG, WU, Tok, TE, TF, TL, Gs, Us, H: tl.constexpr, P: tl.constexpr, D: tl.constexpr,
          BM: tl.constexpr, BK: tl.constexpr):
    t = tl.program_id(0)
    first = tl.load(TF + t)
    last = tl.load(TL + t)
    if first >= last:
        return
    e = tl.load(TE + t)
    m = first + tl.arange(0, BM)
    ok = m < last
    tok = tl.load(Tok + m, mask=ok, other=0)
    n = tl.arange(0, H)
    p = tl.arange(0, P)
    k = tl.arange(0, BK)
    ag = tl.full((BM, H), 0.0, tl.float32)
    au = tl.full((BM, P), 0.0, tl.float32)
    for start in range(0, D, BK):
        col = start + k
        a = tl.load(A + tok[:, None] * D + col[None, :], mask=ok[:, None], other=0.0)
        b = tl.load(B + tok[:, None] * D + col[None, :], mask=ok[:, None], other=0.0)
        wg = tl.load(WG + (e * H + n[None, :]) * D + col[:, None])
        wu = tl.load(WU + (e * P + p[None, :]) * D + col[:, None])
        ag = tl.dot(a, wg, ag)
        au = tl.dot(b, wu, au)
    tl.store(Gs + m[:, None] * H + n[None, :], ag.to(tl.bfloat16), mask=ok[:, None])
    tl.store(Us + m[:, None] * H + p[None, :], au.to(tl.bfloat16), mask=ok[:, None])
    if P < H:
        q = tl.arange(0, P)
        s = tl.load(S + tok[:, None] * P + q[None, :], mask=ok[:, None], other=0.0)
        tl.store(Us + m[:, None] * H + P + q[None, :], s, mask=ok[:, None])


@triton.jit
def _out(X, W, Order, TE, TF, TL, Out, LDX: tl.constexpr, C: tl.constexpr, TRANS: tl.constexpr, D: tl.constexpr,
         BM: tl.constexpr, BN: tl.constexpr):
    """Out[route] = X[row] @ W[e], W stored [C, D] (TRANS=0) or [D, C] (TRANS=1)."""
    pid = tl.program_id(0)
    t = pid // (D // BN)
    first = tl.load(TF + t)
    last = tl.load(TL + t)
    if first >= last:
        return
    e = tl.load(TE + t)
    m = first + tl.arange(0, BM)
    ok = m < last
    n = pid % (D // BN) * BN + tl.arange(0, BN)
    c = tl.arange(0, C)
    x = tl.load(X + m[:, None] * LDX + c[None, :], mask=ok[:, None], other=0.0)
    if TRANS:
        w = tl.load(W + e * D * C + n[None, :] * C + c[:, None])
    else:
        w = tl.load(W + e * D * C + c[:, None] * D + n[None, :])
    r = tl.load(Order + m, mask=ok, other=0)
    tl.store(Out + r[:, None] * D + n[None, :], tl.dot(x, w).to(tl.bfloat16), mask=ok[:, None])


@triton.jit
def _hidden_grad(DY, DY32, WD, Gs, Us, Mix, Tok, Order, TE, TF, TL, DG, DU, HM, DMix, H: tl.constexpr, D: tl.constexpr,
                 BM: tl.constexpr, BK: tl.constexpr):
    t = tl.program_id(0)
    first = tl.load(TF + t)
    last = tl.load(TL + t)
    if first >= last:
        return
    e = tl.load(TE + t)
    m = first + tl.arange(0, BM)
    ok = m < last
    tok = tl.load(Tok + m, mask=ok, other=0)
    r = tl.load(Order + m, mask=ok, other=0)
    n = tl.arange(0, H)
    k = tl.arange(0, BK)
    o = m[:, None] * H + n[None, :]
    g = tl.load(Gs + o, mask=ok[:, None], other=0.0).to(tl.float32)
    u = tl.load(Us + o, mask=ok[:, None], other=0.0).to(tl.float32)
    sig = 1.0 / (1.0 + tl.exp(-g))
    silu = (g * sig).to(tl.bfloat16).to(tl.float32)
    h = (silu * u).to(tl.bfloat16).to(tl.float32)
    hb = h.to(tl.bfloat16)
    acc = tl.full((BM, H), 0.0, tl.float32)
    # Router gradient in fp32: d(out)/d(mix) is the forward's bf16 route answer, rebuilt here and dotted with the
    # unrounded incoming gradient. The bf16 path could zero all 32 gradients of a token (review 12-23, arch-math).
    dm = tl.full((BM,), 0.0, tl.float32)
    for start in range(0, D, BK):
        col = start + k
        y32 = tl.load(DY32 + tok[:, None] * D + col[None, :], mask=ok[:, None], other=0.0)
        y = tl.load(DY + tok[:, None] * D + col[None, :], mask=ok[:, None], other=0.0)
        w = tl.load(WD + e * D * H + col[:, None] * H + n[None, :])
        acc = tl.dot(y, w, acc)
        answer = tl.dot(hb, tl.trans(w)).to(tl.bfloat16).to(tl.float32)
        dm += tl.sum(answer * y32, axis=1)
    mix = tl.load(Mix + r, mask=ok, other=0.0)
    tl.store(DMix + r, dm, mask=ok)
    dh = acc * mix[:, None]
    tl.store(HM + o, (h * mix[:, None]).to(tl.bfloat16), mask=ok[:, None])
    tl.store(DU + o, (dh * silu).to(tl.bfloat16), mask=ok[:, None])
    tl.store(DG + o, (dh * u * sig * (1.0 + g * (1.0 - sig))).to(tl.bfloat16), mask=ok[:, None])


@triton.jit
def _weight_grad(L, R, Tok, Off, Grad, LDL: tl.constexpr, C: tl.constexpr, TRANS: tl.constexpr, D: tl.constexpr,
                 BN: tl.constexpr, BK: tl.constexpr):
    """Grad[e] += L[rows of e]^T @ R[token of row], reduced in fp32."""
    pid = tl.program_id(0)
    e = pid // (D // BN)
    n = pid % (D // BN) * BN + tl.arange(0, BN)
    c = tl.arange(0, C)
    first = tl.load(Off + e)
    last = tl.load(Off + e + 1)
    if first >= last:
        return
    acc = tl.full((C, BN), 0.0, tl.float32)
    for j in range(first, last, BK):
        k = j + tl.arange(0, BK)
        ok = k < last
        tok = tl.load(Tok + k, mask=ok, other=0)
        lt = tl.load(L + k[None, :] * LDL + c[:, None], mask=ok[None, :], other=0.0)
        r = tl.load(R + tok[:, None] * D + n[None, :], mask=ok[:, None], other=0.0)
        acc = tl.dot(lt, r, acc)
    if TRANS:
        o = Grad + e * D * C + n[None, :] * C + c[:, None]
    else:
        o = Grad + e * D * C + c[:, None] * D + n[None, :]
    tl.store(o, tl.load(o) + acc)


@triton.jit
def _reduce(V, Mix, Out, K: tl.constexpr, C: tl.constexpr, LDV: tl.constexpr, USE_MIX: tl.constexpr, BC: tl.constexpr, KP: tl.constexpr):
    pid = tl.program_id(0)
    i = pid // (C // BC)
    c = pid % (C // BC) * BC + tl.arange(0, BC)
    k = tl.arange(0, KP)
    km = k < K  # KP = next power of two >= K (top-24 etc.)
    v = tl.load(V + (i * K + k[:, None]) * LDV + c[None, :], mask=km[:, None], other=0.0).to(tl.float32)
    if USE_MIX:
        v = v * tl.load(Mix + i * K + k, mask=km, other=0.0)[:, None]
    tl.store(Out + i * C + c, tl.sum(v, axis=0))


def _sum_routes(v, k, mix=None):
    c = v.size(1)
    n = v.size(0) // k
    out = torch.empty((n, c), dtype=torch.float32, device=v.device)
    bc = min(c, 128)
    _reduce[(n * (c // bc),)](v, mix if mix is not None else out, out, k, c, c, mix is not None, bc, 1 << (k - 1).bit_length(), num_warps=4)
    return out


def plan(expert, experts):
    n, k = expert.shape
    flat = expert.reshape(-1)
    m = flat.numel()
    dev = flat.device
    keys, order = torch.sort(flat.to(torch.uint8) if experts <= 256 else flat.to(torch.int16), stable=True)
    off = torch.searchsorted(keys.to(torch.int32), torch.arange(experts + 1, device=dev, dtype=torch.int32))
    counts = torch.diff(off)
    tiles = (counts + BM - 1) // BM
    cum = tiles.cumsum(0)
    t = torch.arange((m + BM - 1) // BM + experts, device=dev)
    e = torch.searchsorted(cum, t, right=True)
    live = e < experts
    e = e.clamp(max=experts - 1)
    first = off[e] + (t - (cum - tiles)[e]) * BM
    last = torch.where(live, torch.minimum(off[e + 1], first + BM), first)
    i32 = lambda x: x.to(torch.int32).contiguous()
    return dict(order=order.contiguous(), tok=i32(order // k), off=i32(off), te=i32(e), tf=i32(first), tl=i32(last)), counts


def _master_grad(p):
    if p.grad is None:
        p.grad = torch.zeros_like(p)
    assert p.grad.dtype == torch.float32 and p.grad.is_contiguous()
    return p.grad


def _bf(x):
    return x.detach().to(torch.bfloat16).contiguous()


class Ragged(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u1, u2, s, mix, masters, t, views):
        # views (QAT, T64_QAT_TILE=1): fake-quantised stand-ins the kernels compute with; weight gradients still go to masters.
        gate, up, down = masters if views is None else views
        n, k = mix.shape
        h_, p_ = gate.size(1), up.size(1)
        m = n * k
        a, b, mix = _bf(u1), _bf(u2), mix.contiguous()
        g = torch.empty((m, h_), dtype=torch.bfloat16, device=a.device)
        u = torch.empty_like(g)
        tiles = len(t["te"])
        _pair[(tiles,)](a, b, _bf(s) if s is not None else b, _bf(gate), _bf(up), t["tok"], t["te"], t["tf"], t["tl"],
                        g, u, h_, p_, D, BM, 32, num_warps=4)
        h = torch.nn.functional.silu(g) * u
        o = torch.empty((m, D), dtype=torch.bfloat16, device=a.device)
        _out[(tiles * (D // 128),)](h, _bf(down), t["order"], t["te"], t["tf"], t["tl"], o, h_, h_, True, D, BM, 128, num_warps=4)
        ctx.save_for_backward(a, b, g, u, mix)
        ctx.t, ctx.masters, ctx.views, ctx.shared = t, masters, views, s is not None
        return _sum_routes(o, k, mix)

    @staticmethod
    def backward(ctx, dy):
        a, b, g, u, mix = ctx.saved_tensors
        t, (gate, up, down) = ctx.t, (ctx.masters if ctx.views is None else ctx.views)
        g_master, u_master, d_master = ctx.masters
        n, k = mix.shape
        h_, p_ = gate.size(1), up.size(1)
        e_ = gate.size(0)
        tiles = len(t["te"])
        dy32, dy = dy.detach().float().contiguous(), _bf(dy)
        dg, du, hm = torch.empty_like(g), torch.empty_like(g), torch.empty_like(g)
        dmix = torch.empty(n * k, dtype=torch.float32, device=dy.device)
        _hidden_grad[(tiles,)](dy, dy32, _bf(down), g, u, mix, t["tok"], t["order"], t["te"], t["tf"], t["tl"], dg, du, hm, dmix,
                               h_, D, BM, 32, num_warps=4)
        grid = (e_ * (D // 64),)
        _weight_grad[grid](hm, dy, t["tok"], t["off"], _master_grad(d_master), h_, h_, True, D, 64, 64, num_warps=4)
        _weight_grad[grid](dg, a, t["tok"], t["off"], _master_grad(g_master), h_, h_, False, D, 64, 64, num_warps=4)
        _weight_grad[grid](du, b, t["tok"], t["off"], _master_grad(u_master), h_, p_, False, D, 64, 64, num_warps=4)
        o = torch.empty((n * k, D), dtype=torch.bfloat16, device=dy.device)
        args = t["order"], t["te"], t["tf"], t["tl"], o
        _out[(tiles * (D // 128),)](dg, _bf(gate), *args, h_, h_, False, D, BM, 128, num_warps=4)
        da = _sum_routes(o, k)
        _out[(tiles * (D // 128),)](du, _bf(up), *args, h_, p_, False, D, BM, 128, num_warps=4)
        db = _sum_routes(o, k)
        ds = None
        if ctx.shared:
            back = torch.empty((n * k, h_ - p_), dtype=torch.bfloat16, device=dy.device)
            back[t["order"]] = du[:, p_:]
            ds = _sum_routes(back, k)
        return da, db, ds, dmix.view(n, k), None, None, None


def ragged_experts(u1, u2, shared, expert, gate, up, down, mix, views=None):
    assert u1.size(1) == D and (shared is None or shared.size(1) == gate.size(1) - up.size(1) == up.size(1))
    assert not (torch.distributed.is_available() and torch.distributed.is_initialized())
    t, counts = plan(expert, gate.size(0))
    assert views is None or all(v.shape == m.shape for v, m in zip(views, (gate, up, down)))
    return Ragged.apply(u1, u2, shared, mix, (gate, up, down), t, views), counts
