"""R1 BF16 grouped projection for Ada. No device-to-host expert lengths.
Specialized for 512x512 expert projections. Ragged start/end on every tile, no work cap.
Triton grouped-GEMM programming model, https://triton-lang.org/main/getting-started/tutorials/08-grouped-gemm.html
"""

import torch
from torch.nn import functional as F
import triton
import triton.language as tl


@triton.jit
def _route_table(Off, Tile, G: tl.constexpr, BM: tl.constexpr):
    e = tl.arange(0, 32)
    end = tl.load(Off + e, mask=e < G, other=0)
    start = tl.load(Off + e - 1, mask=(e > 0) & (e < G), other=0)
    tiles = tl.cumsum((end - start + BM - 1) // BM, axis=0)
    tl.store(Tile + e, tiles, mask=e < G)


@triton.jit
def _project(
    A,
    B,
    C,
    Off,
    Tile,
    G: tl.constexpr,
    H: tl.constexpr,
    DX: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    # Each candidate output tile has exactly one owner. Surplus tiles return immediately.
    pid = tl.program_id(0)
    row = pid // (H // BN)
    col = pid % (H // BN)
    e = tl.arange(0, 32)
    ends = tl.load(Tile + e, mask=e < G, other=2147483647)
    g = tl.sum((row >= ends).to(tl.int32), axis=0)
    if g >= G:
        return
    first = tl.load(Off + g - 1, mask=g > 0, other=0)
    last = tl.load(Off + g)
    prev = tl.load(Tile + g - 1, mask=g > 0, other=0)
    m = first + (row - prev) * BM + tl.arange(0, BM)
    n = col * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for start in range(0, H, BK):
        a = tl.load(A + m[:, None] * H + start + k[None, :], mask=m[:, None] < last, other=0.0)
        if DX:
            b = tl.load(B + g * H * H + (start + k[:, None]) * H + n[None, :])
        else:
            b = tl.load(B + g * H * H + (start + k[:, None]) + n[None, :] * H)
        acc = tl.dot(a, b, acc)
    tl.store(C + m[:, None] * H + n[None, :], acc.to(tl.bfloat16), mask=m[:, None] < last)


@triton.jit
def _grad_weight(A, DY, DW, Off, H: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    g = pid // ((H // BM) * (H // BN))
    m = pid // (H // BN) % (H // BM) * BM + tl.arange(0, BM)
    n = pid % (H // BN) * BN + tl.arange(0, BN)
    first = tl.load(Off + g - 1, mask=g > 0, other=0)
    last = tl.load(Off + g)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    # Empty groups write zero. Each weight tile reduces K in token order.
    for j in range(first, last, BK):
        k = j + tl.arange(0, BK)
        trans = tl.load(DY + k[None, :] * H + m[:, None], mask=k[None, :] < last, other=0.0)
        a = tl.load(A + k[:, None] * H + n[None, :], mask=k[:, None] < last, other=0.0)
        acc = tl.dot(trans, a, acc)
    tl.store(DW + g * H * H + m[:, None] * H + n[None, :], acc.to(tl.bfloat16))


def tile_map(off, bm):
    ans = torch.empty_like(off)
    _route_table[(1,)](off, ans, len(off), bm, num_warps=1)
    return ans


def project(a, w, off, table, dx, shape):
    bm, bn, bk, warps, stages = shape
    z = torch.empty_like(a)
    if a.numel():
        grid = ((triton.cdiv(len(a), bm) + len(off) - 1) * (512 // bn),)
        _project[grid](
            a, w, z, off, table, len(off), 512, dx, bm, bn, bk, num_warps=warps, num_stages=stages
        )
    return z


def dw(a, dy, w, off, shape):
    bm, bn, bk, warps, stages = shape
    z = torch.empty_like(w)
    grid = (len(w) * (512 // bm) * (512 // bn),)
    _grad_weight[grid](a, dy, z, off, 512, bm, bn, bk, num_warps=warps, num_stages=stages)
    return z


class Grouped(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, w, off, table, shape, dw_shape, directions):
        assert a.is_contiguous() and w.is_contiguous() and off.is_contiguous()
        assert a.shape[1:] == (512,) and w.shape == (len(off), 512, 512) and 0 < len(off) <= 32
        assert a.dtype == w.dtype == torch.bfloat16 and off.dtype == torch.int32
        ctx.save_for_backward(a, w, off, table)
        ctx.cfg = (shape, dw_shape, directions)
        if "f" in directions:
            return project(a, w, off, table, False, shape)
        return torch._grouped_mm(a, w.transpose(1, 2), offs=off)

    @staticmethod
    def backward(ctx, dy):
        a, w, off, table = ctx.saved_tensors
        shape, ds, mode = ctx.cfg
        dy = dy.contiguous()
        dx = (
            project(dy, w, off, table, True, shape)
            if "x" in mode
            else torch._grouped_mm(dy, w, offs=off)
        )
        grad = dw(a, dy, w, off, ds) if "w" in mode else torch._grouped_mm(dy.t(), a, offs=off)
        return dx, grad, None, None, None, None, None


DEFAULT = (64, 128, 32, 4, 3)
DW = (64, 64, 32, 4, 4)


def multiply(a, w, off, tiles, shape=DEFAULT, dw_shape=DW, mode="fxw"):
    return Grouped.apply(a, w, off, tiles, shape, dw_shape, mode)


@triton.jit
def _pair_in(A, B, Order, GA, UB, H: tl.constexpr):
    slot = tl.program_id(0)
    col = tl.arange(0, H)
    origin = tl.load(Order + slot).to(tl.int32) // 2
    a = tl.load(A + origin * H + col)
    b = tl.load(B + origin * H + col)
    tl.store(GA + slot * H + col, a.to(tl.bfloat16))
    tl.store(UB + slot * H + col, b.to(tl.bfloat16))


@triton.jit
def _pair_grad(GA, UB, Inverse, A, B, H: tl.constexpr):
    token = tl.program_id(0)
    i = tl.load(Inverse + 2 * token).to(tl.int32)
    j = tl.load(Inverse + 2 * token + 1).to(tl.int32)
    col = tl.arange(0, H)
    a = tl.load(GA + i * H + col).to(tl.float32) + tl.load(GA + j * H + col).to(tl.float32)
    b = tl.load(UB + i * H + col).to(tl.float32) + tl.load(UB + j * H + col).to(tl.float32)
    tl.store(A + token * H + col, a)
    tl.store(B + token * H + col, b)


class PackedPair(torch.autograd.Function):
    """Distinct gate and up activations. Two unconditional contributions per live token."""

    @staticmethod
    def forward(ctx, a, b, order, inverse):
        assert a.is_contiguous() and b.is_contiguous() and a.shape == b.shape == (len(order) // 2, 512)
        assert order.is_contiguous() and inverse.is_contiguous() and a.dtype == b.dtype == torch.float32
        ctx.save_for_backward(inverse)
        g = torch.empty((len(order), 512), device=a.device, dtype=torch.bfloat16)
        u = torch.empty_like(g)
        if len(order):
            _pair_in[(len(order),)](a, b, order, g, u, 512, num_warps=2)
        return g, u

    @staticmethod
    def backward(ctx, dg, du):
        (inv,) = ctx.saved_tensors
        n = len(inv) // 2
        a = torch.empty((n, 512), device=dg.device, dtype=torch.float32)
        b = torch.empty_like(a)
        if n:
            _pair_grad[(n,)](dg.contiguous(), du.contiguous(), inv, a, b, 512, num_warps=2)
        return a, b, None, None


@triton.jit
def _combine(V, Inv, Mix, Out, H: tl.constexpr):
    i = tl.program_id(0)
    d = tl.arange(0, H)
    left = tl.load(Inv + 2 * i).to(tl.int32)
    right = tl.load(Inv + 2 * i + 1).to(tl.int32)
    a = tl.load(V + left * H + d).to(tl.float32)
    b = tl.load(V + right * H + d).to(tl.float32)
    left_mix = tl.load(Mix + 2 * i)
    right_mix = tl.load(Mix + 2 * i + 1)
    tl.store(Out + i * H + d, a * left_mix + b * right_mix)


@triton.jit
def _combine_bwd(V, Inv, Mix, Grad, DV, Products, H: tl.constexpr):
    i = tl.program_id(0)
    d = tl.arange(0, H)
    dy = tl.load(Grad + i * H + d)
    left = tl.load(Inv + 2 * i).to(tl.int32)
    right = tl.load(Inv + 2 * i + 1).to(tl.int32)
    a = tl.load(V + left * H + d).to(tl.float32)
    b = tl.load(V + right * H + d).to(tl.float32)
    left_mix = tl.load(Mix + 2 * i)
    right_mix = tl.load(Mix + 2 * i + 1)
    tl.store(DV + left * H + d, (dy * left_mix).to(tl.bfloat16))
    tl.store(DV + right * H + d, (dy * right_mix).to(tl.bfloat16))
    tl.store(Products + (2 * i) * H + d, dy * a)
    tl.store(Products + (2 * i + 1) * H + d, dy * b)


class Combine(torch.autograd.Function):
    """Consume sorted BF16 values directly. Match two rounded products then FP32 add."""

    @staticmethod
    def forward(ctx, values, inv, mix):
        n = len(mix)
        assert values.shape == (2 * n, 512) and mix.shape == (n, 2) and inv.shape == (2 * n,)
        assert values.is_contiguous() and mix.is_contiguous() and inv.is_contiguous()
        assert values.dtype == torch.bfloat16 and mix.dtype == torch.float32
        ctx.save_for_backward(values, inv, mix)
        out = mix.new_empty((n, 512))
        if n:
            _combine[(n,)](values, inv, mix, out, 512, num_warps=2, enable_fp_fusion=False)
        return out

    @staticmethod
    def backward(ctx, delta):
        values, inv, mix = ctx.saved_tensors
        n = len(mix)
        dv = torch.empty_like(values)
        products = mix.new_empty((n, 2, 512))
        if n:
            _combine_bwd[(n,)](values, inv, mix, delta.contiguous(), dv, products, 512, num_warps=2)
        # Match PyTorch's reduction order for the router gradient.
        return dv, None, products.sum(2)


@triton.jit
def _rot(
    X,
    C,
    S,
    Out,
    NT: tl.constexpr,
    NH: tl.constexpr,
    D: tl.constexpr,
    SXB: tl.constexpr,
    SXH: tl.constexpr,
    SXT: tl.constexpr,
    BACK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Adjacent rotary pairs are interleaved as (a0,b0,a1,b1,...).
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    t = p // D % NT
    h = p // (D * NT) % NH
    b = p // (D * NT * NH)
    d = p % D
    i = b * SXB + h * SXH + t * SXT + d * 2
    j = (b * NT + t) * D + d
    a = tl.load(X + i).to(tl.float32)
    z = tl.load(X + i + 1).to(tl.float32)
    c = tl.load(C + j)
    s = tl.load(S + j)
    if BACK:
        left = a * c + z * s
        right = z * c - a * s
    else:
        left = a * c - z * s
        right = z * c + a * s
    tl.store(Out + 2 * p, left.to(tl.bfloat16))
    tl.store(Out + 2 * p + 1, right.to(tl.bfloat16))


def apply_rot(x, c, s, back):
    b, h, t, d = x.shape
    assert c.shape == s.shape == (b, 1, t, 32) and x.stride(3) == 1 and d == 64
    assert c.is_contiguous() and s.is_contiguous() and c.dtype == s.dtype == torch.float32
    assert x.dtype == torch.bfloat16
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    block = 512
    assert x.numel() % (2 * block) == 0
    _rot[(x.numel() // (2 * block),)](
        x, c, s, out, t, h, d // 2, *x.stride()[:3], back, block, num_warps=4, enable_fp_fusion=False
    )
    return out


class Rotate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, c, s):
        ctx.save_for_backward(c, s)
        return apply_rot(x, c, s, False)

    @staticmethod
    def backward(ctx, g):
        c, s = ctx.saved_tensors
        return apply_rot(g if g.stride(-1) == 1 else g.contiguous(), c, s, True), None, None


class CachedCast(torch.autograd.Function):
    """Reuse only the value. Preserve one FP32 adjoint per visit before accumulation."""

    @staticmethod
    def forward(ctx, w, value):
        return value

    @staticmethod
    def backward(ctx, g):
        return g.float(), None


def weight(w, cache):
    if cache is None:
        return w.to(torch.bfloat16)
    if id(w) not in cache:
        cache[id(w)] = w.detach().to(torch.bfloat16)
    return CachedCast.apply(w, cache[id(w)])


def routed_change(gate_in, up_in, expert, gate, up, down, mix, casts, *, tiled=False, qat=None):
    """Exact top-2 routing and separate gate/up inputs for the R1 model.

    Keep the ordinary PyTorch BF16 GEMM unless explicitly training an alternate
    precision trajectory. The tiled path accumulates in FP32 throughout.
    """
    assert gate.shape == up.shape == down.shape == (29, 512, 512)
    assert gate_in.is_cuda and len(expert) == 2 * len(gate_in)
    if qat is not None:
        gate, up, down = map(qat.weight, (gate, up, down))
        gate_in, up_in = qat.activate(gate_in), qat.activate(up_in)
    order = expert.argsort(stable=True)
    counts = (expert[:, None] == torch.arange(len(gate), device=expert.device)).sum(0)
    off = counts.cumsum(0).to(torch.int32)
    inv = torch.empty_like(order)
    inv.scatter_(0, order, torch.arange(len(order), device=order.device))
    a, b = PackedPair.apply(gate_in, up_in, order, inv)
    tile = tile_map(off, DEFAULT[0]) if tiled else None

    def mm(x, w):
        ww = weight(w, casts)
        xx = x.to(torch.bfloat16)
        if tiled:
            return multiply(xx, ww, off, tile)
        return torch._grouped_mm(xx, ww.transpose(1, 2), offs=off)

    hidden = F.silu(mm(a, gate)) * mm(b, up)
    values = mm(qat.activate(hidden) if qat is not None else hidden, down)
    return Combine.apply(values, inv, mix), counts
