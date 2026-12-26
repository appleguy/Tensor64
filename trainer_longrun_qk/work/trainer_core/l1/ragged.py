"""Ragged Triton expert kernels for many narrow experts (std and half-shared up forms), any top-k.

Rows are sorted by expert and cut into tiles of BM rows; each kernel reads its inputs through the token
index, so nothing is copied or padded. Expert weight gradients are reduced in fp32 straight into .grad
(single process only). Projections back to 512 are written in routed order, so the sum over a token's
routes is a plain reduction. Math order matches the old path: bf16 products, fp32 mix and sum.
"""
import os

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice as _ld

# T64_EXPERT_BF16_CACHE=1 (tensor64-trainspeed 12-24): reuse the bf16 copy of each fp32 expert stack across calls
# until the master changes in place (optimizer step, load); same values, so bit-identical. Default 0.
_W_CACHE = os.environ.get("T64_EXPERT_BF16_CACHE", "0") == "1"
_w_cache = {}
# T64_RAGGED_TUNE=1 (tensor64-trainspeed 12-24): per-GPU launch configs, timed by tools/trainspeed/ragged_bench.py.
# The backward hidden-gradient kernel spills ~12 KB per thread at 4 warps (ptxas); the tuned configs split it into a
# matmul kernel (writes the fp32 accumulator) and an elementwise kernel with the same formulas.
#   sm_86 (RTX 3070, flux f2 bench 12-24, 4096 tokens): split (4 warps, BK 16), _out BN 64: about -19% fwd+bwd.
#     BK 16 sums the hidden-gradient dot in a different order: close (1e-7 relative), not bit-identical.
#   sm_89 (RTX 4090, wrx80 s4 bench 12-24, 16384 tokens): split (4 warps, BK 32), default _pair: -17% fwd+bwd,
#     same accumulation order, bit-identical. (The earlier 8-warp split with _pair at 8 warps BK 16 was 3% slower than default.)
#   Other GPUs keep the defaults.
_TUNE = os.environ.get("T64_RAGGED_TUNE", "0")
assert _TUNE in ("0", "1"), _TUNE
_LAYOUT = os.environ.get("T64_RAGGED_LAYOUT", "0")
assert _LAYOUT in ("0", "compact", "transpose", "retain"), _LAYOUT
# T64_RAGGED_FUSED_SILU=1: fuse PyTorch SiLU into the compact multiply kernel. Same BF16 rounding
# boundaries and backward; the ordinary F.silu plus _compact_mul path stays the default. Default 0.
_FUSED_SILU = os.environ.get("T64_RAGGED_FUSED_SILU", "0") == "1"
_WG_SPLIT = os.environ.get("T64_RAGGED_WG_SPLIT", "0") == "1"
_wt_cache = {}
# (PAIR_CFG (num_warps, BK), HG_SPLIT (dot warps, dot BK, epilogue rows, epilogue warps) or None,
#  OUT_CFG _out (BN, num_warps), WG_CFG _weight_grad (BN, BK, num_warps))
DEFAULT_CFG = ((4, 32), None, (128, 4), (64, 64, 4))
TUNED_CFG = {
    (8, 6): ((4, 32), (4, 16, 16, 4), (64, 4), (64, 64, 4)),
    (8, 9): ((4, 32), (4, 32, 16, 4), (128, 4), (64, 64, 4)),
}
_cap = torch.cuda.get_device_capability() if _TUNE == "1" and torch.cuda.is_available() else None
PAIR_CFG, HG_SPLIT, OUT_CFG, WG_CFG = TUNED_CFG.get(_cap, DEFAULT_CFG)
# Opt-in diagnostic for the measured wide gated compact geometry on SM86.
if (os.environ.get("T64_RAGGED_COMPACT_TILES") == "1" and _cap == (8, 6)
        and _LAYOUT == "compact" and os.environ.get("T64_ATTN_GATE") == "head"
        and os.environ.get("T64_EXPERTS") == "64" and os.environ.get("T64_EXPERT_HIDDEN") == "256"
        and os.environ.get("T64_HYBRID_SHARED") == "128" and os.environ.get("T64_TOPK") == "8"):
    PAIR_CFG, OUT_CFG = (8, 32), (128, 4)

D = 512
BM = 64


def weight_grad_parts(compact, experts, hidden, topk):
    """Stripe the output channels only. Each stripe still reduces every routed row in order."""
    if not compact or _cap != (8, 9):
        return 1
    return 2 if hidden == 256 or (_WG_SPLIT and (experts, hidden, topk) == (128, 128, 16)) else 1


def _layout(cap, masters, k, shared, views):
    if _LAYOUT == "0" or cap not in TUNED_CFG or HG_SPLIT is None or views is not None or shared is None:
        return "0"
    if _LAYOUT == "transpose" and not (_W_CACHE and all(isinstance(w, torch.nn.Parameter) for w in masters)):
        return "0"
    # At 15 visits, retaining the wide top-8 route outputs costs 480 MiB per
    # microbatch of 8 rows. The top-16 model would require twice that much.
    if _LAYOUT == "retain" and k != 8:
        return "0"
    gate, up, down = masters
    e, h, d = gate.shape
    if (d == D and (e, h, k) in ((64, 256, 8), (128, 128, 16))
            and up.shape == (e, h // 2, d) and down.shape == (e, d, h)
            and shared.size(1) == h // 2 and all(w.dtype == torch.float32 for w in masters)):
        return _LAYOUT
    return "0"


@triton.jit
def _pair(A, B, S, WG, WU, Tok, TE, TF, TL, Gs, Us, H: tl.constexpr, P: tl.constexpr, D: tl.constexpr,
          BM: tl.constexpr, BK: tl.constexpr, COMPACT: tl.constexpr = False):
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
    tl.store(Us + m[:, None] * (P if COMPACT else H) + p[None, :], au.to(tl.bfloat16), mask=ok[:, None])
    if P < H and not COMPACT:
        q = tl.arange(0, P)
        s = tl.load(S + tok[:, None] * P + q[None, :], mask=ok[:, None], other=0.0)
        tl.store(Us + m[:, None] * H + P + q[None, :], s, mask=ok[:, None])


@triton.jit
def _compact_up(U, m, tok, M, H: tl.constexpr):
    # Private rows are in expert order. The tail has just one shared row per token.
    n = tl.arange(0, H)
    row = tl.where(n[None, :] < H // 2, m[:, None], M + tok[:, None])
    return tl.load(U + row * (H // 2) + n[None, :] % (H // 2), mask=m[:, None] < M, other=0.0)


@triton.jit
def _compact_mul(X, U, Tok, M, H: tl.constexpr, BR: tl.constexpr, G=None):
    # Keep PyTorch's forward SiLU rounding. Overwrite only its temporary result.
    # With G, read the saved g into a separate X and compute x / (1 + exp(-x)) in
    # fp32 with libdevice exp and rounded division before the same bf16 multiply.
    m = tl.program_id(0) * BR + tl.arange(0, BR)
    o = m[:, None] * H + tl.arange(0, H)[None, :]
    tok = tl.load(Tok + m, mask=m < M, other=0)
    if G is None:
        x = tl.load(X + o, mask=m[:, None] < M, other=0.0)
    else:
        g = tl.load(G + o, mask=m[:, None] < M, other=0.0).to(tl.float32)
        x = tl.div_rn(g, 1.0 + _ld.exp(-g)).to(tl.bfloat16, fp_downcast_rounding="rtne")
    u = _compact_up(U, m, tok, M, H)
    prod = x.to(tl.float32) * u.to(tl.float32)
    tl.store(X + o, prod.to(tl.bfloat16, fp_downcast_rounding="rtne"), mask=m[:, None] < M)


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
def _hidden_dot(DY, DY32, WD, Gs, Us, Order, Tok, TE, TF, TL, ACC, DMix, H: tl.constexpr, D: tl.constexpr,
                BM: tl.constexpr, BK: tl.constexpr, M=None):
    """Compute dy @ down[e]. Rebuild route answers only if the forward didn't retain them."""
    t = tl.program_id(0)
    first = tl.load(TF + t)
    last = tl.load(TL + t)
    if first >= last:
        return
    e = tl.load(TE + t)
    m = first + tl.arange(0, BM)
    ok = m < last
    tok = tl.load(Tok + m, mask=ok, other=0)
    row = tok * D
    k = tl.arange(0, BK)
    if DMix is not None:
        gp = tl.make_block_ptr(Gs, (last, H), (H, 1), (first, 0), (BM, H), (1, 0))
        g = tl.load(gp, boundary_check=(0,), padding_option="zero").to(tl.float32)
        if M is None:
            up = tl.make_block_ptr(Us, (last, H), (H, 1), (first, 0), (BM, H), (1, 0))
            u = tl.load(up, boundary_check=(0,), padding_option="zero").to(tl.float32)
        else:
            u = _compact_up(Us, m, tok, M, H).to(tl.float32)
        hb = (((g * (1.0 / (1.0 + tl.exp(-g)))).to(tl.bfloat16).to(tl.float32)) * u).to(tl.bfloat16)
    wp = tl.make_block_ptr(WD + e * D * H, (D, H), (H, 1), (0, 0), (BK, H), (1, 0))
    acc = tl.full((BM, H), 0.0, tl.float32)
    if DMix is not None:
        dm = tl.full((BM,), 0.0, tl.float32)
    for start in range(0, D, BK):
        y = tl.load(DY + row[:, None] + (start + k)[None, :], mask=ok[:, None], other=0.0)
        w = tl.load(wp)
        acc = tl.dot(y, w, acc)
        if DMix is not None:
            y32 = tl.load(DY32 + row[:, None] + (start + k)[None, :], mask=ok[:, None], other=0.0)
            answer = tl.dot(hb, tl.trans(w)).to(tl.bfloat16).to(tl.float32)
            dm += tl.sum(answer * y32, axis=1)
        wp = tl.advance(wp, (BK, 0))
    if DMix is not None:
        tl.store(DMix + tl.load(Order + m, mask=ok, other=0), dm, mask=ok)
    ap = tl.make_block_ptr(ACC, (last, H), (H, 1), (first, 0), (BM, H), (1, 0))
    tl.store(ap, acc, boundary_check=(0,))


@triton.jit
def _hidden_epi(ACC, Gs, Us, Mix, Order, DG, DU, HM, M, H: tl.constexpr, BR: tl.constexpr, Tok=None):
    m = tl.program_id(0) * BR + tl.arange(0, BR)
    ok = m < M
    n = tl.arange(0, H)
    o = m[:, None] * H + n[None, :]
    g = tl.load(Gs + o, mask=ok[:, None], other=0.0).to(tl.float32)
    r = tl.load(Order + m, mask=ok, other=0)
    if Tok is None:
        u = tl.load(Us + o, mask=ok[:, None], other=0.0).to(tl.float32)
        du_off = o
    else:
        tok = tl.load(Tok + m, mask=ok, other=0)
        u = _compact_up(Us, m, tok, M, H).to(tl.float32)
        # Order is a permutation. Write the shared half directly in token/top-k
        # order for _sum_routes; the private half stays sorted for both GEMMs.
        row = tl.where(n[None, :] < H // 2, m[:, None], M + r[:, None])
        du_off = row * (H // 2) + n[None, :] % (H // 2)
    mix = tl.load(Mix + r, mask=ok, other=0.0)
    sig = 1.0 / (1.0 + tl.exp(-g))
    silu = (g * sig).to(tl.bfloat16).to(tl.float32)
    h = (silu * u).to(tl.bfloat16).to(tl.float32)
    dh = tl.load(ACC + o, mask=ok[:, None], other=0.0) * mix[:, None]
    tl.store(HM + o, (h * mix[:, None]).to(tl.bfloat16), mask=ok[:, None])
    tl.store(DU + du_off, (dh * silu).to(tl.bfloat16), mask=ok[:, None])
    tl.store(DG + o, (dh * u * sig * (1.0 + g * (1.0 - sig))).to(tl.bfloat16), mask=ok[:, None])


@triton.jit
def _weight_grad(L, R, Tok, Off, Grad, LDL: tl.constexpr, C: tl.constexpr, TRANS: tl.constexpr, D: tl.constexpr,
                 BN: tl.constexpr, BK: tl.constexpr, PARTS: tl.constexpr = 1):
    """Grad[e] += L[rows of e]^T @ R[token of row], reduced in fp32."""
    pid = tl.program_id(0)
    e = pid // (PARTS * (D // BN))
    n = pid // PARTS % (D // BN) * BN + tl.arange(0, BN)
    c = pid % PARTS * (C // PARTS) + tl.arange(0, C // PARTS)
    first = tl.load(Off + e)
    last = tl.load(Off + e + 1)
    if first >= last:
        return
    acc = tl.full((C // PARTS, BN), 0.0, tl.float32)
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


def _route_vjp(routes, dy):
    # routes are the actual BF16 down-projection values used by the forward.
    # Keep the incoming gradient and reduction in FP32, including tiny values.
    y = routes.view(dy.size(0), -1, D)
    return (y.float() * dy[:, None, :]).sum(-1)


_route_vjp_compiled = None


def _saved_mix_grad(routes, dy):
    global _route_vjp_compiled
    if not routes.is_cuda:
        return _route_vjp(routes, dy)
    if _route_vjp_compiled is None:
        _route_vjp_compiled = torch.compile(_route_vjp, fullgraph=True, dynamic=False)
    return _route_vjp_compiled(routes, dy)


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


def _bfw(p):
    """bf16 copy of an expert weight stack (cached under T64_EXPERT_BF16_CACHE=1 while p is unchanged)."""
    if not (_W_CACHE and isinstance(p, torch.nn.Parameter)):  # QAT views are fresh tensors: no cache
        return _bf(p)
    hit = _w_cache.get(id(p))
    if (hit is not None and hit[0] is p and hit[1] == p._version and hit[2] == p.data_ptr()
            and hit[4] is p.untyped_storage()):
        return hit[3]
    _wt_cache.pop(id(p), None)
    w = _bf(p)
    _w_cache[id(p)] = (p, p._version, p.data_ptr(), w, p.untyped_storage())
    return w


@triton.jit
def _transpose_tiles(W, WT, C: tl.constexpr, D: tl.constexpr, B: tl.constexpr):
    # The selected gate/up widths and D are exact multiples of B.
    tile = tl.program_id(0)
    base = tl.program_id(1) * C * D
    c = (tile // (D // B)) * B + tl.arange(0, B)
    d = (tile % (D // B)) * B + tl.arange(0, B)
    x = tl.load(W + base + c[:, None] * D + d[None, :])
    tl.store(WT + base + d[:, None] * C + c[None, :], tl.trans(x))


def _bfw_transposed(p):
    """Cached [expert, D, C] for the two backward input projections only."""
    w = _bfw(p)
    hit = _wt_cache.get(id(p))
    # A fresh native BF16 copy after a version/storage change forces a repack.
    if hit is not None and hit[0] is w:
        return hit[1]
    e, c, d = w.shape
    wt = w.new_empty((e, d, c))
    block = 64
    _transpose_tiles[((c // block) * (d // block), e)](w, wt, c, d, block, num_warps=4)
    _wt_cache[id(p)] = (w, wt)
    return wt


class Ragged(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u1, u2, s, mix, masters, t, views):
        # views (QAT, T64_QAT_TILE=1): fake-quantised stand-ins the kernels compute with; weight gradients still go to masters.
        gate, up, down = masters if views is None else views
        n, k = mix.shape
        h_, p_ = gate.size(1), up.size(1)
        m = n * k
        layout = _layout(_cap, masters, k, s, views)
        compact = ctx.compact = layout == "compact"
        ctx.transpose_weights = layout == "transpose"
        ctx.retain_routes = layout == "retain"
        fused_silu = ctx.fused_silu = compact and _FUSED_SILU
        a, b, mix = _bf(u1), _bf(u2), mix.contiguous()
        g = torch.empty((m, h_), dtype=torch.bfloat16, device=a.device)
        if compact:
            u = g.new_empty((m + n, p_))
            u[m:].copy_(s)
            shared = b  # unused by the compact _pair
        else:
            u = torch.empty_like(g)
            shared = _bf(s) if s is not None else b
        tiles = len(t["te"])
        _pair[(tiles,)](a, b, shared, _bfw(gate), _bfw(up), t["tok"], t["te"], t["tf"], t["tl"],
                        g, u, h_, p_, D, BM, PAIR_CFG[1], compact, num_warps=PAIR_CFG[0])
        if fused_silu:
            h = torch.empty_like(g)
            br = 2048 // h_
            _compact_mul[(triton.cdiv(m, br),)](h, u, t["tok"], m, h_, br, g, num_warps=4)
        else:
            h = torch.nn.functional.silu(g)
            if compact:
                br = 2048 // h_
                _compact_mul[(triton.cdiv(m, br),)](h, u, t["tok"], m, h_, br, num_warps=4)
            else:
                h = h * u
        o = torch.empty((m, D), dtype=torch.bfloat16, device=a.device)
        _out[(tiles * (D // OUT_CFG[0]),)](h, _bfw(down), t["order"], t["te"], t["tf"], t["tl"], o, h_, h_, True, D, BM, OUT_CFG[0],
                                           num_warps=OUT_CFG[1])
        ctx.save_for_backward(a, b, g, u, mix, o if ctx.retain_routes else None)
        ctx.t, ctx.masters, ctx.views, ctx.shared = t, masters, views, s is not None
        return _sum_routes(o, k, mix)

    @staticmethod
    def backward(ctx, dy):
        a, b, g, u, mix, routes = ctx.saved_tensors
        t, (gate, up, down) = ctx.t, (ctx.masters if ctx.views is None else ctx.views)
        g_master, u_master, d_master = ctx.masters
        n, k = mix.shape
        h_, p_ = gate.size(1), up.size(1)
        e_ = gate.size(0)
        compact = ctx.compact
        tiles = len(t["te"])
        dy32, dy = dy.detach().float().contiguous(), _bf(dy)
        dg, du, hm = torch.empty_like(g), torch.empty_like(g), torch.empty_like(g)
        dmix = torch.empty(n * k, dtype=torch.float32, device=dy.device) if routes is None else None
        if HG_SPLIT is None:
            _hidden_grad[(tiles,)](dy, dy32, _bfw(down), g, u, mix, t["tok"], t["order"], t["te"], t["tf"], t["tl"], dg, du, hm,
                                   dmix, h_, D, BM, 32, num_warps=4)
        else:
            dw, dbk, er, ew = HG_SPLIT
            acc = torch.empty(g.shape, dtype=torch.float32, device=g.device)
            _hidden_dot[(tiles,)](dy, dy32, _bfw(down), g, u, t["order"], t["tok"], t["te"], t["tf"], t["tl"], acc, dmix,
                                  h_, D, BM, dbk, len(g) if compact else None, num_warps=dw)
            _hidden_epi[(triton.cdiv(len(g), er),)](acc, g, u, mix, t["order"], dg, du, hm, len(g), h_, er,
                                                     t["tok"] if compact else None, num_warps=ew)
            del acc
            if routes is not None:
                dmix = _saved_mix_grad(routes, dy32)
        wn, wk, ww = WG_CFG
        grid = (e_ * (D // wn),)
        # On sm89 expose more independent output tiles for 64 wide experts.
        # Adjacent CTAs reuse R. Neither the reduction nor the master layout changes.
        parts = weight_grad_parts(compact, e_, h_, k)
        wide = (grid[0] * parts,)
        ldu = p_ if compact else h_
        _weight_grad[wide](hm, dy, t["tok"], t["off"], _master_grad(d_master), h_, h_, True, D, wn, wk, parts, num_warps=ww)
        _weight_grad[wide](dg, a, t["tok"], t["off"], _master_grad(g_master), h_, h_, False, D, wn, wk, parts, num_warps=ww)
        _weight_grad[grid](du, b, t["tok"], t["off"], _master_grad(u_master), ldu, p_, False, D, wn, wk, num_warps=ww)
        o = torch.empty((n * k, D), dtype=torch.bfloat16, device=dy.device)
        args = t["order"], t["te"], t["tf"], t["tl"], o
        trans = ctx.transpose_weights
        weight = _bfw_transposed if trans else _bfw
        _out[(tiles * (D // OUT_CFG[0]),)](dg, weight(gate), *args, h_, h_, trans, D, BM, OUT_CFG[0], num_warps=OUT_CFG[1])
        da = _sum_routes(o, k)
        _out[(tiles * (D // OUT_CFG[0]),)](du, weight(up), *args, ldu, p_, trans, D, BM, OUT_CFG[0], num_warps=OUT_CFG[1])
        db = _sum_routes(o, k)
        ds = None
        if compact:
            ds = _sum_routes(du.view(-1, p_)[n * k:], k)
        elif ctx.shared:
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
