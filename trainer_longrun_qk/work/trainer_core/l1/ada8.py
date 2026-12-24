"""FP8 (e4m3) grouped expert GEMMs for sm89+ (RTX 4090). Ampere keeps the bf16 kernels in ada.py.
Row-wise scales for activations/grads, per-expert scales for weights; fp32 accumulate; bf16 output.
"""
import torch
import triton
import triton.language as tl

E4M3 = torch.float8_e4m3fn
FMAX = 448.0


def supported(device=None):
    return torch.cuda.is_available() and torch.cuda.get_device_capability(device) >= (8, 9)


def q_rows(x):
    s = x.float().abs().amax(1, keepdim=True).clamp_min(1e-12) / FMAX
    return (x.float() / s).to(E4M3), s.squeeze(1).contiguous()


def q_cols(x):
    s = x.float().abs().amax(0, keepdim=True).clamp_min(1e-12) / FMAX
    return (x.float() / s).to(E4M3), s.squeeze(0).contiguous()


def q_experts(w):
    s = w.float().abs().amax((1, 2), keepdim=True).clamp_min(1e-12) / FMAX
    return (w.float() / s).to(E4M3), s.flatten().contiguous()


@triton.jit
def _project8(A, SA, B, SB, C, Off, Tile, G: tl.constexpr, H: tl.constexpr, DX: tl.constexpr,
              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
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
    sa = tl.load(SA + m, mask=m < last, other=0.0)
    sb = tl.load(SB + g)
    acc = acc * sa[:, None] * sb
    tl.store(C + m[:, None] * H + n[None, :], acc.to(tl.bfloat16), mask=m[:, None] < last)


@triton.jit
def _grad_weight8(A, SA, DY, SD, DW, Off, H: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # dW[g] = dy[g]^T a[g]; dy is column-scaled (per output feature m), a column-scaled (per input feature n).
    pid = tl.program_id(0)
    g = pid // ((H // BM) * (H // BN))
    m = pid // (H // BN) % (H // BM) * BM + tl.arange(0, BM)
    n = pid % (H // BN) * BN + tl.arange(0, BN)
    first = tl.load(Off + g - 1, mask=g > 0, other=0)
    last = tl.load(Off + g)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for j in range(first, last, BK):
        kk = j + tl.arange(0, BK)
        trans = tl.load(DY + kk[None, :] * H + m[:, None], mask=kk[None, :] < last, other=0.0)
        a = tl.load(A + kk[:, None] * H + n[None, :], mask=kk[:, None] < last, other=0.0)
        acc = tl.dot(trans, a, acc)
    acc = acc * tl.load(SD + m)[:, None] * tl.load(SA + n)[None, :]
    tl.store(DW + g * H * H + m[:, None] * H + n[None, :], acc.to(tl.bfloat16))


SHAPE = (64, 128, 64, 4, 4)
DWSHAPE = (64, 64, 64, 4, 3)


def project8(a8, sa, w8, sw, off, table, dx, shape=SHAPE):
    bm, bn, bk, warps, stages = shape
    z = torch.empty(a8.shape, device=a8.device, dtype=torch.bfloat16)
    if a8.numel():
        grid = ((triton.cdiv(len(a8), bm) + len(off) - 1) * (512 // bn),)
        _project8[grid](a8, sa, w8, sw, z, off, table, len(off), 512, dx, bm, bn, bk,
                        num_warps=warps, num_stages=stages)
    return z


def dw8(a, dy, w, off, shape=DWSHAPE):
    # Column scales over all tokens (shared by every expert): one scale per feature.
    a8, sa = q_cols(a)
    d8, sd = q_cols(dy)
    bm, bn, bk, warps, stages = shape
    z = torch.empty(w.shape, device=a.device, dtype=torch.bfloat16)
    grid = (len(w) * (512 // bm) * (512 // bn),)
    _grad_weight8[grid](a8, sa, d8, sd, z, off, 512, bm, bn, bk, num_warps=warps, num_stages=stages)
    return z


class Grouped8(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, w, off, table):
        assert a.dtype == w.dtype == torch.bfloat16 and a.is_contiguous() and w.is_contiguous()
        a8, sa = q_rows(a)
        w8, sw = q_experts(w)
        ctx.save_for_backward(a, w, w8, sw, off, table)
        return project8(a8, sa, w8, sw, off, table, False)

    @staticmethod
    def backward(ctx, dy):
        a, w, w8, sw, off, table = ctx.saved_tensors
        dy = dy.contiguous()
        d8, sd = q_rows(dy)
        dx = project8(d8, sd, w8, sw, off, table, True)
        return dx, dw8(a, dy, w, off), None, None


def multiply8(a, w, off, table):
    return Grouped8.apply(a, w, off, table)
