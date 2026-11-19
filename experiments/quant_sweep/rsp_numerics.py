#!/usr/bin/env python3
"""Exact RSP vector-unit arithmetic for Monad weight formats, in PyTorch (b-5fbif.8).

What is emulated bit-exactly (integer values carried in float64, exact while |x| < 2^53):
  * Activations: per-vector Q15 (or production Q13) codes. C rule of norm_quant.c:t64_quantize_act:
    f32 scale = max(1e-8, amax) / qmax, f32 inverse, round-nearest-even of x*inverse, clamp to +-qmax.
  * Weight lanes: integer code shifted to a lane position. LPV puts a signed byte at bits 15:8 (code<<8),
    LUV an unsigned byte at bits 14:7 (byte<<7, zero point 128<<7 removed inside the accumulator),
    a two's-complement nibble masked in place at bits 15:12 is code<<12, the production unpack
    (vand / vmudl by 4096,256,16) leaves an unsigned nibble at bits 3:0 (code+8, zero point via group sums).
  * MAC + readout (one lane = one output row; element-broadcast activation; accumulator is 48 bits):
      vmudh/vmadh : acc += (a*w) << 16; read ACC_HI:ACC_MD with vsar -> exact signed 32-bit dot (wraps mod 2^32).
      vmulf/vmacf : acc  = 2*a*w + 0x8000 on the first column, acc += 2*a*w after; acc wraps mod 2^48;
                    VD = clamp_s16(acc >> 16)   ("vd16": rounding + clamp)  or
                    vsar ACC_HI:ACC_MD = acc >> 16 unclamped ("acc32": rounding only).
  * Group scale application: production ScaledGemv contract floor(D*S/512) with S unsigned Q0.15 (>=1) relative to an
    fp16 per-row base, summed exactly over groups ("q6"); or exact pow2 shift for block-float ("shift"); or
    fp16 scale per group applied on the host ("fp16").
Not emulated: RMSNorm, RoPE, softmax, SiLU and the attention dots run in FP32 (KV storage formats are emulated by
kv_fake_quant). The source of each rule is in the module docstrings of rsp_weight_format_bench/generate.py,
kernels/rsp_scaled_i4.S and kernels/norm_quant.c in this repo.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

S16_MIN, S16_MAX = -32768, 32767
TWO48, TWO47, TWO32, TWO31 = 2.0 ** 48, 2.0 ** 47, 2.0 ** 32, 2.0 ** 31
# fp16 scale floor (b-5fbif.11): Falcon's Mamba in_proj has output rows with amax 1e-37..1e-16
# (layers.11 rows 476/1244, layers.22 rows 99/867 per lanes-854). fp16(half) rounds those row
# bases to 0, so s/base = inf and codes = NaN. Floor the base instead: the row then dequantizes
# to exact zeros (codes round to 0) and costs 1 LSB of scale, never NaN.
SCALE_FLOOR = 2.0 ** -14


# ---------------------------------------------------------------- lane-level scalar references (tests use these)
def _wrap(x: int, bits: int) -> int:
    m = 1 << bits
    x %= m
    return x - m if x >= m >> 1 else x


def _clamp16(x: int) -> int:
    return max(S16_MIN, min(S16_MAX, x))


def ref_vmulf_chain(a: list[int], w: list[int]) -> tuple[int, int, int]:
    """One lane: VMULF on the first pair, VMACF on the rest. Returns (VD clamp16, ACC_HI:MD signed 32, raw acc48)."""
    acc = 0
    for i, (x, y) in enumerate(zip(a, w)):
        acc = _wrap((2 * x * y + 0x8000) if i == 0 else acc + 2 * x * y, 48)
    return _clamp16(acc >> 16), _wrap(acc >> 16, 32), acc


def ref_vmudh_chain(a: list[int], w: list[int]) -> tuple[int, int, int]:
    """One lane: VMUDH then VMADH. Returns (VD clamp16, ACC_HI:MD signed 32, raw acc48)."""
    acc = 0
    for i, (x, y) in enumerate(zip(a, w)):
        acc = _wrap(((x * y) << 16) if i == 0 else acc + ((x * y) << 16), 48)
    return _clamp16(acc >> 16), _wrap(acc >> 16, 32), acc


def ref_vmudl(p: int, m: int) -> int:
    """VMUDL with unsigned operands < 2^16: acc = (p*m) >> 16, VD = acc[15:0] (acc[47:16] = 0 here)."""
    return ((p & 0xFFFF) * (m & 0xFFFF)) >> 16


def ref_unpack_nibbles(word: int) -> list[int]:
    """Production unpack of one 16-bit lane into 4 unsigned nibbles: vand 15; vmudl 4096,256,16 then vand 15."""
    w = word & 0xFFFF
    return [w & 15, ref_vmudl(w, 4096) & 15, ref_vmudl(w, 256) & 15, ref_vmudl(w, 16)]


def ref_lpv(byte: int) -> int:
    return _wrap(byte & 0xFF, 8) << 8


def ref_luv(byte: int) -> int:
    return (byte & 0xFF) << 7


# ---------------------------------------------------------------- vectorized exact arithmetic
def wrap(x: torch.Tensor, bits: int) -> torch.Tensor:
    m = 2.0 ** bits
    return torch.remainder(x + m / 2, m) - m / 2


def quantize_act(x: torch.Tensor, qmax: int) -> tuple[torch.Tensor, torch.Tensor]:
    """C t64_quantize_act rule (f32 scale, f32 inverse, RNE, clamp). Returns (codes float64, scale f32 [..,1])."""
    x = x.float()
    amax = x.abs().amax(-1, keepdim=True).clamp_min(1e-8)
    scale = amax / float(qmax)
    inv = 1.0 / scale
    codes = torch.round(x * inv).clamp(-qmax, qmax)
    return codes.double(), scale


def readout(dot: torch.Tensor, mac: str, first_round: bool = True) -> tuple[torch.Tensor, float, torch.Tensor]:
    """dot = exact integer sum(a*lane). Returns (value in readout units, unit, saturation mask)."""
    if mac == 'exact':  # vmudh/vmadh + vsar HI:MD
        v = wrap(dot, 32)
        return v, 1.0, v != dot
    acc = wrap(2.0 * dot + (0x8000 if first_round else 0), 48)
    hi = torch.floor(acc / 65536.0)
    if mac == 'acc32':
        return wrap(hi, 32), 32768.0, torch.zeros_like(hi, dtype=torch.bool)
    if mac == 'vd16':
        v = hi.clamp(S16_MIN, S16_MAX)
        return v, 32768.0, v != hi
    raise ValueError(mac)


# ---------------------------------------------------------------- weight formats
NF4 = [-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635, -0.18477343022823334,
       -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
       0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0]
NF3 = [-1.0, -0.5350227355957031, -0.2469314038753510, 0.0, 0.1833375245332718, 0.3819939494132996, 0.6229856610298157, 1.0]


@dataclass
class Fmt:
    """A weight format. levels are integer lane codes (before the lane shift). group: int or 'row'.
    scale: 'q6' (fp16 row base x Q0.15 group code, production floor(D*S/512)), 'fp16' (fp16 per group),
    'row' (single fp16 per row), 'shift' (block-float: row base / 2^k, k in [0, 2^ebits-1])."""
    name: str
    levels: list[int]
    group: object = 32
    scale: str = 'q6'
    pos: int = 0
    ebits: int = 0
    scale_bits: int = 16
    clip_search: bool = True
    absmean: bool = False   # ternary BitNet-style scale
    note: str = ''
    lv: torch.Tensor = field(init=False, repr=False)

    def __post_init__(self):
        self.lv = torch.tensor(sorted(self.levels), dtype=torch.float64)

    @property
    def bits(self) -> float:
        return math.log2(len(self.levels))

    def bpw(self, k: int) -> float:
        code = math.ceil(self.bits) if self.name not in ('t158_row',) else 1.6
        g = k if self.group == 'row' else self.group
        sb = self.ebits if self.scale == 'shift' else self.scale_bits
        extra = 16.0 / k if self.scale in ('q6', 'shift', 'sub6') else 0.0  # fp16 row base
        return code + sb / g + extra


def _uniform(b: int) -> list[int]:
    return list(range(-(2 ** (b - 1)), 2 ** (b - 1)))


def _odd(b: int) -> list[int]:
    return [2 * n - (2 ** b - 1) for n in range(2 ** b)]


def _q15(levels: list[float]) -> list[int]:
    return [int(round(v * 32767)) for v in levels]


def _cubic(a: int, b: int) -> list[int]:
    """In-lane companded int4 (no LUT): u=c<<12, u3=VMULF(VMULF(u,u),u), v=VMULF(u,a)+VMACF(u3,b) read clamp16(acc>>16).
    a=20040, b=15104 is the least-squares fit to mirrored NF4 (4 VU ops per 8 weights)."""
    def mulf(x, y):
        return max(-32768, min(32767, (2 * x * y + 0x8000) >> 16))
    out = []
    for c in range(-8, 8):
        u = c << 12
        u3 = mulf(mulf(u, u), u)
        out.append(max(-32768, min(32767, (2 * u * a + 0x8000 + 2 * u3 * b) >> 16)))
    return out


def _companded(bits: int = 4, mu: float = 14.0) -> list[float]:
    """mu-law companded symmetric levels: uniform steps in the companded domain, i.e. the inverse
    expansion x = ((1+mu)^u - 1)/mu, so levels are dense near 0 (15 levels for 4 bits incl. 0)."""
    half = (2 ** bits - 2) // 2
    mags = [((1 + mu) ** ((i + 1) / half) - 1) / mu for i in range(half)]
    return sorted([-m for m in mags] + [0.0] + mags)


FORMATS: dict[str, Fmt] = {f.name: f for f in [
    Fmt('w16_row', _uniform(16), 'row', 'row', pos=0, clip_search=False, note='W16 Q15 per-row scale (LQV)'),
    Fmt('w8_lpv_row', list(range(-127, 128)), 'row', 'row', pos=8, clip_search=False, note='W8 per-row, LPV byte<<8'),
    Fmt('w8_luv_row', list(range(-128, 128)), 'row', 'row', pos=7, clip_search=False, note='W8 per-row, LUV byte<<7 zp 128'),
    Fmt('w8_g32', list(range(-127, 128)), 32, 'q6', pos=8, clip_search=False, note='W8 g32 Q0.15 scales'),
    Fmt('w6_g32', _uniform(6), 32, 'q6', pos=10, note='W6 g32'),
    # K-quant-like: fp16 row base x 6-bit integer sub-scale per group of 32 (CPU epilogue applies base*code/63 in float)
    Fmt('w4s_g32', _uniform(4), 32, 'sub6', pos=0, scale_bits=6, note='W4 g32, 6-bit integer sub-scales'),
    Fmt('w5s_g32', _uniform(5), 32, 'sub6', pos=0, scale_bits=6, note='W5 g32, 6-bit integer sub-scales (nibble + bit-plane)'),
    Fmt('w6s_g32', _uniform(6), 32, 'sub6', pos=0, scale_bits=6, note='W6 g32, 6-bit integer sub-scales'),
    Fmt('w8s_g32', list(range(-127, 128)), 32, 'sub6', pos=0, scale_bits=6, clip_search=False, note='W8 g32, 6-bit integer sub-scales'),
    Fmt('w4_g32', _uniform(4), 32, 'q6', pos=0, note='W4 g32 int -8..7 (production nibble+8), Q0.15 scale'),
    Fmt('w4_g64', _uniform(4), 64, 'q6', pos=0, note='W4 g64 (measured ScaledGemv grouping)'),
    Fmt('w4m_g32', _uniform(4), 32, 'q6', pos=0, clip_search=False, note='W4 g32, min-max scale (no clip search)'),
    Fmt('w4m_g64', _uniform(4), 64, 'q6', pos=0, clip_search=False, note='W4 g64, min-max scale'),
    Fmt('w3m_g32', _uniform(3), 32, 'q6', pos=0, clip_search=False, note='W3 g32, min-max scale'),
    Fmt('w2om_g32', _odd(2), 32, 'q6', pos=0, clip_search=False, note='W2 odd g32, min-max scale'),
    Fmt('w4o_g32', _odd(4), 32, 'q6', pos=0, note='W4 g32 odd grid +-1..15 (zero-free)'),
    Fmt('w3_g32', _uniform(3), 32, 'q6', pos=0, note='W3 g32 int -4..3'),
    Fmt('w3o_g32', _odd(3), 32, 'q6', pos=0, note='W3 g32 odd grid +-1..7'),
    Fmt('w2o_g32', _odd(2), 32, 'q6', pos=0, note='W2 g32 odd grid +-1,+-3'),
    Fmt('w2o_g16', _odd(2), 16, 'q6', pos=0, note='W2 g16 odd grid'),
    Fmt('t_g32', [-1, 0, 1], 32, 'q6', pos=0, note='ternary g32, 2-bit packed'),
    Fmt('t_g64', [-1, 0, 1], 64, 'q6', pos=0, note='ternary g64, 2-bit packed'),
    Fmt('t_row', [-1, 0, 1], 'row', 'row', pos=0, absmean=True, clip_search=False, note='ternary per-row absmean (BitNet)'),
    Fmt('nf4_g32', _q15(NF4), 32, 'q6', pos=0, note='NF4 codebook g32 (needs LUT: RDP TLUT or CPU)'),
    Fmt('nf3_g32', _q15(NF3), 32, 'q6', pos=0, note='NF3 codebook g32 (needs LUT)'),
    Fmt('w4c3_g32', _cubic(20040, 15104), 32, 'q6', pos=0, note='cubic companded int4 g32, NF4-like, computed in-lane (no LUT)'),
    Fmt('bfp4_e3_g16', _uniform(4), 16, 'shift', pos=0, ebits=3, note='block-float 4-bit mantissa, 3-bit exp / 16'),
    Fmt('bfp4_e3_g32', _uniform(4), 32, 'shift', pos=0, ebits=3, note='block-float 4-bit mantissa, 3-bit exp / 32'),
    Fmt('bfp3_e3_g16', _uniform(3), 16, 'shift', pos=0, ebits=3, note='block-float 3-bit mantissa, 3-bit exp / 16'),
    Fmt('c4_g32', _q15(_companded(4)), 32, 'q6', pos=0, note='companded 4-bit mu-law 15-level DMEM table, g32'),
    Fmt('c4_g16', _q15(_companded(4)), 16, 'q6', pos=0, note='companded 4-bit mu-law 15-level DMEM table, g16'),
]}


def _fp16(x: torch.Tensor) -> torch.Tensor:
    return x.half().double()


def group_scales(w: torch.Tensor, f: Fmt) -> torch.Tensor:
    """w [N, G, gs] float64 -> per-group scale [N, G, 1] (before scale-format rounding)."""
    lmax = float(min(-f.lv[0], f.lv[-1]))  # largest level usable on both sides (int4 -8..7 -> 7: no positive clipping)
    if f.absmean:
        return w.abs().mean(-1, keepdim=True).clamp_min(1e-12)
    amax = w.abs().amax(-1, keepdim=True).clamp_min(1e-12)
    if not f.clip_search:
        return amax / lmax
    best, berr = None, None
    for c in (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5):
        s = amax * c / lmax
        e = ((nearest(w / s, f.lv) * s - w) ** 2).sum(-1, keepdim=True)
        if best is None:
            best, berr = s, e
        else:
            m = e < berr
            best, berr = torch.where(m, s, best), torch.where(m, e, berr)
    return best


def nearest(x: torch.Tensor, lv: torch.Tensor) -> torch.Tensor:
    """Nearest level (ties to the lower level), lv sorted ascending."""
    lv = lv.to(x.dtype)
    idx = torch.bucketize(x.contiguous(), (lv[1:] + lv[:-1]) / 2, right=True)
    return lv[idx]


def round_scales(s: torch.Tensor, f: Fmt) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """s [N, G, 1] -> (effective scale, row base [N,1,1] or None, integer scale code or None)."""
    if f.scale in ('row', 'fp16'):
        return _fp16(s).clamp_min(SCALE_FLOOR), None, None
    base = _fp16(s.amax(1, keepdim=True)).clamp_min(SCALE_FLOOR)
    if f.scale == 'q6':
        code = torch.round(s / base * 32767).clamp(1, 32767)
        return base * code / 32767, base, code
    if f.scale == 'sub6':  # K-quant-like: fp16 row base x integer sub-scale 1..63 per group (6 bits/group)
        code = torch.round(s / base * 63).clamp(1, 63)
        return base * code / 63, base, code
    if f.scale == 'shift':
        kmax = 2 ** f.ebits - 1
        k = torch.floor(torch.log2(base / s)).clamp(0, kmax)  # largest k with base/2^k >= s (round scale up, no clipping)
        return base / 2.0 ** k, base, k
    raise ValueError(f.scale)


@dataclass
class QWeight:
    """Codes and scales of one quantized matrix in RSP form."""
    fmt: Fmt
    codes: torch.Tensor        # [N, K] float64 integer lane codes (pre-shift)
    scale: torch.Tensor        # [N, G, 1] effective float64 scale
    base: torch.Tensor | None  # [N, 1, 1]
    scode: torch.Tensor | None  # [N, G, 1] Q0.15 code or pow2 exponent k
    gs: int

    def dequant(self) -> torch.Tensor:
        n, k = self.codes.shape
        return (self.codes.view(n, -1, self.gs) * self.scale).view(n, k)


def gsize(f: Fmt, k: int) -> int:
    return k if f.group == 'row' else int(f.group)


def quantize_rtn(w: torch.Tensor, f: Fmt) -> QWeight:
    n, k = w.shape
    gs = gsize(f, k)
    wg = w.double().view(n, k // gs, gs)
    s, base, scode = round_scales(group_scales(wg, f), f)
    codes = nearest(wg / s, f.lv)
    return QWeight(f, codes.view(n, k), s, base, scode, gs)


def quantize_gptq(w: torch.Tensor, h: torch.Tensor, f: Fmt, damp: float = 0.01, block: int = 128) -> QWeight:
    """GPTQ (Frantar et al. 2022, lazy batch + Cholesky) with group scales chosen at each group start from the
    error-updated weights, then rounded to the scale format. h = X^T X of the layer inputs [K, K]."""
    w = w.double().clone()
    n, k = w.shape
    gs = gsize(f, k)
    h = h.double().clone()
    dead = torch.diag(h) == 0
    h[dead, dead] = 1
    w[:, dead] = 0
    eye = torch.eye(k, dtype=torch.float64)
    for d in (damp, damp * 10, damp * 100):  # ill-conditioned H: raise damping until both factorizations succeed
        try:
            hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h + d * torch.mean(torch.diag(h)) * eye)), upper=True)
            break
        except torch._C._LinAlgError:
            if d == damp * 100:
                raise
    codes = torch.zeros_like(w)
    scales = torch.zeros(n, k // gs, 1, dtype=torch.float64)
    if f.scale in ('q6', 'shift', 'sub6'):  # row base must be known up front: from the original weights
        s0 = group_scales(w.view(n, k // gs, gs), f)
        base_fixed = _fp16(s0.amax(1, keepdim=True)).clamp_min(SCALE_FLOOR)
    static = None
    if gs > block or block % gs:  # row-scale formats: scales from the original weights, fixed up front
        static = round_scales(group_scales(w.view(n, k // gs, gs), f), f)[0]
    for i1 in range(0, k, block):
        i2 = min(i1 + block, k)
        w1 = w[:, i1:i2].clone()
        q1 = torch.zeros_like(w1)
        err1 = torch.zeros_like(w1)
        hi = hinv[i1:i2, i1:i2]
        for j in range(i2 - i1):
            col = i1 + j
            if col % gs == 0:
                g = col // gs
                if static is not None:
                    sc = static[:, g:g + 1]
                else:
                    s = group_scales(w1[:, j:j + gs].unsqueeze(1), f)
                    if f.scale == 'q6':
                        sc = base_fixed * torch.round(s / base_fixed * 32767).clamp(1, 32767) / 32767
                    elif f.scale == 'sub6':
                        sc = base_fixed * torch.round(s / base_fixed * 63).clamp(1, 63) / 63
                    elif f.scale == 'shift':
                        kk = torch.floor(torch.log2(base_fixed / s)).clamp(0, 2 ** f.ebits - 1)
                        sc = base_fixed / 2.0 ** kk
                    else:
                        sc = _fp16(s)
                scales[:, g] = sc[:, 0]
                cur = sc[:, 0, 0]
            c = nearest(w1[:, j] / cur, f.lv)
            codes[:, col] = c
            q1[:, j] = c * cur
            e = (w1[:, j] - q1[:, j]) / hi[j, j]
            w1[:, j:] -= e.unsqueeze(1) * hi[j, j:].unsqueeze(0)
            err1[:, j] = e
        w[:, i2:] -= err1 @ hinv[i1:i2, i2:]
    s, base, scode = scales, None, None
    if f.scale in ('q6', 'shift', 'sub6'):
        base = base_fixed
        scode = (torch.round(s / base * 32767) if f.scale == 'q6' else torch.round(s / base * 63) if f.scale == 'sub6'
                 else torch.round(torch.log2(base / s)))
    return QWeight(f, codes, s, base, scode, gs)


# ---------------------------------------------------------------- the RSP GEMV
@dataclass
class Contract:
    """N64 numeric contract for one GEMV. act_qmax 32767 = Q15, 8191 = production Q13. mac: exact|acc32|vd16.
    pos: lane position override (None = format default). headroom: right shift of activation full scale
    (None = calibrate per layer from calibration traffic so that vd16 does not clamp)."""
    act_qmax: int = 32767
    mac: str = 'exact'
    pos: int | None = None
    headroom: int | None = 0
    scale_path: str = 'format'  # 'format' -> fmt.scale; 'fp' -> host float scale (ablation)


def _lane_layout(qw: QWeight, pos: int, dt: torch.dtype) -> torch.Tensor:
    """[G, gs, N] lanes (code << pos), cached on the QWeight."""
    key = (pos, dt)
    lay = getattr(qw, '_lay', None)
    if lay is None:
        lay = qw._lay = {}
    if key not in lay:
        n, k = qw.codes.shape
        lay[key] = (qw.codes * (2.0 ** pos)).view(n, k // qw.gs, qw.gs).permute(1, 2, 0).contiguous().to(dt)
    return lay[key]


def rsp_gemv(x: torch.Tensor, qw: QWeight, c: Contract, headroom: int = 0, stats: dict | None = None) -> torch.Tensor:
    """y = W x under the contract. x [T, K] float -> y [T, N] float32.
    Integer dots are computed in float32 when every partial sum is provably < 2^24 (exact), else float64 (< 2^53)."""
    f = qw.fmt
    pos = f.pos if c.pos is None else c.pos
    qmax = c.act_qmax >> headroom
    a, sx = quantize_act(x, qmax)  # [T,K] float64 codes, [T,1] f32
    t, k = a.shape
    gs = qw.gs
    g = k // gs
    lmax = float(qw.codes.abs().max()) * 2.0 ** pos
    bound = gs * float(qmax) * lmax
    assert bound < 2 ** 52
    dt = torch.float32 if bound < 2 ** 24 else torch.float64
    lanes = _lane_layout(qw, pos, dt)  # [G, gs, N]
    dot = torch.bmm(a.to(dt).view(t, g, gs).transpose(0, 1), lanes).double()  # [G, T, N] exact integers
    if stats is not None:
        md = float(dot.abs().max())
        stats['maxdot'] = max(stats.get('maxdot', 0.0), md)
    if c.mac == 'exact' and bound < 2 ** 31:  # no wrap possible: skip the remainder
        v, unit, sat = dot, 1.0, None
    else:
        v, unit, sat = readout(dot, c.mac)
    if stats is not None:
        stats['sat'] = stats.get('sat', 0) + (0 if sat is None else int(sat.sum()))
        stats['n'] = stats.get('n', 0) + dot.numel()
    path = f.scale if c.scale_path == 'format' else 'fp'
    if path == 'q6' and qw.scode is not None:
        # production ScaledGemv: floor(D*S/512) per tile (D = integer readout value), exact integer sum over tiles
        s_code = qw.scode[:, :, 0].T.unsqueeze(1)  # [G,1,N]
        y = torch.floor(v * s_code / 512.0).sum(0) * ((512.0 / 32767.0) * unit / 2.0 ** pos) * qw.base[:, 0, 0].unsqueeze(0)
    elif path == 'shift' and qw.scode is not None:
        y = (v * 2.0 ** (-qw.scode[:, :, 0].T.unsqueeze(1))).sum(0) * (unit / 2.0 ** pos) * qw.base[:, 0, 0].unsqueeze(0)
    else:
        y = (v * qw.scale[:, :, 0].T.unsqueeze(1)).sum(0) * (unit / 2.0 ** pos)
    return (y * sx.double()).float()


class RSPLinear(torch.nn.Module):
    """Drop-in nn.Linear replacement: quantized weights + N64 GEMV arithmetic (or float dequant if c is None)."""

    def __init__(self, lin: torch.nn.Linear, qw: QWeight, c: Contract | None):
        super().__init__()
        self.qw, self.c = qw, c
        self.in_features, self.out_features = lin.in_features, lin.out_features
        self.wdq = torch.nn.Parameter(qw.dequant().float(), requires_grad=False)
        self.headroom = 0 if c is None or c.headroom is None else c.headroom
        self.calibrating = False
        self.peak = 0.0
        self.stats: dict = {}

    def forward(self, x):
        shp = x.shape
        if self.c is None:
            return torch.nn.functional.linear(x, self.wdq)
        x2 = x.reshape(-1, shp[-1])
        if self.calibrating:  # record max |dot| at headroom 0 to pick a static per-layer headroom
            st: dict = {}
            y = rsp_gemv(x2, self.qw, Contract(self.c.act_qmax, 'acc32', self.c.pos, 0, self.c.scale_path), 0, st)
            self.peak = max(self.peak, st['maxdot'])
        else:
            y = rsp_gemv(x2, self.qw, self.c, self.headroom, self.stats)
        return y.reshape(*shp[:-1], self.out_features)

    def set_headroom_from_peak(self, margin_bits: int = 0):
        """Smallest activation right-shift so the calibration max |dot| neither clamps (vd16: |dot| <= 2^30 - 2^15)
        nor wraps the 32-bit ACC_HI:MD read (exact: |dot| < 2^31)."""
        if self.c is None or self.c.headroom is not None:
            return
        limit = 2.0 ** 31 - 1 if self.c.mac == 'exact' else (2.0 ** 30 - 2.0 ** 15 if self.c.mac == 'vd16' else 2.0 ** 46)
        self.headroom = (max(0, math.ceil(math.log2(self.peak / limit))) if self.peak > limit else 0) + margin_bits


# ---------------------------------------------------------------- KV storage formats (per head vector of head_dim)
KV_FORMATS = {
    'fp32': (4.0, 'reference'), 'fp16': (2.0, 'IEEE half'), 'q15_raw': (2.0, 'unscaled Q15 [-1,1) (rejected spec)'),
    'q15_h64': (2.0 + 2 / 64, 'Q15 + fp16 scale per head vector'), 'int8_h64': (1.0 + 2 / 64, 'INT8 + fp16 scale per head vector'),
    'int8_pow2': (1.0 + 1 / 64, 'INT8 + pow2 exponent byte per head vector (shift on RSP)'),
    'int6_h64': (0.75 + 2 / 64, 'INT6 + fp16 scale per head vector'),
    'int4_h64': (0.5 + 2 / 64, 'INT4 + fp16 scale per head vector'), 'int4_g16': (0.5 + 2 / 16, 'INT4 + fp16 scale / 16'),
    'k8v4': (0.75 + 2 / 64, 'K INT8 h64, V INT4 h64'), 'k4v8': (0.75 + 2 / 64, 'K INT4 h64, V INT8 h64'),
}


def _kvq(x: torch.Tensor, bits: int, gs: int, pow2: bool = False) -> torch.Tensor:
    shp = x.shape
    xg = x.float().reshape(*shp[:-1], -1, gs)
    q = 2 ** (bits - 1) - 1
    s = xg.abs().amax(-1, keepdim=True).clamp_min(1e-8) / q
    s = 2.0 ** torch.ceil(torch.log2(s)) if pow2 else s.half().float()
    return (torch.round(xg / s).clamp(-q, q) * s).reshape(shp).to(x.dtype)


def kv_fake_quant(x: torch.Tensor, fmt: str, which: str) -> torch.Tensor:
    if fmt == 'fp32':
        return x
    if fmt == 'fp16':
        return x.half().to(x.dtype)
    if fmt == 'q15_raw':
        return (torch.round(x.float() * 32768).clamp(S16_MIN, S16_MAX) / 32768).to(x.dtype)
    if fmt == 'q15_h64':
        return _kvq(x, 16, x.shape[-1])
    if fmt == 'int8_h64':
        return _kvq(x, 8, x.shape[-1])
    if fmt == 'int8_pow2':
        return _kvq(x, 8, x.shape[-1], pow2=True)
    if fmt == 'int6_h64':
        return _kvq(x, 6, x.shape[-1])
    if fmt == 'int4_h64':
        return _kvq(x, 4, x.shape[-1])
    if fmt == 'int4_g16':
        return _kvq(x, 4, 16)
    if fmt == 'k8v4':
        return _kvq(x, 8 if which == 'k' else 4, x.shape[-1])
    if fmt == 'k4v8':
        return _kvq(x, 4 if which == 'k' else 8, x.shape[-1])
    raise ValueError(fmt)


def code_entropy_bits(codes: torch.Tensor) -> float:
    """Zeroth-order empirical entropy (bits/code) of an integer code stream."""
    _, cnt = torch.unique(codes.flatten(), return_counts=True)
    p = cnt.double() / cnt.sum()
    return float(-(p * torch.log2(p)).sum())
