"""Independent integer oracle for the trained packed ABI head path + T75 sampler.

No imports from the exporter, QAT trainer or C sources. numpy/zlib only; torch is
used (verify.py only) as a pickle reader for the checkpoint.  Formulas are written
from the C kernels' documented contract (t64_kernels.h/norm_quant.c/gemv_i4.c,
EXPORT_ABI.md) and cross-checked against two_position_host/numerics/query_reference.py.
"""
import zlib
import numpy as np

F = np.float32
EOS = 1
T75_SEEN_Q_POS, T75_SEEN_Q_NONPOS, T75_UNSEEN = 100, 169, 130


def decode_tiles(codes, scales, rows, cols):
    """x5v6 column-group-major 8x64 tiles -> (int weights [rows,cols], q15 scales [rows//8, cols//64])."""
    if rows % 8 or cols % 64 or len(codes) != rows * cols // 2 or len(scales) != rows // 8 * cols // 64 * 2:
        raise ValueError('bad tile geometry')
    r = np.arange(rows)[:, None]; c = np.arange(cols)[None, :]
    off = ((c // 64) * (rows // 8) + r // 8) * 256 + (c % 64 // 4) * 16 + (r % 8) * 2
    b = np.frombuffer(codes, np.uint8)
    word = (b[off].astype(np.uint16) << 8) | b[off + 1]
    w = ((word >> (4 * (c % 4))) & 15).astype(np.int16) - 8
    s = np.frombuffer(scales, '>u2').astype(np.int64).reshape(cols // 64, rows // 8).T
    if (s > 32767).any():
        raise ValueError('q15 scale out of range')
    return w, s


def rne(x):
    """Round-half-to-even on float32 values (C: t64_rne_f32_to_i32 / lrintf)."""
    return np.rint(np.asarray(x, F)).astype(np.int64)


def quantize_act(x):
    """Signed-13-bit activation quantization: scale=amax/8191, reciprocal multiply, RNE, clamp."""
    x = np.asarray(x, F)
    amax = np.maximum(np.max(np.abs(x)), F(1e-8))
    scale = F(amax / F(8191))
    inv = F(F(1) / scale)                       # reciprocal, then multiply (not divide)
    act = np.clip(rne(x * inv), -8191, 8191).astype(np.int16)
    return act, scale


def rmsnorm_quant(x, gamma, eps=F(1e-6)):
    x = np.asarray(x, F)
    s = F(0)
    for v in x:                                 # sequential float32 accumulation as in C
        s = F(s + F(v * v))
    inv = F(F(1) / F(np.sqrt(F(F(s / F(len(x))) + eps))))
    y = (x * inv) * np.asarray(gamma, F)
    amax = np.maximum(np.max(np.abs(y)), F(1e-8))
    scale = F(amax / F(8191))
    act = np.clip(rne(y * F(F(1) / scale)), -8191, 8191).astype(np.int16)
    return act, scale


def gemv_q6(w, s, act):
    """acc = sum over 64-col groups of floor(dot*q15/512) (floor toward -inf per group)."""
    rows, cols = w.shape
    dot = (w.astype(np.int64).reshape(rows, cols // 64, 64) * act.astype(np.int64).reshape(1, -1, 64)).sum(2)
    acc = ((dot * np.repeat(s, 8, 0)) // 512).sum(1)
    if (acc < -2**31).any() or (acc > 2**31 - 1).any():
        raise OverflowError('q6 overflow')
    return acc.astype(np.int32)


def q6_to_f(q6, scale):
    return q6.astype(F) * F(scale / F(64))


def rank_head(a, b, act, scale):
    """A GEMV -> Q6->float -> requantize -> B GEMV. Returns (q6 logits[16384], first-stage rank)."""
    r = q6_to_f(gemv_q6(*a, act), scale)
    act2, scale2 = quantize_act(r)
    return gemv_q6(*b, act2), scale2


def crc_i32be(v):
    return zlib.crc32(np.asarray(v, '>i4').tobytes()) & 0xFFFFFFFF


def crc_f32be(v):
    return zlib.crc32(np.asarray(v, '>f4').tobytes()) & 0xFFFFFFFF


class T75:
    """t75-q6-rep13-full-history-v1: seen => rank=q*(100 if q>0 else 169); unseen => q*130; first max wins."""
    def __init__(self, vocab=16384):
        self.vocab = vocab; self.seen = np.zeros(vocab, bool)

    def observe(self, ids):
        for t in ids:
            if not 0 <= t < self.vocab: raise ValueError('token out of range')
            self.seen[t] = True

    def select(self, q6):
        q = np.asarray(q6, np.int64)
        if len(q) != self.vocab: raise ValueError('bad logits length')
        f = np.where(self.seen, np.where(q > 0, T75_SEEN_Q_POS, T75_SEEN_Q_NONPOS), T75_UNSEEN)
        return int(np.argmax(q * f))            # argmax = lowest index on ties, like strict '>'


def parse_expected(text):
    rows = []
    for ln in text.split('\n'):
        if ln.strip():
            p = ln.split(); rows.append((int(p[0]), int(p[1]), int(p[2]), p[3:8], int(p[8])))
    return rows


def check_expected_chain(rows, prompt_last):
    """Structural audit of expected-t75.txt: contiguous steps, input[k]==out[k-1], first input==last prompt id."""
    bad = []
    for i, (st, inp, out, crcs, _) in enumerate(rows):
        if st != i: bad.append(('step', i))
        if inp != (prompt_last if i == 0 else rows[i - 1][2]): bad.append(('chain', i))
        if len(crcs) != 5 or any(len(c) != 8 for c in crcs): bad.append(('crc', i))
    return bad
