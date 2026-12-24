"""Bit-exact fixed-point numerics for the L1 R1 W4/Q15 and INT8-KV export.

Every routine mirrors one guest C oracle op for op:

* W4 tile packing and the checked Q6 GEMV: ``benchmarks/n64/kernels/gemv_i4.c``
* activation quantization and round-to-nearest-even: ``kernels/norm_quant.c``
* attention, INT8 KV and deterministic exp: ``e2e_decoder_v1/e2e_core.c``

Arrays are NumPy ``float32`` unless a function says otherwise.  Weight scales
are unsigned Q0.15 integers, one per 8x64 sub-tile (four per 32x64 tile), with
one shared binary exponent per matrix.  Codes are stored offset-binary with the
value reconstructed as ``code * S * 2**e / 32768`` for ``code`` in ``[-8, 7]``.

The arithmetic contract is deliberately narrow so a host build of the C kernels
can be compared bit for bit:

* all rounding is nearest-even on binary32, using the same floor/fraction test
  as ``t64_rne_f32_to_i32`` (ties to even);
* every scale division uses a binary32 reciprocal first, as the guest does with
  ``volatile float`` intermediates;
* Q6 GEMV accumulates ``floor(dot * S * 2**e / 512)`` per 64-column group in
  signed 64 bit, with checked signed-32-bit output.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

F32 = np.float32
F64 = np.float64


def _H(text: str) -> np.float32:
    """Parse a C99 hex float (Python source has no hex-float literal)."""
    return np.float32(float.fromhex(text))

ACT_MAX = 8191
KV_MAX = 127
W8_MAX = 127
ACT_FLOOR = F32(1e-8)
MIN_NORMAL_F16 = F32(2.0 ** -14)
MAX_EXPONENT = 30
SUPPORTED_EXPONENTS = (0, 1)
DEFAULT_EPS = F32(1e-5)
ROPE_THETA = F32(10000.0)
INT32_MIN, INT32_MAX = -(2 ** 31), 2 ** 31 - 1
INT64_MIN, INT64_MAX = -(2 ** 63), 2 ** 63 - 1


class QuantError(ValueError):
    """A value or shape is outside the frozen export contract."""


class UnsupportedExponent(QuantError):
    """A matrix needs a binary exponent outside the guest-supported set."""


class Q6Overflow(QuantError):
    """The checked signed-32-bit Q6 accumulator left its range."""


# ---------------------------------------------------------------------------
# binary16 helpers (the export stores FP16 scales and the Engram table)
# ---------------------------------------------------------------------------


def f16_round(value):
    """Round to binary16 and return the value widened back to binary32."""
    array = np.asarray(value, dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        rounded = array.astype(np.float16)
    if not np.isfinite(rounded).all():
        raise QuantError("binary16 overflow")
    return rounded.astype(np.float32)


def f16_bits(value) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        return array.astype(np.float16).view(np.uint16)


def f16_from_bits(bits: np.ndarray) -> np.ndarray:
    return np.asarray(bits, dtype=np.uint16).view(np.float16).astype(np.float32)


def seq_sum(value, axis=-1) -> np.ndarray:
    """Binary32 sum in increasing index order, as the guest scalar loops do."""
    array = np.asarray(value, dtype=np.float32)
    return np.cumsum(array, axis=axis, dtype=np.float32).take(-1, axis=axis)


# ---------------------------------------------------------------------------
# rounding and activation quantization (norm_quant.c)
# ---------------------------------------------------------------------------


def rne_f32_to_i32(value: np.ndarray) -> np.ndarray:
    """Nearest-even binary32 -> int32, matching t64_rne_f32_to_i32."""
    array = np.asarray(value, dtype=np.float32)
    if not np.isfinite(array).all():
        raise QuantError("non-finite round operand")
    return np.rint(array).astype(np.int32)


def quantize_act(value, max_code: int = ACT_MAX, floor: float = ACT_FLOOR):
    """Dynamic symmetric quantization to +-``max_code``.

    ``scale = max(absmax, floor) / max_code`` computed in binary32, then
    ``codes = rne(x * (1/scale))`` clamped.  Matches ``t64_quantize_act``.
    """
    array = np.asarray(value, dtype=np.float32)
    if array.ndim != 1:
        raise QuantError("activation must be one-dimensional")
    if not np.isfinite(array).all():
        raise QuantError("non-finite activation")
    amax = F32(max(F32(floor), F32(np.max(np.abs(array)))))
    scale = F32(amax / F32(max_code))
    inverse = F32(F32(1.0) / scale)
    codes = np.clip(rne_f32_to_i32(array * inverse), -max_code, max_code)
    return codes.astype(np.int16), scale


def round_fold16(act: np.ndarray) -> np.ndarray:
    """Round odd columns of an already quantized Q6 input to 16, ties to even.

    The physical weight pair is (even + 8) + 16*(odd + 8). Rounding
    eliminates one vector multiply per pair. Endpoints can reach ±8192.
    Leave the shared input and its original floating-point scale unchanged.
    """
    act = np.asarray(act)
    if act.dtype != np.int16 or act.ndim < 1 or act.shape[-1] % 2:
        raise QuantError("fold16 requires int16 pairs")
    out = act.copy()
    odd = out[..., 1::2]
    odd[:] = ((odd + 7 + ((odd >> 4) & 1)) >> 4) << 4
    return out


def quantize_q(value):
    """Attention Q to +-8191, as e2e_core.c: divide by the stored scale.

    The linear-activation quantizer (``t64_quantize_act``) multiplies by a
    reciprocal; the attention path divides element by element, so the two are
    separate functions on purpose.
    """
    array = np.asarray(value, dtype=np.float32)
    if not np.isfinite(array).all():
        raise QuantError("non-finite attention Q")
    amax = F32(max(F32(1e-8), F32(np.max(np.abs(array)))))
    scale = F32(amax / F32(ACT_MAX))
    codes = np.clip(rne_f32_to_i32(array / scale), -ACT_MAX, ACT_MAX)
    return codes.astype(np.int16), scale


def quantize_kv(value):
    """K or V head vector to INT8 with an FP16-rounded, floored scale.

    Rules frozen by the export contract:

    * a zero vector encodes with scale one;
    * otherwise ``scale = absmax / 127`` rounded to binary16, and each nonzero
      vector has its scale floored at the minimum normal (2**-14);
    * codes are nearest-even to +-127 against the stored scale.
    """
    array = np.asarray(value, dtype=np.float32)
    if not np.isfinite(array).all():
        raise QuantError("non-finite KV vector")
    amax = F32(np.max(np.abs(array)))
    if amax == 0.0:
        scale = F32(1.0)
    else:
        scale = F32(f16_round(F32(amax / F32(KV_MAX)))[()])
        if not np.isfinite(scale):
            raise QuantError("non-finite stored KV scale")
        scale = max(scale, MIN_NORMAL_F16)
    inverse = F32(F32(1.0) / scale)
    codes = np.clip(rne_f32_to_i32(array * inverse), -KV_MAX, KV_MAX)
    return codes.astype(np.int8), F32(scale)


def quantize_kv_ideal(value):
    """INT8 KV with an exact binary32 scale (the ideal-cache control)."""
    array = np.asarray(value, dtype=np.float32)
    amax = F32(np.max(np.abs(array)))
    scale = F32(1.0) if amax == 0.0 else F32(amax / F32(KV_MAX))
    inverse = F32(F32(1.0) / scale)
    codes = np.clip(rne_f32_to_i32(array * inverse), -KV_MAX, KV_MAX)
    return codes.astype(np.int8), scale


# ---------------------------------------------------------------------------
# W4 matrices
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class W4:
    """One W4 matrix: signed codes, Q15 tile scales, shared exponent."""

    codes: np.ndarray  # int8 [rows, cols]
    scales: np.ndarray  # uint16 [groups, rows // 8]
    exponent: int

    @property
    def shape(self):
        return self.codes.shape

    def dequant(self) -> np.ndarray:
        return dequant_w4(self)


def _tile_pad(weight: np.ndarray):
    """Return [row-groups, groups, 8, 64] float32 tiles and the padding width."""
    rows, cols = weight.shape
    if rows % 8:
        raise QuantError(f"rows {rows} not a multiple of 8")
    groups = (cols + 63) // 64
    width = groups * 64
    if width != cols:
        padded = np.zeros((rows, width), dtype=np.float32)
        padded[:, :cols] = weight
        weight = padded
    tiles = weight.reshape(rows // 8, 8, groups, 64).transpose(0, 2, 1, 3)
    return np.ascontiguousarray(tiles), groups


def _tile_scales(tiles: np.ndarray) -> np.ndarray:
    """Positive extent / 7 and negative extent / 8, floored at 1e-8."""
    positive = np.maximum(tiles, F32(0.0)).max(axis=(2, 3))
    negative = np.maximum(-tiles, F32(0.0)).max(axis=(2, 3))
    return np.maximum(
        np.maximum(positive / F32(7.0), negative / F32(8.0)), F32(1e-8)
    ).astype(np.float32)


def _choose_exponent(scales: np.ndarray, allowed) -> int:
    exponent = 0
    while True:
        q15 = np.rint(scales * F32(32768.0) / F32(2 ** exponent))
        if float(q15.max()) <= 32767.0:
            break
        exponent += 1
        if exponent > MAX_EXPONENT:
            raise UnsupportedExponent("no supported matrix exponent fits the scales")
    if allowed is not None and exponent not in allowed:
        raise UnsupportedExponent(
            f"matrix needs exponent {exponent}, guest supports {tuple(allowed)}"
        )
    return exponent


def _quantize_tiles(tiles: np.ndarray, scales: np.ndarray, exponent: int):
    q15 = np.rint(scales * F32(32768.0) / F32(2 ** exponent))
    if float(q15.max()) > 32767.0:
        raise UnsupportedExponent("explicit exponent overflows Q15 scales")
    q15 = np.clip(q15, 1.0, 32767.0).astype(np.uint16)
    # effective tile scale in binary32: S / 32768 * 2**e, exact for e <= 1
    effective = q15.astype(np.float32) * F32(2 ** exponent) / F32(32768.0)
    codes = np.rint(tiles / effective[:, :, None, None])
    return codes, q15, effective


def _search_w4_scale(tiles: np.ndarray, maximum: np.ndarray, exponent: int) -> np.ndarray:
    """Minimize reconstruction error on the actual integer grid, tile by tile.

    The incumbent is always evaluated. Use a small coarse search followed by
    integer-neighbor refinement. This is an offline, calibration-free search,
    with no claim to the global optimum. Keep the per-matrix exponent fixed.
    """
    unit = F32(2 ** exponent / 32768)
    codes = np.empty_like(tiles)
    error = np.empty(tiles.shape, dtype=np.float64)

    def cost(q15):
        s = (q15.astype(np.float32) * unit)[..., None, None]
        np.divide(tiles, s, out=codes)
        np.rint(codes, out=codes)
        np.clip(codes, -8, 7, out=codes)
        np.multiply(codes, s, out=codes)
        np.subtract(codes, tiles, dtype=np.float64, out=error)
        np.square(error, out=error)
        return error.sum(axis=(-2, -1))

    base = maximum.astype(np.int32)
    best = base.copy()
    loss = cost(best)
    # Integer candidates on both sides of the peak-derived scale. Evaluate
    # larger candidates first in the event of a tie between improvements.
    def test(candidate):
        np.clip(candidate, 1, 32767, out=candidate)
        new = cost(candidate)
        wins = new < loss
        np.copyto(best, candidate, where=wins)
        np.copyto(loss, new, where=wins)

    for num in (17, *range(15, 3, -1)):
        test((base * num + 8) // 16)
    for divisor in (32, 64, 128, 256, 512):
        step = (base + divisor // 2) // divisor
        if not np.any(step > 1):
            break
        center = best.copy()
        test(center + step)
        test(center - step)
    center = best.copy()
    test(center + 1)
    test(center - 1)
    return best.astype(np.uint16)


def quantize_w4(weight, exponent=None, allowed=SUPPORTED_EXPONENTS, *, method="peak") -> W4:
    """Quantize one matrix to the 8x64-tile W4 contract.

    Tile scale is ``max(positive/7, negative/8, 1e-8)`` so codes round against
    the stored scale with asymmetric -8/+7 limits; the matrix exponent is the
    smallest value that keeps every stored Q15 scale in [1, 32767].
    Optional `mse` fits a new integer scale and codes with that exponent.
    The original peak policy remains the QAT contract.
    """
    matrix = np.ascontiguousarray(weight, dtype=np.float32)
    if matrix.ndim != 2:
        raise QuantError("matrix must be two-dimensional")
    if not np.isfinite(matrix).all():
        raise QuantError("non-finite weight")
    tiles, groups = _tile_pad(matrix)
    scales = _tile_scales(tiles)
    if exponent is None:
        chosen = _choose_exponent(scales, allowed)
    else:
        chosen = int(exponent)
        q15 = np.rint(scales * F32(32768.0) / F32(2 ** chosen))
        if float(q15.max()) > 32767.0:
            raise UnsupportedExponent("explicit exponent overflows Q15 scales")
        if allowed is not None and chosen not in allowed:
            raise UnsupportedExponent(
                f"exponent {chosen} outside guest set {tuple(allowed)}"
            )
    codes_tiles, q15, _ = _quantize_tiles(tiles, scales, chosen)
    if method == "mse":
        q15 = _search_w4_scale(tiles, q15, chosen)
        effective = q15.astype(np.float32) * F32(2 ** chosen / 32768)
        codes_tiles = np.rint(tiles / effective[..., None, None])
    elif method != "peak":
        raise QuantError(f"unknown W4 scale method {method!r}")
    codes = np.clip(codes_tiles, -8, 7).astype(np.int8)
    rows, cols = matrix.shape
    codes = codes.transpose(0, 2, 1, 3).reshape(rows, groups * 64)[:, :cols]
    return W4(codes=np.ascontiguousarray(codes), scales=q15.transpose(1, 0), exponent=chosen)


@dataclass(frozen=True)
class W4Stack:
    """A stack of W4 matrices (experts), one exponent per plane."""

    codes: np.ndarray  # int8 [planes, rows, cols]
    scales: np.ndarray  # uint16 [planes, groups, rows // 8]
    exponents: tuple

    def plane(self, index: int) -> W4:
        return W4(self.codes[index], self.scales[index], int(self.exponents[index]))


def quantize_w4_stack(weight, exponents=None, allowed=SUPPORTED_EXPONENTS, *, method="peak") -> W4Stack:
    array = np.ascontiguousarray(weight, dtype=np.float32)
    if array.ndim != 3:
        raise QuantError("stack must be [planes, rows, cols]")
    codes, scales, chosen = [], [], []
    for plane in range(array.shape[0]):
        one = quantize_w4(array[plane], None if exponents is None else exponents[plane], allowed, method=method)
        codes.append(one.codes)
        scales.append(one.scales)
        chosen.append(one.exponent)
    return W4Stack(np.stack(codes), np.stack(scales), tuple(chosen))


def dequant_w4(matrix: W4) -> np.ndarray:
    codes = matrix.codes.astype(np.float32)
    rows, cols = codes.shape
    groups = matrix.scales.shape[0]
    q15 = matrix.scales.astype(np.float32)
    effective = q15 * F32(2 ** matrix.exponent) / F32(32768.0)
    row_scale = np.repeat(effective, 8, axis=1)  # (groups, rows)
    full = np.zeros((rows, groups * 64), dtype=np.float32)
    full[:, :cols] = codes
    full = full.reshape(rows, groups, 64) * row_scale.T[:, :, None]
    return full.reshape(rows, groups * 64)[:, :cols].astype(np.float32)


# ---------------------------------------------------------------------------
# tile byte layout (gemv_i4.c t64_mat_get_code)
# ---------------------------------------------------------------------------


def pack_codes(codes: np.ndarray) -> bytes:
    """Pack signed codes into the planar 8x64 tile layout, big-endian words.

    For a full tile: ``t = g*(rows/8) + r/8``, ``p = t*256 + q*16 + (r%8)*2``,
    low nibble first by column.  A partial final column group uses the tail
    layout of ``t64_mat_get_code``.
    """
    codes = np.asarray(codes, dtype=np.int8)
    rows, cols = codes.shape
    if rows % 8:
        raise QuantError("rows must be a multiple of 8")
    full_groups, tail = divmod(cols, 64)
    nib = (codes.astype(np.int16) + 8).astype(np.uint16)
    parts = []
    if full_groups:
        lanes = nib[:, :full_groups * 64].reshape(rows // 8, 8, full_groups, 16, 4)
        words = np.zeros((full_groups, rows // 8, 16, 8), dtype=np.uint16)
        for index in range(4):
            words |= lanes[..., index].transpose(2, 0, 3, 1) << (4 * index)
        parts.append(words.astype(">u2").tobytes())
    if tail:
        if tail % 4:
            raise QuantError("tail columns must be a multiple of four")
        quads = tail // 4
        lanes = nib[:, full_groups * 64:].reshape(rows // 8, 8, quads, 4)
        words = np.zeros((rows // 8, quads, 8), dtype=np.uint16)
        for index in range(4):
            words |= lanes[..., index].transpose(0, 2, 1) << (4 * index)
        parts.append(words.astype(">u2").tobytes())
    return b"".join(parts)


def pack_tail_codes(codes: np.ndarray) -> bytes:
    """Tail-only layout used after the full tiles of a matrix."""
    codes = np.asarray(codes, dtype=np.int8)
    rows, cols = codes.shape
    if rows % 8 or cols % 4:
        raise QuantError("tail needs rows%8==0 and cols%4==0")
    nib = (codes.astype(np.int16) + 8).astype(np.uint16)
    quads = cols // 4
    lanes = nib.reshape(rows // 8, 8, quads, 4)
    words = np.zeros((rows // 8, quads, 8), dtype=np.uint16)
    for index in range(4):
        words |= lanes[..., index].transpose(0, 2, 1).astype(np.uint16) << (4 * index)
    return words.astype(">u2").tobytes()


def unpack_codes(blob: bytes, rows: int, cols: int) -> np.ndarray:
    """Read codes back with the exact t64_mat_get_code addressing."""
    if rows % 8 or cols % 4:
        raise QuantError("codes need rows%8==0 and cols%4==0")
    raw = np.frombuffer(blob, dtype=np.uint8)
    full_groups, tail = divmod(cols, 64)
    out = np.zeros((rows, (full_groups + (1 if tail else 0)) * 64), dtype=np.int8)
    shifts = np.arange(4, dtype=np.uint16) * 4
    if full_groups:
        need = full_groups * (rows // 8) * 256
        if raw.size < need:
            raise QuantError("code blob is short")
        words = np.frombuffer(blob[:need], dtype=">u2").reshape(
            full_groups, rows // 8, 16, 8)
        nib = (words[..., None] >> shifts) & 15  # [g, rg, q, r8, lane]
        lanes = nib.transpose(0, 1, 3, 2, 4).reshape(
            full_groups, rows // 8, 8, 64)
        out[:, :full_groups * 64] = (
            lanes.transpose(1, 2, 0, 3).reshape(rows, full_groups * 64) - 8)
    if tail:
        base = full_groups * (rows // 8) * 256
        need = (rows // 8) * tail * 4
        if raw.size < base + need:
            raise QuantError("code blob is short")
        words = np.frombuffer(blob[base:base + need], dtype=">u2").reshape(
            rows // 8, tail // 4, 8)
        nib = (words[..., None] >> shifts) & 15  # [rg, q, r8, lane]
        lanes = nib.transpose(0, 2, 1, 3).reshape(rows // 8, 8, tail)
        out[:, full_groups * 64:cols] = (
            lanes.reshape(rows, tail) - 8)
    return np.ascontiguousarray(out[:, :cols])


def pack_scales(scales: np.ndarray) -> bytes:
    return np.ascontiguousarray(scales.astype(np.uint16)).astype(">u2").tobytes()


def unpack_scales(blob: bytes, groups: int, row_groups: int) -> np.ndarray:
    return np.frombuffer(blob, dtype=">u2").astype(np.uint16).reshape(groups, row_groups)


# ---------------------------------------------------------------------------
# checked Q6 GEMV (gemv_i4.c)
# ---------------------------------------------------------------------------


def _floor_div_pow2(value: np.ndarray, shift: int) -> np.ndarray:
    divisor = np.int64(1) << np.int64(shift)
    quotient = value // divisor
    remainder = value % divisor
    return quotient - (remainder < 0).astype(np.int64)


def dot_group(codes: np.ndarray, act: np.ndarray) -> np.ndarray:
    """Exact signed-32 dot of one 64-column group.

    Every product is <= 8*8191 and every partial sum is < 2**24, so a binary32
    matmul is exact for the *aligned* W4 case; the cast back to int64 is exact.
    """
    products = np.matmul(
        codes.astype(np.float32), np.asarray(act, dtype=np.float32)
    )
    return products.astype(np.int64)


def gemv_q6(codes, scales, exponent, act) -> np.ndarray:
    """Checked signed-int32 Q6 row scores, matching t64_gemv_i4_q6_exp_checked."""
    codes = np.asarray(codes, dtype=np.int8)
    scales = np.asarray(scales, dtype=np.uint16)
    rows, cols = codes.shape
    groups = scales.shape[0]
    if scales.shape != (groups, rows // 8):
        raise QuantError("scale table shape mismatch")
    if exponent > MAX_EXPONENT:
        raise QuantError("exponent above 30")
    act = np.asarray(act, dtype=np.int16)
    accumulator = np.zeros(rows, dtype=np.int64)
    for group in range(groups):
        start = group * 64
        stop = min(cols, start + 64)
        width = stop - start
        dot = dot_group(codes[:, start:stop], act[start:stop])
        if np.any(np.abs(dot) > INT32_MAX):
            raise Q6Overflow("group dot exceeds int32")
        scale = np.repeat(scales[group].astype(np.int64), 8)
        product = dot * scale
        if exponent <= 9:
            scaled = _floor_div_pow2(product, 9 - exponent)
        else:
            factor = np.int64(1) << np.int64(exponent - 9)
            if np.any(product > INT64_MAX // factor) or np.any(product < INT64_MIN // factor):
                raise Q6Overflow("scale product overflows int64")
            scaled = product * factor
        if np.any((scaled > 0) & (accumulator > INT64_MAX - scaled)) or np.any(
            (scaled < 0) & (accumulator < INT64_MIN - scaled)
        ):
            raise Q6Overflow("int64 accumulator overflow")
        accumulator += scaled
    if np.any(accumulator < INT32_MIN) or np.any(accumulator > INT32_MAX):
        raise Q6Overflow("Q6 score exceeds checked int32")
    return accumulator.astype(np.int32)


def q6_to_f32(q6: np.ndarray, activation_scale) -> np.ndarray:
    """Epilogue ``q6 * (activation_scale / 64)`` with the guest binary32 order."""
    factor = F32(F32(activation_scale) / F32(64.0))
    value = np.asarray(q6, dtype=np.float32) * factor
    if not np.isfinite(value).all():
        raise QuantError("non-finite epilogue")
    value[value == 0.0] = 0.0
    return value


def linear_q6(matrix: W4, x):
    """Full guest matrix application: quantize the activation, Q6 GEMV, epilogue."""
    codes, scale = quantize_act(x, ACT_MAX)
    return q6_to_f32(gemv_q6(matrix.codes, matrix.scales, matrix.exponent, codes), scale)


# ---------------------------------------------------------------------------
# W8 router (signed +-127, per-row FP16 scale before rounding)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class W8:
    codes: np.ndarray  # int8 [rows, cols]
    scales: np.ndarray  # uint16 fp16 bits [rows]

    @property
    def scale_f32(self) -> np.ndarray:
        return f16_from_bits(self.scales)

    def dequant(self) -> np.ndarray:
        return self.codes.astype(np.float32) * self.scale_f32[:, None]


def quantize_w8(weight) -> W8:
    """Per-row signed +-127 weights with a stored binary16 row scale."""
    matrix = np.ascontiguousarray(weight, dtype=np.float32)
    if matrix.ndim != 2:
        raise QuantError("router matrix must be two-dimensional")
    if not np.isfinite(matrix).all():
        raise QuantError("non-finite router weight")
    rows, cols = matrix.shape
    amax = np.max(np.abs(matrix), axis=1).astype(np.float32)
    scales = np.empty(rows, dtype=np.float32)
    for row in range(rows):
        value = amax[row]
        if value == 0.0:
            scales[row] = F32(1.0)
            continue
        scale = F32(f16_round(F32(value / F32(W8_MAX)))[()])
        if scale == 0.0:
            scale = MIN_NORMAL_F16
        scales[row] = scale
    inverse = F32(F32(1.0) / scales)
    codes = np.clip(rne_f32_to_i32(matrix * inverse[:, None]), -W8_MAX, W8_MAX)
    return W8(codes.astype(np.int8), f16_bits(scales))


def w8_scores(router: W8, x) -> np.ndarray:
    """Row-wise W8 weights times floating activations, FP32 reduction in lane order."""
    values = np.asarray(x, dtype=np.float32)
    if values.shape[-1] != router.codes.shape[-1]:
        raise QuantError("mismatched router input columns")
    return np.stack([seq_sum(values * row) for row in router.dequant()], axis=-1)


# ---------------------------------------------------------------------------
# deterministic exp, RMSNorm, RoPE and attention (e2e_core.c)
# ---------------------------------------------------------------------------


def expf(x):
    """Deterministic binary32 exponential, identical to t64_expf."""
    array = np.asarray(x, dtype=np.float32)
    clipped = np.where(array < F32(-86.0), F32(-86.0), np.minimum(array, F32(87.0)))
    zero = array < F32(-86.0)
    y = clipped * _H("0x1.715476p+0")
    n = np.rint(y).astype(np.int32)
    r = (y - n.astype(np.float32)) * _H("0x1.62e43p-1")
    p = np.full_like(r, _H("0x1.a01a02p-13"))
    for coefficient in (
        "0x1.6c16c2p-10", "0x1.111112p-7", "0x1.555556p-5", "0x1.555556p-3",
        "0x1.0p-1", "0x1.0p+0", "0x1.0p+0",
    ):
        p = p * r + _H(coefficient)
    bits = ((n + 127).astype(np.uint32) << np.uint32(23))
    power = bits.view(np.float32)
    return np.where(zero, F32(0.0), p * power).astype(np.float32)


def rmsnorm(x, gain, eps=DEFAULT_EPS) -> np.ndarray:
    """t64_rmsnorm_eps in binary32: sequential sum, one reciprocal sqrt."""
    array = np.asarray(x, dtype=np.float32)
    squares = seq_sum(array * array)
    inv = F32(F32(1.0) / np.sqrt(F32(squares / F32(array.shape[-1]) + F32(eps))))
    return ((array * inv[..., None]) * np.asarray(gain, dtype=np.float32)).astype(np.float32)


def rms_only(x, eps=DEFAULT_EPS) -> np.ndarray:
    """F.rms_norm without gain, as used by the Engram gate."""
    array = np.asarray(x, dtype=np.float32)
    squares = seq_sum(array * array)
    inv = F32(F32(1.0) / np.sqrt(F32(squares / F32(array.shape[-1]) + F32(eps))))
    return (array * inv[..., None]).astype(np.float32)


def rope_tables(context: int = 128, theta=ROPE_THETA, head: int = 64):
    """Guest RoPE table: inv = 1/powf(theta, 2j/head), angle = pos*inv."""
    half = head // 2
    cos_table = np.empty((context, half), dtype=np.float32)
    sin_table = np.empty((context, half), dtype=np.float32)
    for j in range(half):
        inverse = F32(F32(1.0) / np.power(F32(theta), F32(F32(2 * j) / F32(head))))
        for pos in range(context):
            angle = F32(F32(pos) * inverse)
            cos_table[pos, j] = F32(np.cos(angle.astype(np.float64)))
            sin_table[pos, j] = F32(np.sin(angle.astype(np.float64)))
    return cos_table, sin_table


def rope_half_split(x, pos: int, cos_table, sin_table) -> np.ndarray:
    """t64_rope: rotate x[j] / x[j+32] pairs in place-equivalent form."""
    array = np.asarray(x, dtype=np.float32).copy()
    half = array.shape[-1] // 2
    a = array[..., :half].copy()
    b = array[..., half:].copy()
    c = cos_table[pos]
    s = sin_table[pos]
    array[..., :half] = a * c - b * s
    array[..., half:] = b * c + a * s
    return array


def permute_interleaved_to_half_split(matrix: np.ndarray, head: int = 64) -> np.ndarray:
    """Row permutation that turns the trainer's interleaved RoPE into t64_rope.

    The trainer rotates pairs (2j, 2j+1).  The guest rotates (j, j+32).  Mapping
    guest row j <- trainer row 2j and guest row j+32 <- trainer row 2j+1 makes
    the two rotations identical, so Q/K rows are permuted once at export.
    """
    matrix = np.asarray(matrix)
    if matrix.shape[0] % head:
        raise QuantError("row count is not a multiple of the head width")
    heads = matrix.shape[0] // head
    half = head // 2
    source = np.empty(head, dtype=np.int64)
    source[:half] = 2 * np.arange(half)
    source[half:] = 2 * np.arange(half) + 1
    blocks = matrix.reshape(heads, head, *matrix.shape[1:])[:, source]
    return blocks.reshape(matrix.shape)


def attention_guest(q_codes, q_scale, k_codes, k_scale, v_codes, v_scale, heads: int = 8):
    """QK, stable softmax, coefficient quantization and V accumulation.

    ``k_codes``/``v_codes`` are [T, kv_heads, 64], the scale tables [T, kv_heads].
    Mirrors e2e_core.c: score = ((dot * qscale) * kscale) * 0.125.
    """
    kv_heads = k_codes.shape[1]
    heads_per_kv = heads // kv_heads
    q_codes = np.asarray(q_codes, dtype=np.int16)
    k_codes = np.asarray(k_codes, dtype=np.int8)
    v_codes = np.asarray(v_codes, dtype=np.int8)
    out = np.zeros((heads, 64), dtype=np.float32)
    for head in range(heads):
        kv_head = head // heads_per_kv
        keys = k_codes[:, kv_head, :].astype(np.int32)
        dots = np.matmul(keys, q_codes[head].astype(np.int32))
        if np.any(np.abs(dots.astype(np.int64)) > INT32_MAX):
            raise QuantError("QK dot exceeds int32")
        qs = F32(q_scale[head])
        ks = np.asarray(k_scale[:, kv_head], dtype=np.float32)
        vs = np.asarray(v_scale[:, kv_head], dtype=np.float32)
        scores = (dots.astype(np.float32) * qs) * ks
        scores = (scores * F32(0.125)).astype(np.float32)
        maximum = F32(np.max(scores))
        weights = expf(scores - maximum)
        total = seq_sum(weights)
        coefficient = (weights / total) * vs
        max_weight = F32(np.max(coefficient))
        ws = F32(max_weight / F32(32767.0))
        if ws < F32(1e-12):
            ws = F32(1e-12)
        codes = np.clip(rne_f32_to_i32(coefficient / ws), 0, 32767)
        values = v_codes[:, kv_head, :].astype(np.float32)
        accum = np.matmul(codes.astype(np.float64), values.astype(np.float64))
        if np.any(np.abs(accum) > INT32_MAX):
            raise QuantError("V dot exceeds int32")
        out[head] = accum.astype(np.float32) * ws
    return out


def attention_ideal(q, k, v, heads: int = 8):
    """INT8 KV with exact binary32 scales; Q and softmax stay binary32."""
    kv_heads = k.shape[1]
    heads_per_kv = heads // kv_heads
    out = np.zeros((heads, 64), dtype=np.float32)
    for head in range(heads):
        kv_head = head // heads_per_kv
        scores = np.matmul(k[:, kv_head, :].astype(np.float32), q[head].astype(np.float32))
        scores = (scores * F32(0.125)).astype(np.float32)
        scores = scores - F32(np.max(scores))
        weights = np.exp(scores).astype(np.float32)
        weights = weights / F32(np.sum(weights, dtype=np.float32))
        out[head] = np.matmul(weights.astype(np.float32), v[:, kv_head, :].astype(np.float32))
    return out


def attention_fixed(q_codes, q_scale, k_codes, k_scale, v_codes, v_scale,
                    causal=None, heads: int = 8, gate=None):
    """Batched e2e_core.c attention for a whole causal prefix.

    gate: optional [heads] multipliers on each query head's output scale (the
    head-wise attention gate, one query row only).

    Inputs are [T, heads, 64] for codes and [T, kv_heads] for KV scales.  Every
    query row sums over keys in index order; future keys are excluded before the
    max, exactly as ``for t < n`` does.
    """
    q_codes = np.asarray(q_codes, dtype=np.int16)
    k_codes = np.asarray(k_codes, dtype=np.int8)
    v_codes = np.asarray(v_codes, dtype=np.int8)
    q_scale = np.asarray(q_scale, dtype=np.float32)
    k_scale = np.asarray(k_scale, dtype=np.float32)
    v_scale = np.asarray(v_scale, dtype=np.float32)
    length = q_codes.shape[0]
    kv_heads = k_codes.shape[1]
    heads_per_kv = heads // kv_heads
    history = k_codes.shape[0]
    if causal is None:
        if length != history:
            raise QuantError("supply a mask for a non-square prefix")
        causal = np.tril(np.ones((length, history), dtype=bool))
    else:
        causal = np.asarray(causal, dtype=bool)
        if causal.shape != (length, history) or not causal.any(axis=1).all():
            raise QuantError("causal mask shape mismatch or empty attention")
    out = np.zeros((length, heads, 64), dtype=np.float32)
    for head in range(heads):
        kv_head = head // heads_per_kv
        dots = np.matmul(
            q_codes[:, head, :].astype(np.float64),
            k_codes[:, kv_head, :].astype(np.float64).T)
        if np.any(np.abs(dots) > INT32_MAX):
            raise QuantError("QK dot exceeds int32")
        scores = (dots.astype(np.float32) * q_scale[:, head][:, None])
        scores = (scores * k_scale[:, kv_head][None, :]).astype(np.float32)
        scores = (scores * F32(0.125)).astype(np.float32)
        scores = np.where(causal, scores, F32(-np.inf))
        maximum = scores.max(axis=1, keepdims=True)
        weights = expf(scores - maximum)
        total = seq_sum(weights, axis=1)[:, None]
        coefficient = (weights / total) * v_scale[:, kv_head][None, :]
        max_weight = coefficient.max(axis=1)
        ws = (max_weight / F32(32767.0)).astype(np.float32)
        ws = np.where(ws < F32(1e-12), F32(1e-12), ws).astype(np.float32)
        codes = np.clip(rne_f32_to_i32(coefficient / ws[:, None]), 0, 32767)
        accum = np.matmul(
            codes.astype(np.float64),
            v_codes[:, kv_head, :].astype(np.float64))
        if np.any(np.abs(accum) > INT32_MAX):
            raise QuantError("V dot exceeds int32")
        if gate is not None:
            ws = (ws * np.float32(gate[head])).astype(np.float32)
        out[:, head, :] = accum.astype(np.float32) * ws[:, None]
    return out


def attention_f32(q, k, v, heads: int = 8):
    kv_heads = k.shape[1]
    heads_per_kv = heads // kv_heads
    out = np.zeros((heads, 64), dtype=np.float32)
    for head in range(heads):
        kv_head = head // heads_per_kv
        scores = np.matmul(k[:, kv_head, :].astype(np.float32), q[head].astype(np.float32))
        scores = (scores * F32(0.125)).astype(np.float32)
        scores = scores - F32(np.max(scores))
        weights = np.exp(scores).astype(np.float32)
        weights = weights / F32(np.sum(weights, dtype=np.float32))
        out[head] = np.matmul(weights.astype(np.float32), v[:, kv_head, :].astype(np.float32))
    return out
