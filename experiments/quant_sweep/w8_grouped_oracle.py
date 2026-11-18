#!/usr/bin/env python3
"""Independent host oracle for complete W8 g32 GEMV and tied row-W8 readout.

Evidence: HOST-TEST / corroborated emulator-source contract, not silicon proof.
SGI RSP Guide (cover v1.1, footers rev1.0; PDF 6ec646ba) documents LPV high-byte
placement (p188) and shifted multiply narratives (pp264/275), but its VMADH/
VMUDH pseudocode (pp265/276) truncates product/ACC widths, and VSAR pp315-316
specifies selectors 0/1/2 plus ACC writes. Those passages conflict with the
executable implementations; this oracle does not claim literal conformance.
Adopted arithmetic: Ares 47bab688e68c, ares/n64/rsp/interpreter-vpu.cpp,
accumulatorGet/Set (87-95), LPV (215-223), VMADH (907-933), VMUDH (1079-1100),
VSAR (1418-1425); pinned manifest sco145-av-20261029, file SHA 563e7d8a.
VSAR is independently corroborated by CEN64 e0641c8452a3 rsp/vfunctions.c,
RSP_VSAR (412-426): read-only selectors 8/9/10, zero for other selectors.
These are inspected implementation sources, not emulator executions or a
resolution of the manual's hardware provenance. Full pins/dispositions are
in the lane's continuation/w8-oracle/source-audit.json and RESULT.md.
Implementation interfaces: benchmarks/n64/falcon_w8_matrix.{c,h},
scripts/export_falcon_w8.py and experiments/quant_sweep/rsp_numerics.py.

The input is the existing T64FHW01 *slab payload*: group-major [group,row,32]
signed bytes, then big-endian [group,row] (FP16 row base <<16 | group scale).
This is NOT an LPV-ready layout. stage_tile explicitly transposes a group to
[column,8 output lanes] before LPV. Rows are padded; K tails are rejected.
Zero-padded head tails extend the reference beyond current C validation: the
C routine rejects their zero metadata when passed as live rows. The current
saved bank has no head tails; native C head tests use unpadded rows.

Each body group starts VMUDH, continues VMADH, wraps ACC48 after every opcode,
and reconstructs signed HI:MD with VSAR, ignoring saturated VD. Q6 epilogue
is floor(readout*S/512), with S in 1..32767, accumulated in signed 64 bits.
This epilogue/reduction is a reference contract, NOT an implemented RSP
instruction schedule. The tied row head keeps one ACC chain across all groups,
does one final readout and applies a single FP16 row scale.

The current scalar decoder quantizes activations to +/-2047; the research
contract normally uses +/-32767 with optional headroom. Both are explicit
inputs here; no implicit change to either implementation. Direct integer
inputs can exercise every signed int16 value and all 256 LPV byte patterns.
FP32 output rounding follows the scalar C finalization. No DMA, delay-slot,
cycle, cache, contention, pipeline, model-quality or console claim is made.
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Sequence

GROUP = 32
LANES = 8
DMEM_BYTES = 4096
MASK48 = (1 << 48) - 1


def f32(value: float) -> float:
    """IEEE binary32 conversion, including signed infinity on finite overflow."""
    try:
        return struct.unpack(">f", struct.pack(">f", value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def signed(value: int, bits: int) -> int:
    raw = value & ((1 << bits) - 1)
    return raw if raw < (1 << (bits - 1)) else raw - (1 << bits)


def lpv(byte: int) -> int:
    if not 0 <= byte <= 255:
        raise ValueError("LPV input must be one byte")
    return signed(byte, 8) * 256


@dataclass(frozen=True)
class Activation:
    codes: tuple[int, ...]
    scale: float
    qmax: int


def quantize_activations(values: Sequence[float], qmax: int,
                         headroom: int = 0, profile: str = "research") -> Activation:
    """f32 operations and RNE; research floors amax, scalar special-cases zero."""
    if not values or not isinstance(qmax, int) or not 1 <= qmax <= 32767:
        raise ValueError("nonempty activations and qmax in 1..32767 required")
    if not isinstance(headroom, int) or headroom < 0 or qmax >> headroom == 0:
        raise ValueError("headroom must leave a nonzero activation range")
    xs = [f32(float(v)) for v in values]
    if not all(math.isfinite(v) for v in xs):
        raise ValueError("nonfinite activation")
    limit = qmax >> headroom
    amax = max(abs(v) for v in xs)
    if profile == "research":
        scale = f32(max(f32(1e-8), amax) / limit)
    elif profile == "scalar":
        scale = 1.0 if amax == 0.0 else f32(amax / limit)
    else:
        raise ValueError("unknown activation quantizer profile")
    if scale == 0.0:
        raise ValueError("scalar activation scale underflow; no finite oracle contract")
    inv = f32(1.0 / scale)
    codes = tuple(max(-limit, min(limit, round(f32(v * inv)))) for v in xs)
    return Activation(codes, scale, limit)


@dataclass(frozen=True)
class DotTrace:
    raw_acc48: int
    wide_lane_dot: int
    products: int
    wrap_steps: int

    @property
    def slices(self) -> tuple[int, int, int]:
        """Unsigned ACC_HI, ACC_MD, ACC_LO, each exactly 16 bits."""
        return (self.raw_acc48 >> 32, (self.raw_acc48 >> 16) & 65535,
                self.raw_acc48 & 65535)

    @property
    def hi_md(self) -> int:
        hi, md, _ = self.slices
        return signed((hi << 16) | md, 32)

    @property
    def vd(self) -> int:
        return max(-32768, min(32767, signed(self.raw_acc48, 48) >> 16))

    @property
    def final_wrap(self) -> bool:
        return self.hi_md != self.wide_lane_dot


def vmudh_chain(activations: Sequence[int], lanes: Sequence[int],
                previous: DotTrace | None = None) -> DotTrace:
    """One lane, instruction-by-instruction; optional prior VMADH state."""
    if len(activations) != len(lanes) or not activations:
        raise ValueError("equal nonempty vectors required")
    raw = previous.raw_acc48 if previous else 0
    wide = previous.wide_lane_dot if previous else 0
    count = previous.products if previous else 0
    wraps = previous.wrap_steps if previous else 0
    for a, w in zip(activations, lanes):
        if not isinstance(a, int) or not isinstance(w, int):
            raise ValueError("integer lanes required")
        if not -32768 <= a <= 32767 or not -32768 <= w <= 32767:
            raise ValueError("lane outside signed int16")
        product = a * w
        candidate = signed(raw, 48) + (product << 16)
        wraps += not -(1 << 47) <= candidate < (1 << 47)
        raw = candidate & MASK48
        wide += product
        count += 1
    return DotTrace(raw, wide, count, wraps)


def q6_scaled(readout: int, scale: int) -> int:
    """Independent signed-HI/unsigned-LO product, arithmetic floor after /512."""
    if not -(1 << 31) <= readout < (1 << 31) or not 1 <= scale <= 32767:
        raise ValueError("signed readout and positive Q0.15 scale required")
    lo = readout & 65535
    hi = signed((readout >> 16) & 65535, 16)
    product = (hi * scale << 16) + lo * scale
    return product >> 9


@dataclass(frozen=True)
class TileLayout:
    activations: int = 0
    weights: int = GROUP * 2
    scales: int = GROUP * 2 + GROUP * LANES
    bases: int = GROUP * 2 + GROUP * LANES + LANES * 2

    def validate(self) -> None:
        regions = [(self.activations, GROUP * 2, 16),
                   (self.weights, GROUP * LANES, 8),
                   (self.scales, LANES * 2, 8),
                   (self.bases, LANES * 2, 8)]
        for start, size, align in regions:
            if start < 0 or start % align or start + size > DMEM_BYTES:
                raise ValueError("unaligned or out-of-DMEM tile region")
        ordered = sorted((a, a + n) for a, n, _ in regions)
        if any(a[1] > b[0] for a, b in zip(ordered, ordered[1:])):
            raise ValueError("overlapping DMEM tile regions")


@dataclass(frozen=True)
class PackedW8:
    data: bytes
    rows: int
    cols: int
    true_rows: int
    head: bool = False

    @property
    def groups(self) -> int:
        return self.cols // GROUP

    def code_offset(self, group: int, row: int, col: int = 0) -> int:
        return (group * self.rows + row) * GROUP + col

    def metadata(self, group: int, row: int) -> tuple[int, int]:
        offset = self.rows * self.cols + (group * self.rows + row) * 4
        return struct.unpack_from(">HH", self.data, offset)

    def validate(self, strict_grid: bool = True) -> None:
        if self.rows < 1 or self.cols < 1 or self.cols % GROUP:
            raise ValueError("positive rows and K divisible by 32 required")
        if not 1 <= self.true_rows <= self.rows:
            raise ValueError("invalid true row count")
        expected = self.rows * self.cols + self.groups * self.rows * 4
        if len(self.data) != expected:
            raise ValueError("slab length/stride mismatch")
        for row in range(self.rows):
            first = self.metadata(0, row)[0]
            base = struct.unpack(">e", struct.pack(">H", first))[0]
            for group in range(self.groups):
                base_bits, scale = self.metadata(group, row)
                codes = self.data[self.code_offset(group, row):
                                  self.code_offset(group, row) + GROUP]
                if row >= self.true_rows:
                    if any(codes) or base_bits or scale:
                        raise ValueError("padding rows must have zero codes and metadata")
                elif base_bits != first or not math.isfinite(base) or base <= 0:
                    raise ValueError("inconsistent/nonpositive/nonfinite FP16 row base")
                elif not 1 <= scale <= 32767 or (self.head and scale != 32767):
                    raise ValueError("invalid group scale")
                elif strict_grid and 128 in codes:
                    raise ValueError("exported W8 grid excludes -128; raw LPV permits it")


def pack_w8(codes: Sequence[Sequence[int]], bases: Sequence[float],
            scales: Sequence[Sequence[int]], *, head: bool = False,
            row_alignment: int = 8, strict_grid: bool = True) -> PackedW8:
    """Build a validated existing-bank-format payload; not a new bank format."""
    if not codes or row_alignment < 1:
        raise ValueError("nonempty rows and positive row alignment required")
    n, k = len(codes), len(codes[0])
    if not k or k % GROUP or len(bases) != n or len(scales) != n:
        raise ValueError("matrix/base/scale shape mismatch or unsupported K tail")
    groups = k // GROUP
    if any(len(row) != k for row in codes) or any(len(s) != groups for s in scales):
        raise ValueError("ragged matrix/scales")
    if any(not isinstance(v, int) or not -128 <= v <= 127 for row in codes for v in row):
        raise ValueError("signed byte codes required")
    if any(not isinstance(s, int) or not 0 <= s <= 65535 for row in scales for s in row):
        raise ValueError("integer 16-bit metadata scales required")
    rows = ((n + row_alignment - 1) // row_alignment) * row_alignment
    data = bytearray(rows * k)
    meta = bytearray(groups * rows * 4)
    for group in range(groups):
        for row in range(n):
            start = (group * rows + row) * GROUP
            data[start:start + GROUP] = bytes(v & 255 for v in codes[row][group * GROUP:(group + 1) * GROUP])
            b = struct.unpack(">H", struct.pack(">e", bases[row]))[0]
            struct.pack_into(">HH", meta, (group * rows + row) * 4, b, scales[row][group])
    result = PackedW8(bytes(data + meta), rows, k, n, head)
    result.validate(strict_grid)
    return result


def stage_tile(slab: PackedW8, group: int, first_row: int,
               activations: Sequence[int], layout: TileLayout = TileLayout()) -> bytes:
    """Transpose existing row-major groups to a fresh, nonoverlapping DMEM tile."""
    layout.validate()
    if not 0 <= group < slab.groups or first_row < 0 or first_row % LANES or first_row >= slab.rows:
        raise ValueError("invalid group/tile boundary")
    if len(activations) != slab.cols or any(not isinstance(a, int) or not -32768 <= a <= 32767 for a in activations):
        raise ValueError("one signed int16 activation per column required")
    dmem = bytearray(DMEM_BYTES)
    for col in range(GROUP):
        struct.pack_into(">h", dmem, layout.activations + col * 2, activations[group * GROUP + col])
        for lane in range(LANES):
            row = first_row + lane
            if row < slab.true_rows:
                dmem[layout.weights + col * LANES + lane] = slab.data[slab.code_offset(group, row, col)]
    for lane in range(LANES):
        row = first_row + lane
        if row < slab.true_rows:
            base, scale = slab.metadata(group, row)
            struct.pack_into(">H", dmem, layout.scales + lane * 2, scale)
            struct.pack_into(">H", dmem, layout.bases + lane * 2, base)
    return bytes(dmem)


@dataclass(frozen=True)
class OracleResult:
    outputs: tuple[float, ...]
    totals: tuple[int, ...]
    traces: tuple[tuple[DotTrace, ...], ...]  # row -> group (cumulative for head)
    head: bool

    @property
    def wrapped_readouts(self) -> int:
        return sum(row[-1].final_wrap if self.head else sum(t.final_wrap for t in row)
                   for row in self.traces)


def grouped_gemv(slab: PackedW8, activations: Sequence[int], act_scale: float,
                 *, strict_grid: bool = True,
                 layout: TileLayout = TileLayout()) -> OracleResult:
    """Full integer dot, slice readout, scaling and row reduction; no model load."""
    slab.validate(strict_grid)
    act_scale = f32(act_scale)
    if not math.isfinite(act_scale) or act_scale <= 0:
        raise ValueError("positive finite FP32 activation scale required")
    traces: list[list[DotTrace]] = [[] for _ in range(slab.true_rows)]
    totals = [0] * slab.true_rows
    for tile in range(0, slab.rows, LANES):
        previous: list[DotTrace | None] = [None] * LANES
        for group in range(slab.groups):
            dmem = stage_tile(slab, group, tile, activations, layout)
            acts = struct.unpack_from(">" + "h" * GROUP, dmem, layout.activations)
            for lane in range(min(LANES, slab.true_rows - tile)):
                row = tile + lane
                weights = [lpv(dmem[layout.weights + col * LANES + lane]) for col in range(GROUP)]
                trace = vmudh_chain(acts, weights, previous[lane] if slab.head else None)
                previous[lane] = trace
                traces[row].append(trace)
                if slab.head:
                    totals[row] = trace.hi_md
                else:
                    scale = struct.unpack_from(">H", dmem, layout.scales + lane * 2)[0]
                    totals[row] += q6_scaled(trace.hi_md, scale)
                if not -(1 << 63) <= totals[row] < (1 << 63):
                    raise OverflowError("reference row reduction exceeds signed int64")
    outputs = []
    for row, total in enumerate(totals):
        base_bits = slab.metadata(0, row)[0]
        base = struct.unpack(">e", struct.pack(">H", base_bits))[0]
        factor = 1.0 / 256.0 if slab.head else 2.0 / 32767.0
        outputs.append(f32(float(total) * factor * (base * act_scale)))
    return OracleResult(tuple(outputs), tuple(totals), tuple(tuple(row) for row in traces), slab.head)
