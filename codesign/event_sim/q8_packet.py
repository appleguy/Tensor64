"""Check the standalone Q8 FP32 wire packet, from a signed dot to LWC1.

Counts cover every integer in the bounding interval, including integers
that might be unreachable by any particular quantized activation.  The
two paths share no floating conversion.  This is an arithmetic model of
the committed sequence.  Issue hazards and execution need the guest test.
"""
from __future__ import annotations

import json
from struct import Struct

BLOCK = 32
MIN_DOT = BLOCK * (-128) * 127
MAX_DOT = BLOCK * (-128) * (-128)
BIAS_HI = 0x4B40
BIAS = 12_582_912.0
ACC_MASK = (1 << 48) - 1
WORD = Struct(">I")
PAIR = Struct(">HH")
F32 = Struct(">f")
B16 = Struct(">e")
HALF = Struct(">H")


def packet(dot: int) -> bytes:
    """Model VSAR H/M, the three MAC operations, VSAR M/L and two SSVs."""
    if not MIN_DOT <= dot <= MAX_DOT:
        raise ValueError("out of bounds for a 32-element Q8 dot")
    # LPV puts the signed octet in the upper half of the weight.
    # VMUDH/VMADH place the product 16 bits above accumulator bit 0.
    acc = (dot << 24) & ACC_MASK
    high, middle = acc >> 32, (acc >> 16) & 0xFFFF
    if high & 0x8000:
        high -= 0x10000
    # The saturated destination vector is discarded at every MAC.
    acc = (middle * 256) >> 16                # VMUDL, unsigned x unsigned
    acc = (acc + high * 256) & ACC_MASK       # VMADM, signed x unsigned
    acc = (acc + (1 * BIAS_HI << 16)) & ACC_MASK   # VMADH, signed x signed
    return PAIR.pack((acc >> 16) & 0xFFFF, acc & 0xFFFF)


def unpack(wire: bytes) -> float:
    """Undo the bias as a single binary32 subtraction."""
    value = F32.unpack(wire)[0]
    return F32.unpack(F32.pack(value - BIAS))[0]


def verify() -> dict:
    for dot in range(MIN_DOT, MAX_DOT + 1):
        wire = packet(dot)
        if wire != F32.pack(BIAS + dot) or F32.pack(unpack(wire)) != F32.pack(dot):
            raise ArithmeticError((dot, wire.hex()))
    # Both consumers specialize only this range. Check against a separate
    # binary16 implementation and avoid counting zero or subnormals here.
    for half in range(0x400, 0x7C00):
        if WORD.pack(0x38000000 + (half << 13)) != F32.pack(B16.unpack(HALF.pack(half))[0]):
            raise ArithmeticError(("positive normal half", half))
    edge = [MIN_DOT, -257, -256, -1, 0, 255, 256, MAX_DOT]
    group = b"".join(map(packet, edge))
    if tuple(x[0] - BIAS for x in F32.iter_unpack(group)) != tuple(edge):
        raise ArithmeticError("lane order")
    return dict(dot_min=MIN_DOT, dot_max=MAX_DOT, checked=MAX_DOT - MIN_DOT + 1,
                positive_normal_scales=0x7C00 - 0x400, bias=BIAS, test_lanes=edge,
                wire_hex=group.hex(), bytes_per_tile=8 * len(group),
                scope="exact 32-element signed Q8 dot and positive normal binary16 "
                      "weight scale, big-endian binary32 output, round to nearest")


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
