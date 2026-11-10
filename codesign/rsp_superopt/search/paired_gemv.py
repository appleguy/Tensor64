"""Standalone Ares prototype of centered two-row packed GEMV (not an overlay).

Run from the repository root, with ARES_EQUIV_LIBRARY and
RSP_REFERENCE_LIBRARY set to the pinned verifier libraries. PROFILE_LIBRARY
optionally points at the T-23 profile.dylib. The encoded body deliberately
uses the original row order for its low/high planar output.
"""

import os
import sys

sys.path.insert(0, ".")
from codesign.rsp_superopt.verify.machine import base
from codesign.rsp_superopt.verify.engines import Ares, References
from codesign.rsp_superopt.verify.tiles import tiles, reference, Tile, pack_codes

A, V, M, B = base.alu, base.vec, base.mem, base.branch
lpv = lambda v, r, o: 50 << 26 | r << 21 | v << 16 | 6 << 11 | (o // 8 & 127)
sh = lambda op, rd, rt, n: rt << 16 | rd << 11 | n << 6 | ({"sll": 0, "srl": 2}[op])
andi = lambda rt, rs, n: 12 << 26 | rs << 21 | rt << 16 | n
lhu = lambda rt, rs, o: 37 << 26 | rs << 21 | rt << 16 | (o & 65535)
w = []


def E(x):
    w.append(x)


def li(r, v):
    E(A("ori", r, 0, v))


def move(dst, src):
    E(A("addiu", dst, src, 0))


def vec(op, d, s, t, e=0):
    E(V(op, d, s, t, e))


def mt(g, v, e):
    E(base.cop("mtc2", g, v, e=e * 2))


# s0=16,s1=17,s2=18,s3=19,s4=20,s7=23, t0=8..t8=24
li(16, 0x400)
li(17, 0)
li(18, 0x800)
li(19, 0xC00)
li(20, 0x280)
li(8, 0x300)
for i in range(8):
    E(M("lqv", 16 + i, 17, 16 * i))
E(M("lqv", 24, 8, 0))
body_start = len(w)
move(8, 16)
move(9, 17)
li(23, 2)
for i in range(4):
    E(lpv(i, 16, 8 * i))
outer = len(w)
li(10, 4)
vec("vmudn", 30, 24, 24, 8)
inner = len(w)
for i in range(12):
    vec("vand", i, i, 24, 9)
    E(lpv(i + 4, 8, 32 + 8 * i))
vec("vand", 12, 12, 24, 9)
E(M("lqv", 25, 9, 0))
vec("vand", 13, 13, 24, 9)
E(M("lqv", 26, 9, 16))
vec("vand", 14, 14, 24, 9)
E(A("addiu", 8, 8, 128))
vec("vand", 15, 15, 24, 9)
E(A("addiu", 9, 9, 32))
vec("vor", 31, 30, 30)
for i in range(16):
    vec("vmadn", 31, i, 25 + i // 8, 8 + i % 8)
    if 1 <= i <= 4:
        E(lpv(i - 1, 8, 8 * (i - 1)))
    if i == 5:
        E(A("addiu", 10, 10, -1))
E(V("vsar", 30, e=10))
E(B("bne", 10, 0, inner - len(w) - 1))
E(0)
E(lhu(11, 20, 0))
E(V("vsar", 25, e=9))
E(lhu(12, 20, 2))
E(V("vsar", 26, e=8))
E(lpv(0, 16, 0))
vec("vmudl", 31, 30, 24, 10)
E(andi(13, 11, 511))
E(sh("sll", 13, 13, 7))
vec("vmadn", 31, 25, 24, 10)
E(sh("srl", 14, 11, 9))
vec("vmadh", 29, 26, 24, 10)
E(lpv(1, 16, 8))
E(V("vsar", 28, e=10))
E(lpv(2, 16, 16))
E(lpv(3, 16, 24))
E(andi(15, 12, 511))
E(sh("sll", 15, 15, 7))
vec("vmudn", 31, 28, 24, 11)
E(sh("srl", 24, 12, 9))
vec("vmadh", 31, 29, 24, 11)
for i in range(64):
    vec("vmacf", 31, i % 4, 16 + i // 8, 8 + i % 8)
    if i < 60:
        E(lpv(i % 4, 16, 8 * (i + 4)))
    else:
        E(lpv(i % 4, 8, 8 * (i - 60)))
move(16, 8)
E(V("vsar", 30, e=10))
E(A("addiu", 20, 20, 4))
E(V("vsar", 25, e=9))
mt(13, 27, 0)
E(V("vsar", 26, e=8))
E(A("addiu", 23, 23, -1))
E(M("lqv", 4, 18, 0))
vec("vmudl", 31, 30, 24, 12)
mt(14, 27, 1)
vec("vmadn", 31, 25, 24, 12)
E(0)
vec("vmadh", 14, 26, 24, 12)
E(M("lqv", 5, 18, 16))
E(V("vsar", 12, e=10))
mt(15, 15, 0)
vec("vsubc", 28, 28, 24, 13)
E(A("addiu", 18, 18, 64))
vec("vsub", 29, 29, 24, 14)
E(M("lqv", 8, 18, -32))
mt(24, 15, 1)
vec("vmudl", 31, 28, 27, 8)
vec("vmadm", 31, 29, 27, 8)
E(M("lqv", 9, 18, -16))
vec("vmadn", 31, 28, 27, 9)
vec("vmadh", 7, 29, 27, 9)
E(V("vsar", 6, e=10))
vec("vmudl", 31, 12, 15, 8)
vec("vmadm", 31, 14, 15, 8)
vec("vmadn", 31, 12, 15, 9)
vec("vmadh", 11, 14, 15, 9)
E(V("vsar", 10, e=10))
vec("vaddc", 6, 6, 4)
vec("vadd", 7, 7, 5)
move(9, 17)
vec("vaddc", 10, 10, 8)
vec("vadd", 11, 11, 9)
E(M("sqv", 6, 19, 0))
E(M("sqv", 7, 19, 16))
E(A("addiu", 19, 19, 64))
E(M("sqv", 10, 19, -32))
E(B("bne", 23, 0, outer - len(w) - 1))
E(M("sqv", 11, 19, -16))
E(13)


def pack_tile(weights):
    """Convert one legacy 32x64 int4 tile into centered row-pair bytes."""
    if len(weights) != 1024:
        raise ValueError("expected one 1024-byte 32x64 tile")
    packed = bytearray(1024)
    for g in range(2):
        for c in range(64):
            for lane in range(8):

                def code(row):
                    pos = row // 8 * 256 + c // 4 * 16 + row % 8 * 2
                    return (
                        int.from_bytes(weights[pos : pos + 2], "big") >> (4 * (c % 4))
                        & 15
                    )

                packed[g * 512 + c * 8 + lane] = (
                    (code(g * 16 + 8 + lane) ^ 8) << 4
                ) | code(g * 16 + lane)
    return bytes(packed)


def run(t, ares, refs):
    d = bytearray(4096)
    d[:128] = b"".join((a & 65535).to_bytes(2, "big") for a in t.act)
    z = sum(t.act) * 8
    const = [0, 0x0F00, 0x100, 0xFE00, 8, z, z >> 16, 0]
    d[0x300:0x310] = b"".join((x & 65535).to_bytes(2, "big") for x in const)
    d[0x280:0x288] = b"".join(x.to_bytes(2, "big") for x in t.scales)
    d[0x400:0x800] = pack_tile(t.weights)
    for g in range(4):
        for j in range(8):
            x = t.prior[g * 8 + j]
            off = 0x800 + g * 32 + j * 2
            d[off : off + 2] = (x & 65535).to_bytes(2, "big")
            d[off + 16 : off + 18] = (x >> 16 & 65535).to_bytes(2, "big")
    out = ares.execute(w, d).dmem
    actual = []
    for g in range(4):
        for j in range(8):
            off = 0xC00 + g * 32 + j * 2
            x = int.from_bytes(out[off : off + 2], "big") | (
                int.from_bytes(out[off + 16 : off + 18], "big") << 16
            )
            actual.append(x - (1 << 32) if x & (1 << 31) else x)
    raw = reference(t.weights, t.act, t.scales)
    expected = [x + y for x, y in zip(raw, t.prior)]
    assert actual == expected, (t.label, actual, expected)
    assert tuple(raw) == refs.evaluate(t.weights, t.act, t.scales)


if __name__ == "__main__":
    ares = Ares(os.environ["ARES_EQUIV_LIBRARY"])
    refs = References(os.environ["RSP_REFERENCE_LIBRARY"])
    ntest = int(os.environ.get("N", "300"))
    for n, t in enumerate(tiles(count=ntest)):
        run(t, ares, refs)
    for code in (-8, 7):
        for act in (-32768, -8191, 8191, 32767):
            t = Tile(
                f"edge-code{code+8}-act{act}",
                pack_codes(lambda r, c: code),
                [act] * 64,
                [32767] * 4,
                [0] * 32,
                bytes(4096),
            )
            run(t, ares, refs)
    print(
        "exact",
        n + 1,
        "corpus tiles and 8 max-scale edge tiles; words",
        len(w),
        "body_start",
        body_start,
    )
    if os.environ.get("PROFILE_LIBRARY"):
        import ctypes as C

        lib = C.CDLL(os.environ["PROFILE_LIBRARY"])
        f = lib.search_profile
        f.argtypes = [
            C.POINTER(C.c_uint32),
            C.POINTER(C.c_uint8),
            C.POINTER(C.c_uint8),
            C.POINTER(C.c_uint64),
            C.c_uint,
        ]
        f.restype = C.c_int
        out = (C.c_uint8 * 4096)()
        counters = (C.c_uint64 * 7168)()
        steps = f((C.c_uint32 * 1024)(*w), (C.c_uint8 * 4096)(), out, counters, 4096)
        if steps < 0:
            raise RuntimeError("profile did not reach BREAK")
        rows = range(body_start, len(w) - 1)
        print(
            "body cycles",
            sum(counters[3 * i] for i in rows) // 3,
            "dual",
            sum(counters[3 * i + 2] for i in rows),
            "stalls",
            sum(counters[3 * i + 1] for i in rows),
        )
