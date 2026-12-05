#!/usr/bin/env python3
"""Generate the Mamba scan v3 bit-exact fixtures (RSP kernel vs integer model).

Semantics, all values two's complement int16 unless stated:

    st'[n] = sat16( (st[n]*r + B[n]*c + 0x4000) >> 15 )
    dot    = s32( (sum_n st'[n]*C[n]) >> 16 )

`>>` is an arithmetic floor shift.  VMULF adds 0x8000 at Q30 and writes the
saturated 16-bit destination; VMACF adds the B*c term; VMUDH/VMADH accumulate
the Q30 state*C products; VSAR MD/HI return bits 16..47 (the Q14 floor).

Writes scan_fixture.bin and scan_fixture.h for the rsplib Ares test.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

D_STATE = 128
ROWS_PER_TILE = 4
MAGIC = b"S64SCAN1"
MAX_ROWS = 1216                  # 19 heads x 64 head-dim, one Mamba layer


def s16(x: int) -> int:
    return -32768 if x < -32768 else 32767 if x > 32767 else x


def s32(x: int) -> int:
    return -2147483648 if x < -2147483648 else 2147483647 if x > 2147483647 else x


def _lane_q30(st, C):
    return [sum(st[i + 8 * v] * C[i + 8 * v] for v in range(D_STATE // 8)) for i in range(8)]


def lane_sums(st, C):
    """The eight 32-bit Q30 lane sums the RSP accumulator holds (ACC bits 16..47).

    The ACC is 48 bits, so each lane wraps modulo 2^32 in the Q30 domain.  With
    |lane| < 2^31 this is just the lane's product sum; the layer fixture reports
    whether it stayed inside that bound.
    """
    return [sum(st[i + 8 * v] * C[i + 8 * v] for v in range(D_STATE // 8)) & 0xffffffff
            for i in range(8)]


def dot_of_lanes(lanes):
    """sum(HI) + (sum(MD) >> 16) over the eight wrapped lane sums -- exactly what
    the block computes from VSAR ACC_HI/ACC_MD, and floor(total>>16) when no lane
    wrapped."""
    hi = sum((x if x < 0x80000000 else x - 0x100000000) >> 16 for x in lanes)
    md = sum(x & 0xffff for x in lanes)
    return hi + (md >> 16)


def step_row(st, rc, B, C):
    r, c = rc
    out = [s16((st[n] * r + B[n] * c + 0x4000) >> 15) for n in range(D_STATE)]
    # Each 64-n half is read out of the ACC on its own before the two are
    # combined, so a half can wrap even when the 16-product total fits.
    half = D_STATE // 2
    for name, lo, hi in (("half0", 0, half), ("half1", half, D_STATE), ("total", 0, D_STATE)):
        for lane in range(8):
            acc = sum(out[n] * C[n] for n in range(lo + lane, hi, 8))
            if not -0x80000000 <= acc < 0x80000000:
                raise SystemExit(f"lane {lane} {name} Q30 sum {acc} leaves signed 32 bits; "
                                 "the kernel dot would differ from the reference")
    return out, dot_of_lanes(lane_sums(out, C))


class Lcg:
    def __init__(self, seed):
        self.x = seed & 0x7FFFFFFF

    def next(self):
        self.x = (self.x * 1103515245 + 12345) & 0x7FFFFFFF
        return self.x

    def range(self, lo, hi):
        return lo + self.next() % (hi - lo + 1)


def layer_fixture(rows=MAX_ROWS, seed=20261204):
    rng = Lcg(seed)
    B = [rng.range(-20000, 20000) for _ in range(D_STATE)]
    # C is scaled to +-16000 so every 16-product Q30 lane sum stays inside
    # signed 32 bits for all 1,216 rows (VADD must never saturate).
    C = [rng.range(-16000, 16000) for _ in range(D_STATE)]
    state, rc = [], []
    for _ in range(rows):
        state.append([rng.range(-24000, 24000) for _ in range(D_STATE)])
        rc.append((rng.range(28672, 32767), rng.range(-16000, 16000)))
    return state, rc, B, C


def edge_fixture():
    B = [1] * D_STATE
    C = [1] * D_STATE
    B[0], B[1], B[2] = 32767, -32768, 1
    C[0], C[1], C[2] = 32767, 32767, -32768
    # Alternate the sign every 8 elements (once per vector) so a lane whose
    # state has one sign gets 8 positive and 8 negative products and stays
    # inside the 32-bit lane bound, including the all-saturated rows below.
    for n in range(3, D_STATE):
        C[n] = 16384 if (n // 8) % 2 == 0 else -16384
    state = [[0] * D_STATE for _ in range(8)]
    rc = []
    # +saturate: st*r + B*c is ~2^31
    state[0] = [32767] * D_STATE
    rc.append((32767, 32767))
    # -saturate: ~-2^31
    state[1] = [-32768] * D_STATE
    rc.append((32767, 32767))
    # rounding down at +1.5 LSB and a large negative dot (floor, not truncate)
    state[2] = [1] * D_STATE
    rc.append((16384, 16384))
    # alternating extremes, r near 1, c = 0
    state[3] = [32767 if n & 1 else -32768 for n in range(D_STATE)]
    rc.append((32767, 0))
    # B only (state*r is zero), c negative
    state[4] = [0] * D_STATE
    rc.append((0, -32768))
    # state only, negative decay (r = -0.5 keeps the lane sums in bound)
    state[5] = [32767 if n % 3 else -32768 for n in range(D_STATE)]
    rc.append((-16384, 0))
    # exact half-LSB ties in both directions
    state[6] = [16384 if n & 1 else -16384 for n in range(D_STATE)]
    rc.append((16384, 16384))
    # small values around zero, dot sign mixed
    state[7] = [((n * 37) % 7) - 3 for n in range(D_STATE)]
    rc.append((32767, -1))
    return state, rc, B, C


def pack_fixture(state, rc, B, C):
    exp_state, exp_dot = [], []
    for row in range(len(state)):
        st2, dot = step_row(state[row], rc[row], B, C)
        exp_state.append(st2)
        exp_dot.append(dot)
    blob = bytearray()
    for row in state:
        blob += struct.pack(">%dh" % D_STATE, *row)
    for r, c in rc:
        blob += struct.pack(">hh", r, c)
    blob += struct.pack(">%dh" % D_STATE, *B)
    blob += struct.pack(">%dh" % D_STATE, *C)
    for row in exp_state:
        blob += struct.pack(">%dh" % D_STATE, *row)
    blob += struct.pack(">%di" % len(exp_dot), *exp_dot)
    return bytes(blob), exp_dot


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    fixtures = [
        ("layer", *layer_fixture()),
        ("edge", *edge_fixture()),
    ]
    blob = bytearray(MAGIC + struct.pack(">I", len(fixtures)))
    entries = []
    for name, state, rc, B, C in fixtures:
        rows = len(state)
        if rows % ROWS_PER_TILE:
            raise SystemExit(f"{name}: rows must be a multiple of {ROWS_PER_TILE}")
        body, dots = pack_fixture(state, rc, B, C)
        # section offsets inside this fixture body
        n_state = rows * D_STATE * 2
        off_state = 0
        off_rc = n_state
        off_b = off_rc + rows * 4
        off_c = off_b + D_STATE * 2
        off_exp_state = off_c + D_STATE * 2
        off_exp_dots = off_exp_state + n_state
        while len(blob) % 16:
            blob.append(0)
        base = len(blob)
        blob += body
        entries.append({"name": name, "rows": rows, "base": base,
                        "state": base + off_state, "rc": base + off_rc,
                        "b": base + off_b, "c": base + off_c,
                        "exp_state": base + off_exp_state, "exp_dots": base + off_exp_dots,
                        "dots": dots})
    (args.out / "scan_fixture.bin").write_bytes(bytes(blob))

    lines = ["/* Generated by gen_scan_fixture.py -- do not edit. */",
             "#ifndef SCAN_FIXTURE_H", "#define SCAN_FIXTURE_H", "#include <stdint.h>",
             f"#define SCAN_FIXTURE_COUNT {len(entries)}",
             f"#define SCAN_FIXTURE_MAX_ROWS {max(e['rows'] for e in entries)}",
             "#define SCAN_FIXTURE_MAX_STATE (SCAN_FIXTURE_MAX_ROWS * 256)",
             "typedef struct { const char *name; uint32_t nrows; uint32_t state_off, rc_off, b_off, c_off, exp_state_off, exp_dots_off; } scan_fixture_t;",
             "extern const uint8_t scan_fixture_blob[];",
             "static const scan_fixture_t scan_fixtures[SCAN_FIXTURE_COUNT] = {"]
    for e in entries:
        lines.append(f'    {{"{e["name"]}", {e["rows"]}, {e["state"]}, {e["rc"]}, {e["b"]}, {e["c"]}, '
                     f'{e["exp_state"]}, {e["exp_dots"]}}},')
    lines += ["};", "#endif"]
    (args.out / "scan_fixture.h").write_text("\n".join(lines) + "\n")

    summary = {"blob_bytes": len(blob), "sha256": hashlib.sha256(bytes(blob)).hexdigest(),
               "fixtures": [{"name": e["name"], "rows": e["rows"],
                             "dots_sha256": hashlib.sha256(
                                 b"".join(struct.pack(">i", d) for d in e["dots"])).hexdigest(),
                             "dot_min": min(e["dots"]), "dot_max": max(e["dots"])}
                            for e in entries]}
    (args.out / "scan_fixture.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
