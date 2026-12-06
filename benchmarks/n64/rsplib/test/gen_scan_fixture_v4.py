#!/usr/bin/env python3
"""Generate mode-3 Mamba scan fixtures for the rsplib mamba_scan_v4 block.

The model is the committed host model (pebble_ops.c PEBBLE_RSP_SCAN == 3):

    st'  = sat30( (st*dA15 + Bq*K + 16384) >> 15 )
    dot  = sum_j st'[j] * Cq[j]                    (exact int64)

State is int32, dA15 is Q15, K is in 2^-35 units clamped to +-2^30.  Values
are stored big-endian, planar per row (low 16 bits then high 16 bits), which
is the layout the block consumes.

Writes scan_v4_fixture.bin (+ .json summary, + .h for the Ares test).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

D_STATE = 128
MAGIC = b"S64SCNV4"
MAX_ROWS = 1216
SAT = 1 << 30
CHUNK = 4 * 8                      # four vectors


def sat30(v: int) -> int:
    if v > SAT:
        return SAT
    if v < -SAT:
        return -SAT
    return v


def row_model(st, dA15, K, Bq, Cq):
    out = []
    dot = 0
    for j in range(D_STATE):
        s = st[j] * dA15 + Bq[j] * K
        s = sat30((s + 16384) >> 15)
        out.append(s)
        dot += s * Cq[j]
    return out, dot


def check_bounds(st2, Cq, name, row):
    """The block folds four vectors per ACC load; each lane must stay in 48 bits."""
    for start in range(0, D_STATE, CHUNK):
        for lane in range(8):
            hi = sum((st2[start + lane + 8 * v] >> 16) * Cq[start + lane + 8 * v]
                     for v in range(4))
            lo = sum((st2[start + lane + 8 * v] & 0xFFFF) * Cq[start + lane + 8 * v]
                     for v in range(4))
            acc = (hi << 16) + lo
            if not -(1 << 47) <= acc < (1 << 47):
                raise SystemExit(f"{name} row {row} chunk {start}: lane {lane} "
                                 f"ACC {acc} leaves signed 48 bits")


class Lcg:
    def __init__(self, seed):
        self.x = seed & 0x7FFFFFFF

    def next(self):
        self.x = (self.x * 1103515245 + 12345) & 0x7FFFFFFF
        return self.x

    def range(self, lo, hi):
        return lo + self.next() % (hi - lo + 1)


def layer_fixture(rows=MAX_ROWS, seed=20261206):
    rng = Lcg(seed)
    out = []
    for r in range(rows):
        # Host mode-3 ranges: |state| <= ~6.5e8, dA15 close to 1, K up to
        # +-2^30 on the heavy tail, Bq/Cq full int16 (C is scaled to 32767).
        st = [rng.range(-660_000_000, 660_000_000) for _ in range(D_STATE)]
        dA15 = rng.range(24000, 32767)
        ksign = -1 if rng.next() & 1 else 1
        K = ksign * rng.range(1, 1 << 30)
        Bq = [rng.range(-32768, 32767) for _ in range(D_STATE)]
        Cq = [rng.range(-32768, 32767) for _ in range(D_STATE)]
        out.append((st, dA15, K, Bq, Cq))
    return out


def heavy_fixture(rows=256, seed=20261207):
    """dA near 1 and full-range K: the state rides the saturation edge."""
    rng = Lcg(seed)
    out = []
    for r in range(rows):
        st = [rng.range(-(1 << 30), 1 << 30) for _ in range(D_STATE)]
        dA15 = 32767 if r % 2 else rng.range(32000, 32767)
        K = (1 << 30) if r % 4 < 2 else -(1 << 30)
        Bq = [32767 if (r + j) & 1 else -32768 for j in range(D_STATE)]
        Cq = [rng.range(-32768, 32767) for _ in range(D_STATE)]
        out.append((st, dA15, K, Bq, Cq))
    return out


def edge_fixture():
    """Directed rows: ties, saturation, zero/sign edges, wrap-adjacent dots."""
    rows = []
    # +2^30 exactly: st*dA + Bq*K lands just above 2^30 after rounding.
    st = [1 << 30] * D_STATE
    rows.append((st, 32767, 1 << 30, [32767] * D_STATE, [32767] * D_STATE))
    # -2^30 - 1: clamp at the negative edge.
    st = [-(1 << 30)] * D_STATE
    rows.append((st, 32767, -(1 << 30), [-32768] * D_STATE, [-32768] * D_STATE))
    # Rounding ties at +-half an LSB (T = ...7FFF / ...8000 / ...8001).
    for t in (-32769, -32768, -32767, 32767, 32768, 32769):
        st = [0] * D_STATE
        Bq = [1] * D_STATE
        # Bq*K = t with K = 1, then st*dA contributes 0.
        rows.append((st, 0, t, Bq, [12345 if j & 1 else -12345 for j in range(D_STATE)]))
    # dA = 0, K = 0: state -> 0, dot 0.
    rows.append(([(1 << 30) - 1] * D_STATE, 0, 0, [0] * D_STATE,
                 [0] * D_STATE))
    # Alternating full-scale state and C: dot cancellation at the 48-bit edge.
    st = [(1 << 30) if j & 1 else -(1 << 30) for j in range(D_STATE)]
    Cq = [32767 if (j // 8) & 1 else -32768 for j in range(D_STATE)]
    rows.append((st, 32767, 0, [0] * D_STATE, Cq))
    # Sticky +saturation with a large positive dot.
    st = [467_000_000 if j % 3 else -467_000_000 for j in range(D_STATE)]
    rows.append((st, 32767, 1 << 30, [32767] * D_STATE, [32767] * D_STATE))
    # Negative K, negative C: dot sign edge.
    st = [-(1 << 30) if j % 5 else 1 << 30 for j in range(D_STATE)]
    rows.append((st, 32767, -(1 << 30), [-32768] * D_STATE, [-32768] * D_STATE))
    return rows


def pack_fixture(rows):
    exp_state, exp_dot = [], []
    for i, (st, dA15, K, Bq, Cq) in enumerate(rows):
        st2, dot = row_model(st, dA15, K, Bq, Cq)
        check_bounds(st2, Cq, "fixture", i)
        exp_state.append(st2)
        exp_dot.append(dot)
    return exp_state, exp_dot


def row_bytes(st):
    lo = struct.pack(">%dH" % D_STATE, *[v & 0xFFFF for v in st])
    hi = struct.pack(">%dH" % D_STATE, *[(v >> 16) & 0xFFFF for v in st])
    return lo + hi


def pack(rows, exp_state, exp_dot):
    body = bytearray()
    for st, dA15, K, Bq, Cq in rows:
        body += row_bytes(st)
        body += struct.pack(">%dh" % D_STATE, *Bq)
        body += struct.pack(">%dh" % D_STATE, *Cq)
        body += struct.pack(">Hxxi", dA15, K)
    for st2 in exp_state:
        body += row_bytes(st2)
    for d in exp_dot:
        body += struct.pack(">q", d)
    return bytes(body)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    fixtures = [("layer", layer_fixture()), ("heavy", heavy_fixture()),
                ("edge", edge_fixture())]
    blob = bytearray(MAGIC + struct.pack(">I", len(fixtures)))
    entries = []
    for name, rows in fixtures:
        exp_state, exp_dot = pack_fixture(rows)
        body = pack(rows, exp_state, exp_dot)
        while len(blob) % 16:
            blob.append(0)
        base = len(blob)
        blob += body
        n = len(rows)
        entries.append({
            "name": name, "rows": n, "base": base,
            # one row per record: state, Bq, Cq, rc, then expected state, dot
            "rec": 512 + 256 + 256 + 8,
            "exp_state": base + n * (512 + 256 + 256 + 8),
            "exp_dot": base + n * (512 + 256 + 256 + 8) + n * 512,
        })
    (args.out / "scan_v4_fixture.bin").write_bytes(bytes(blob))

    lines = ["/* Generated by gen_scan_fixture_v4.py -- do not edit. */",
             "#ifndef SCAN_V4_FIXTURE_H", "#define SCAN_V4_FIXTURE_H",
             "#include <stdint.h>",
             f"#define SCAN_V4_FIXTURE_COUNT {len(entries)}",
             f"#define SCAN_V4_MAX_ROWS {max(e['rows'] for e in entries)}",
             "typedef struct { const char *name; uint32_t rows; uint32_t base; "
             "uint32_t exp_state; uint32_t exp_dot; } scan_v4_fixture_t;",
             "extern const uint8_t scan_v4_fixture_blob[];",
             "static const scan_v4_fixture_t scan_v4_fixtures[SCAN_V4_FIXTURE_COUNT] = {"]
    for e in entries:
        lines.append(f'    {{"{e["name"]}", {e["rows"]}, {e["base"]}, '
                     f'{e["exp_state"]}, {e["exp_dot"]}}},')
    lines += ["};", "#endif"]
    (args.out / "scan_v4_fixture.h").write_text("\n".join(lines) + "\n")

    summary = {"blob_bytes": len(blob),
               "sha256": hashlib.sha256(bytes(blob)).hexdigest(),
               "fixtures": [{"name": e["name"], "rows": e["rows"],
                             "dot_min": min(exp_dot), "dot_max": max(exp_dot)}
                            for e, (_, exp_dot) in
                            zip(entries, [pack_fixture(f[1]) for f in fixtures])]}
    (args.out / "scan_v4_fixture.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
