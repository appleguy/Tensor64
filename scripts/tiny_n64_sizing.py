#!/usr/bin/env python3
"""Analytic sizing for Tiny-2.1-style decoders on N64 (gc-2czn.3).

Every output is ANALYTIC arithmetic over the shapes below.  The rates used are
MEASURED-PHYS values quoted in the doc; nothing here is a console measurement.

  python3 scripts/tiny_n64_sizing.py            # markdown tables
  python3 scripts/tiny_n64_sizing.py --json     # machine-readable
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "codesign"))
import pwd0  # noqa: E402

# MEASURED-PHYS rates (see docs/research_notes/2026-11-26_n64_upsized_design.md)
CPU_GEMV_INT8 = 4.3e6      # MAC/s, scalar C GEMV, N64 ROM 2 (2026-10-19)
CPU_GEMV_INT4 = 3.6e6      # MAC/s
CPU_GEMV_SMALL = 1.72e6    # MAC/s, per-element CPU GEMV actually observed (MoE stream, 2026-10-21)
CPU_GEMV_UNDER_RSP = 2.2e6 # MAC/s, CPU INT4 GEMV under RSP traffic (W7 P3, 2026-10-20)
RSP_GEMV_INT4 = 121.0e6    # MAC/s, resident scaled GEMV (120.7 reproduced, 129.4 promoted)
PI_STEADY = pwd0.rate("pwd4")  # B/s
CPU_COLD_STREAM = 34.8e6   # B/s

# Fixed resident terms carried from the Pebble-25M ledger (same engine class):
RUNTIME_FIXED = 1_980_480 + 262_144 + 66_560 + 131_072  # scratch/stage/stack/safety

# Loaded engine code (text+data+bss) of the built pebble25_demo.elf. A TN ROM
# reuses the same libdragon/status/crash core, so the 4/8 MB fit tests must
# include it: the heap starts after .bss and code cannot overlap model state.
ENGINE_CODE = 285_656  # mips64-elf-size obj/pebble25_demo.elf, 2026-11-27


class GEO:
    def __init__(self, name, vocab, ctx, d, layers, hid, heads=4, tie=True, notes=""):
        self.name, self.vocab, self.ctx = name, vocab, ctx
        self.d, self.layers, self.hid, self.heads = d, layers, hid, heads
        self.tie, self.notes = tie, notes

    def params(self):
        emb = self.vocab * self.d
        pos = self.ctx * self.d
        per = 4 * self.d * self.d + self.d * self.hid + self.hid * self.d + 2 * self.d
        return emb + pos + self.layers * per + self.d

    def macs(self, t=None):
        t = self.ctx if t is None else t
        body = self.layers * (4 * self.d * self.d + 2 * self.d * self.hid)
        head = self.vocab * self.d
        attn = 2 * self.d * t
        return body + head + attn

    def int8_bytes(self):
        # one fp32 scale per row + int8 payload, plus TNY2-style header
        emb = self.vocab * (4 + self.d)
        pos = self.ctx * (4 + self.d)
        per = 4 * self.d * 4 + 4 * self.d * (4 + self.d) + self.hid * (4 + self.d) + self.d * (4 + self.hid)
        return 12 + emb + pos + self.layers * per + 4 * self.d

    def int4_bytes(self):
        # 64-code group, one fp16 scale per group (codes rounded up to groups)
        g = (self.params() + 63) // 64
        return 12 + self.params() // 2 + 2 * g

    def kv_bytes(self):
        return 2 * self.layers * self.ctx * self.d * 2  # fp16 K+V

    def resident(self):
        return self.int8_bytes() + self.kv_bytes() + RUNTIME_FIXED

    def streamed_floor(self):
        # streamed weights: only KV, runtime and a small pin/scratch budget stay resident
        return self.kv_bytes() + RUNTIME_FIXED + 512 * 1024

    def table(self):
        p, m = self.params(), self.macs()
        i8, i4, kv = self.int8_bytes(), self.int4_bytes(), self.kv_bytes()
        res, floor = self.resident(), self.streamed_floor()
        cpu_ms = 1000 * m / CPU_GEMV_INT8
        cpu_small_ms = 1000 * m / CPU_GEMV_SMALL
        rsp_ms = 1000 * m / RSP_GEMV_INT4
        stream8 = max(1000 * i8 / PI_STEADY, rsp_ms)
        stream4 = max(1000 * i4 / PI_STEADY, rsp_ms)
        return dict(
            name=self.name, vocab=self.vocab, ctx=self.ctx, d=self.d, layers=self.layers,
            hid=self.hid, params=p, mac_per_token=m,
            int8_bytes=i8, int4_bytes=i4, kv_bytes=kv, resident_bytes=res, streamed_floor_bytes=floor,
            fits_4mb=(res + ENGINE_CODE) <= 4 * 1024 * 1024, fits_8mb=(res + ENGINE_CODE) <= 8 * 1024 * 1024,
            stream_fits_4mb=(floor + ENGINE_CODE) <= 4 * 1024 * 1024, stream_fits_8mb=(floor + ENGINE_CODE) <= 8 * 1024 * 1024,
            resident_with_code=res + ENGINE_CODE, streamed_with_code=floor + ENGINE_CODE,
            cpu_int8_ms=cpu_ms, cpu_tok_s=1000 / cpu_ms,
            cpu_small_int8_ms=cpu_small_ms, cpu_small_tok_s=1000 / cpu_small_ms,
            rsp_int8_ms=stream8, rsp_int8_tok_s=1000 / stream8,
            rsp_int4_ms=stream4, rsp_int4_tok_s=1000 / stream4,
            labels="ANALYTIC over MEASURED-PHYS rates", notes=self.notes,
        )


GEOS = [
    GEO("Tiny 2.1 (reference)", 97, 128, 96, 4, 256, notes="byte-level, released model"),
    GEO("TN-1M", 1024, 128, 160, 4, 416, notes="attention-only, 1k BPE, CPU-resident"),
    GEO("TN-3M", 1024, 128, 224, 6, 560, notes="attention-only, 1k BPE, PI/RSP streamed"),
    GEO("TN-4M (variant)", 1024, 128, 256, 6, 640, notes="attention-only, 1k BPE, streamed"),
]


def md(rows):
    out = []
    out.append("| model | V | D | L | HID | params | MAC/token @128 | int8 B | int4 B | KV B | resident B | 4 MB res | 8 MB res | 4 MB stream | 8 MB stream |")
    out.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:--:|:--:|:--:|:--:|")
    for r in rows:
        out.append("| {name} | {vocab} | {d} | {layers} | {hid} | {params:,} | {mac_per_token:,} | {int8_bytes:,} | {int4_bytes:,} | {kv_bytes:,} | {resident_bytes:,} | {f4} | {f8} | {s4} | {s8} |".format(
            f4="yes" if r["fits_4mb"] else "**no**", f8="yes" if r["fits_8mb"] else "**no**",
            s4="yes" if r["stream_fits_4mb"] else "**no**", s8="yes" if r["stream_fits_8mb"] else "**no**", **r))
    out.append("")
    out.append("| model | CPU int8 ms/tok @4.3 | CPU tok/s | CPU int8 ms/tok @1.72 | CPU tok/s | RSP+PI int8 ms/tok | int8 tok/s | RSP+PI int4 ms/tok | int4 tok/s |")
    out.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        out.append("| {name} | {cpu_int8_ms:.0f} | {cpu_tok_s:.2f} | {cpu_small_int8_ms:.0f} | {cpu_small_tok_s:.2f} | {rsp_int8_ms:.0f} | {rsp_int8_tok_s:.2f} | {rsp_int4_ms:.0f} | {rsp_int4_tok_s:.2f} |".format(**r))
    out.append("")
    out.append(f"Rates: CPU int8 GEMV 4.3 MMAC/s (router-sized, ROM 2) and 1.72 MMAC/s (per-element, measured in the MoE stream); RSP int4 GEMV 121 MMAC/s; PI {PI_STEADY/1e6:.2f} MB/s, fp16 scales. Scalar-CPU rows are MEASURED-PHYS-rate x ANALYTIC MAC count; streamed rows are max(PI bytes, RSP compute) and exclude per-layer launch/overlap costs, so they are lower bounds. The 4/8 MB columns add the 285,656 B engine code (pebble25_demo.elf text+data+bss) to the resident or streamed floor, because the heap starts after .bss.")
    return "\n".join(out)


def main():
    rows = [g.table() for g in GEOS]
    if "--json" in sys.argv:
        print(json.dumps(rows, indent=1))
    else:
        print(md(rows))


if __name__ == "__main__":
    main()
