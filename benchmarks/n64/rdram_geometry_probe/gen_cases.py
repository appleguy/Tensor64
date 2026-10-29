#!/usr/bin/env python3
"""Single source of truth for the B-P2 RDRAM geometry probe case list.

Emits cases_gen.h (C table in execution order) and case_list.json (host side).
Physical layout (device d = [2d, 2d+2) MiB; d2,d3 are the Expansion Pak):
  R_d  = dev_base + 0x080000   read windows (cached fill, SP DMA source, 2 KiB seq window)
  A_d  = dev_base + 0x100000   pair/ROW-probe anchor (low 20 bits zero, bit 20 set)
  W_d  = isolated 256 KiB uncached store scratch (see W())
  PI_d = dev_base + 0x000000   256 KiB PI DMA destination (d1..d3 only)
Reads may touch any RDRAM; WRITES happen only in W_d and PI_d.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SEED = 0x20261029
DEV = 2 * 1024 * 1024
REPS = 7
N_WALK = 2048
KINDS = ["WALK_LW", "WALK_LD", "SW", "PAIR", "CFILL", "SPDMA", "CONTEND",
         "OVH_WALK", "OVH_PAIR", "OVH_LD", "OVH_SW", "PIDMA"]


def dev_base(d: int) -> int:
    return d * DEV


R = lambda d: dev_base(d) + 0x080000  # noqa: E731
A = lambda d: dev_base(d) + 0x100000  # noqa: E731
def W(d: int) -> int:
    # Keep chip-0 stores above the low heap/stack island. On Pak selectors,
    # place stores after the PI destination and before the read-only window.
    return dev_base(d) + (0x140000 if d == 0 else 0x40000)
PIB = lambda d: dev_base(d) + 0x000000  # noqa: E731


def label(s: int) -> str:
    return f"{s >> 20}M" if s >= 1 << 20 else (f"{s >> 10}K" if s >= 1 << 10 else str(s))


def build() -> list[dict]:
    cases: list[dict] = []

    def add(name, kind, group, *, dev=0, dev2=0xFF, a=0, b=0, c=0, n=0, nbytes=0, ovh=None, pi_bytes=0):
        cases.append(dict(name=name, kind=kind, group=group, dev=dev, dev2=dev2, a=a, b=b, c=c, n=n,
                          bytes=nbytes, ovh=ovh, pi_bytes=pi_bytes))

    # overhead baselines (cached, D-cache hot)
    add("ovh_walk_lw", "OVH_WALK", "OVH", n=N_WALK, nbytes=4 * N_WALK, b=4, c=0x7FF)
    add("ovh_walk_ld", "OVH_LD", "OVH", n=N_WALK, nbytes=8 * N_WALK, b=8, c=0x7FF)
    add("ovh_pair", "OVH_PAIR", "OVH", n=N_WALK, nbytes=4 * N_WALK)
    add("ovh_sw", "OVH_SW", "OVH", n=N_WALK, nbytes=4 * N_WALK, b=4, c=0x7FF)
    for d in range(4):
        add(f"unc_seq_w{d}", "WALK_LW", "A", dev=d, a=R(d), b=4, c=0x7FF, n=N_WALK, nbytes=4 * N_WALK, ovh="ovh_walk_lw")
        add(f"unc_seq_d{d}", "WALK_LD", "A", dev=d, a=R(d), b=8, c=0x7FF, n=N_WALK, nbytes=8 * N_WALK, ovh="ovh_walk_ld")
        add(f"unc_sw_{d}", "SW", "A", dev=d, a=W(d), b=4, c=0x7FF, n=N_WALK, nbytes=4 * N_WALK, ovh="ovh_sw")
    # Exploratory transfer-size curves: span unique sequential bytes at each
    # size rather than repeatedly wrapping a fixed 2 KiB window. Pair each
    # uncached case with a same-iteration-count loop control that wraps inside
    # the 4 KiB cache-hot overhead buffer.
    curve_sizes = (1024, 4096, 16384, 65536, 262144)
    for size in curve_sizes:
        n_lw = size // 4
        n_ld = size // 8
        lw_ovh = f"ovh_lw_{label(size)}"
        ld_ovh = f"ovh_ld_{label(size)}"
        sw_ovh = f"ovh_sw_{label(size)}"
        add(lw_ovh, "OVH_WALK", "OVH", n=n_lw, nbytes=size, b=4, c=0xFFF)
        add(ld_ovh, "OVH_LD", "OVH", n=n_ld, nbytes=size, b=8, c=0xFFF)
        add(sw_ovh, "OVH_SW", "OVH", n=n_lw, nbytes=size, b=4, c=0xFFF)
        for d in range(4):
            add(f"unc_curve_lw_{label(size)}_d{d}", "WALK_LW", "H", dev=d, a=R(d), b=4, c=size - 1,
                n=n_lw, nbytes=size, ovh=lw_ovh)
            add(f"unc_curve_ld_{label(size)}_d{d}", "WALK_LD", "H", dev=d, a=R(d), b=8, c=size - 1,
                n=n_ld, nbytes=size, ovh=ld_ovh)
            add(f"unc_curve_sw_{label(size)}_d{d}", "SW", "H", dev=d, a=W(d), b=4, c=size - 1,
                n=n_lw, nbytes=size, ovh=sw_ovh)
    add("unc_seq_w0_b1", "WALK_LW", "A", dev=0, a=0x180000, b=4, c=0x7FF, n=N_WALK,
        nbytes=4 * N_WALK, ovh="ovh_walk_lw")
    sizes = [1 << k for k in range(3, 21)]  # 8 B .. 1 MiB
    for d in range(4):
        for s in sizes:
            add(f"unc_pair_s{label(s)}_d{d}", "PAIR", "B", dev=d, a=A(d), b=A(d) ^ s, n=N_WALK, nbytes=4 * N_WALK, ovh="ovh_pair")
    # B-P3 follow-up: the first PHYS matrix showed a timing step between 1 KiB
    # and 2 KiB separation. Sample both sides densely on every 2 MiB selector;
    # the 1 KiB and 2 KiB controls above remain interleaved in the same shuffle.
    edge_offsets = (768, 896, 960, 992, 1008, 1040, 1088, 1280, 1536, 1792, 1984,
                    2016, 2040, 2044, 2052, 2064, 2112, 2304, 2560, 3072)
    for d in range(4):
        for s in edge_offsets:
            add(f"unc_pair_edge_s{s}_d{d}", "PAIR", "B", dev=d, a=A(d), b=A(d) ^ s,
                n=N_WALK, nbytes=4 * N_WALK, ovh="ovh_pair")
    add("unc_pair_x_d1d2", "PAIR", "B", dev=1, dev2=2, a=A(1), b=A(1) + DEV, n=N_WALK, nbytes=4 * N_WALK, ovh="ovh_pair")
    add("unc_pair_x_d0d3", "PAIR", "B", dev=0, dev2=3, a=A(0), b=A(0) + 6 * 1024 * 1024, n=N_WALK, nbytes=4 * N_WALK, ovh="ovh_pair")
    for suffix, a, b in ((0, 0x480000, 0x680000), (1, 0x500000, 0x700000)):
        add(f"unc_pair_x_d2d3_b{suffix}", "PAIR", "B", dev=2, dev2=3,
            a=a, b=b, n=N_WALK, nbytes=4 * N_WALK, ovh="ovh_pair")
    for d in (1, 3):
        for s in (4, 64, 512, 1024, 2048, 4096, 8192, 65536):
            add(f"unc_stride_s{label(s)}_d{d}", "WALK_LW", "C", dev=d, a=dev_base(d), b=s, c=DEV - 1, n=N_WALK,
                nbytes=4 * N_WALK, ovh="ovh_walk_lw")
            cases[-1]["off0"] = R(d) - dev_base(d)
    for d in range(4):
        add(f"cached_fill_16k_{d}", "CFILL", "E", dev=d, a=R(d), b=16, c=16384, n=1024, nbytes=16 * 1024)
        add(f"cached_fill_64k_{d}", "CFILL", "E", dev=d, a=R(d), b=16, c=65536, n=4096, nbytes=16 * 4096)
        add(f"cached_fill_stride2k_{d}", "CFILL", "E", dev=d, a=R(d), b=2048, c=1 << 20, n=512, nbytes=16 * 512)
    for d in range(4):
        for L in (1024, 4096):
            add(f"spdma_{L // 1024}k_d{d}", "SPDMA", "F", dev=d, a=R(d), b=L, n=16, nbytes=16 * L)
    # Sustained SP service curves vary the number of maximum-size DMA blocks;
    # n is repetitions, while b remains the per-DMA transfer length.
    for d in range(4):
        for L in (1024, 4096):
            for reps in (64, 256):
                add(f"spdma_{L // 1024}k_rep{reps}_d{d}", "SPDMA", "H", dev=d, a=R(d), b=L,
                    n=reps, nbytes=reps * L)
    for s, p in [(1, 1), (1, 2), (2, 2), (2, 1), (3, 3), (3, 1)]:
        add(f"contend_sp{s}_pi{p}", "CONTEND", "G", dev=s, dev2=p, a=R(s), b=PIB(p), n=512, nbytes=512 * 1024,
            pi_bytes=256 * 1024)
    for s in (1, 2, 3):
        add(f"contend_sp{s}_pix", "CONTEND", "G", dev=s, dev2=0xFF, a=R(s), b=0, n=512, nbytes=512 * 1024)
    for p in (1, 2, 3):
        add(f"contend_spx_pi{p}", "CONTEND", "G", dev=0xFF, dev2=p, a=0, b=PIB(p), n=0, nbytes=0, pi_bytes=256 * 1024)

    # fixed xorshift32 shuffle (Fisher-Yates), independent of the Python version
    state = SEED
    def nxt() -> int:
        nonlocal state
        state ^= (state << 13) & 0xFFFFFFFF
        state ^= state >> 17
        state ^= (state << 5) & 0xFFFFFFFF
        return state
    order = list(range(len(cases)))
    for i in range(len(order) - 1, 0, -1):
        j = nxt() % (i + 1)
        order[i], order[j] = order[j], order[i]
    cases = [cases[i] for i in order]
    shuffled_count = len(cases)
    viblank_sources = ("unc_seq_w0", "unc_seq_w0_b1", "unc_seq_w1",
                       "unc_pair_s1M_d0", "unc_pair_s512K_d0", "cached_fill_64k_0", "cached_fill_64k_1",
                       "spdma_1k_d0", "spdma_1k_d1")
    viblank = []
    for source in viblank_sources:
        copy = dict(next(c for c in cases if c["name"] == source))
        copy["name"] = source + "_viblank"
        copy["phase"] = "viblank"
        if copy["ovh"]:
            copy["ovh"] += "_viblank"
        viblank.append(copy)
    for baseline in ("ovh_walk_lw", "ovh_pair"):
        copy = dict(next(c for c in cases if c["name"] == baseline))
        copy["name"] = baseline + "_viblank"
        copy["phase"] = "viblank"
        copy["ovh"] = None
        viblank.append(copy)
    cases.extend(viblank)
    names = [c["name"] for c in cases]
    assert len(set(names)) == len(names)
    for c in cases:
        if c["ovh"]:
            assert c["ovh"] in names
    return cases


def build_boundary() -> list[dict]:
    """Focused exploratory suite; no replay of the historical geometry table.

    0x800 and 2 KiB are the same address interval, not independent axes.
    Source offsets are relative to the final-ROM 64 KiB-aligned PI source.
    """
    cases = []

    def add(name, kind, group, a, size, *, source_offset=0, **metadata):
        width = 16 if kind == "CFILL" else (8 if kind == "WALK_LD" else 4)
        c = dict(name=name, kind=kind, group=group, dev=a // DEV, dev2=255,
                 a=a, b=size if kind == "PIDMA" else width,
                 c=source_offset if kind == "PIDMA" else (size if kind == "CFILL" else size - 1),
                 n=1 if kind == "PIDMA" else size // width,
                 bytes=size, ovh=None, pi_bytes=size if kind == "PIDMA" else 0)
        c.update(metadata)
        cases.append(c)

    sizes = (1024, 4096, 16384, 65536, 262144)
    starts = []
    for d in range(4):
        # +16 remains line-aligned; +8 is a true half-line placement control.
        for offset in (0, 8, 16):
            starts.append((f"line_d{d}_p{offset}", R(d) + 64 + offset, "cache_line", offset))
        for axis, anchor in (("edge2k", R(d) + 0x800), ("bank1m", A(d))):
            for offset in (-16, 0, 16):
                starts.append((f"{axis}_d{d}_{offset:+d}", anchor + offset, axis, offset))
    for anchor in (DEV, 2 * DEV, 3 * DEV):
        for offset in (-16, 0, 16):
            starts.append((f"selector{anchor // DEV}_{offset:+d}", anchor + offset,
                           "selector2m", offset))
    for tag, start, axis, offset in starts:
        for size in sizes:
            for path, kind in (("lw", "WALK_LW"), ("ld", "WALK_LD"), ("sw", "SW"), ("cf", "CFILL")):
                add(f"boundary_{path}_{label(size)}_{tag}", kind, "BOUNDARY_CPU", start, size,
                    axis=axis, offset=offset, control=f"boundary_{path}_{label(size)}_{tag.rsplit('_', 1)[0]}_+0"
                    if axis != "cache_line" else f"boundary_{path}_{label(size)}_line_d{start // DEV}_p0")
    # Vary only one side's placement per arm. No Cartesian source/dest mix.
    pi_sizes = (16, 64, 256, 1024, 2048, 4096, 16384, 65536, 262144)
    for d in (1, 2, 3):
        for size in pi_sizes:
            base = PIB(d) + 0x80000
            add(f"pi_{label(size)}_d{d}_aligned", "PIDMA", "BOUNDARY_PI", base, size,
                axis="aligned", offset=0)
            for offset in (-16, 0, 16):
                add(f"pi_{label(size)}_d{d}_src2k_{offset:+d}", "PIDMA", "BOUNDARY_PI", base, size,
                    source_offset=0x800 + offset, axis="cart_source2k", offset=offset)
                add(f"pi_{label(size)}_d{d}_dst2k_{offset:+d}", "PIDMA", "BOUNDARY_PI",
                    base + 0x800 + offset, size, axis="rdram_destination2k", offset=offset)
    # Stable shuffle isolates suite order from the legacy build's evolution.
    state = SEED ^ 0xB0A0DA7A
    for i in range(len(cases) - 1, 0, -1):
        state ^= (state << 13) & 0xFFFFFFFF
        state ^= state >> 17
        state ^= (state << 5) & 0xFFFFFFFF
        j = state % (i + 1)
        cases[i], cases[j] = cases[j], cases[i]
    names = {c["name"] for c in cases}
    assert len(names) == len(cases)
    for c in cases:
        # Guard bytes are outside the timed span and inside safe scratch.
        assert 0x80000 <= c["a"] - 16 < c["a"] + c["bytes"] + 16 <= 0x7E0000
        assert c["a"] % (8 if c["kind"] in ("WALK_LD", "PIDMA") else 4) == 0
        assert c.get("control", c["name"]) in names
        if c["kind"] == "PIDMA":
            assert c["c"] + c["b"] <= 327680
    return cases


def emit_header(cases: list[dict], suite: str = "geometry") -> str:
    out = ["/* Generated by gen_cases.py; do not edit. */",
           f"#define GEO_BOUNDARY {int(suite == 'boundary')}",
           f'#define GEO_SCHEMA "t64_rdram_geometry_v{3 if suite == "boundary" else 2}"',
           f"#define GEO_SEED 0x{SEED:08X}u", f"#define GEO_REPS {REPS}u",
           f"#define GEO_CASE_COUNT {len(cases)}u",
           f"#define GEO_SHUFFLED_COUNT {next((i for i, c in enumerate(cases) if c.get('phase') == 'viblank'), len(cases))}u",
           "enum { " + ", ".join(f"GK_{k}" for k in KINDS) + " };",
           "typedef struct { const char *name; uint8_t kind, dev, dev2, pad; uint32_t a, b, c, off0, n; } geo_case_t;",
           "static const geo_case_t g_cases[GEO_CASE_COUNT] = {"]
    for c in cases:
        out.append(f'    {{ "{c["name"]}", GK_{c["kind"]}, {c["dev"]}, {c["dev2"]}, 0, 0x{c["a"]:08X}u, '
                   f'0x{c["b"]:08X}u, 0x{c["c"]:08X}u, 0x{c.get("off0", 0):08X}u, {c["n"]}u }},')
    out.append("};")
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--suite", choices=("geometry", "boundary"), default="geometry")
    args = ap.parse_args()
    cases = build_boundary() if args.suite == "boundary" else build()
    args.outdir.mkdir(parents=True, exist_ok=True)
    (args.outdir / "cases_gen.h").write_text(emit_header(cases, args.suite), encoding="utf-8")
    doc = {"schema": f"t64_rdram_geometry_v{3 if args.suite == 'boundary' else 2}", "suite": args.suite, "seed": SEED, "reps": REPS,
           "shuffled_count": next((i for i, c in enumerate(cases) if c.get("phase") == "viblank"), len(cases)),
           "cases": cases}
    (args.outdir / "case_list.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{len(cases)} cases")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
