#!/usr/bin/env python3
"""Generate the fixed, shuffled console-suite RDRAM case set.

The case list is the preregistration's tested-byte coverage: every timed case
names its domain (physical 2 MiB selector window), addresses, operation count
and transfer size.  Domains 1/2/3 are the onboard selector-2 window
(0x200000) and the coupled Expansion Pak selector-4/6 windows (0x400000,
0x600000).  Domain 0 (chip 0, 0x000000-0x1FFFFF) is the recovery island and
is never a timed target.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SEED = 0x20261211
REPS = 5
MIB = 1024 * 1024
DOMAIN_BYTES = 2 * MIB
CPU_BYTES = 64 * 1024
SP_BYTES = 64 * 1024
SP_XFER_BYTES = 1024
PI_4K = 4 * 1024
PI_64K = 64 * 1024
PI_256K = 256 * 1024
STAGING_BYTES = 8 * 1024
GATHER_WORDS = 256
PATTERN_BYTES = 2048
RETENTION_BYTES = 4096
RETENTION_DWELLS = (1, 10, 60)

# Fixed offsets inside each 2 MiB domain window.  Documented in the README and
# checked by the verifier against the case list.
OFF = {
    "cpu": 0x000000,        # 64 KiB cached/uncached A window
    "cpu_write": 0x020000,  # 64 KiB store window
    "row": 0x040000,        # row-hit A; row-conflict B = A + 2048
    "store": 0x050000,      # store A; row-conflict store B = A + 2048
    "staging": 0x060000,    # 32 KiB: PI dest 8K, SP source 8K, gather 8K
    "bank_a": 0x080000,     # 8 KiB
    "bank_b": 0x100000,     # 8 KiB, 1 MiB from bank_a, same selector
    "sel_a": 0x120000,      # 8 KiB, paired with the next selector window
    "cache": 0x140000,      # 128 KiB cached span
    "unc": 0x160000,        # 64 KiB uncached sequential window
    "sp": 0x180000,         # 64 KiB SP window
    "pi": 0x1A0000,         # 256 KiB PI landing window
    "ret": 0x1E0000,        # 4 KiB retention window
    "pat": 0x1E8000,        # 8 KiB pattern window
    "alias": 0x1F0000,      # 64 B alias signature
}

DOMAINS = [
    {"index": 1, "base": 1 * DOMAIN_BYTES, "selector": 2, "role": "onboard"},
    {"index": 2, "base": 2 * DOMAIN_BYTES, "selector": 4, "role": "pak"},
    {"index": 3, "base": 3 * DOMAIN_BYTES, "selector": 6, "role": "pak"},
]
SEL_PARTNER = {1: 2, 2: 3, 3: 2}  # selector-cross partner domain index

FAMILIES = {
    "loop_control": "SUITE_LOOP_CONTROL",
    "row_hit": "SUITE_ROW_HIT",
    "row_conflict": "SUITE_ROW_CONFLICT",
    "row_hit_store": "SUITE_ROW_HIT_STORE",
    "row_conflict_store": "SUITE_ROW_CONFLICT_STORE",
    "bank_cross": "SUITE_BANK_CROSS",
    "selector_cross": "SUITE_SELECTOR_CROSS",
    "cached_fill_seq": "SUITE_CACHED_FILL_SEQ",
    "cached_stride256": "SUITE_CACHED_STRIDE256",
    "cached_stride2048": "SUITE_CACHED_STRIDE2048",
    "uncached_seq_read": "SUITE_UNCACHED_SEQ_READ",
    "uncached_seq_write": "SUITE_UNCACHED_SEQ_WRITE",
    "uncached_stride256": "SUITE_UNCACHED_STRIDE256",
    "pi_4k": "SUITE_PI_4K",
    "pi_64k": "SUITE_PI_64K",
    "pi_256k": "SUITE_PI_256K",
    "sp_rdram_to_dmem": "SUITE_SP_RDRAM_TO_DMEM",
    "sp_dmem_to_rdram": "SUITE_SP_DMEM_TO_RDRAM",
    "sp_single_1k": "SUITE_SP_SINGLE_1K",
    "pi_sp_concurrent": "SUITE_PI_SP_CONCURRENT",
    "staging_trace": "SUITE_STAGING_TRACE",
    "staging_overlap": "SUITE_STAGING_OVERLAP",
}
PATTERN_NAMES = ("aa55", "address", "inverse_address", "walking_one",
                 "walking_zero", "zero", "one", "prng")


def _xorshift32(state: int) -> int:
    state ^= (state << 13) & 0xFFFFFFFF
    state ^= state >> 17
    state ^= (state << 5) & 0xFFFFFFFF
    return state & 0xFFFFFFFF


def _addr(domain: dict, key: str, extra: int = 0) -> int:
    return domain["base"] + OFF[key] + extra


def build_cases() -> list[dict]:
    cases: list[dict] = [{
        "name": "loop_control_hot_pair",
        "family": "loop_control",
        "domain": 255,
        "selector": 255,
        "address": 0,
        "aux": 64,
        "operations": 2048,
        "bytes": 8192,
        "transfer_bytes": 4,
    }]
    for d in DOMAINS:
        n = f"d{d['index']}"
        common = {"domain": d["index"], "selector": d["selector"]}
        row = _addr(d, "row")
        store = _addr(d, "store")
        bank_a = _addr(d, "bank_a")
        bank_b = _addr(d, "bank_b")
        sel_a = _addr(d, "sel_a")
        partner = next(x for x in DOMAINS if x["index"] == SEL_PARTNER[d["index"]])
        sel_b = partner["base"] + OFF["sel_a"]
        staging = _addr(d, "staging")
        cases.extend([
            {"name": f"{n}_row_hit", "family": "row_hit", **common,
             "address": row, "aux": row + 64, "operations": 2048, "bytes": 8192, "transfer_bytes": 4},
            {"name": f"{n}_row_conflict", "family": "row_conflict", **common,
             "address": row, "aux": row + 2048, "operations": 2048, "bytes": 8192, "transfer_bytes": 4},
            {"name": f"{n}_row_hit_store", "family": "row_hit_store", **common,
             "address": store, "aux": store + 64, "operations": 1024, "bytes": 8192, "transfer_bytes": 4},
            {"name": f"{n}_row_conflict_store", "family": "row_conflict_store", **common,
             "address": store, "aux": store + 2048, "operations": 1024, "bytes": 8192, "transfer_bytes": 4},
            {"name": f"{n}_bank_cross", "family": "bank_cross", **common,
             "address": bank_a, "aux": bank_b, "operations": 2048, "bytes": 8192, "transfer_bytes": 4},
            {"name": f"{n}_selector_cross", "family": "selector_cross", **common,
             "address": sel_a, "aux": sel_b, "operations": 2048, "bytes": 8192, "transfer_bytes": 4},
            {"name": f"{n}_cached_fill_seq", "family": "cached_fill_seq", **common,
             "address": _addr(d, "cache"), "aux": 16, "operations": CPU_BYTES // 16,
             "bytes": CPU_BYTES, "transfer_bytes": 16},
            {"name": f"{n}_cached_stride256", "family": "cached_stride256", **common,
             "address": _addr(d, "cache"), "aux": 256, "operations": 256,
             "bytes": 256 * 256, "transfer_bytes": 16},
            {"name": f"{n}_cached_stride2048", "family": "cached_stride2048", **common,
             "address": _addr(d, "cache"), "aux": 2048, "operations": 64,
             "bytes": 64 * 2048, "transfer_bytes": 16},
            {"name": f"{n}_uncached_seq_read", "family": "uncached_seq_read", **common,
             "address": _addr(d, "unc"), "aux": 0, "operations": CPU_BYTES // 4,
             "bytes": CPU_BYTES, "transfer_bytes": 4},
            {"name": f"{n}_uncached_seq_write", "family": "uncached_seq_write", **common,
             "address": _addr(d, "cpu_write"), "aux": 0, "operations": CPU_BYTES // 4,
             "bytes": CPU_BYTES, "transfer_bytes": 4},
            {"name": f"{n}_uncached_stride256", "family": "uncached_stride256", **common,
             "address": _addr(d, "unc"), "aux": 256, "operations": 256,
             "bytes": 256 * 256, "transfer_bytes": 4},
            {"name": f"{n}_pi_4k", "family": "pi_4k", **common,
             "address": _addr(d, "pi"), "aux": 0, "operations": 1, "bytes": PI_4K, "transfer_bytes": PI_4K},
            {"name": f"{n}_pi_64k", "family": "pi_64k", **common,
             "address": _addr(d, "pi"), "aux": 0, "operations": 1, "bytes": PI_64K, "transfer_bytes": PI_64K},
            {"name": f"{n}_pi_256k", "family": "pi_256k", **common,
             "address": _addr(d, "pi"), "aux": 0, "operations": 1, "bytes": PI_256K, "transfer_bytes": PI_256K},
            {"name": f"{n}_sp_rdram_to_dmem", "family": "sp_rdram_to_dmem", **common,
             "address": _addr(d, "sp"), "aux": 0, "operations": SP_BYTES // SP_XFER_BYTES,
             "bytes": SP_BYTES, "transfer_bytes": SP_XFER_BYTES},
            {"name": f"{n}_sp_dmem_to_rdram", "family": "sp_dmem_to_rdram", **common,
             "address": _addr(d, "sp"), "aux": 0, "operations": SP_BYTES // SP_XFER_BYTES,
             "bytes": SP_BYTES, "transfer_bytes": SP_XFER_BYTES},
            {"name": f"{n}_sp_single_1k", "family": "sp_single_1k", **common,
             "address": _addr(d, "sp"), "aux": 0, "operations": 1,
             "bytes": SP_XFER_BYTES, "transfer_bytes": SP_XFER_BYTES},
            {"name": f"{n}_pi_sp_concurrent", "family": "pi_sp_concurrent", **common,
             "address": _addr(d, "pi"), "aux": _addr(d, "sp"), "operations": SP_BYTES // SP_XFER_BYTES,
             "bytes": PI_64K + SP_BYTES, "transfer_bytes": SP_XFER_BYTES},
            {"name": f"{n}_staging_trace", "family": "staging_trace", **common,
             "address": staging, "aux": staging + STAGING_BYTES, "operations": GATHER_WORDS,
             "bytes": 2 * STAGING_BYTES, "transfer_bytes": SP_XFER_BYTES},
            {"name": f"{n}_staging_overlap", "family": "staging_overlap", **common,
             "address": staging, "aux": staging + STAGING_BYTES, "operations": SP_BYTES // SP_XFER_BYTES,
             "bytes": STAGING_BYTES + SP_BYTES, "transfer_bytes": SP_XFER_BYTES},
        ])

    state = SEED
    for i in range(len(cases) - 1, 0, -1):
        state = _xorshift32(state)
        j = state % (i + 1)
        cases[i], cases[j] = cases[j], cases[i]
    if len({c["name"] for c in cases}) != len(cases):
        raise ValueError("case names are not unique")
    return cases


def build_patterns() -> list[dict]:
    return [{"name": name, "domain": d["index"], "selector": d["selector"],
             "address": _addr(d, "pat"), "bytes": PATTERN_BYTES}
            for d in DOMAINS for name in PATTERN_NAMES]


def build_retention() -> list[dict]:
    return [{"dwell_s": dwell, "domain": d["index"], "selector": d["selector"],
             "address": _addr(d, "ret"), "bytes": RETENTION_BYTES}
            for dwell in RETENTION_DWELLS for d in DOMAINS]


def emit_header(cases: list[dict]) -> str:
    enum_values = ", ".join(FAMILIES.values())
    out = [
        "/* Generated by gen_cases.py; do not edit. */",
        f"#define SUITE_CASE_SEED 0x{SEED:08X}u",
        f"#define SUITE_CASE_REPS {REPS}u",
        f"#define SUITE_CASE_COUNT {len(cases)}u",
        f"#define SUITE_PATTERN_COUNT {len(PATTERN_NAMES) * len(DOMAINS)}u",
        f"#define SUITE_RETENTION_COUNT {len(RETENTION_DWELLS) * len(DOMAINS)}u",
        "enum { " + enum_values + " };",
        "typedef struct { const char *name; uint8_t family, domain, selector, pad; uint32_t address, aux, operations, bytes, transfer_bytes; } suite_case_t;",
        "static const suite_case_t g_cases[SUITE_CASE_COUNT] = {",
    ]
    for c in cases:
        out.append(
            f'    {{ "{c["name"]}", {FAMILIES[c["family"]]}, {c["domain"]}, {c["selector"]}, 0, '
            f'0x{c["address"]:08X}u, 0x{c["aux"]:08X}u, {c["operations"]}u, {c["bytes"]}u, '
            f'{c["transfer_bytes"]}u }},'
        )
    out.append("};")
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", type=Path, default=Path(__file__).resolve().parent)
    args = ap.parse_args()
    cases = build_cases()
    patterns = build_patterns()
    retention = build_retention()
    args.outdir.mkdir(parents=True, exist_ok=True)
    (args.outdir / "cases_gen.h").write_text(emit_header(cases), encoding="utf-8")
    manifest = {
        "schema": "t64_rdram_console_suite_cases_v1",
        "seed": SEED,
        "reps": REPS,
        "domain_bytes": DOMAIN_BYTES,
        "island_bytes": DOMAIN_BYTES,
        "offsets": OFF,
        "domains": DOMAINS,
        "selector_partner": {str(k): v for k, v in SEL_PARTNER.items()},
        "families": FAMILIES,
        "family_codes": {name: index for index, name in enumerate(FAMILIES)},
        "recovery_policy": "domain 0 (chip 0) holds code, data, heap and stack; never timed or written by cases",
        "pi_asset_bytes": 512 * 1024,
        "cases": cases,
        "patterns": patterns,
        "retention": retention,
    }
    (args.outdir / "case_list.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{len(cases)} cases; {len(patterns)} patterns; {len(retention)} retention rows; "
          f"seed=0x{SEED:08x}; reps={REPS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
