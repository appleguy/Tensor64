#!/usr/bin/env python3
"""Count the Pebble-25M tile+plane RSP GEMV row loops against the turn-08 budget.

The kernel is benchmarks/n64/rsp/pebble_tile_gemv.S: one row loop per width
(4/5/6-bit) consuming one 8x64 tile row (64 codes) in the T64TIL01 layout.
This script extracts each loop, runs the in-order SU/VU issue estimator in
codesign/event_sim/rsp_pipe.py, and scales the per-row-group cost by the exact
width histogram of the policy pack.

Evidence class: SIM-PIPE-UNVALIDATED.  The pipe model excludes SP DMA, RSPQ
dispatch, the x-vector permutation prologue, DMEM bank conflicts and any
reciprocal unit.  Unit: RSP clocks.

Usage:
  python3 scripts/predict_pebble_rsp_gemv.py [--pack pack.t64p] [OUT_JSON]
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KERNEL = ROOT / "benchmarks/n64/rsp/pebble_tile_gemv.S"
PIPE = ROOT / "codesign/event_sim/rsp_pipe.py"

ROWS_PER_TILE = 8
CODES_PER_ROW = 64

# Turn-08 budget for the adopted lambda=0.01 policy pack (report
# 2026-12-01_pebble25_5bit_pack_and_perf.md section 3).
BUDGET_TOTAL_CYCLES = 47_579_207
BUDGET_NON_MAC_CYCLES = 44_413_607
BUDGET_INSTR_PER_CODE = 1.754
POLICY_CODES = 25_324_800

# Fallback histogram if no pack is supplied (parsed from the policy pack).
FALLBACK_CODES = {4: 389_120, 5: 10_608_000, 6: 14_327_680}

spec = importlib.util.spec_from_file_location("rsp_pipe", PIPE)
pipe = importlib.util.module_from_spec(spec)
sys.modules["rsp_pipe"] = pipe
spec.loader.exec_module(pipe)


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def loop_listing(text: str, label: str) -> str:
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(label + ":"))
    end = next(i for i in range(start, len(lines)) if f"bne   t9, 8, {label}" in lines[i])
    return "\n".join(lines[start + 1:end + 2])


def width_codes(pack: Path | None) -> dict[int, int]:
    """Exact code count per width from a T64PBL01 table (struct only, no numpy)."""
    if pack is None:
        return dict(FALLBACK_CODES)
    import struct

    raw = Path(pack).read_bytes()
    if raw[:8] != b"T64PBL01":
        raise SystemExit(f"{pack}: not a T64PBL01 pack")
    fields = struct.unpack(">5I", raw[52:72])
    n_entries, table_off = fields[0], fields[1]
    out: dict[int, int] = {}
    for i in range(n_entries):
        off = table_off + i * 84
        entry = struct.unpack(">10I", raw[off + 40:off + 80])
        rows, cols_padded, kind = entry[0], entry[2], entry[3]
        bits = struct.unpack(">I", raw[off + 80:off + 84])[0]
        if kind != 0:
            continue
        out[bits] = out.get(bits, 0) + rows * cols_padded
    return out


def predict(pack: Path | None) -> dict:
    text = KERNEL.read_text()
    codes = width_codes(pack)
    total_codes = sum(codes.values())
    loops = {}
    total_cycles = 0.0
    total_instr = 0
    for bits, label in ((4, ".Lrow4"), (5, ".Lrow5"), (6, ".Lrow6")):
        insts = pipe.parse_listing(loop_listing(text, label))
        result = pipe.simulate(insts, repeat=ROWS_PER_TILE)
        row_groups = codes[bits] / CODES_PER_ROW
        cycles = result.cycles / ROWS_PER_TILE * row_groups
        instr = len(insts) * row_groups
        total_cycles += cycles
        total_instr += instr
        loops[f"{bits}b"] = {
            "instructions_per_row": len(insts),
            "cycles_per_row": round(result.cycles / ROWS_PER_TILE, 4),
            "cycles_per_code": round(result.cycles / ROWS_PER_TILE / CODES_PER_ROW, 4),
            "instructions_per_code": round(len(insts) / CODES_PER_ROW, 4),
            "dual_issue_pct": round(result.dual_pct, 2),
            "stall_cycles_per_row": {k: round(v / ROWS_PER_TILE, 3)
                                     for k, v in result.stalls.items()},
            "codes": codes[bits],
            "row_groups": round(row_groups, 1),
            "scaled_cycles": round(cycles, 0),
        }
    return {
        "label": "SIM-PIPE-UNVALIDATED instruction path only; RSP clocks; DMA/RSPQ/prologue/contention not modelled",
        "kernel": str(KERNEL.relative_to(ROOT)),
        "kernel_sha256": sha(KERNEL),
        "pipe_sha256": sha(PIPE),
        "inputs": {"pack": str(pack) if pack else None,
                   "codes_by_width": {str(k): v for k, v in sorted(codes.items())},
                   "total_codes": total_codes},
        "loops": loops,
        "scaled": {
            "total_instructions": round(total_instr, 0),
            "total_cycles": round(total_cycles, 0),
            "instructions_per_code": round(total_instr / total_codes, 4),
            "cycles_per_code": round(total_cycles / total_codes, 4),
            "budget_total_cycles": BUDGET_TOTAL_CYCLES,
            "budget_non_mac_cycles": BUDGET_NON_MAC_CYCLES,
            "budget_instr_per_code": BUDGET_INSTR_PER_CODE,
            "headroom_vs_total_pct": round(100 * (1 - total_cycles / BUDGET_TOTAL_CYCLES), 2),
            "within_budget": total_cycles <= BUDGET_TOTAL_CYCLES,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", type=Path, default=None,
                    help="policy T64PBL01 pack for the exact width histogram")
    ap.add_argument("out", nargs="?", type=Path, default=None)
    args = ap.parse_args()
    doc = predict(args.pack)
    text = json.dumps(doc, indent=2)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
