"""RSP dual-issue/pipeline/hazard score of the live Pebble wide GEMV and scan
kernels (default OFF; SIM-PIPE-UNVALIDATED).

Uses codesign/event_sim/rsp_pipe.py (in-order SU/VU issue model) to score the
straight-line inner schedules of:
  - benchmarks/n64/pebble25_rsp_v3/pb3_wide_kernel.inc  (.Lblk6wide inner block)
  - benchmarks/n64/rsplib/kernels/mamba_scan_v4.inc     (.Lv4_upd pass 1, .Lv4_dot)
and ranks reorder/pairing candidates by cycles saved.  It never runs a console,
emulator or RSP.  Ares per-PC validation (rsp_pipe_ares_compare.py) needs an ELF
+ profile TSV that is not in the repo, so every number stays SIM-PIPE-UNVALIDATED.

Issue-slot utilisation is dual_issue_pct; stall causes are the rsp_pipe
stall_breakdown (vu_raw, su_load_raw, load_store_2, taken_branch, acc_raw,
flags_raw).  Candidates are research schedules, NOT assembled patches; they may
change numerics and must be byte-checked before a ROM.
"""
from __future__ import annotations

from typing import Any
from .rsp_pipe import parse_listing, simulate

WIDE_INC = "benchmarks/n64/pebble25_rsp_v3/pb3_wide_kernel.inc"
SCAN_INC = "benchmarks/n64/rsplib/kernels/mamba_scan_v4.inc"


def _expand_wide_inner() -> list[str]:
    """Expand .Lblk6wide load + 6x pb3_wide_bytes into a flat straight-line block.

    pb3_wide_bytes base,cl,ch -> 8x pb3_wide_slot with the 4-lane rotation; the
    .if pos<352 / pos<360 guards are resolved here (parse_listing rejects .if).
    """
    src = open(WIDE_INC).read()
    body = src.split(".Lblk6wide:", 1)[1].split("addiu t0, a2, -2", 1)[0]
    out: list[str] = []
    rot = [("$v00", "$v01", "$v06", "$v07"), ("$v02", "$v03", "$v00", "$v01"),
           ("$v04", "$v05", "$v02", "$v03"), ("$v06", "$v07", "$v04", "$v05")]
    for line in body.splitlines():
        s = line.split("#", 1)[0].strip()
        if not s:
            continue
        if s.startswith("pb3_wide_bytes"):
            parts = [x.strip() for x in s.split(None, 1)[1].split(",")]
            base, cl, ch = int(parts[0]), parts[1], parts[2]
            for k in range(8):
                pos, e = base + 8 * k, k % 4
                code, hi, pcode, phi = rot[k % 4]
                out.append(f"vmadn $v08, {code}, {cl}, VE_{e}")
                out.append(f"vmadn $v08, {hi}, {ch}, VE_{e}")
                if pos < 352:
                    out.append(f"lpv {code}, 0, {pos + 32}, a0")
                if pos < 360:
                    out.append(f"vand {phi}, {pcode}, $v28, e(0)")
        else:
            out.append(s)
    return [l for l in out if not l.endswith(":")]


def _scan_loop(loop: str, branch: str) -> list[str]:
    src = open(SCAN_INC).read()
    body = src.split(loop, 1)[1].splitlines()[1:]
    out: list[str] = []
    for line in body:
        s = line.split("#", 1)[0].strip()
        if s.startswith(branch):
            break
        if s and not s.endswith(":"):
            out.append(s)
    return out


def _score(lines: list[str], repeat: int = 1) -> dict[str, Any]:
    listing = parse_listing("\n".join(lines))
    r = simulate(listing, repeat=repeat)
    return {"instructions": len(listing), "cycles": r.cycles,
            "dual_issue_pct": round(r.dual_pct, 2),
            "stall_breakdown": dict(r.stalls), "evidence": r.evidence}


def score_baseline() -> dict[str, Any]:
    wide = _score(_expand_wide_inner())
    scan_upd = _score(_scan_loop(".Lv4_upd:", "bnez"))
    scan_dot = _score(_scan_loop(".Lv4_dot:", "bnez"))
    return {"evidence": "SIM-PIPE-UNVALIDATED",
            "wide_gemv_inner_block": wide,
            "scan_pass1_loop_body": scan_upd,
            "scan_dot_inner_loop_body": scan_dot}


def rank_candidates() -> dict[str, Any]:
    """Rank reorder/pairing candidates by cycles saved vs baseline (SIM-PIPE)."""
    base_lines = _expand_wide_inner()
    base = _score(base_lines)
    cands: list[dict[str, Any]] = []

    # 1. Drop the vand refill (2-plane exactness where host proves it): removes
    #    the lagged vand + its refill dependency.
    no_vand = [l for l in base_lines if not l.startswith("vand")]
    cands.append({"name": "drop_vand_refill_2plane_NOT_BYTE_CHECKED",
                  **_score(no_vand),
                  "cycles_saved_vs_base": base["cycles"] - _score(no_vand)["cycles"]})

    # 2. Hoist the a3 output pointer addiu to the block end (pointer advance is
    #    not read in the block): pair the addiu with an SU/VU boundary.
    hoist = [l for l in base_lines if l != "addiu a3, a3, PB3_OUT_REC"]
    hoist.append("addiu a3, a3, PB3_OUT_REC")
    cands.append({"name": "hoist_out_pointer_NOT_BYTE_CHECKED",
                  **_score(hoist),
                  "cycles_saved_vs_base": base["cycles"] - _score(hoist)["cycles"]})

    ranked = sorted(cands, key=lambda c: c["cycles_saved_vs_base"], reverse=True)
    return {"evidence": "SIM-PIPE-UNVALIDATED", "baseline": base,
            "ranked": ranked,
            "note": "cycles_per_inner_block; 3 planes/record + prologue not included; Ares per-PC validation absent"}


def summary() -> dict[str, Any]:
    return {"schema": "rsp_pipe.pebble_live_kernels.v1",
            "baseline": score_baseline(),
            "candidates": rank_candidates()}


def main() -> None:
    import json
    print(json.dumps(summary(), indent=1, default=str))


if __name__ == "__main__":
    main()