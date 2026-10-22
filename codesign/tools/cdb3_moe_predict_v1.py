#!/usr/bin/env python3
"""SIM check of the A2 MoE arm on the N64 (CDB3-MoE and variants), for t64-training's MoE+Engram goal (owner ~23:1x 2026-10-21).

EVIDENCE CLASS: SIM. Base = x5v6 phase model v3 at F1344 (MEASURED-PHYS constants; dense g5l2 = CDB3 held out on the console:
x5v6 hold_steady 952.4 / p5_steady 933.2 ms, `2026-10-21_x5v6_physical_results_v1.md`). Same method as the frozen MoE ROM
predictor `moe_stream_rom_predict_v1.py` (9550d04), whose PI and DMA terms matched the MoE-8/14 ROMs on the console (PI per ring
load 93.37 vs 93.47 ms, f0590cb). An aligned MoE layer keeps the dense FFN's MACs and PI bytes (shared + top_k x expert = 1344)
and changes these terms:
  * H-TAIL: 0. 704 = 11 and 640 = 10 RSP tiles of 64 (the 672-wide tail on the CPU cost +180-188 ms/token, f0590cb). F320 = 5 tiles.
  * H-CALLS: extra RSP GEMV dispatches + one 512-wide requantize per extra FFN block: 0.5 ms/pass per extra block (band 0.2-1.0),
    the frozen 9550d04 value. MEASURED-PHYS MoE-8 up/gate 2.82 ms each vs dense 5.678 / 2 = 2.84 suggests the point is high.
  * H-DMA2: each expert is one more PI DMA into the layer's ring slot: + isr_issue + issue_lat per expert per load; bytes scale by
    the MoE ROM's receipt ratio 8,272,896 / 8,272,128 (+128 B per load per extra block, ANALYTIC for 704/640 widths).
  * H-ROUTER (new; the MoE ROMs used a synthetic hash): one d x E router GEMV per physical layer per token (routing tied across
    the loops of a group, prev_token_early), FP32 on the CPU at the MEASURED-PHYS scalar rate 4.3 MMAC/s (band 2.5-6), spread
    evenly over the 2GR passes. Router weights resident in RDRAM (INT8: 2G x d x E bytes).
Not modelled: expert-choice cache effects (none: experts are DMA'd, never CPU-read), real Engram v2 compute (hidden under PI on
PI-bound shapes: SOL11 CDB3 950.99 vs 952.4 ms stand-in, MEASURED-PHYS).
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x5v6_phase_model_v3 as pm  # noqa: E402

D = 512
CPU_MMAC_S = {"point": 4.3, "lo": 2.5, "hi": 6.0}
CALLS_MS = {"point": 0.5, "lo": 0.2, "hi": 1.0}
BYTES_RATIO_PER_BLOCK = 8_272_896 / 8_272_128 - 1.0
MEASURED = {"g5l2": {"p5_steady": 933.2, "p5_sd8_hold_steady": 952.4},
            "g4l2": {"p5_steady": 746.9, "p5_sd8_hold_steady": 765.2}}
ARMS = [  # (id, groups, shared, experts, expert_width, top_k)
    ("CDB3-MoE A2 (g5l2, s704 + 1 of 10 x F640)", 5, 704, 10, 640, 1),
    ("CDB3-MoE top-2 (g5l2, s704 + 2 of 20 x F320)", 5, 704, 20, 320, 2),
    ("CDB1-MoE (g4l2, s704 + 1 of 12 x F640)", 4, 704, 12, 640, 1),
]


def run(groups: int, policy: str, add_pass_ms: float, extra_dmas: int, extra_bytes_frac: float) -> float:
    cal = copy.deepcopy(pm.CALIB)
    K = cal["f1344"]
    K["cpu_pass"] = [x + add_pass_ms for x in K["cpu_pass"]]
    if extra_dmas:
        K["dma_ms"] = K["dma_ms"] * (1.0 + extra_bytes_frac) + extra_dmas * (K["isr_issue"] + K["issue_lat"])
    res = pm.simulate("f1344", policy, "steady", {"steady_gap_ms": pm.STEADY_GAP_MS}, cal, groups, 2)
    return res["wall_period_ms"]


def arm_terms(groups: int, experts: int, top_k: int, rate: float, calls: float) -> tuple[float, int, float]:
    passes = 2 * groups * 2
    router_ms_token = 2 * groups * D * experts / (rate * 1e3)
    add = calls * top_k + router_ms_token / passes
    return add, top_k, BYTES_RATIO_PER_BLOCK * top_k


def cpu_headroom(groups: int, policy: str, base: float, limit_ms: float = 1.0) -> float:
    """Largest uniform per-pass CPU addition (0.25 ms steps) that moves the wall period by < limit_ms."""
    add = 0.0
    while add < 40.0 and run(groups, policy, add + 0.25, 0, 0.0) - base < limit_ms:
        add += 0.25
    return add


def main() -> int:
    out = {"label": "SIM (x5v6 phase model v3 + H-CALLS/H-DMA2/H-ROUTER; see docstring)", "dense": {}, "arms": {}}
    for g in (5, 4):
        key = f"g{g}l2"
        out["dense"][key] = {}
        for case, pol in (("p5_steady", "p5"), ("p5_sd8_hold_steady", "p5_sd8_hold")):
            base = run(g, pol, 0.0, 0, 0.0)
            out["dense"][key][case] = {"sim_ms": round(base, 2), "measured_phys_ms": MEASURED[key][case],
                                       "resid_pct": round(100 * (base - MEASURED[key][case]) / MEASURED[key][case], 2),
                                       "pi_floor_ms": round(2 * g * pm.CALIB["f1344"]["dma_ms"], 2),
                                       "cpu_headroom_ms_per_pass": cpu_headroom(g, pol, base)}
    for name, g, shared, experts, ew, k in ARMS:
        assert shared % 64 == 0 and ew % 64 == 0 and shared + k * ew == 1344, name
        arm = {"groups": g, "shared": shared, "experts": experts, "expert_width": ew, "top_k": k,
               "router_ms_per_token_point": round(2 * g * D * experts / (CPU_MMAC_S["point"] * 1e3), 2),
               "router_rdram_int8_bytes": 2 * g * D * experts, "cases": {}}
        for case, pol in (("p5_steady", "p5"), ("p5_sd8_hold_steady", "p5_sd8_hold")):
            dense = run(g, pol, 0.0, 0, 0.0)
            pt = run(g, pol, *arm_terms(g, experts, k, CPU_MMAC_S["point"], CALLS_MS["point"]))
            fast = run(g, pol, *arm_terms(g, experts, k, CPU_MMAC_S["hi"], CALLS_MS["lo"]))
            slow = run(g, pol, *arm_terms(g, experts, k, CPU_MMAC_S["lo"], CALLS_MS["hi"]))
            arm["cases"][case] = {"dense_sim_ms": round(dense, 2), "moe_sim_ms": round(pt, 2),
                                  "moe_band_ms": [round(fast, 2), round(slow, 2)],
                                  "delta_vs_dense_ms": round(pt - dense, 2),
                                  "anchored_ms": round(MEASURED[f"g{g}l2"][case] + (pt - dense), 2)}
        out["arms"][name] = arm
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
