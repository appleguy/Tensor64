#!/usr/bin/env python3
"""Frozen SIM predictions for the x5 v6 MoE streaming ROMs (4ea98c2 + 4b5f772; g3l2, shared FFN 672 + top-1 of 8 or 14 x F672).

EVIDENCE CLASS: SIM. Base = x5v6 phase model v3 at F1344 (MEASURED-PHYS constants, held out on the console for the dense G x R
shapes: C4 g3l2 p5_steady 560.232 / p5_sd8_hold_steady 578.981 ms, x5v6_physical_results_v1.md:30). The MoE ROM keeps the dense
FFN's MACs and PI bytes (672 + 672 = 1344) and changes three things, each added here as an explicit term:
  * H-TAIL (dominant, SIM gap): the 672-wide down matrices (shared and expert) store a compact 32-column last tile; rsp_gemv runs
    the 10 full tiles on the RSP and the 32-column tail on the CPU with per-element e_code() (x5v6_main.c rsp_gemv). 2 x 512 x 32
    = 32,768 MACs per pass at the MEASURED-PHYS scalar CPU rate 4.3 MMAC/s (resource_codesign_sweep_v1.CPU_MMAC_S), band 2.5-6.
  * H-CALLS: 3 extra RSP GEMV dispatches per pass (6 FFN GEMVs instead of 3) + one 512-wide requantize: ANALYTIC 0.5 ms/pass,
    band 0.2-1.0.
  * H-DMA2: the expert is a second PI DMA into the same slot, issued from the PI ISR: + isr_issue + issue_lat (MEASURED-PHYS
    calibration constants) per load; bytes 8,272,896 vs dense 8,272,128 per token (builder receipts) scale dma_ms.
No router GEMV runs in this ROM (synthetic 32-element hash), so the sweep's H-ROUTER term is not charged.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x5v6_phase_model_v3 as pm  # noqa: E402

TAIL_MACS_PER_PASS = 2 * 512 * 32
CPU_MMAC_S = {"point": 4.3, "lo": 2.5, "hi": 6.0}
CALLS_MS = {"point": 0.5, "lo": 0.2, "hi": 1.0}
BYTES_RATIO = 8_272_896 / 8_272_128


def run(policy: str, tail_rate: float | None, calls_ms: float, dma2: bool) -> float:
    cal = copy.deepcopy(pm.CALIB)
    K = cal["f1344"]
    add = (TAIL_MACS_PER_PASS / (tail_rate * 1e3) if tail_rate else 0.0) + calls_ms
    K["cpu_pass"] = [x + add for x in K["cpu_pass"]]
    if dma2:
        K["dma_ms"] = K["dma_ms"] * BYTES_RATIO + K["isr_issue"] + K["issue_lat"]
    res = pm.simulate("f1344", policy, "steady", {"steady_gap_ms": pm.STEADY_GAP_MS}, cal, 3, 2)
    return res["wall_period_ms"]


def main() -> int:
    out = {"label": "SIM (x5v6 phase model v3 + H-TAIL/H-CALLS/H-DMA2, see docstring)", "cases": {}}
    for case, pol in (("p5_steady", "p5"), ("p5_sd8_hold_steady", "p5_sd8_hold")):
        dense = run(pol, None, 0.0, False)
        point = run(pol, CPU_MMAC_S["point"], CALLS_MS["point"], True)
        fast = run(pol, CPU_MMAC_S["hi"], CALLS_MS["lo"], True)
        slow = run(pol, CPU_MMAC_S["lo"], CALLS_MS["hi"], True)
        no_tail = run(pol, None, CALLS_MS["point"], True)
        out["cases"][case] = {"dense_sim_ms": round(dense, 2), "moe_rom_sim_ms": round(point, 2),
                              "moe_rom_band_ms": [round(fast, 2), round(slow, 2)],
                              "moe_if_tail_on_rsp_sim_ms": round(no_tail, 2),
                              "tail_ms_per_pass_point": round(TAIL_MACS_PER_PASS / (CPU_MMAC_S["point"] * 1e3), 3)}
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
