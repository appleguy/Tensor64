"""Tick what-if for the production-path per-pack weight check (x5v6 g5l2, fast PI DOM1 5,4,15,0, SD hold).

Registered BEFORE any ROM or builder edit (docs/research_notes/2026-10-24_fast_pi_per_pack_check_integration_design_v1.md).
Inputs are the permitted held-out-safe captures (calibration.py) scaled to the fast PI rate exactly as freeze_pifast_v2 does.
Added work, each labelled by source:
  * RSP lane-sum signature: +64.06 clk/tile on every streamed GEMV tile (PHYS, 2026-10-24_rsp_lane_sum_kernel_physical_v1.md).
  * Signature DMA out, 48 B per command: 250 clk (HEUR, band 100..400).
  * CPU Fletcher-64 over scales + norms + step embeds per pack (18,816 B at the PHYS 29.54 ns/B of the weight-check probe)
    plus a hit-invalidate of the 10,624 B of scale ranges (PHYS fence_invalidate 94 ns per 16 B line).
  * CPU signature read-back + compare per command (HEUR 1.5 us).
SIM-TICK has no CPU/RSP concurrency, so every added CPU or RSP tick lands on the critical path; this is an upper-bound style
serial sum that the dependency structure confirms (PI idle > 0, fence block 0).
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from .calibration import calibrate
from .freeze_pifast_v2 import run, source_rate_evidence
from .freeze_shape import BROOT, BSESSIONS

RCP_HZ = 62_500_000
TICKS_HZ = 46_875_000
TICKS_PER_RCP_CLK = TICKS_HZ / RCP_HZ            # 0.75
TICKS_PER_MS = TICKS_HZ / 1000

TILE_CLASSES = (32, 128, 336)                    # 32x64 tiles: 128x512, 512x512, 1344x512 / 512x1344 (SOURCE e2e_core.c:22-23)
TICKS_PER_TILE_NOMINAL = 740                     # PHYS per-command RSP time from the calibration (964..1014 clk/tile)
TILE_TOLERANCE = 60

SIG_CLK_PER_TILE = 64.06                         # PHYS
SIG_DMA_CLK = 250                                # HEUR (100..400)
CPU_FLETCHER_NS_PER_BYTE = 40.73e6 / 1_378_688   # PHYS probe: 40.73 ms for one 1,378,688 B pack
CPU_CHECK_BYTES = 18_816                         # 10,624 B scales + 8,192 B norms/step embeds (SOURCE)
SCALE_BYTES = 10_624
INVALIDATE_NS_PER_LINE = 2266 / TICKS_PER_MS * 1e6 / 512   # PHYS fence_invalidate: 2266 ticks for 8,192 B = 512 lines
SIG_READBACK_US = 1.5                            # HEUR: 3 line fills + compare
CPU_PACK_TICKS = round((CPU_CHECK_BYTES * CPU_FLETCHER_NS_PER_BYTE + SCALE_BYTES / 16 * INVALIDATE_NS_PER_LINE) / 1e6 * TICKS_PER_MS)
CPU_CMD_TICKS = round(SIG_READBACK_US / 1e3 * TICKS_PER_MS)

OUT = Path(__file__).parent / "results/weight_check_integration_price_v1.json"


def classify(rsp_ticks: int) -> int | None:
    """Tile count of a GEMV command from its PHYS RSP time; None for the resident head (not streamed)."""
    for tiles in TILE_CLASSES:
        if abs(rsp_ticks / tiles - TICKS_PER_TILE_NOMINAL) < TILE_TOLERANCE:
            return tiles
    return None


def variant(c, sig_clk=SIG_CLK_PER_TILE, dma_clk=SIG_DMA_CLK, cpu_pack_ticks=CPU_PACK_TICKS, cpu_cmd_ticks=CPU_CMD_TICKS):
    rsp = dict(c.rsp_ticks)
    prog = list(c.program)
    streamed = tiles_total = 0
    for i, ins in enumerate(c.program):
        if ins.kind == "RSP_SUBMIT" and ins.detail.startswith("gemv"):
            tiles = classify(c.rsp_ticks[ins.arg])
            if tiles is None:
                continue
            streamed += 1
            tiles_total += tiles
            rsp[ins.arg] = c.rsp_ticks[ins.arg] + round((tiles * sig_clk + dma_clk) * TICKS_PER_RCP_CLK)
            if cpu_cmd_ticks:
                for j in range(i + 1, len(prog)):
                    if prog[j].kind == "CACHE_END" and prog[j].detail == "invalidate":
                        prog[j] = replace(prog[j], delay=prog[j].delay + cpu_cmd_ticks)
                        break
        elif ins.kind == "CACHE_END" and ins.arg == 4 and cpu_pack_ticks:
            prog[i] = replace(prog[i], delay=prog[i].delay + cpu_pack_ticks)
    return replace(c, rsp_ticks=rsp, program=prog), streamed, tiles_total


def main() -> dict:
    c = calibrate("p5_sd8_hold_steady", capture_root=BROOT, sessions=BSESSIONS)
    speed = source_rate_evidence()["empirical_fast_to_ctrl"]
    tokens = sum(1 for i in c.program if i.kind == "TOKEN_BEG")
    base = run(c, "hold", speed)
    arms = {
        "rsp_body_only": dict(dma_clk=0, cpu_pack_ticks=0, cpu_cmd_ticks=0),
        "rsp_body_plus_dma": dict(cpu_pack_ticks=0, cpu_cmd_ticks=0),
        "cpu_check_only": dict(sig_clk=0, dma_clk=0),
        "all": {},
        "all_dma_100": dict(dma_clk=100),
        "all_dma_400": dict(dma_clk=400),
        "all_cpu_plus_30pct": dict(cpu_pack_ticks=round(CPU_PACK_TICKS * 1.3)),
    }
    result = {"baseline_fast_hold_ms_per_token": base["wall_ms_per_token"], "speed_ratio": speed,
              "PI_busy_ms_per_token": base["PI_busy_ms_per_token"], "tokens_in_program": tokens, "arms": {},
              "inputs": {"CPU_PACK_TICKS": CPU_PACK_TICKS, "CPU_CMD_TICKS": CPU_CMD_TICKS, "SIG_CLK_PER_TILE": SIG_CLK_PER_TILE,
                         "SIG_DMA_CLK": SIG_DMA_CLK}}
    for name, kw in arms.items():
        v, streamed, tiles = variant(c, **kw)
        r = run(v, "hold", speed)
        result["arms"][name] = {"delta_ms_per_token": r["wall_ms_per_token"] - base["wall_ms_per_token"],
                                "fence_block_ms_per_token": r["fence_block_ms_per_token"],
                                "PI_idle_ms_per_token": r["PI_idle_ms_per_token"],
                                "streamed_gemv_per_token": streamed / tokens, "tiles_per_token": tiles / tokens}
    return result


if __name__ == "__main__":
    out = main()
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out, indent=1, sort_keys=True))
