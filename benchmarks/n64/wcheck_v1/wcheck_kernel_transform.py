#!/usr/bin/env python3
"""Per-pack weight check kernel: production SOL5 ScaledGemv_Batch + lane-sum signature + 48 B signature DMA out.

Production text is never edited.  transform(sol5_text) = rsp_lane_sum_probe/generate.py:overlay_variant (merged constants,
`vaddc` lane sums into v25/v26/v27, accumulators zeroed at command start, three `sqv` to GV_SIG, GV_STATE 0xD10 -> 0xD40)
plus, new here, the 8th command word (CMD_ADDR(28), unused by production) carrying the RDRAM pointer of a 48 B buffer:
saved at entry to GV_PARAM+36, DMA'd out from GV_SIG after the last output chunk, before the existing final DMAWaitIdle.
Design: docs/research_notes/2026-10-24_fast_pi_per_pack_check_integration_design_v1.md.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SOL5 = ROOT / "benchmarks/n64/sol5_pipeline_v1/rsp_gemv_pipeline_cached_wait.S"
PROBE = ROOT / "benchmarks/n64/rsp_lane_sum_probe"
ENTRY_OLD = " sw s6, 28(t4)\n"
ENTRY_NEW = " sw s6, 28(t4)\n lw t3, CMD_ADDR(28, 32)\n sw t3, 36(t4)\n"
TAIL_OLD = " sqv $v27, 0, 0x20, t0\n jal DMAWaitIdle\n nop\n move ra, s7\n jr ra\n nop\n"
TAIL_NEW = (" sqv $v27, 0, 0x20, t0\n li t4, GV_PARAM\n lw s0, 36(t4)\n li s4, GV_SIG\n li t0, 47\n move t1, zero\n"
            " jal DMAOutAsync\n nop\n jal DMAWaitIdle\n nop\n move ra, s7\n jr ra\n nop\n")


def _probe_generate():
    sys.path.insert(0, str(PROBE))
    spec = importlib.util.spec_from_file_location("lsum_generate", PROBE / "generate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def transform(text: str) -> str:
    out = _probe_generate().overlay_variant(text)
    assert out.count(ENTRY_OLD) == 1, "entry anchor"
    out = out.replace(ENTRY_OLD, ENTRY_NEW, 1)
    assert out.count(TAIL_OLD) == 1, "tail anchor"
    return out.replace(TAIL_OLD, TAIL_NEW, 1)


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else SOL5
    sys.stdout.write(transform(src.read_text()))
