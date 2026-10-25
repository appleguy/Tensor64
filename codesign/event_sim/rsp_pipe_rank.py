"""Reproducible, unvalidated RSP GEMV inner-loop schedule what-ifs.

Source macros are expanded explicitly; candidates are research schedules, NOT
tested/assembled patches and may change numerics. No ROM/SC64 access.
"""
from __future__ import annotations
import json
from pathlib import Path
from .rsp_pipe import parse_listing, simulate

SOURCE = Path(__file__).resolve().parents[2] / "benchmarks/n64/kernels/rsp_scaled_i4.S"

def variants():
    src = SOURCE.read_text()
    macro = src.split(".macro unpack_preloaded", 1)[1].split(".endm", 1)[0]
    body = src.split(".Lbatch_inner_block:", 1)[1].split("\n move t0, s3", 1)[0]
    # Each current-code candidate is derived from exactly this same source slice.
    assert body.count("unpack_preloaded") == 4
    assert body.count("lqv $v15, 0, 0x130, t8") == 1
    assert body.count(" addiu t8, 256") == 1
    assert body.count(" addiu t4, 2") == 1
    assert body.count(" lhu t7, 0(t4)") == 1
    assert body.count(" vmadh $v28, $v30, $v02.e0") == 1
    hoist = body.replace(" addiu t8, 256\n", "")
    hoist = hoist.replace(" lqv $v15, 0, 0x130, t8\n",
                          " lqv $v15, 0, 0x130, t8\n addiu t8, 256\n")
    # t4 may advance as soon as current pointer value is no longer read.
    # t7 must not be reloaded until its old value was consumed by SRL.
    interleave = body.replace(" addiu t4, 2\n", "").replace(" lhu t7, 0(t4)              # last iteration reads an unused in-DMEM word\n", "")
    interleave = interleave.replace(" srl t7, t7, 9\n",
                                    " srl t7, t7, 9\n addiu t4, 2\n")
    interleave = interleave.replace(" vmadh $v28, $v30, $v02.e0\n",
                                    " vmadh $v28, $v30, $v02.e0\n lhu t7, 0(t4)\n")
    # The source line has a trailing comment. A partial-pattern remove would
    # insert a second LHU, changing the experiment rather than just its order.
    assert interleave.count(" lhu t7, 0(t4)") == 1
    assert interleave.count(" addiu t4, 2") == 1
    # Adapt the 20261024-030614-4879 wrap candidate *concept* to the
    # current Batch epilogue. This is not source-equivalent to that old patch.
    first = " vaddc $v12, $v12, $v04\n"
    last = " sqv $v14, 0, -0x10, t9    # safe on both branch outcomes\n"
    epilogue = body[body.index(first):body.index(last) + len(last)]
    wrap = body.replace(epilogue, """ vxor $v00, $v00, $v00
 vaddc $v12, $v12, $v04
 addiu t5, 32
 vadd $v02, $v00, $v00
 addiu t9, 32
 vaddc $v14, $v14, $v05
 lhu t7, 0(t4)
 nop
 nop
 vaddc $v14, $v14, $v02
 sqv $v12, 0, -0x20, t9
 nop
 bnez t6, .Lbatch_inner_block
 sqv $v14, 0, -0x10, t9
""")
    return macro, {
        "baseline_batch": body,
        "wrap_review_adapted_NOT_BYTE_CHECKED": wrap,
        "hoist_weight_pointer": hoist,
        "early_scale_load_interleave": interleave,
    }

def rank(*, repeat=4):
    macro, bodies = variants()
    results = []
    for name, source in bodies.items():
        listing = parse_listing(source, macros={"unpack_preloaded": macro})
        result = simulate(listing, repeat=repeat)
        results.append({"variant": name, "cycles_per_tile": result.cycles,
                        "tile_definition": "4 inner iterations, 2048 MAC, body only",
                        "cycles_per_512MAC_inner": round(result.cycles / repeat, 3),
                        "cycles_total": result.cycles,
                        "dual_issue_pct": round(result.dual_pct, 2),
                        "stall_breakdown_total": result.stalls,
                        "instructions_per_tile": len(listing),
                        "evidence": result.evidence,
                        "correctness": "UNTESTED; simulation only"})
    return results

if __name__ == "__main__":
    print(json.dumps(rank(), indent=2))
