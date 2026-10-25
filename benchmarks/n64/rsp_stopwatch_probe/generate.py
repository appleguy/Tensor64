#!/usr/bin/env python3
"""Generate independent, linked RSP-only GEMV stopwatch ucodes from promoted Batch.

No edits to production microcode. The source body and unpack macro are extracted
verbatim, and only the ranker's two exact rearrangements are allowed.
"""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "benchmarks/n64/kernels/rsp_scaled_i4.S"

def variants():
    src = SOURCE.read_text()
    macro = src.split(".macro unpack_preloaded", 1)[1].split(".endm", 1)[0]
    body = src.split(".Lbatch_inner_block:", 1)[1].split("\n move t0, s3", 1)[0]
    assert body.count("unpack_preloaded") == 4
    hoist = body.replace(" addiu t8, 256\n", "")
    hoist = hoist.replace(" lqv $v15, 0, 0x130, t8\n",
                          " lqv $v15, 0, 0x130, t8\n addiu t8, 256\n")
    interleave = body.replace(" addiu t4, 2\n", "").replace(" lhu t7, 0(t4)              # last iteration reads an unused in-DMEM word\n", "")
    interleave = interleave.replace(" srl t7, t7, 9\n",
                                    " srl t7, t7, 9\n addiu t4, 2\n")
    interleave = interleave.replace(" vmadh $v28, $v30, $v02.e0\n",
                                    " vmadh $v28, $v30, $v02.e0\n lhu t7, 0(t4)\n")
    return macro, {"baseline_batch": body,
                   "early_scale_load_interleave": interleave,
                   "hoist_weight_pointer": hoist}

OUT = Path(__file__).resolve().parent
HEADER = """#include <rsp.inc>
.set noreorder
.set at
.text
.globl _start
.macro unpack_preloaded
{macro}
.endm
_start:
    # No RSP DMA or CPU interaction during the stopwatch window.
    # CPU prepopulates DMEM with ACT, scales, zero-point sum, weights, OUT.
    lw s0, 0x180(zero)
.Louter:
    li t8, 0x400
    li t5, 0x0c0
    li t9, 0x0c0
    li t4, 0x080
    li t6, 4
    lw t2, 0x090(zero)
    sll t2, t2, 3
    sra t3, t2, 16
    lhu t7, 0(t4)
    vxor $v00, $v00, $v00
    li t0, 0x0c0
    sqv $v00, 0, 0x00, t0
    sqv $v00, 0, 0x10, t0
    sqv $v00, 0, 0x20, t0
    sqv $v00, 0, 0x30, t0
    sqv $v00, 0, 0x40, t0
    sqv $v00, 0, 0x50, t0
    sqv $v00, 0, 0x60, t0
    sqv $v00, 0, 0x70, t0
    li t0, 0x300
    lqv $v24, 0, 0x00, t0
    lqv $v25, 0, 0x10, t0
    lqv $v26, 0, 0x20, t0
    lqv $v27, 0, 0x30, t0
    li t0, 0
    lqv $v16, 0, 0x00, t0
    lqv $v17, 0, 0x10, t0
    lqv $v18, 0, 0x20, t0
    lqv $v19, 0, 0x30, t0
    lqv $v20, 0, 0x40, t0
    lqv $v21, 0, 0x50, t0
    lqv $v22, 0, 0x60, t0
    lqv $v23, 0, 0x70, t0
    lqv $v03, 0, 0x00, t8
    lqv $v07, 0, 0x10, t8
    lqv $v11, 0, 0x20, t8
    lqv $v15, 0, 0x30, t8
    .align 3
.Lbatch_inner_block:
"""
FOOTER = """
    addiu s0, -1
    bnez s0, .Louter
    nop
    break
    nop

.data
.align 3
.word 0, 0
"""


def main():
    macro, bodies = variants()
    chosen = {
        "baseline": bodies["baseline_batch"],
        "early": bodies["early_scale_load_interleave"],
        "hoist": bodies["hoist_weight_pointer"],
    }
    # Exact multiset of uncommented instructions, independent of schedule order.
    def instructions(s):
        return sorted(x.split("#", 1)[0].strip() for x in s.splitlines()
                      if x.strip() and not x.strip().startswith("#"))
    baseline = instructions(chosen["baseline"])
    for key, body in chosen.items():
        assert instructions(body) == baseline, key
        assert body.count("unpack_preloaded") == 4
        generated = HEADER.format(macro=macro) + body + FOOTER
        dest = OUT / ("rsp_stopwatch_" + key + ".S")
        dest.write_text(generated)
        print(f"{key}: {dest.name}, {len(generated)} source bytes")
    # Empty 4-iteration control: same outer setup/reset/DMEM accesses but
    # removes the 218-word GEMV inner body; use slope, not raw CPU Count ticks.
    empty = " addiu t6, -1\n bnez t6, .Lbatch_inner_block\n nop\n"
    dest = OUT / "rsp_stopwatch_empty.S"
    dest.write_text(HEADER.format(macro=macro) + empty + FOOTER)
    print(f"empty: {dest.name}, 3 source instructions")


if __name__ == "__main__":
    main()
