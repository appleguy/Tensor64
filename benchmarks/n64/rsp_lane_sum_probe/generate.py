#!/usr/bin/env python3
"""Generate the lane-sum stopwatch ucodes (and the two full-overlay IMEM-size builds) from the promoted production kernel.

Production microcode is never edited.  Harness arms (same body, same outer harness instruction count; see the prediction note):
  baseline  production unpack_preloaded, constants v24..v27 from DMEM 0x300
  merged    constants merged into v24 e1-e3, no signature; v24 from 0x340, v25..v27 reset from zero vectors 0x350..
  sig       merged + one vaddc per vand/vmudl quad (P2); three sqv after the loop store v25..v27 to DMEM 0x200
  empty     harness control with a 3-instruction body (use slopes, not raw ticks)
Overlay builds (IMEM size only; not executed): the verbatim production kernel and the full lane-sum variant of ScaledGemv_Batch.
"""
from pathlib import Path

import lanesum_transform as lt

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
    # CPU prepopulates DMEM with ACT, scales, zero-point sum, weights, OUT, constants.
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
    li t0, {const_base}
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
{store}    break
    nop

.data
.align 3
.word 0, 0
"""
SIG_STORE = """    li t0, 0x200
    sqv $v25, 0, 0x00, t0
    sqv $v26, 0, 0x10, t0
    sqv $v27, 0, 0x20, t0
"""


def body_of(src: str) -> str:
    body = src.split(".Lbatch_inner_block:", 1)[1].split("\n move t0, s3", 1)[0]
    assert body.count("unpack_preloaded") == 4
    return body


def macro_text(src: str) -> str:
    return src.split(".macro unpack_preloaded", 1)[1].split(".endm", 1)[0]


def overlay_variant(src: str) -> str:
    """Full-overlay lane-sum build of ScaledGemv_Batch (IMEM size check; DMA out of the signature is NOT wired here)."""
    out = src
    mac = macro_text(src)
    # Anchor on the macro header: unpack_4words (Run) repeats the same body text, so a bare replace hit Run, not Batch.
    anchor = ".macro unpack_preloaded" + mac
    assert out.count(anchor) == 1, "unpack_preloaded anchor"
    out = out.replace(anchor, ".macro unpack_preloaded\n" + lt.variant_macro(src) + "\n", 1)
    # Batch only: constants block -> merged v24 + zeroed accumulators.  Run keeps its own load of v24..v27 (separate command).
    old = (" li t0, GV_CONSTS\n lqv $v24, 0, 0x00, t0\n lqv $v25, 0, 0x10, t0\n"
           " lqv $v26, 0, 0x20, t0\n lqv $v27, 0, 0x30, t0\n\n move s2, zero\n")
    assert out.count(old) == 1
    new = (" li t0, GV_CONSTS_MERGED\n lqv $v24, 0, 0x00, t0\n vxor $v25, $v25, $v25\n vxor $v26, $v26, $v26\n"
           " vxor $v27, $v27, $v27\n\n move s2, zero\n")
    out = out.replace(old, new)
    old_end = " jal DMAWaitIdle\n nop\n move ra, s7\n jr ra\n nop\n"
    assert out.endswith(old_end) or out.rstrip().endswith(old_end.rstrip())
    idx = out.rindex(old_end)
    store = " li t0, GV_SIG\n sqv $v25, 0, 0x00, t0\n sqv $v26, 0, 0x10, t0\n sqv $v27, 0, 0x20, t0\n"
    out = out[:idx] + store + out[idx:]
    # data: merged constant vector (lanes e0..e3 = 15, 4096, 256, 16) and the signature store inside the saved state
    out = out.replace(" .half 1,-1,16384,64,128,0,0,0\n",
                      " .half 1,-1,16384,64,128,0,0,0\nGV_CONST_MERGED_DATA:\n .half 15,4096,256,16,0,0,0,0\n", 1)
    out = out.replace("#define GV_CONSTS (%lo(GV_CONST_DATA))\n",
                      "#define GV_CONSTS (%lo(GV_CONST_DATA))\n#define GV_CONSTS_MERGED (%lo(GV_CONST_MERGED_DATA))\n"
                      "#define GV_SIG (%lo(GV_STATE)+0xD10)\n", 1)
    out = out.replace("GV_STATE: .ds.b 0xD10", "GV_STATE: .ds.b 0xD40", 1)
    return out


def main():
    src = lt.kernel_text()
    macro = macro_text(src)
    body = body_of(src)
    variants = {
        "baseline": (macro, body, "0x300", ""),
        "merged": ("\n" + lt.merged_macro(src) + "\n", body, "0x340", ""),
        "sig": ("\n" + lt.variant_macro(src) + "\n", body, "0x340", SIG_STORE),
    }
    for key, (mac, bd, base, store) in variants.items():
        text = HEADER.format(macro=mac, const_base=base) + bd + FOOTER.format(store=store)
        dest = OUT / ("rsp_lsum_" + key + ".S")
        dest.write_text(text)
        print(f"{key}: {dest.name}, {len(text)} source bytes")
    empty = " addiu t6, -1\n bnez t6, .Lbatch_inner_block\n nop\n"
    (OUT / "rsp_lsum_empty.S").write_text(HEADER.format(macro=macro, const_base="0x300") + empty + FOOTER.format(store=""))
    print("empty: rsp_lsum_empty.S, 3 source instructions")
    (OUT / "rsp_lsum_prod.S").write_text(src)
    (OUT / "rsp_lsum_prodsig.S").write_text(overlay_variant(src))
    print("prod / prodsig: full-overlay IMEM-size builds")


if __name__ == "__main__":
    main()
