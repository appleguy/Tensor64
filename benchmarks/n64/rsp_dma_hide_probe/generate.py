#!/usr/bin/env python3
"""Generate RSP-only GEMV ucodes that add production-style SP DMA to the timed tile.

The compute body is the promoted Batch loop extracted verbatim (via the
rsp_stopwatch_probe generator). Only the per-tile DMA blocks differ, so
(variant minus nodma) is the DMA cost in the same harness:
  nodma  control: same counters/registers, no DMA
  pf8    wait-idle + 8-byte async prefetch  (DMA instruction path, ~no transfer)
  pf     wait-idle + 1 KiB async weight prefetch into the other buffer (production)
  pfact  pf + blocking 128 B activation DMA at tile start (production non-cache mode)
  pfout  pf + 128 B async output DMA at tile end (production chunk epilogue, worst case: 1 group per chunk)
  all    pf + activation + output
Hide-lever arms (this probe only):
  pfhide pf + 128 B activation prefetch issued ASYNC into a spare DMEM buffer (0xc00), queued behind the
         1 KiB weight prefetch: the wait is hidden, the issue path is still paid; no pointer swap is modeled
  pfout8 pf + the 128 B output DMA once per 8 tiles (s6 down-counter; counter cost is part of the arm)
  prod   pf + async activation prefetch + output once per 8 tiles (production-faithful composite)
"""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("sw_generate", HERE.parent / "rsp_stopwatch_probe" / "generate.py")
sw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sw)

OLD_TAIL = "    addiu s0, -1\n    bnez s0, .Louter\n    nop\n    break\n    nop\n"
NAMES = ["nodma", "pf8", "pf", "pfact", "pfout", "all", "pfhide", "pfout8", "prod"]
ACT = """    move s0, s3
    li s4, 0x000
    li t0, 127
    move t1, zero
    jal DMAIn
    nop
"""
ACT_ASYNC = """    move s0, s3
    li s4, 0xc00
    li t0, 127
    move t1, zero
    jal DMAInAsync
    nop
"""
PREFETCH = """.Ldma_wait:
    mfc0 t2, COP0_SP_STATUS
    andi t2, t2, (SP_STATUS_DMA_BUSY | SP_STATUS_DMA_FULL)
    bnez t2, .Ldma_wait
    nop
    move s0, s2
    li s4, 0x800
    li t0, {len_m1}
    move t1, zero
    jal DMAInAsync
    nop
"""
OUT = """    move s0, s5
    li s4, 0x0c0
    li t0, 127
    move t1, zero
    jal DMAOutAsync
    nop
"""
OUT8 = """    addiu s6, -1
    bnez s6, .Lskip_out
    nop
    move s0, s5
    li s4, 0x0c0
    li t0, 127
    move t1, zero
    jal DMAOutAsync
    nop
    li s6, 8
.Lskip_out:
"""
START = """    lw s1, 0x180(zero)
    lw s2, 0x184(zero)
    lw s3, 0x188(zero)
    lw s5, 0x18c(zero)
.Louter:
"""


def build(name, macro, body):
    pre = ""
    post = ""
    dma = name != "nodma"
    if name in ("pfact", "all"):
        pre += ACT
    if dma:
        pre += PREFETCH.format(len_m1=7 if name == "pf8" else 1023)
    if name in ("pfhide", "prod"):
        pre += ACT_ASYNC
    if name in ("pfout", "all"):
        post = OUT
    if name in ("pfout8", "prod"):
        post = OUT8
    header = sw.HEADER.format(macro=macro)
    assert "    lw s0, 0x180(zero)\n.Louter:\n" in header
    start = START.replace(".Louter:\n", "    li s6, 8\n.Louter:\n") if name in ("pfout8", "prod") else START
    header = header.replace("    lw s0, 0x180(zero)\n.Louter:\n", start + pre)
    footer = sw.FOOTER
    assert OLD_TAIL in footer
    tail = "    addiu s1, -1\n    bnez s1, .Louter\n    nop\n"
    if dma:
        tail += "    jal DMAWaitIdle\n    nop\n"
    tail += "    break\n    nop\n#include <rsp_dma.inc>\n"
    footer = footer.replace(OLD_TAIL, post + tail)
    return header + body + footer


def main():
    macro, bodies = sw.variants()
    body = bodies["baseline_batch"]
    for name in NAMES:
        dest = HERE / f"rsp_dma_{name}.S"
        dest.write_text(build(name, macro, body))
        print(f"{name}: {dest.name}")


if __name__ == "__main__":
    main()
