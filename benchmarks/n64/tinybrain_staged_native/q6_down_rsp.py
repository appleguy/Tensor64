"""--down-rsp: the Q6 down kernel that fetches its own activations (q6_down_rsp.S, same results).

It takes the place of the strip program (page 3). The two older users of that page, the generic strip
and the output layer's head, expect the CPU to load the activations, so they refuse to run.
--down-fast (instead of --down-rsp) takes q6s.S: 8,265 cycles a launch instead of 10,063 in the shared-port model,
4,024 bytes of program and a table of 192 bytes in the RSP's data memory, loaded with the page.
--down-guard: the wait for the activations no longer trusts DMA_FULL, which clears before the copy has landed, by a
time that may grow with other memory traffic (sim-20261230/FLOW-S-RACE.md). With --down-fast it waits until
DMA_SPADDR shows 128 bytes of the next copy (n64brew: a read gives the running copy's place). That is free: the
first tile's weights are still on their way when the activations are prepared. With --down-rsp, for the test of the
cause only, it waits on DMA_BUSY.
"""
from pathlib import Path

from mixed_direct_build import edit

KERNELS = Path(__file__).resolve().parent.parent / "tinybrain_packed_kernels"


# The fast loop ends in every case: the first copy ends at 0x120, and after both the register reads 0x8c0.
GUARD = {True: (("0x401a2800, 0x340b0cc0", "0x401a0000, 0x2f5a02c0"),       # k0 = SPADDR < 0x2c0
                ("0xe97a2000", "0xe9da207e"), ("0xe9732001", "0xe9d3207f")),   # t3 gave its place: t6-32
         False: (("0x40192800", "0x40193000"),)}


def words(fast, guard):
    data = (KERNELS / ("q6s_words.inc" if fast else "q6_down_words.inc")).read_text()
    for old, new in GUARD[fast] if guard else ():
        data = edit(data, old, new)
    return data


def apply(unit, data, fast=False, guard=False):
    if unit.name != "packed_kernels.c":
        return data
    data = edit(data, "    [3] = {tb_pk_strip_start,tb_pk_strip_end,0x1000u,1720u,q6_constants,sizeof q6_constants,0xfa0u},",
                "    [3] = {(const uint8_t *)NAME,(const uint8_t *)NAME+sizeof NAME,0x1000u,sizeof NAME,\n           ".replace("NAME", "q6s_code" if fast else "q6u_code")
                + ("q6s_constants,sizeof q6s_constants,0xce0u}," if fast else "q6_constants,sizeof q6_constants,0xfa0u},"))
    page = "enum { CODE_Q4 = 1, CODE_Q6, CODE_STRIP, CODE_Q8 };\n"
    data = edit(data, page, page + words(fast, guard))
    data = edit(data, "    if (!upload_code(sp, CODE_STRIP))\n", "    if (true)                           /* q6_down_rsp.py */\n")
    data = edit(data, "        if (!jip_code_ready(CODE_STRIP)) return false;\n", "        if (true) return false;         /* q6_down_rsp.py */\n")
    data = edit(data, """        if (!transfer(JPD_STRIP_ACTIVATION_ADDR, act, JPD_STRIP_ACTIVATION_BYTES, false) ||
            !transfer(JPD_STRIP_WEIGHT_ADDR, src, JPD_STRIP_WEIGHT_BYTES, false)) goto fault;
""", "        if (!wait_sp(DMA_MASK | SP_STATUS_HALTED, SP_STATUS_HALTED)) goto fault;\n")
    config = "        SP_DMEM[CONFIG / 4 + 1] = PhysicalAddr(strip_raw[s][0].words);\n        SP_DMEM[CONFIG / 4 + 2] = 8;\n"
    return edit(data, config + "        SP_DMEM[CONFIG / 4 + 3] = JPD_STRIP_ACTIVATION_ADDR;\n",
                config + "        SP_DMEM[CONFIG / 4 + 3] = PhysicalAddr(act);\n")

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
