"""--down-rsp: the Q6 down kernel that fetches its own activations (q6_down_rsp.S, same results).

It takes the place of the strip program (page 3). The two older users of that page, the generic strip
and the output layer's head, expect the CPU to load the activations, so they refuse to run.
"""
from pathlib import Path

from mixed_direct_build import edit

WORDS = Path(__file__).resolve().parent.parent / "tinybrain_packed_kernels" / "q6_down_words.inc"


def apply(unit, data):
    if unit.name != "packed_kernels.c":
        return data
    data = edit(data, "    [3] = {tb_pk_strip_start,tb_pk_strip_end,0x1000u,1720u,q6_constants,sizeof q6_constants,0xfa0u},",
                "    [3] = {(const uint8_t *)q6u_code,(const uint8_t *)q6u_code+sizeof q6u_code,0x1000u,sizeof q6u_code,\n"
                "           q6_constants,sizeof q6_constants,0xfa0u},")
    page = "enum { CODE_Q4 = 1, CODE_Q6, CODE_STRIP, CODE_Q8 };\n"
    data = edit(data, page, page + WORDS.read_text())
    data = edit(data, "    if (!upload_code(sp, CODE_STRIP))\n", "    if (true)                           /* q6_down_rsp.py */\n")
    data = edit(data, "        if (!jip_code_ready(CODE_STRIP)) return false;\n", "        if (true) return false;         /* q6_down_rsp.py */\n")
    data = edit(data, """        if (!transfer(JPD_STRIP_ACTIVATION_ADDR, act, JPD_STRIP_ACTIVATION_BYTES, false) ||
            !transfer(JPD_STRIP_WEIGHT_ADDR, src, JPD_STRIP_WEIGHT_BYTES, false)) goto fault;
""", "        if (!wait_sp(DMA_MASK | SP_STATUS_HALTED, SP_STATUS_HALTED)) goto fault;\n")
    words = "        SP_DMEM[CONFIG / 4 + 1] = PhysicalAddr(strip_raw[s][0].words);\n        SP_DMEM[CONFIG / 4 + 2] = 8;\n"
    return edit(data, words + "        SP_DMEM[CONFIG / 4 + 3] = JPD_STRIP_ACTIVATION_ADDR;\n",
                words + "        SP_DMEM[CONFIG / 4 + 3] = PhysicalAddr(act);\n")

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
