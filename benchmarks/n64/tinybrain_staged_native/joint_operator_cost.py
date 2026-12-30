"""Opt-in projection and KV Count windows for the observed IMEM guest."""
from pathlib import Path
import re

from resident_frequency_build import edit


DECL = "extern void jcost_begin(unsigned role);\nextern void jcost_end(void);\n"


def kernel(data):
    anchor = "static bool wait_sp(unsigned mask, unsigned target)"
    data = edit(data, anchor, Path(__file__).with_suffix(".inc").read_text() + "\n" + anchor)
    anchor = "    return true;\n}\n\nstatic bool transfer("
    data = edit(data, anchor, "    jcost_wait(mask, target, start);\n" + anchor)
    anchor = "    *SP_DMA_SPADDR = address;"
    data = edit(data, anchor, "    uint32_t dma_begin = pk_count();\n" + anchor)
    data = edit(data, "    return wait_sp(DMA_MASK, 0);",
                """    bool ok = wait_sp(DMA_MASK, 0);
    jcost->dspan += pk_count() - dma_begin;
    jcost->dma++;
    return ok;""")
    # Both start_tile and the Q6 head strip issue PC/status directly.
    data, starts = re.subn(r"(?m)^( +)(\*SP_PC = (?:pc|0|JPD_STRIP_PC);[^;]*;\s*\*SP_STATUS = [^;]+;)",
                           r"\1uint32_t issuing = pk_count();\n\1\2\n\1jcost_launch(issuing);", data)
    # Do not count reduce() inside fold_strip() a second time.
    data, folds = re.subn(r"(?m)^( +)((?:reduce\(input, previous_slab,|(?:fold_q8|q4s_fold|fold_strip)\()[^;]+\));",
                          r"\1JCOST_FOLD(\2);", data)
    if (starts, folds) != (2, 7):
        raise ValueError(f"unexpected PC/fold sites {starts}/{folds}")
    anchor = "    bool ok = tb_pk_project_q6_strip(s->sp, s->input, packet, bytes, rows, dst);"
    data = edit(data, anchor, "    jcost_begin(8);\n" + anchor + "\n    jcost_end();")
    import os
    if os.environ.get("T64_RSP_SERVICE") == "1":
        data = "#define T64_RSP_SERVICE 1\n" + data
        data = edit(data, "    while ((*SP_STATUS & mask) != target) {",
                    "    jsr_mark=jsr_prior=start; jsr_busy=0;\n"
                    "    while ((*SP_STATUS & mask) != target) {")
        data = edit(data, "        if (pk_count() - start > TICKS_FROM_MS(250))",
                    "        uint32_t t=pk_count(); jsr_prior=jsr_mark; jsr_mark=t; ++jsr_busy;\n"
                    "        if (t - start > TICKS_FROM_MS(250))")
        data = edit(data, "    jcost->dspan += pk_count() - dma_begin;",
                    "    uint32_t dma_end=pk_count();\n"
                    "    jcost->dspan += dma_end - dma_begin;\n"
                    "    jsr_note(4,dma_begin,dma_end,address,PhysicalAddr(ram),bytes,receive);")
    return edit(data, "        if (!head_rsp(s))",
                """        jcost_begin(9);
        bool scanned = head_rsp(s);
        jcost_end();
        if (!scanned)""")


def apply(unit, data):
    if unit.name == "packed_kernels.c":
        return kernel(data)
    if unit.name == "native.c":
        anchor = "static bool jip_project("
        data = edit(data, anchor, DECL + "extern void jcost_report(unsigned end);\n"
                    "unsigned jcost_phase(void) { return rh.phase; }\n" + anchor)
        anchor = "    bool ok=page==8u ? tb_pk_project_q4_strip"
        data = edit(data, anchor, "    jcost_begin(role);\n" + anchor)
        anchor = "    if (ok && (sp->loaded!=page"
        data = edit(data, anchor, "    jcost_end();\n" + anchor)
        anchor = "        jip_report(end);"
        return edit(data, anchor, anchor + "\n        jcost_report(end);")
    if unit.name == "tinybrain.c":
        anchor = "    for (int i = 0; i < first; ++i) append_attention(layer, i, 0);"
        data = edit(data, anchor, "    jcost_begin(10);\n" + anchor)
        data = edit(data, "    if (first == count) return 0;",
                    "    if (first == count) { jcost_end(); return 0; }")
        anchor = ".in=tile[i].attn.attended, .out=tile[i].attn.q};\n    }"
        return DECL + edit(data, anchor, anchor + "\n    jcost_end();")
    return data


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
