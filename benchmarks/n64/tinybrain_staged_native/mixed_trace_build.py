"""Guest-only bracket insertion into the pinned TBMD compilation stream."""
import sys
import build
import mixed_build
from mixed_direct_build import edit, packet_variant


def trace_variant(unit, data):
    data = packet_variant(unit, data)
    if unit.name == "native.c":
        data = edit(data, "static counter mark[4];",
                    "static counter mark[4];\n"+(build.HERE/"operator_clock.inc").read_text())
        data = edit(data, "snap[i]=current;", "tbmt_mark(i,mark[i].tick); snap[i]=current;")
        data = edit(data, "report_mixed(i);", "report_ops(i); report_mixed(i);")
        return (data.replace("TBMD,", "TBMT,").replace('"TBMD"', '"TBMT"')
                .replace('"tbmd28"', '"tbmt28"')
                .replace('"tinybrain_staged_mixed_direct"', '"tinybrain_staged_mixed_trace"'))
    if unit.name == "v8_staged_file.c":
        data = """extern void tbmt_read_begin(void), tbmt_read_end(void);
extern void tbmt_copy_begin(void), tbmt_copy_end(void);
""" + data
        copy = "memcpy(out, (const uint8_t *)file->scratch + skip, copied);"
        data = edit(data, copy, "tbmt_copy_begin(); "+copy+" tbmt_copy_end();")
        for name in ("native", "packed"):
            call = f"read_file(&{name}, offset, dst, size)"
            data = edit(data, "return "+call+";", "tbmt_read_begin(); int rc = "+call+
                        "; tbmt_read_end(); return rc;")
    if unit.name != "tinybrain.c":
        return data
    data = """extern void tbmt_switch(unsigned);
enum { REST, EMBED, NORMS, ATTN, ROUTER, GATE, ACTIVATE, DOWN, COMBINE, HEAD, PREP };
""" + data
    def before(needle, name):
        nonlocal data
        data = edit(data, needle, "tbmt_switch("+name+");\n    "+needle)

    before("for (int i = 0; i < n; ++i)\n            if (embed(", "EMBED")
    before("if (norm(l->attn_norm, count)) return -1;", "NORMS")
    before("for (int i = 0; i < count; ++i)\n        jobs[i] = (struct matvec){.in=tile[i].x, .out=tile[i].attn.q};", "ATTN")
    data = edit(data, "if (norm(l->ffn_norm, count) || tb_read(l->router,", """
    tbmt_switch(NORMS);
    if (norm(l->ffn_norm, count)) return -1;
    tbmt_switch(ROUTER);
    if (tb_read(l->router,""")
    data = edit(data, "route(&tile[t]);", "tbmt_switch(ROUTER); route(&tile[t]); tbmt_switch(PREP);")
    before("if (packed_reader) {\n        for (int t = 0; t < count; ++t)", "GATE")
    before("int down = down_type((int)(l - layers));\n    for (unsigned j", "ACTIVATE")
    call = "project_as(l->down + batch->expert * D * row_size(down, HIDDEN), HIDDEN, D, jobs, batch->count, down)"
    data = edit(data, "return !"+call+";", "tbmt_switch(DOWN); bool ok = !"+call+
                "; tbmt_switch(GATE); return ok;")
    before("for (int t = 0; t < count; ++t) {\n        struct token_state *s = &tile[t];\n        for (int i = 0; i < D;", "COMBINE")
    data = edit(data, "if (mix(i, n-first)) return -1;",
                "if (mix(i, n-first)) return -1;\n            tbmt_switch(REST);")
    before("if (norm(final_norm, 1)) return -1;", "NORMS")
    before("const struct matvec scan =", "HEAD")
    return data


if __name__ == "__main__":
    mixed_build.configure()
    build.MAC="/Volumes/NVM/T64-build/tinybrain-staged-mixed-trace-20261228"
    build.NAME="tinybrain_staged_mixed_trace"
    build.TRANSPORT="48ec684ea02c8f22f2e4d31ad80a667572c29e83"
    {"build":lambda:build.build(mixed=True,adapt=trace_variant),
     "ares":lambda:build.ares("TBMT")}[sys.argv[1]]()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24
