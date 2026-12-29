"""Standalone explicit-query adapter. Existing reader and kernel sources stay intact."""
import sys

import run_attention as runner

base = runner.base
HERE = base.HERE
base.BUILD = "/Volumes/NVM/T64-build/tinybrain-packed-attention-step-20261229"


def edit(code, old, new):
    if code.count(old) != 1:
        raise ValueError(old)
    return code.replace(old, new)


def checks():
    # Consume the actual last-layer selection in a small synthetic tile.
    reader = (HERE.parent/"tinybrain"/"tinybrain.c").read_text()
    a = reader.index("#if defined(TB_V8) && !defined(TB_ALL_PROMPT_ROWS)")
    b = reader.index("static void append_attention(", a)
    c = reader.index("int first = 0;\n#ifdef TB_LAST_ONLY", b)
    d = reader.index("            if (attention_rows(", c)
    selector = "#define TB_V8\n"+reader[a:b]+reader[c:d]+"""
#ifndef TB_LAST_ONLY
#error The last-only schedule must stay active
#endif
"""
    test = edit(base.source(HERE/"check_attention_step.inc"),
                "    /* TB_LAST_ONLY_FIRST */", selector)
    reference = base.source(HERE/"check_attention.inc").split("static unsigned check_attention(")[0]
    reference = edit(reference, "static struct tb_pk_kv history;", """
static struct tb_pk_kv history, step_history;
static float step_key[256], step_value[256];""")
    reference = edit(reference, "cache != &history", "cache != &step_history")
    reference = edit(reference, "        half_k[(h * 128 + t) * 64 + j] = to_half(keys[i]);",
                     """        step_key[i] = keys[i];
        step_value[i] = values[i];
        half_k[(h * 128 + t) * 64 + j] = to_half(keys[i]);""")
    code = edit(base.source(HERE/"check.c"), "int main(void)",
                runner.reader_oracle()+reference+test+"\nint main(void)")
    point = "            errors += check_q8(i == 0 ? TB_PK_Q8_A12 : TB_PK_Q8_A8);"
    return edit(code, point, point+"\n            if (!i) errors += check_attention_step();")


def faults():
    # Exercise the N64 branches using mock MMIO at their four hardware boundaries.
    source = (HERE/"packed_kernels.c").read_text()
    start = source.index("bool tb_pk_drain(")
    drain = source[start:source.index("\n}", start)+2]
    helpers = source[source.index("static int signed_half("):source.index("static float half_float(")]
    mode = source.index("enum { CODE_Q4 =")
    helpers += source[mode:source.index(";", mode)+1]+"\n"
    att = (HERE/"attention.c").read_text()
    att = edit(att, '#include "packed_kernels.c"', "")
    att = edit(att, '#include "attention.h"', "")
    att = edit(att, "extern const uint8_t tb_pk_att_start[], tb_pk_att_end[];",
               "#define tb_pk_att_start image\n#define tb_pk_att_end (image + sizeof image)")
    code = edit(base.source(HERE/"check_attention_fault.inc"),
                "/* ATTENTION_AND_DRAIN */", helpers+drain+"\n"+att)
    base.mac("/Volumes/NVM/T64-build", "mkdir", "-p", base.BUILD+"/obj")
    base.make("host", code)


if __name__ == "__main__":
    if sys.argv[1] == "faults":
        faults()
    else:
        runner.checks = checks
        runner.build(sys.argv[1])
