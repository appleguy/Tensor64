"""Inject SP wait accounting at build time. No edits to the production kernel."""
from pathlib import Path
from run import replace

INC = Path(__file__).with_name("waits.inc").read_text()


def observe(src):
    i = src.index("static bool transfer(")
    src = src[:i] + "#define TBWS_KERNEL\n" + INC + "\n" + src[i:].replace("wait_sp(", "observed_wait(")
    for expression, final in (
        ("reduce(input, previous_slab, previous, raw, previous_out)", False),
        ("reduce(input, previous_slab, previous, raw, previous_out)", True),
        ("fold_strip(input, slab - 1, tiles, packet, out)", False),
        ("fold_strip(input, 2, tiles, packet, out)", True),
        ("fold_q8(input->act.q8.scale + ((i - 1) / 8) * 8,\n"
         "                    packet - (TB_PK_Q8_TILE - V_WEIGHT_BYTES), raw, out + ((i - 1) % 8) * 8)", False),
        ("fold_q8(input->act.q8.scale + 16, packet - (TB_PK_Q8_TILE - V_WEIGHT_BYTES), raw, out + 56)", True),
    ):
        if expression+";" not in src:
            raise ValueError(expression)
        src = src.replace(expression+";", f"OBSERVE_FOLD({int(final)},{expression});", 1)
    return src


def guest(src):
    src = replace(src, "enum { TIMED_CASES=18", INC+"\nenum { TIMED_CASES=18")
    src = replace(src, "    if (bad)\n", "    for (unsigned j=0;j<used;++j) report_waits(j);\n    if (bad)\n")
    src = replace(src, "        unsigned start=tbpt_count();\n        bool ok=project",
                  "        tbws=(i==2 || i==3)?&records[used-1][i-2]:NULL;\n"
                  "        unsigned start=tbpt_count();\n        bool ok=project")
    src = replace(src, "        r->ticks[i]=tbpt_count()-start;",
                  "        r->ticks[i]=tbpt_count()-start;\n        tbws=NULL;")
    return (src.replace("tinybrain_packed_timed", "tinybrain_packed_waits")
            .replace("TBPT,", "TBWS,").replace("tbpt28", "tbws28")
            .replace("Packed timed", "Packed waits"))
