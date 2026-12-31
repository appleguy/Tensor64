"""SD at 100 MHz with a fallback: edits v8_image_c_roll.h, or a guest that holds its text.

After a read error the list restarts at the failed read, first at the same clock, then
at 66.7 MHz for the rest of the run (v8_image_c_retry.h). Other builds edit the same
header by its text, so it stays as it is."""
from pathlib import Path

from mixed_direct_build import edit

RETRY = Path(__file__).resolve().parent.parent / "tinybrain/v8_image_c_retry.h"
FAST = "    V8R_START=0x5d415353u, V8R_ECHO=0x80400000u,\n"


def apply(data, phase=5):
    # Rate 2: 100 MHz. The echo carries the rate in bits 22-23.
    data = edit(data, FAST, f"    V8R_START=0x5d{phase}25353u, V8R_ECHO=0x80800000u,\n"
                "    V8R_SLOW_START=0x5d415353u, V8R_SLOW_ECHO=0x80400000u,\n")
    return retry(data)


def retry(data):
    data = edit(data, "    v8c_poke(c,V8C_LIST,V8R_START);\n", "    v8r.first=0;\n    v8c_poke(c,V8C_LIST,V8R_START);\n")
    data = edit(data, "    uint32_t start=v8c_clock(),tail=v8c_roll.posted&63u;\n",
                "    uint32_t start=v8c_clock(),tail=V8R_SLOT(v8c_roll.posted);\n")
    data = edit(data, "        uint32_t head=v8c_roll.head+(((raw>>16)-v8c_roll.head)&63u);\n",
                """        if (raw&0x70000000u) {
            v8c_roll_retry(c,raw);
            tail=V8R_SLOT(v8c_roll.posted);
            continue;
        }
        uint32_t head=v8c_roll.head+(((raw>>16)-V8R_SLOT(v8c_roll.head))&63u);
""")
    data = edit(data, "    uint32_t a=V8R_RING+16*(v8c_roll.posted&63u);\n",
                """    uint32_t a=V8R_RING+16*V8R_SLOT(v8c_roll.posted);
    uint32_t *job=v8r.job[v8c_roll.posted&63u];
    job[0]=((sectors-1)<<4)|5u|(hint ? 0x1000u : 0u);
    job[1]=source-0x10000000u;
    job[2]=sectors*512u;
    job[3]=lba;
""")
    data = edit(data, "    v8c_poke(c,V8R_TAIL,(++v8c_roll.posted)&63u);\n",
                "    ++v8c_roll.posted;\n    v8c_poke(c,V8R_TAIL,V8R_SLOT(v8c_roll.posted));\n")
    return edit(data, "static struct v8c_roll_state v8c_roll;\n",
                "static struct v8c_roll_state v8c_roll;\n#define V8C_ROLL_RETRY 1\n" + RETRY.read_text())

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
