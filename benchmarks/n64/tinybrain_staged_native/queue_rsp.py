"""Move the router's and the attention's arithmetic from the CPU to the RSP.

joint_wave_build.py --rsp applies this to the full-memory guest. Both kernels are
the standalone ones of tinybrain_packed_kernels. They use integer codes in place
of FP32 weights and FP16 history, so scores can differ in the last bits.

Router matrices are packed on first use, in the retained copy of the FP32 matrix,
which they replace. The attention history is one tb_pk_kv per layer.
"""
from pathlib import Path

from joint_imem_v8 import assemble_payload
from joint_router_v6 import DIGEST as ROUTER, assemble as assemble_router
from mixed_direct_build import edit

KERNEL = Path(__file__).resolve().parent.parent / "tinybrain_packed_kernels"
ATTENTION = "56ebb0aed62331ceccfa59e032f6135b48ea3e76abb849060c950621a4ed9f8c"


def prepare(remote, folder, sdk):
    assemble_router(remote, folder, sdk)
    assemble_payload(remote, folder, sdk, "attention", (KERNEL / "attention.S").read_text(), ATTENTION)


def _part(name, after=None):
    text = (KERNEL / name).read_text()
    return text.split(after, 1)[1] if after else text.replace('#include "packed_kernels.h"\n', "")


def kernels(data):
    # Page 5 is the head's here, so attention takes the next free number.
    attention = edit(_part("attention.c", '#include "attention.h"\n'),
                     "enum { CODE_ATTENTION = CODE_Q8 + 1 };", "enum { CODE_ATTENTION = CODE_Q4S + 1 };")
    return "\n".join((data, _part("attention.h"), attention, _part("router.h"),
                      _part("router.c", '#include "router.h"\n')))


HISTORY = """
static struct tb_pk_kv kv_rows[LAYERS];
static bool kv_failed;
_Static_assert(TB_CONTEXT>=128 && KV_HEADS==4 && DIM==64 && HEADS==12, "packed history shape");
"""

ROUTE = """
extern void data_cache_hit_writeback(volatile const void *, unsigned long);
_Static_assert(EXPERTS==24 && D==768, "packed router shape");
static bool rt_packed[LAYERS];
/* The FP32 matrix is read from its retained copy once and gives way to its
 * packed form, which is half as long. The scratch buffer is free here. */
static bool pack_router(int layer) {
    if (rt_packed[layer]) return true;
    struct tb_pk_router *p = (void *)buffer;
    _Static_assert(sizeof buffer >= sizeof *p, "router scratch");
    if (jd_router == buffer || !tb_pk_router_pack(p, jd_router)) return false;
    memcpy((void *)jd_router, p, sizeof *p);
    data_cache_hit_writeback(jd_router, sizeof *p);
    return rt_packed[layer] = true;
}
"""


def core(data):
    data = edit(data, "static uint16_t keys[TB_KV_ELEMENTS], values[TB_KV_ELEMENTS];",
                _part("attention.h") + _part("router.h") + HISTORY)
    begin = data.index("    for (int h = 0; h < KV_HEADS; ++h)\n        for (int i = 0; i < DIM; ++i) {\n"
                       "            TB_HISTORY_ROW(keys")
    end = data.index("static void attend(int layer, int t)")
    data = data[:begin] + """    if (packed_sp.failed || !tb_pk_kv_append(&kv_rows[layer], pos, k, v) ||
        (query && !tb_pk_attend(&packed_sp, &kv_rows[layer], pos + 1, q, attended, softmax)))
        kv_failed = true;
}

""" + data[end:]
    data = edit(data, "        attend(layer, i);\n", "        attend(layer, i);\n        if (kv_failed) return fail(\"RSP attention\");\n")
    data = edit(data, "    if (first == count) return 0;\n",
                "    if (kv_failed) return fail(\"packed history\");\n    if (first == count) return 0;\n")
    begin = data.index("    _Static_assert(EXPERTS % 2 == 0, \"paired V6 route shape\");")
    end = data.index("    /* Softmax of the top four logits equals", begin)
    data = data[:begin] + """    if (tb_pk_router_scores(&packed_sp, (const void *)jd_router, s->x, weights) != TB_PK_RT_OK)
        return false;
    __builtin_memcpy(&jo_score, &weights[21], 4);
""" + data[end:]
    data = edit(data, "static void route(struct token_state *s) {", ROUTE + "static bool route(struct token_state *s) {")
    data = edit(data, "    softmax(s->ffn.prob, SELECTED);\n}", "    softmax(s->ffn.prob, SELECTED);\n    return true;\n}")
    data = edit(data, "        route(&tile[t]);\n", "        if (!route(&tile[t])) return fail(\"RSP router\");\n")
    return edit(data, "    if (!jd_router) return fail(\"dense router\");\n",
                "    if (!jd_router) return fail(\"dense router\");\n"
                "    if (!pack_router(layer)) return fail(\"router packing\");\n")


def apply(unit, data):
    if unit.name == "embed.S":
        for name, macro in (("router", "RT"), ("attention", "ATT")):
            data += f'\n#define TB_PK_{macro}_BIN "build/{name}.bin"\n' + _part(name + "_embed.S")
        return data
    part = {"packed_kernels.c": kernels, "tinybrain.c": core}.get(unit.name)
    return part(data) if part else data

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
