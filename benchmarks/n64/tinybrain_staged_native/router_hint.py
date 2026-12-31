"""Start on a layer's experts before its routing is known.

joint_wave_build.py --early N applies this. At the start of a layer the router runs
once on the state before attention. Its best four experts are read behind the
layer's attention, up to N packets of 28 per expert (vs_early in joint_wave_v8.inc).
The true routing then keeps what is right, drops the rest, and runs the right guesses
first. Every layer but the first of a decode token does this; the prompt does not.
A layer's experts are summed by rank, so their order leaves the numbers alone.

A negative N guesses the four worst experts instead, to test the dropping.

Guessing with the next layer's own router needs no training: see arXiv 2511.10676.
Needs --rsp (packed routers) and --fast-loops (norm weights in native byte order).
"""
from mixed_direct_build import edit

HINT = """
extern bool vs_early_open(void);
extern bool vs_early(unsigned, const unsigned char *);
static const uint8_t *hint_norm[LAYERS], *hint_router[LAYERS];  /* retained copies, once in use */
_Static_assert(TILE > 1 && SELECTED == 4, "the guess borrows the second position's input");
static bool hint(int layer) {
    if (!layer || !hint_router[layer] || !hint_norm[layer] || !vs_early_open()) return true;
    tbmt_switch(ROUTER);
    float score[EXPERTS];
    float *x = tile[1].x;
    fl_norm(tile[0].residual, (const float *)hint_norm[layer], x, D, norm_inverse);
    if (tb_pk_router_scores(&packed_sp, (const void *)hint_router[layer], x, score) != TB_PK_RT_OK) return false;
    unsigned char best[SELECTED];
    for (int k = 0; k < SELECTED; ++k) {
        int top = 0;
        for (int e = 1; e < EXPERTS; ++e) if (score[e] > score[top]) top = e;
        best[k] = top;
        score[top] = -1e30f;
    }
    return vs_early(layer, best);
}
"""


def core(data):
    data = edit(data, "static int norm(uint32_t offset, int count, int id) {\n",
                "static float norm_inverse;              /* of the last norm */\n"
                "static const uint8_t *norm_weights;     /* its retained weights, or none */\n"
                "static int norm(uint32_t offset, int count, int id) {\n")
    data = edit(data, "        fl_norm(state, (const float *)weights, tile[t].x, D, inv);\n",
                "        fl_norm(state, (const float *)weights, tile[t].x, D, inv);\n"
                "        norm_inverse = inv;\n        norm_weights = weights != buffer ? weights : NULL;\n")
    data = edit(data, "static int attention_rows(", HINT + "\nstatic int attention_rows(")
    data = edit(data, "    if (norm(l->attn_norm, count, 2 * layer)) return -1;\n",
                "    if (norm(l->attn_norm, count, 2 * layer)) return -1;\n"
                "    if (count == 1 && !hint(layer)) return fail(\"router guess\");\n")
    return edit(data, "    if (!pack_router(layer)) return fail(\"router packing\");\n",
                "    if (!pack_router(layer)) return fail(\"router packing\");\n"
                "    hint_norm[layer] = norm_weights;\n    hint_router[layer] = jd_router;\n")


def bind(data):
    """Right guesses come first in the wave, best guess first."""
    data = edit(data, "static bool has_ids(uint32_t first, unsigned count)\n",
                "extern unsigned vs_guesses(unsigned, unsigned char *);\n"
                "static bool has_ids(uint32_t first, unsigned count)\n")
    data = edit(data, "    for (unsigned e = 0; e < V8X_EXPERTS; ++e) {\n        if (!members[e]) continue;\n",
                "    unsigned char order_of[2 * V8X_EXPERTS];\n"
                "    unsigned visits = vs_guesses(layer, order_of);\n"
                "    for (unsigned e = 0; e < V8X_EXPERTS; ++e) order_of[visits++] = (unsigned char)e;\n"
                "    for (unsigned i = 0; i < visits; ++i) {\n        const unsigned e = order_of[i];\n"
                "        if (!members[e]) continue;\n")
    return edit(data, "        previous = drain + 1;\n        ++batch;\n",
                "        previous = drain + 1;\n        ++batch;\n        members[e] = 0;\n")


def reader(early):
    early = abs(early)
    if not 0 < early <= 4 * 28:
        raise ValueError("--early takes 1 to 112 packets, or the same below zero")
    return lambda data: f"#define VS_EARLY {early}u\n" + data


def apply(unit, data, early):
    part = {"native.c": reader(early), "tinybrain.c": core, "v8_live_bind.c": bind}.get(unit.name)
    data = part(data) if part else data
    if early < 0 and part is core:
        data = edit(data, "if (score[e] > score[top]) top = e;", "if (score[e] < score[top]) top = e;")
        data = edit(data, "score[top] = -1e30f;", "score[top] = 1e30f;")
    return data

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
