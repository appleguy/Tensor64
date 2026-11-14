"""Variant-only rewrites of X5 v6 staged e2e core, leaving E=0 byte-for-byte unchanged."""
from __future__ import annotations

def replace_one(text: str, before: str, after: str) -> str:
    if text.count(before) != 1:
        raise ValueError("MoE pinned core text changed: " + before[:100])
    return text.replace(before, after)

def patch(header: str, core: str, a2: bool = False, router_defer: bool = False) -> tuple[str, str]:
    if router_defer and not a2:
        raise ValueError("router_defer needs the A2 router")
    header = replace_one(header, "#define T64_E2E_CORE_H",
                         '#define T64_E2E_CORE_H\n#include "x5v6_moe.h"')
    header = replace_one(header, "    e_mat w[E_LAYERS][E_NMAT];",
                         "    e_mat w[E_LAYERS][E_NMAT];\n    e_mat moe_w[E_LAYERS][3]; /* one selected expert, streamed */")
    header = replace_one(header, "    unsigned pos;",
                         "    uint8_t moe_current[E_LAYERS], moe_next[E_LAYERS];\n    unsigned pos;")
    header = replace_one(header, "    bool (*token_end)(void *ctx, e_model *model);",
                         "    bool (*token_end)(void *ctx, e_model *model);\n"
                         "    bool (*moe_select)(void *ctx, e_model *model, void *state, unsigned layer);\n"
                         "    void (*moe_routes_ready)(void *ctx, unsigned next_pos, const uint8_t *routes, unsigned n);"
                         + ("\n    bool (*moe_route_defer)(void *ctx, unsigned next_pos, const float *x, uint8_t *moe_next);"
                            if router_defer else ""))
    if a2:
        core = replace_one(core, '#include "e2e_core.h"',
                           '#include "e2e_core.h"\n'
                           '#if (X5V6_MOE_E == 10 || X5V6_MOE_E == 12) && X5V6_MOE_ROUTER_GEMV\n'
                           'float x5v6_router_weight[2 * X5V6_G][X5V6_MOE_E][E_D];\n'
                           'int x5v6_router_initialized;\n'
                       'int32_t x5v6_router_margin_units[2 * X5V6_G];\n'
                       '#endif')
    core = replace_one(core,
                       "sz[e + 1] != w->rows * w->cols / 256",
                       "sz[e + 1] != (w->rows / 8) * ((w->cols + 63) / 64) * 2")
    header = replace_one(header, "int32_t sums[E_MAXCOLS / 64];",
                         "int32_t sums[(E_MAXCOLS + 63) / 64];")
    core = replace_one(core,
                       "    if (token >= E_VOCAB || s->pos >= E_CTX) return -1;",
                       "    if (token >= E_VOCAB || s->pos >= E_CTX) return -1;\n"
                       "    memcpy(s->moe_current, s->moe_next, E_LAYERS);")
    core = replace_one(core,
                       "            const e_mat *W = m->w[layer];",
                       "            if (be->moe_select && !be->moe_select(be->ctx, (e_model *)m, s, layer)) return -1;\n"
                       "            const e_mat *W = m->w[layer];")
    marker = "            TICK(s, S_ACT, t64_vec_add(s->x, s->down, E_D));"
    extra = """            TICK(s, S_ACT, t64_vec_add(s->x, s->down, E_D));
            /* The next token's routes are derived from the first resident
             * (attention+shared FFN) pass, BEFORE its routed expert. */
            if (g == 0 && r == 0 && l == 0) {
                if (!x5v6_moe_routes(s->x, E_LAYERS, X5V6_MOE_E, s->moe_next)) return -1;
                if (be->moe_routes_ready)
                    be->moe_routes_ready(be->ctx, s->pos + 1u, s->moe_next, E_LAYERS);
            }
            /* Both FFNs consume the SAME normalized input. linear() overwrites
             * s->quant for the shared down matrix; reconstruct its integer
             * activation for the expert's gate/up path. */
            if (!quantize(s->n, E_D, &s->quant)) return -1;
            const e_mat *EX = m->moe_w[layer];
            if (!gemv_with_quant(s, be, &EX[0], &s->quant, s->gate) ||
                !gemv_with_quant(s, be, &EX[1], &s->quant, s->up)) return -1;
            TICK(s, S_ACT, t64_swiglu(s->gate, s->up, X5V6_MOE_EXPERT, s->ff));
            if (!linear(s, be, &EX[2], s->ff, s->down)) return -1;
            TICK(s, S_ACT, t64_vec_add(s->x, s->down, E_D));"""
    if router_defer:
        # A2 P3: the backend snapshots x now and finishes the routes inside its PI
        # fence waits (deadline: token_end). Backends without the hook (host oracle)
        # keep the synchronous call, so oracle routes are unchanged.
        extra = replace_one(extra, """                if (!x5v6_moe_routes(s->x, E_LAYERS, X5V6_MOE_E, s->moe_next)) return -1;
                if (be->moe_routes_ready)
                    be->moe_routes_ready(be->ctx, s->pos + 1u, s->moe_next, E_LAYERS);""",
                            """                if (be->moe_route_defer) {
                    if (!be->moe_route_defer(be->ctx, s->pos + 1u, s->x, s->moe_next)) return -1;
                } else {
                    if (!x5v6_moe_routes(s->x, E_LAYERS, X5V6_MOE_E, s->moe_next)) return -1;
                    if (be->moe_routes_ready)
                        be->moe_routes_ready(be->ctx, s->pos + 1u, s->moe_next, E_LAYERS);
                }""")
    if not a2:
        extra = extra.replace(
            'if (!x5v6_moe_routes(s->x, E_LAYERS, X5V6_MOE_E, s->moe_next)) return -1;',
            'x5v6_moe_routes(s->x, E_LAYERS, X5V6_MOE_E, s->moe_next);'
        ).replace('X5V6_MOE_EXPERT, s->ff', 'E_F, s->ff')
    core = replace_one(core, marker, extra)
    return header, core
