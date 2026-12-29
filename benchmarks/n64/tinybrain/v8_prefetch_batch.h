#ifndef T64_V8_PREFETCH_BATCH_H
#define T64_V8_PREFETCH_BATCH_H

#include "v8_executor.h"
#include "v8_prefetch.h"

/* Optional adapter for an already validated, staged, band-major batch.
 * Bind after the preceding native down and any buffer reacquisition.
 * Caller supplies storage for the compact request list through completion. */
static inline bool v8p_bind_batch(struct v8p *p, struct v8a_transport *t,
        const struct v8x_live *live, const struct v8x_batch *b,
        struct v8p_request requests[V8X_BANDS])
{
    if (!t || !live || !live->prepared_id || !live->routes ||
        live->positions > V8P_POSITIONS || !b || !b->consumers ||
        !b->ops || !b->count || !requests) return false;
    unsigned n = 0;
    for (unsigned i = 0; i < live->positions; ++i) {
        for (unsigned j = 0; j < V8X_RANKS; ++j) {
            if (live->routes[i].expert[j] != b->expert) continue;
            if (n >= b->count || b->consumers[n].tile != i ||
                b->consumers[n].rank != j) return false;
            ++n;
        }
    }
    if (n != b->count) return false;
    for (unsigned i = 0; i < V8X_BANDS; ++i) {
        const struct v8x_op *o = &b->ops[i];
        if (o->cart >= V8A_SLOTS || o->ram >= V8A_SLOTS) return false;
        requests[i] = (struct v8p_request){
            o->op_id, { (enum v8a_role)o->role, b->consumers[0].rank, o->row_start },
            b->consumers[0].tile, 1u << o->cart, 1u << o->ram
        };
    }
    return v8p_init(p, t, live->routes, live->positions, requests, V8X_BANDS);
}
#endif
/* Codex GPT-6 · 01a2bfff-4f15-7981-bd5b-7fcc6dfe70c3 · trial-r79 */
