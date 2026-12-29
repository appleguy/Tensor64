#include "v8_executor.h"

static enum v8x_result check_op(const struct v8x_op *op, unsigned layer,
    const struct v8x_batch *batch, const struct v8x_grant *g,
    const struct v8x_callbacks *cb, void *ctx)
{
    if (!op->op_id || !op->request_id || !op->packet_id || !op->lease_id ||
        !op->first_consumer_id || UINT32_MAX - op->first_consumer_id < batch->count - 1u ||
        op->role > V8A_UP || op->row_start >= 512 || op->row_start % 64)
        return V8X_INVALID;

    struct v8a_band b;
    if (!cb->lookup(ctx, layer, (enum v8a_role)op->role, batch->expert,
                    op->row_start, &b) ||
        b.format != 1 || b.cols != 768 || b.rows != 64 || b.payload ||
        b.valid != 28416 || b.padded != 28672 ||
        op->image_offset != (uint64_t)b.sector * V8A_SECTOR ||
        op->valid_bytes != b.valid || op->backing_bytes != b.padded ||
        op->image_offset > g->image_bytes ||
        b.padded > g->image_bytes - op->image_offset)
        return V8X_EXTENT;

    if (op->ram >= g->rams || !g->ram[op->ram].addr ||
        ((uintptr_t)g->ram[op->ram].addr & 15u) ||
        g->ram[op->ram].capacity < (g->staged ? b.valid : b.padded))
        return V8X_GRANT;
    if (g->staged && (op->cart >= g->carts ||
        g->cart[op->cart].capacity < b.padded ||
        g->cart[op->cart].addr % V8A_SECTOR ||
        UINT32_MAX - g->cart[op->cart].addr < b.padded - 1))
        return V8X_GRANT;
    return V8X_OK;
}

enum v8x_result v8x_validate(const struct v8x_plan *p, const struct v8x_live *live,
    const struct v8x_grant *g, const struct v8x_callbacks *cb, void *ctx)
{
    if (!p || !p->batches || !p->count || !p->positions ||
        p->positions > V8X_TILE || p->layer >= 12 ||
        p->count > p->positions * V8X_RANKS || !p->route_id ||
        !cb || !cb->lookup || !cb->read || !cb->project || !cb->release ||
        !cb->drain || !cb->down)
        return V8X_INVALID;
    if (!live || !live->routes || !live->position_ids ||
        live->positions != p->positions || live->prepared_id != p->route_id)
        return V8X_ROUTE;
    if (!g || !g->ram || !g->rams || g->rams > V8A_SLOTS ||
        (g->staged && (!g->cart || !g->carts || g->carts > V8A_SLOTS)))
        return V8X_GRANT;

    /* Each logical rank must receive one complete set of gate/up rows.
     * No other expert may overwrite scratch before down has consumed it. */
    uint32_t required[V8X_EXPERTS] = {0};
    for (unsigned t = 0; t < p->positions; ++t) {
        if (live->routes[t].layer != p->layer ||
            (t && live->position_ids[t-1] >= live->position_ids[t]))
            return V8X_ROUTE;
        for (unsigned r = 0; r < V8X_RANKS; ++r) {
            unsigned e = live->routes[t].expert[r];
            if (e >= V8X_EXPERTS || (required[e] & (1u << t))) return V8X_ROUTE;
            required[e] |= 1u << t;
        }
    }

    uint32_t previous = p->route_id;
    for (unsigned i = 0; i < p->count; ++i) {
        const struct v8x_batch *b = &p->batches[i];
        if (!b->ops || !b->consumers || b->expert >= V8X_EXPERTS ||
            !b->count || b->count > p->positions || !b->drain_id)
            return V8X_INVALID;
        for (unsigned j = 0; j < b->count; ++j) {
            const struct v8x_consumer *c = &b->consumers[j];
            unsigned t = c->tile;
            if (t >= p->positions || c->rank >= V8X_RANKS ||
                (j && t <= b->consumers[j-1].tile) ||
                live->position_ids[t] != c->position_id ||
                live->routes[t].expert[c->rank] != b->expert ||
                !(required[b->expert] & (1u << t)))
                return V8X_ROUTE;
            required[b->expert] &= ~(1u << t);
        }
        unsigned bands = 0;
        for (unsigned j = 0; j < V8X_BANDS; ++j) {
            const struct v8x_op *op = &b->ops[j];
            if (op->predecessor != previous) return V8X_EDGE;
            enum v8x_result rc = check_op(op, p->layer, b, g, cb, ctx);
            if (rc) return rc;
            unsigned bit = 1u << (op->role * 8 + op->row_start / 64);
            if (bands & bit) return V8X_INVALID;
            /* Both solver variants keep each stage ascending, and gate
             * must exist before the corresponding up can consume it. */
            if ((op->row_start && !(bands & (bit >> 1))) ||
                (op->role == V8A_UP && !(bands & (bit >> 8))))
                return V8X_EDGE;
            bands |= bit;
            previous = op->op_id;
        }
        if (b->drain_after != previous) return V8X_EDGE;
        previous = b->drain_id;
        if (b->down_id) {
            if (b->down_after != previous) return V8X_EDGE;
            if (required[b->expert]) return V8X_ROUTE;
            previous = b->down_id;
        } else if (b->down_after || i+1 == p->count ||
                   p->batches[i+1].expert != b->expert) {
            return V8X_EDGE;
        }
    }
    for (unsigned e = 0; e < V8X_EXPERTS; ++e)
        if (required[e]) return V8X_ROUTE;
    return p->combine_after == previous ? V8X_OK : V8X_EDGE;
}

enum v8x_result v8x_execute(const struct v8x_plan *p, const struct v8x_live *live,
    const struct v8x_grant *g, const struct v8x_callbacks *cb, void *ctx)
{
    enum v8x_result rc = v8x_validate(p, live, g, cb, ctx);
    if (rc) return rc;
    for (unsigned i = 0; i < p->count; ++i) {
        const struct v8x_batch *b = &p->batches[i];
        for (unsigned j = 0; j < V8X_BANDS; ++j) {
            const struct v8x_op *op = &b->ops[j];
            const void *payload = NULL;
            if (!cb->read(ctx, b, op, &payload) || payload != g->ram[op->ram].addr)
                return V8X_READ;
            for (unsigned k = 0; k < b->count; ++k)
                if (!cb->project(ctx, b, op, k, payload)) return V8X_PROJECT;
            if (!cb->release(ctx, op)) return V8X_RELEASE;
        }
        if (!cb->drain(ctx, b)) return V8X_DRAIN;
        if (b->down_id && !cb->down(ctx, b)) return V8X_DOWN;
    }
    return V8X_OK;
}
/* packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79 */
