#include "v8_live_bind.h"

/* Each stage advances by one band. An up never outruns its gate. */
static bool valid_order(const struct v8x_template *t)
{
    if (!t) return false;
    unsigned gate = 0, up = 0;
    for (unsigned i = 0; i < V8X_BANDS; ++i) {
        unsigned k = t->band[i];
        if (k < 8) {
            if (k != gate) return false;
            ++gate;
        } else {
            if (k != 8 + up || up >= gate) return false;
            ++up;
        }
    }
    return gate == 8 && up == 8;
}

enum v8x_result v8x_extract_template(const struct v8x_plan *source,
                                    struct v8x_template *out)
{
    if (!source || !out || !source->batches || !source->count ||
        source->count > V8X_EXPERTS) return V8X_INVALID;
    struct v8x_template t;
    for (unsigned i = 0; i < source->count; ++i) {
        const struct v8x_batch *b = &source->batches[i];
        if (!b->ops || !b->down_id) return V8X_INVALID;
        for (unsigned j = 0; j < V8X_BANDS; ++j) {
            const struct v8x_op *o = &b->ops[j];
            if (o->role > V8A_UP || o->row_start >= 512 || o->row_start % 64)
                return V8X_INVALID;
            unsigned k = o->role * 8 + o->row_start / 64;
            if (i && t.band[j] != k) return V8X_EDGE;
            t.band[j] = (uint8_t)k;
        }
    }
    if (!valid_order(&t)) return V8X_EDGE;
    *out = t;
    return V8X_OK;
}

static bool has_ids(uint32_t first, unsigned count)
{
    return first && count - 1 <= UINT32_MAX - first;
}

enum v8x_result v8x_bind_live(struct v8x_plan *out, struct v8x_storage *s,
    const struct v8x_template *order, const struct v8x_live *live,
    const struct v8x_grant *g, unsigned ram, struct v8x_first_ids ids,
    const struct v8x_callbacks *cb, void *ctx)
{
    if (!out) return V8X_INVALID;
    *out = (struct v8x_plan){0};
    if (!s || !cb || !cb->lookup) return V8X_INVALID;
    if (!valid_order(order)) return V8X_EDGE;
    if (!live || !live->prepared_id || !live->routes || !live->position_ids ||
        !live->positions || live->positions > V8X_TILE) return V8X_ROUTE;
    if (!g || g->staged || !g->ram || g->rams > V8A_SLOTS || ram >= g->rams ||
        !g->ram[ram].addr || ((uintptr_t)g->ram[ram].addr & 15u) ||
        g->ram[ram].capacity < 28672 || !g->image_bytes || g->image_bytes % 512)
        return V8X_GRANT;

    unsigned layer = live->routes[0].layer;
    uint32_t members[V8X_EXPERTS] = {0};
    unsigned groups = 0;
    for (unsigned t = 0; t < live->positions; ++t) {
        if (layer >= 12 || live->routes[t].layer != layer ||
            (t && live->position_ids[t-1] >= live->position_ids[t])) return V8X_ROUTE;
        for (unsigned r = 0; r < V8X_RANKS; ++r) {
            unsigned e = live->routes[t].expert[r];
            if (e >= V8X_EXPERTS || (members[e] & (1u << t))) return V8X_ROUTE;
            if (!members[e]) ++groups;
            members[e] |= 1u << t;
        }
    }
    unsigned requests = groups * V8X_BANDS;
    /* Reserve the combine operation too, as in Sim's BASE dictionary. */
    if (UINT32_MAX - live->prepared_id < groups * (V8X_BANDS + 2) + 1 ||
        !has_ids(ids.request, requests) || !has_ids(ids.packet, requests) ||
        !has_ids(ids.lease, requests) ||
        !has_ids(ids.consumer, live->positions * V8X_RANKS * V8X_BANDS))
        return V8X_INVALID;

    uint32_t previous = live->prepared_id;
    unsigned batch = 0, used = 0;
    for (unsigned e = 0; e < V8X_EXPERTS; ++e) {
        if (!members[e]) continue;
        unsigned start = used;
        for (unsigned t = 0; t < live->positions; ++t) {
            if (!(members[e] & (1u << t))) continue;
            unsigned rank = 0;
            while (live->routes[t].expert[rank] != e) ++rank;
            s->consumers[used++] = (struct v8x_consumer){
                live->position_ids[t], (uint8_t)t, (uint8_t)rank
            };
        }
        unsigned n = used - start;
        const uint32_t origin = previous;
        for (unsigned j = 0; j < V8X_BANDS; ++j) {
            unsigned k = order->band[j], index = batch * V8X_BANDS + k;
            enum v8a_role role = k < 8 ? V8A_GATE : V8A_UP;
            unsigned row = (k % 8) * 64;
            struct v8a_band b;
            if (!cb->lookup(ctx, layer, role, e, row, &b) || b.payload ||
                b.format != 1 || b.cols != 768 || b.rows != 64 ||
                b.valid != 28416 || b.padded != 28672 ||
                (uint64_t)b.sector * V8A_SECTOR + b.padded > g->image_bytes)
                return V8X_EXTENT;
            /* Canonical IDs depend on the live set and position order, never
             * execution permutation. Only predecessor follows issue order. */
            struct v8x_op *o = &s->ops[batch][j];
            *o = (struct v8x_op){
                .op_id=origin + 1 + k, .request_id=ids.request + index,
                .packet_id=ids.packet + index, .lease_id=ids.lease + index,
                .first_consumer_id=ids.consumer + start * V8X_BANDS + k*n,
                .predecessor=previous, .image_offset=b.sector * V8A_SECTOR,
                .valid_bytes=b.valid, .backing_bytes=b.padded,
                .row_start=(uint16_t)row, .role=(uint8_t)role, .ram=(uint8_t)ram
            };
            previous = o->op_id;
        }
        uint32_t drain = origin + V8X_BANDS + 1;
        s->batches[batch] = (struct v8x_batch){
            .consumers=s->consumers + start, .ops=s->ops[batch],
            .drain_after=previous, .drain_id=drain, .down_after=drain,
            .down_id=drain + 1, .expert=(uint8_t)e, .count=(uint8_t)n
        };
        previous = drain + 1;
        ++batch;
    }
    *out = (struct v8x_plan){s->batches, live->prepared_id, previous,
                             layer, live->positions, groups};
    return V8X_OK;
}
/* packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79 */
