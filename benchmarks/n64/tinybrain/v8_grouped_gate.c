#include "v8_grouped_gate.h"

enum { V8G_Q4 = 1 };

static bool valid_map(const struct v8_staged_extent *runs, size_t count, uint32_t sectors)
{
    uint32_t next = 0;
    if (!runs || !count) return false;
    for (size_t i = 0; i < count; ++i) {
        const struct v8_staged_extent *r = &runs[i];
        if (r->file_sector != next || !r->sectors || r->sectors > sectors - next ||
            r->sectors - 1 > UINT32_MAX - r->lba)
            return false;
        next += r->sectors;
    }
    return next == sectors;
}

static bool map_band(const struct v8_staged_extent *runs, size_t count,
                     uint32_t sector, uint32_t *lba)
{
    uint32_t remaining = V8G_BAND_SECTORS;
    for (size_t i = 0; i < count; ++i) {
        const struct v8_staged_extent *r = &runs[i];
        if (sector >= r->file_sector + r->sectors) continue;
        uint32_t within = sector - r->file_sector;
        uint32_t start = r->lba + within, available = r->sectors - within;
        if (remaining == V8G_BAND_SECTORS) *lba = start;
        else if (start != (uint64_t)*lba + V8G_BAND_SECTORS - remaining) return false;
        if (available >= remaining) return true;
        remaining -= available;
        sector += available;
    }
    return false;
}

static bool matches(const struct v8g_ticket *ticket, const struct v8x_op *op, unsigned i)
{
    return op && op->op_id == ticket->op && op->request_id == ticket->request &&
           op->packet_id == ticket->packet && op->lease_id == ticket->lease &&
           op->image_offset == ticket->offset && op->role == (i % 2 ? V8A_UP : V8A_GATE) &&
           op->row_start == i / 2 * 64 && op->valid_bytes == V8G_BAND_VALID &&
           op->backing_bytes == V8G_BAND_BACKING;
}

int v8g_begin(struct v8g_session *s, const struct v8g_ops *ops, void *context,
    const struct v8_staged_extent *runs, size_t count, uint32_t image_bytes,
    unsigned layer, const struct v8x_batch *batch, void *landing, size_t capacity, bool overlap)
{
    if (!s || s->active || !ops || !ops->lookup || !ops->begin || !ops->read ||
        !ops->finish || !landing || ((uintptr_t)landing & 15u) ||
        capacity < V8G_BAND_VALID || V8G_BAND_VALID - 1 > UINTPTR_MAX - (uintptr_t)landing ||
        layer >= 12 || !batch || !batch->count || !batch->ops || batch->expert >= V8X_EXPERTS ||
        !image_bytes || image_bytes % 512 || !valid_map(runs, count, image_bytes / 512))
        return -1;

    for (unsigned i = 0; i < V8X_BANDS; ++i) {
        const struct v8x_op *op = &batch->ops[i];
        enum v8a_role role = i % 2 ? V8A_UP : V8A_GATE;
        struct v8a_band b;
        struct v8g_ticket t = {op->op_id, op->request_id, op->packet_id, op->lease_id, op->image_offset, 0};
        if (!t.op || !t.request || !t.packet || !t.lease || !matches(&t, op, i) ||
            !ops->lookup(context, layer, role, batch->expert, i / 2 * 64, &b) ||
            b.payload || b.format != V8G_Q4 || b.cols != 768 || b.rows != 64 ||
            b.valid != V8G_BAND_VALID || b.padded != V8G_BAND_BACKING ||
            (uint64_t)b.sector * 512 != op->image_offset ||
            (uint64_t)op->image_offset + b.padded > image_bytes ||
            !map_band(runs, count, b.sector, &t.lba))
            return -1;
        for (unsigned j = 0; j < i; ++j) {
            const struct v8g_ticket *p = &s->ticket[j];
            if (t.op == p->op || t.request == p->request || t.packet == p->packet ||
                t.lease == p->lease ||
                ((uint64_t)t.lba < (uint64_t)p->lba + V8G_BAND_SECTORS &&
                 (uint64_t)p->lba < (uint64_t)t.lba + V8G_BAND_SECTORS))
                return -1;
        }
        s->ticket[i] = t;
        if (i % 4 < 2) s->list[i / 4 * 2 + i % 2] = t.lba;
        else if (t.lba != (uint64_t)s->ticket[i - 2].lba + V8G_BAND_SECTORS) return -1;
    }

    s->ops = ops;
    s->context = context;
    s->landing = landing;
    s->next = 0;
    s->held = s->fault = false;
    s->active = true;
    if (ops->begin(context, landing, s->list, overlap)) {
        s->fault = true;
        return -1;
    }
    return 0;
}

int v8g_read(struct v8g_session *s, const struct v8x_op *op, const void **payload)
{
    if (payload) *payload = NULL;
    if (!s || !s->active || s->fault) return -1;
    if (!payload || s->held || s->next >= V8X_BANDS ||
        !matches(&s->ticket[s->next], op, s->next) ||
        s->ops->read(s->context, s->ticket[s->next].lba, s->landing)) {
        s->fault = true;
        return -1;
    }
    s->held = true;
    *payload = s->landing;
    return 0;
}

int v8g_release(struct v8g_session *s, const struct v8x_op *op)
{
    if (!s || !s->active || s->fault) return -1;
    if (!s->held || !matches(&s->ticket[s->next], op, s->next)) {
        s->fault = true;
        return -1;
    }
    s->held = false;
    ++s->next;
    return 0;
}

int v8g_finish(struct v8g_session *s, bool sp_idle)
{
    if (!s || !s->active || !sp_idle) return -1;
    if (s->ops->finish(s->context)) {
        s->fault = true;
        return -1;
    }
    s->active = false;
    return !s->fault && !s->held && s->next == V8X_BANDS ? 0 : -1;
}
/* Author · codex-01a2bfbb-732b-7bc3-84a3-044559a411e2 · Codex GPT-6 · trial-dlq.12.45.24 */
