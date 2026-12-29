#include "v8x_trace.h"

void v8xt_init(struct v8xt *w, struct tpe_trace *trace, v8xt_count_fn count,
               void *clock_ctx)
{
    *w = (struct v8xt){ .trace=trace, .count=count, .clock_ctx=clock_ctx };
}

enum tpe_cause v8xt_cause(enum v8x_result rc)
{
    switch (rc) {
    case V8X_OK:      return TPE_CAUSE_none;
    case V8X_ROUTE:   return TPE_CAUSE_route_changed;
    case V8X_GRANT:   return TPE_CAUSE_no_grant;
    case V8X_EDGE:    return TPE_CAUSE_dependency;
    case V8X_READ:    return TPE_CAUSE_read_error;
    case V8X_PROJECT: return TPE_CAUSE_project_error;
    case V8X_DRAIN:   return TPE_CAUSE_drain;
    default:          return TPE_CAUSE_unknown;
    }
}

static inline uint64_t stamp(struct v8xt *w)
{
    return w->count(w->clock_ctx);
}

static inline void record(struct v8xt *w, uint64_t now, enum tpe_event event,
                          enum tpe_rail rail, uint32_t detail)
{
    (void)tpe_emit(w->trace, now, &w->key, event, rail, TPE_CAUSE_none, detail);
}

void v8xt_observe(struct v8xt *w, enum tpe_event event, enum tpe_rail rail,
                  enum tpe_cause cause, uint32_t detail)
{
    if (w && w->active)
        (void)tpe_emit(w->trace, stamp(w), &w->key, event, rail, cause, detail);
}

void v8xt_wait(struct v8xt *w, bool begin, enum tpe_cause cause, uint32_t detail)
{
    v8xt_observe(w, begin ? TPE_wait_begin : TPE_wait_end, TPE_RAIL_cpu,
                  cause, detail);
}

static bool lookup(void *ctx, unsigned layer, enum v8a_role role,
                   unsigned expert, unsigned row, struct v8a_band *out)
{
    struct v8xt *w = ctx;
    /* Validation has no request custody. Preserve its single lookup. */
    return w->inner->lookup(w->inner_ctx, layer, role, expert, row, out);
}

static bool read_band(void *ctx, const struct v8x_batch *b, const struct v8x_op *o,
                      const void **payload)
{
    struct v8xt *w = ctx;
    w->key = (struct tpe_key){ o->op_id, o->request_id, o->packet_id, o->lease_id,
        0, o->role == V8A_GATE ? TPE_PHASE_gate : TPE_PHASE_up, w->key.layer };
    uint64_t now = stamp(w);
    record(w, now, TPE_phase_begin, TPE_RAIL_reader, 0);
    record(w, now, TPE_dependency, TPE_RAIL_reader, w->route);
    if (o->predecessor != w->route)
        record(w, now, TPE_dependency, TPE_RAIL_reader, o->predecessor);
    /* Logical claim on the executor's exclusive landing. The callback
     * may contain several transfers, or none. No device issue is inferred. */
    record(w, now, TPE_acquire, TPE_RAIL_rdram, o->ram);
    record(w, stamp(w), TPE_issue, TPE_RAIL_reader, o->image_offset);
    w->active = true;
    bool ok = w->inner->read(w->inner_ctx, b, o, payload);
    w->active = false;
    /* Mirror the executor's pointer check only to suppress false publication.
     * Return the original bool and leave the payload exactly as delivered. */
    if (ok && *payload == w->grant->ram[o->ram].addr) {
        now = stamp(w);
        record(w, now, TPE_join, TPE_RAIL_reader, o->backing_bytes);
        record(w, now, TPE_publish, TPE_RAIL_rdram, o->valid_bytes);
        record(w, now, TPE_fanout, TPE_RAIL_reader, b->count);
    }
    return ok;
}

static bool project(void *ctx, const struct v8x_batch *b, const struct v8x_op *o,
                    unsigned i, const void *payload)
{
    struct v8xt *w = ctx;
    w->key.consumer_id = o->first_consumer_id + i;
    uint64_t now = stamp(w);
    if (!i) record(w, now, TPE_first_use, TPE_RAIL_rdram, o->ram);
    record(w, now, TPE_project_begin, TPE_RAIL_reader, b->consumers[i].position_id);
    w->active = true;
    bool ok = w->inner->project(w->inner_ctx, b, o, i, payload);
    w->active = false;
    if (ok) {
        now = stamp(w);
        record(w, now, TPE_project_end, TPE_RAIL_reader, b->consumers[i].rank);
        if (i+1 == b->count) record(w, now, TPE_last_use, TPE_RAIL_rdram, o->ram);
    }
    return ok;
}

static bool release(void *ctx, const struct v8x_op *o)
{
    struct v8xt *w = ctx;
    w->key.consumer_id = 0;
    w->active = true;
    bool ok = w->inner->release(w->inner_ctx, o);
    w->active = false;
    if (ok) {
        uint64_t now = stamp(w);
        record(w, now, TPE_release, TPE_RAIL_rdram, o->ram);
        record(w, now, TPE_phase_end, TPE_RAIL_reader, 0);
    }
    return ok;
}

static bool batch_call(struct v8xt *w, const struct v8x_batch *b, bool is_down)
{
    w->key = (struct tpe_key){
        .op_id=is_down ? b->down_id : b->drain_id, .layer=w->key.layer,
        .phase=is_down ? TPE_PHASE_down : TPE_PHASE_other
    };
    uint64_t now = stamp(w);
    record(w, now, TPE_dependency, TPE_RAIL_reader,
           is_down ? b->down_after : b->drain_after);
    record(w, now, TPE_phase_begin, TPE_RAIL_reader, b->expert);
    w->active = true;
    bool ok = (is_down ? w->inner->down : w->inner->drain)(w->inner_ctx, b);
    w->active = false;
    if (ok) {
        now = stamp(w);
        if (!is_down) record(w, now, TPE_drain, TPE_RAIL_reader, b->expert);
        record(w, now, TPE_phase_end, TPE_RAIL_reader, b->expert);
    }
    return ok;
}

static bool drain(void *ctx, const struct v8x_batch *b)
{
    return batch_call(ctx, b, false);
}

static bool down(void *ctx, const struct v8x_batch *b)
{
    return batch_call(ctx, b, true);
}

enum v8x_result v8xt_execute(struct v8xt *w, const struct v8x_plan *p,
    const struct v8x_live *live, const struct v8x_grant *g,
    const struct v8x_callbacks *cb, void *ctx)
{
    if (!w || !w->trace || !w->count || w->trace->sealed)
        return v8x_execute(p, live, g, cb, ctx);

    static const struct v8x_callbacks wrapped = {
        .lookup=lookup, .read=read_band, .project=project,
        .release=release, .drain=drain, .down=down
    };
    w->key = (struct tpe_key){ .layer=p && p->layer < 12 ? p->layer : UINT8_MAX };
    w->route = p ? p->route_id : 0;
    w->inner = cb;
    w->inner_ctx = ctx;
    w->grant = g;
    /* A replacement function must never hide a missing required callback. */
    bool valid = cb && cb->lookup && cb->read && cb->project && cb->release &&
                 cb->drain && cb->down;
    enum v8x_result rc = valid ? v8x_execute(p, live, g, &wrapped, w)
                               : v8x_execute(p, live, g, cb, ctx);
    if (rc != V8X_OK)
        (void)tpe_emit(w->trace, stamp(w), &w->key, TPE_failure, TPE_RAIL_reader,
                       v8xt_cause(rc), (uint32_t)rc);
    w->inner = 0;
    w->inner_ctx = 0;
    w->grant = 0;
    return rc;
}
/* packed-emitter · Codex GPT-6 · 01a2bfff-2bdd-7d91-a448-e3a175253fd0 · trial-r79 */
