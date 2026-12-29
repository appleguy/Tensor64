#ifndef T64_PACKED_TRACE_H
#define T64_PACKED_TRACE_H
#include <stdbool.h>
#include <stdint.h>

/* One producer, one decision. No allocator, clock read, IO or MMIO here.
 * Numbers are local to this header. TSV sends the stable symbolic names. */
#define TPE_PHASES(X) X(other) X(embedding) X(q) X(k) X(v) X(o) X(attention_fold) \
    X(routing) X(gate) X(up) X(down) X(activation) X(combine) X(final_norm) \
    X(head_projection) X(head_selection) X(output) X(norm) X(prepare)
#define TPE_EVENTS(X) X(phase_begin) X(phase_end) X(work_begin) X(work_end) \
    X(control_begin) X(control_end) X(wait_begin) X(wait_end) X(idle_begin) \
    X(idle_end) X(dispatch) X(busy_sample) X(completion_observed) X(join) \
    X(issue) X(status_sample) X(ready_observed) X(restore) X(handback) \
    X(acquire) X(publish) X(first_use) X(last_use) X(release) X(dependency) \
    X(fanout) X(offer) X(accept) X(reject) X(cancel) X(drain) X(failure) \
    X(project_begin) X(project_end) X(sdk_begin) X(sdk_end)
#define TPE_RAILS(X) X(cpu) X(sp) X(sp_dma) X(sd) X(pi) X(cart) X(rdram) \
    X(sdk) X(fixture) X(reader)
#define TPE_CAUSES(X) X(none) X(unknown) X(sd_ready) X(pi_idle) X(pi_handback) \
    X(sp_completion) X(sp_dma_idle) X(cart_lease) X(rdram_lease) X(sp_lease) \
    X(route_pending) X(dependency) X(no_grant) X(no_ready_work) X(queue_full) \
    X(buffer_full) X(input_pending) X(output_pending) X(kernel_switch) \
    X(drain) X(poll) X(timeout) X(read_error) X(project_error) X(route_changed) \
    X(cancelled) X(fallback) X(sdk_return) X(profile_restore) X(cache_maintenance) \
    X(sd_busy) X(pi_busy) X(consumer_pending)
#define TPE_PHASE(x) TPE_PHASE_##x,
#define TPE_EVENT(x) TPE_##x,
#define TPE_RAIL(x) TPE_RAIL_##x,
#define TPE_CAUSE(x) TPE_CAUSE_##x,
enum tpe_phase { TPE_PHASES(TPE_PHASE) TPE_PHASE_COUNT };
enum tpe_event { TPE_EVENTS(TPE_EVENT) TPE_EVENT_COUNT };
enum tpe_rail  { TPE_RAILS(TPE_RAIL) TPE_RAIL_COUNT };
enum tpe_cause { TPE_CAUSES(TPE_CAUSE) TPE_CAUSE_COUNT };
#undef TPE_PHASE
#undef TPE_EVENT
#undef TPE_RAIL
#undef TPE_CAUSE

/* IDs are one based in separate per-decision dictionaries. 0 means absent.
 * A lease ID denotes a lifetime, not a reusable physical slot. */
struct tpe_key {
    uint32_t op_id, request_id, packet_id, lease_id, consumer_id;
    uint8_t phase, layer;                 /* UINT8_MAX for no layer */
};
struct tpe_row {
    uint64_t count;                       /* relative to origin_count */
    struct tpe_key key;
    uint32_t detail;                      /* dependency ID, status, etc. */
    uint8_t event, rail, cause;
};
struct tpe_trace {
    struct tpe_row *rows;
    uint64_t origin_count, last, lost;
    uint32_t hz, decision, capacity, emitted;
    enum tpe_cause terminal;
    bool sealed, clock_error;
};

static inline bool tpe_begin(struct tpe_trace *t, struct tpe_row *rows,
                             uint32_t capacity, uint32_t decision,
                             uint64_t origin_count, uint32_t hz)
{
    if (!t || (!rows && capacity) || !hz) return false;
    *t = (struct tpe_trace){ .rows=rows, .capacity=capacity, .decision=decision,
        .origin_count=origin_count, .last=origin_count, .hz=hz };
    return true;
}

/* For raw Count32 only. Sample in order, strictly less than 2^32 ticks
 * apart, including gaps with no events. Use native 64-bit tick() otherwise. */
static inline uint64_t tpe_extend(struct tpe_trace *t, uint32_t sample)
{
    t->last += (uint32_t)(sample - (uint32_t)t->last);
    return t->last;
}

/* t == NULL disables logging. Caller retains all resource ownership on loss.
 * Emit once per consumer with the same request/lease and a new consumer_id.
 * Never convert a dropped event into a reader failure. */
static inline bool tpe_emit(struct tpe_trace *t, uint64_t now,
                            const struct tpe_key *key, enum tpe_event event,
                            enum tpe_rail rail, enum tpe_cause cause, uint32_t detail)
{
    if (!t || t->sealed) return false;
    if (now < t->last) t->clock_error = true;
    t->last = now;
    if (t->emitted == t->capacity || t->clock_error) {
        if (t->lost != UINT64_MAX) ++t->lost;
        return false;
    }
    t->rows[t->emitted++] = (struct tpe_row){ now - t->origin_count, *key,
        detail, (uint8_t)event, (uint8_t)rail, (uint8_t)cause };
    return true;
}

/* End of timed region. On failure keep terminal reason even on overflow. */
static inline void tpe_finish(struct tpe_trace *t, enum tpe_cause terminal)
{
    if (t && !t->sealed) {
        t->terminal = terminal;
        t->sealed = true;
    }
}

static inline bool tpe_complete(const struct tpe_trace *t)
{
    return t && t->sealed && !t->lost && t->terminal == TPE_CAUSE_none;
}

/* Optional post-handback formatter in packed_trace.c. Strings are nonempty
 * TSV-safe manifest references. Write returns 0 on success, nonzero on error. */
struct tpe_identity {
    const char *plan_id, *rom_pin, *manifest_id, *grant_id, *profile_id;
    const char *prompt_id, *history_id, *input_id, *output_id, *clock_id;
};
typedef int (*tpe_write_fn)(void *ctx, const char *data, unsigned length);
bool tpe_export_tsv(const struct tpe_trace *t, bool handback_confirmed,
                    const struct tpe_identity *id, tpe_write_fn write, void *ctx);
#endif
/* packed-emitter · Codex GPT-6 · 01a2bfff-2bdd-7d91-a448-e3a175253fd0 · trial-r79 */
