#ifndef T64_V8_PREFETCH_H
#define T64_V8_PREFETCH_H

#include "v8_async_transport.h"

/* One published tile, one layer. Plan order is binding. A request names
 * one live (position, rank) selecting the expert. All matching positions
 * consume that band in tile order. Zero slot mask means any granted slot. */
enum { V8P_POSITIONS = 32, V8P_EXPERTS = 24 };
struct v8p_request {
    uint32_t op_id;                 /* nonzero manifest ID */
    struct v8a_step step;
    unsigned position;
    unsigned cart_mask, ram_mask;
};

/* Exclusive ordinal limits from actually satisfied predecessor edges.
 * E.g. sd=1 admits request 0 only. positions applies to p->used (head).
 * Supply 0 for a closed edge. No inference from wall time or queue depth. */
struct v8p_ready {
    unsigned sd, pi, use;
    uint32_t positions;
};

enum v8p_reason {
    V8P_END, V8P_ISSUED, V8P_OFFERED, V8P_DEPENDENCY, V8P_SD_BUSY,
    V8P_PI_BUSY, V8P_CART_FULL, V8P_RAM_FULL, V8P_CONSUMER,
    V8P_NO_GRANT, V8P_FAULT, V8P_REASONS
};
struct v8p_action {
    uint32_t op_id;
    enum v8p_reason reason;
    struct v8a_ticket ticket;       /* destination on issue, RAM on offer */
};
struct v8p_use {
    struct v8p_action action;
    unsigned position, rank;
    bool first, last;
    struct v8a_band band;
    const void *payload;            /* non-NULL only on a new offer */
};
struct v8p_report {
    struct v8p_action sd, pi;
    struct v8p_use use;
};

/* Caller-owned, no heap. Only the transport changes slot custody.
 * Keep transport exclusive and initialized, plan and routes immutable. */
struct v8p {
    struct v8a_transport *io;
    const struct v8a_route *route;
    const struct v8p_request *plan;
    unsigned count, sent, copied, used;
    uint32_t members[V8P_EXPERTS], remaining;
    uint32_t next_padded, next_valid; /* cached only after SD eligibility */
    struct v8a_ticket cart[V8A_SLOTS], ram[V8A_SLOTS];
    const void *payload;
    struct v8a_band band;
    bool outstanding, stopped;
};

/* Bind only after all routes in this tile have been published. */
bool v8p_init(struct v8p *, struct v8a_transport *, const struct v8a_route *,
              unsigned positions, const struct v8p_request *, unsigned count);
/* One checkpoint. Returns false on terminal error. Each successful call
 * may issue one SD, one PI and offer one use. Keep pumping during a delay.
 * p->used == p->count signals completion. No hidden wait loop. */
bool v8p_pump(struct v8p *, struct v8p_ready, struct v8p_report *);
/* Acknowledge after project/fold and all readers of this use are done.
 * Never acknowledge a failed use. Keep the original offer until ack. */
bool v8p_finish(struct v8p *, const struct v8p_use *);
/* Terminal cancellation. Retry WAIT. Pass true only after consumer drain. */
enum v8a_result v8p_abort(struct v8p *, bool consumers_idle);

/* Attribute a supplied interval following one report. SD/PI pressure
 * buckets overlap, only an explicit exclusive wait enters wait[]. */
struct v8p_cost {
    uint64_t elapsed, sd[V8P_REASONS], pi[V8P_REASONS], wait[V8P_REASONS];
    unsigned unpriced;
};
bool v8p_charge(struct v8p_cost *, const struct v8p_report *,
                const uint64_t *ticks, bool exclusive_wait);

#endif
/* Codex GPT-6 · 01a2bfff-4f15-7981-bd5b-7fcc6dfe70c3 · trial-r79 */
