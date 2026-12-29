#ifndef T64_V8_STAGED_RUNNER_H
#define T64_V8_STAGED_RUNNER_H

#include "v8_prefetch_batch.h"

/* Default to a fixture. Rail names below describe protocol stages. */
enum v8s_source { V8S_FIXTURE, V8S_ROM_PI, V8S_SD_PI };
enum v8s_state {
    V8S_EMPTY, V8S_ENTRY, V8S_RUNNING, V8S_DRAIN, V8S_DONE, V8S_FAILED, V8S_CANCELLED
};
enum v8s_kind {
    V8S_ADMIT, V8S_SD_ISSUE, V8S_SD_SAMPLE, V8S_SD_READY,
    V8S_PI_ISSUE, V8S_PI_SAMPLE, V8S_PI_READY, V8S_CART_RELEASE,
    V8S_JOIN, V8S_OFFER, V8S_ACK, V8S_RAM_RELEASE, V8S_CHECKPOINT,
    V8S_BATCH_DRAIN, V8S_DOWN_DONE, V8S_FAILURE, V8S_ABORT_DRAIN,
    V8S_CART_CANCEL, V8S_RAM_CANCEL
};
struct v8s_event {
    enum v8s_source source;
    enum v8s_kind kind;
    const struct v8x_batch *batch;
    const struct v8x_op *op;             /* NULL for a boundary */
    struct v8a_ticket cart, ram;         /* generation 0 absent */
    uint32_t consumer_id;                /* 0 absent */
    enum v8a_poll sample;                /* only for *_SAMPLE */
    const struct v8p_report *report;     /* only for CHECKPOINT */
};
typedef void (*v8s_observer)(void *, const struct v8s_event *);

struct v8s_config {
    const struct v8x_plan *plan;          /* v8_lower_staged.py output */
    const struct v8x_live *live;          /* published route + preparation */
    const struct v8x_grant *grant;        /* exclusive staged storage */
    unsigned carts, rams;                 /* SYMBOL_carts, SYMBOL_rams */
    const struct v8a_ops *ops;
    void *backend;
    enum v8s_source source;
    v8s_observer observe;
    void *observer;
};

struct v8s_work {
    const struct v8x_op *op;
    const struct v8x_consumer *consumer;
    uint32_t consumer_id;
    struct v8p_use use;
};

struct v8s_runner {
    enum v8s_state state;
    struct v8s_config cfg;
    unsigned index, consumer, sd_index, pi_index;
    uint32_t cart_live, ram_live; /* observer bookkeeping only */
    struct v8a_ops wrapped;
    struct v8a_transport io;
    struct v8p policy;
    struct v8p_request requests[V8X_BANDS];
    struct v8a_ticket cart[V8X_BANDS], ram[V8X_BANDS];
    struct v8s_work active;
};

/* Zero-initialize once. Single caller, stable address, immutable inputs.
 * No I/O in init. ENTRY waits for route_id or previous completed down_id.
 * Last down acknowledgment enters DONE. */
enum v8x_result v8s_init(struct v8s_runner *, const struct v8s_config *);
bool v8s_admit(struct v8s_runner *, uint32_t completed_id);
/* RUNNING only. One checkpoint. READY offers exactly one projection.
 * WAIT permits more progress, including while a prior work item is held. */
enum v8a_result v8s_step(struct v8s_runner *, uint32_t ready_tiles,
                          struct v8s_work *out);
/* Report READY only after final CPU and SP reads/fold for this work.
 * WAIT retains the offer. ERROR latches failure for v8s_abort. */
bool v8s_finish(struct v8s_runner *, const struct v8s_work *, enum v8a_result result);
/* DRAIN only. Supply actual consumer drain result. READY enters ENTRY. */
bool v8s_drained(struct v8s_runner *, enum v8a_result result);
/* Cancel or recover. Retry WAIT, signal idle only with independent
 * consumer retirement. READY means drained cancellation, never success. */
enum v8a_result v8s_abort(struct v8s_runner *, bool consumers_idle);

#endif
/* Codex GPT-6 · 01a2bfff-4f15-7981-bd5b-7fcc6dfe70c3 · trial-r79 */
