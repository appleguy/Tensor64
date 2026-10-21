/* W7 copy of heldout_x5_pingpong_v3/x5_ring_sched.h. Same decisions; the only change is that `finished[]` is a
 * volatile int32_t (single-word stores) instead of int64_t, so the PI-completion interrupt can read it while the main
 * thread retires a pass without a torn read. Load ids stay < 2^31 (768 loads).
 * Pure scheduling decisions for the x5g3 ring prefetch; no hardware access, host-testable (test_ring_sched.c).
 * A "load" is one layer transfer in first-use order across groups and tokens: load k = step*6 + group*2 + layer,
 * and it goes to slot k mod 3. A slot may be overwritten only once the previous occupant (load k-3) has finished
 * its last pass in its group. */
#ifndef X5V4_RING_SCHED_H
#define X5V4_RING_SCHED_H
#include <stdbool.h>
#include <stdint.h>

#define RING_SLOTS 3u
#define RING_LAYERS_PER_GROUP 2u
#define RING_LOADS_PER_STEP 6u
#define RING_LOOPS_PER_GROUP 2u

typedef struct {
    volatile int32_t finished[RING_SLOTS];   /* highest load id whose last pass has finished, per slot; -1 = none */
    bool prev_valid, prev_last;     /* the pass that started most recently, and whether it was its layer's last pass */
    uint64_t prev_load;
} ring_sched;

static inline void ring_init(ring_sched *r) {
    for (unsigned i = 0; i < RING_SLOTS; ++i) r->finished[i] = -1;
    r->prev_valid = r->prev_last = false; r->prev_load = 0;
}
static inline uint64_t ring_load_id(unsigned step, unsigned group, unsigned layer) {
    return (uint64_t)step * RING_LOADS_PER_STEP + group * RING_LAYERS_PER_GROUP + layer;
}
static inline unsigned ring_slot(uint64_t load) { return (unsigned)(load % RING_SLOTS); }
/* The previously started layer-pass has now completed. */
static inline void ring_retire_prev(ring_sched *r) {
    if (r->prev_valid && r->prev_last) {
        volatile int32_t *f = &r->finished[ring_slot(r->prev_load)];
        if ((int64_t)r->prev_load > (int64_t)*f) *f = (int32_t)r->prev_load;
    }
    r->prev_valid = false;
}
/* Call at the start of every layer-pass (loop = 0 or 1 within its group). Retires the previous pass first. */
static inline void ring_pass_start(ring_sched *r, unsigned step, unsigned group, unsigned loop, unsigned layer) {
    ring_retire_prev(r);
    r->prev_valid = true; r->prev_load = ring_load_id(step, group, layer);
    r->prev_last = loop + 1 == RING_LOOPS_PER_GROUP;
}
/* Call at the token-end hook, after the last layer-pass of a step. */
static inline void ring_token_end(ring_sched *r) { ring_retire_prev(r); }
static inline bool ring_slot_free(const ring_sched *r, uint64_t load) {
    return load < RING_SLOTS || r->finished[ring_slot(load)] >= (int64_t)load - (int64_t)RING_SLOTS;
}
/* Poll decision: issue the next queued load only if no DMA is pending, the queue is not exhausted, and its slot is free. */
static inline bool ring_may_issue(const ring_sched *r, uint64_t next_load, uint64_t total_loads, bool dma_pending) {
    return !dma_pending && next_load < total_loads && ring_slot_free(r, next_load);
}
#endif
