#define G3_RING_REGIONS 1
/* X5 v6 copy of X5 v4 x5v4_chain.h with `sd_hold`: while set, neither the ISR nor a poll issues a new load
 * (an Engram SD job owns the PI bus), and `w7_chain_stalled` does not call that a stall. Same pure state machine.
 * P5 interrupt-chained ring: the pure state machine. `isr` runs from the PI-completion interrupt, `poll` from the main
 * thread (interrupts masked by the caller) and is the fallback when the interrupt was late, lost, or the slot only became
 * free after the completion. Both finish a completed DMA and issue the next queued load when its slot is free, so exactly
 * one DMA is ever in flight. Hardware is reached only through `w7_chain_hw` so test_x5v6_sched.c can drive the same code
 * with random interrupt timing. Shared words are volatile single-word values (a MIPS sw/lw cannot tear). */
#ifndef X5V6_CHAIN_H
#define X5V6_CHAIN_H
#include <stdbool.h>
#include <stdint.h>
#include "x5v6_ring_sched.h"

/* Optional observer: timestamps are supplied by the observer at the call
 * site. COMPLETE is software-observed PI idle, not the physical bus edge.
 * Calls execute under the existing chain lock, including in the PI ISR. */
enum { W7_EDGE_SHARED_ISSUE = 1, W7_EDGE_EXPERT_ISSUE,
       W7_EDGE_SHARED_COMPLETE, W7_EDGE_EXPERT_COMPLETE,
       W7_EDGE_NO_ISSUE, W7_EDGE_PHASE3_ENTER, W7_EDGE_PHASE3_EXIT,
       W7_EDGE_SHARED_ELIGIBLE, W7_EDGE_EXPERT_ELIGIBLE };
enum { W7_NO_PENDING = 1, W7_NO_STOPPED, W7_NO_SD_HOLD,
       W7_NO_ALL_ISSUED, W7_NO_SLOT, W7_NO_HW_REFUSED,
       W7_NO_EXPERT_DEFERRED, W7_NO_EXPERT_SLOT };
#ifndef W7_CHAIN_OBSERVE
#define W7_CHAIN_OBSERVE(event, id, detail) ((void)0)
#endif

typedef struct {
    void *hw;
    bool (*dma_start)(void *hw, uint64_t k);   /* false defers issue if either PI busy bit is set */
    bool (*dma_busy)(void *hw);                /* PI DMA|IO-busy bits */
    void (*dma_done)(void *hw, uint64_t k);    /* post-fence work for load k: cache invalidate, timing */
    bool (*dma_second)(void *hw, uint64_t k); /* optional routed expert DMA into SAME slot */
} w7_chain_hw;

typedef struct {
    ring_sched ring;
    volatile uint32_t pending, in_flight, max_in_flight, stopped;
    volatile uint32_t sd_hold;                 /* SD job pending/running: no new PI DMA may be issued */
    volatile uint32_t finalized;               /* loads whose data the CPU may read: ids < finalized */
    volatile uint32_t pending_k, next_load;
    volatile uint32_t dma_phase;  /* 0=shared, 1=expert, 2=expert deferred, 3=old expert live */
    uint32_t total_loads, isr_issued, poll_issued, isr_completed, poll_completed, isr_stale;
} w7_chain;

static inline void w7_chain_init(w7_chain *c, uint32_t total_loads) {
    ring_init(&c->ring);
    c->pending = c->in_flight = c->max_in_flight = c->stopped = c->sd_hold = 0;
    c->finalized = c->pending_k = c->next_load = c->dma_phase = 0;
    c->total_loads = total_loads;
    c->isr_issued = c->poll_issued = c->isr_completed = c->poll_completed = c->isr_stale = 0;
}
static inline bool w7_chain_issue(w7_chain *c, const w7_chain_hw *h) {
    uint32_t k = c->next_load;
#ifdef W7_CHAIN_TRACE_EDGES
    W7_CHAIN_OBSERVE(W7_EDGE_SHARED_ELIGIBLE, k, 0);
#endif
    if (!h->dma_start(h->hw, k)) return false;
    W7_CHAIN_OBSERVE(W7_EDGE_SHARED_ISSUE, k, 0);
    c->pending_k = k; c->next_load = k + 1;
    c->pending = 1; c->dma_phase = 0;
    if (++c->in_flight > c->max_in_flight) c->max_in_flight = c->in_flight;
    return true;
}
static inline void w7_chain_complete(w7_chain *c, const w7_chain_hw *h) {
    uint32_t k = c->pending_k;
    h->dma_done(h->hw, k);                     /* before the CPU can see finalized > k */
    c->in_flight--; c->pending = 0; c->finalized = k + 1;
}
static inline bool w7_chain_may_issue(const w7_chain *c) {
    return !c->stopped && !c->sd_hold && ring_may_issue(&c->ring, c->next_load, c->total_loads, c->pending);
}
/* True only if load k can never finalize: nothing pending, nothing issuable, k unfinalized. finalized is read last: the
 * ISR can complete k between the caller's `finalized <= k` test and the pending read, and the last load leaves
 * pending=0 with nothing to issue. */
/* The held PI DMA has completed; the ISR cannot issue the next while held. */
static inline bool w7_chain_sd_gap_ready(const w7_chain *c) {
    return c->sd_hold && !c->pending;
}
static inline bool w7_chain_stalled(const w7_chain *c, uint32_t k) {
    return !c->pending && !c->sd_hold && !w7_chain_may_issue(c) && c->finalized <= k;
}
/* The two sequential PI DMAs are one logical ring load. Never finalize or
 * free the slot between shared and expert, even if the second start is deferred
 * by another PI owner. The extra transfer is issued from ISR when possible. */
static inline bool w7_chain_advance(w7_chain *c, const w7_chain_hw *h) {
    /* phase 2/3 is a retry, not a second completion. */
    if (c->dma_phase == 0)
        W7_CHAIN_OBSERVE(W7_EDGE_SHARED_COMPLETE, c->pending_k, 0);
    else if (c->dma_phase == 1)
        W7_CHAIN_OBSERVE(W7_EDGE_EXPERT_COMPLETE, c->pending_k, 0);
    if (h->dma_second && c->dma_phase != 1) {
#ifdef G3_RING_REGIONS
        /* A finished shared transfer may have reused the front while the old
         * expert still runs. Keep the load pending and do not expose it. */
        if (!ring_slot_free(&c->ring, c->pending_k)) {
#ifdef W7_CHAIN_TRACE_EDGES
            if (c->dma_phase != 3)
                W7_CHAIN_OBSERVE(W7_EDGE_PHASE3_ENTER, c->pending_k, 0);
#endif
            c->dma_phase = 3;
            return false;
        }
#ifdef W7_CHAIN_TRACE_EDGES
        if (c->dma_phase == 3) {
            W7_CHAIN_OBSERVE(W7_EDGE_PHASE3_EXIT, c->pending_k, 0);
        }
#endif
#endif
#ifdef W7_CHAIN_TRACE_EDGES
        W7_CHAIN_OBSERVE(W7_EDGE_EXPERT_ELIGIBLE, c->pending_k, 0);
#endif
        if (h->dma_second(h->hw, c->pending_k)) {
            W7_CHAIN_OBSERVE(W7_EDGE_EXPERT_ISSUE, c->pending_k, 0);
            c->dma_phase = 1;
        }
        else c->dma_phase = 2;
        return false;
    }
    w7_chain_complete(c, h);
    return true;
}
/* Called only at an issue decision, not continuously: it identifies the
 * observed reason at that point, not a complete ready-since interval. */
static inline void w7_chain_observe_no_issue(const w7_chain *c, bool refused) {
    (void)c; (void)refused;
    W7_CHAIN_OBSERVE(W7_EDGE_NO_ISSUE, c->next_load,
        refused ? W7_NO_HW_REFUSED :
        c->pending && c->dma_phase == 3 ? W7_NO_EXPERT_SLOT :
        c->pending && c->dma_phase == 2 ? W7_NO_EXPERT_DEFERRED :
        c->pending ? W7_NO_PENDING :
        c->stopped ? W7_NO_STOPPED : c->sd_hold ? W7_NO_SD_HOLD :
        c->next_load >= c->total_loads ? W7_NO_ALL_ISSUED : W7_NO_SLOT);
}
/* PI completion interrupt. Returns true if it issued a load. */
static inline bool w7_chain_isr(w7_chain *c, const w7_chain_hw *h) {
    if (!c->pending || h->dma_busy(h->hw)) { c->isr_stale++; return false; }
    if (!w7_chain_advance(c, h)) return false;
    c->isr_completed++;
    bool eligible = w7_chain_may_issue(c);
    if (eligible && w7_chain_issue(c, h)) { c->isr_issued++; return true; }
    w7_chain_observe_no_issue(c, eligible);
    return false;
}
/* Main-thread poll point (caller masks interrupts around it). */
static inline void w7_chain_poll(w7_chain *c, const w7_chain_hw *h) {
    if (c->pending && !h->dma_busy(h->hw)) {
        if (w7_chain_advance(c, h)) c->poll_completed++;
    }
    bool eligible = w7_chain_may_issue(c);
    if (eligible && w7_chain_issue(c, h)) c->poll_issued++;
    else w7_chain_observe_no_issue(c, eligible);
}
#endif
