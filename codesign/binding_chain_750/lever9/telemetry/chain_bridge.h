#ifndef LEVER9_CHAIN_BRIDGE_H
#define LEVER9_CHAIN_BRIDGE_H
/* Include after the generated x5v6_chain.h. The caller supplies explicit
 * main/IRQ context and samples all status registers for both modes. Absolute
 * load k, not current CPU token, identifies prefetched transfers. */
#include "producer.h"
static inline int l9_chain_event(l9_probe *p, int irq, int split, uint32_t mode,
                                 uint32_t event, uint32_t k, uint64_t tick,
                                 uint32_t pi, uint32_t sp, uint32_t mi) {
    uint32_t position = k / 10u, load = k % 10u, phase, kind;
    if (position < 127u || position >= 255u) return 1;
    switch (event) {
    case W7_EDGE_SHARED_ELIGIBLE: phase = split ? L9_Q : L9_SHARED; kind = L9_ELIGIBLE; break;
    case W7_EDGE_SHARED_ISSUE: phase = split ? L9_Q : L9_SHARED; kind = L9_ISSUE; break;
    case W7_EDGE_SHARED_COMPLETE: phase = split ? L9_T : L9_SHARED; kind = L9_DONE; break;
    case W7_EDGE_EXPERT_ELIGIBLE: phase = L9_EXPERT; kind = L9_ELIGIBLE; break;
    case W7_EDGE_EXPERT_ISSUE: phase = L9_EXPERT; kind = L9_ISSUE; break;
    case W7_EDGE_EXPERT_COMPLETE: phase = L9_EXPERT; kind = L9_DONE; break;
#ifdef L9_SPLIT_CHAIN
    case W7_EDGE_QKV_COMPLETE:
        if (!split) return 0;
        /* Q completion is the observed first opportunity to start T. A tail
         * start can still refuse and be retried; this is not a PI issue. */
        if (!l9_emit(p, irq, split, mode, position - 127u,
                     l9_key(load, L9_Q, L9_DONE), tick, pi, sp, mi)) return 0;
        return l9_emit(p, irq, split, mode, position - 127u,
                       l9_key(load, L9_T, L9_ELIGIBLE), tick, pi, sp, mi);
    case W7_EDGE_TAIL_ISSUE: if (!split) return 0; phase = L9_T; kind = L9_ISSUE; break;
#endif
    default: return 1; /* diagnostic/refusal, not a transfer event */
    }
    return l9_emit(p, irq, split, mode, position - 127u,
                   l9_key(load, phase, kind), tick, pi, sp, mi);
}
#endif
