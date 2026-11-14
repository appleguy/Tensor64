#ifndef LEVER9_PRODUCER_H
#define LEVER9_PRODUCER_H
/* Export only after both staged writers are
 * quiescent, with interrupts disabled and the PI idle; used is not an IRQ
 * publication barrier. The sink must not access either writer concurrently. */
#include "probe.h"

enum l9_phase { L9_SHARED = 1, L9_Q = 2, L9_T = 3, L9_EXPERT = 4 };
enum l9_event { L9_ELIGIBLE = 1, L9_ISSUE = 2, L9_DONE = 3,
                L9_FINAL_READER = 4, L9_POLL = 5, L9_IRQ = 6, L9_IRQ_EXIT = 7 };
/* Stable wire key: load in bits 0..3, phase in 4..6, event in 7..9.
 * Bits 10..31 must be zero. Event IRQ has phase/load zero. */
static inline uint32_t l9_key(unsigned load, unsigned phase, unsigned event) {
    return (uint32_t)(load | (phase << 4) | (event << 7));
}
static inline int l9_valid_key(uint32_t key, int irq, int split) {
    unsigned load = key & 15u, phase = (key >> 4) & 7u, event = (key >> 7) & 7u;
    if (key >> 10) return 0;
    if (irq && load == 0 && phase == 0 && (event == L9_IRQ || event == L9_IRQ_EXIT)) return 1;
    return load < 10 && event >= L9_ELIGIBLE && event <= L9_POLL &&
        (phase == L9_EXPERT || (split ? (phase == L9_Q || phase == L9_T) : phase == L9_SHARED));
}
/* The staged caller samples tick and all three status registers before this
 * call for both arms. No status read may be optimized away in null mode. */
static inline int l9_emit(l9_probe *p, int irq, int split, uint32_t mode,
                          uint32_t token, uint32_t key, uint64_t tick,
                          uint32_t pi, uint32_t sp, uint32_t status) {
    if (!l9_valid_key(key, irq, split) || (mode != L9_NULL && mode != L9_STAMP)) return 0;
    if (irq) l9_irq_write(p, mode, token, key, tick, pi, sp, status);
    else l9_main_write(p, mode, token, key, tick, pi, sp, status);
    return 1;
}
/* Bounded export visits a stable snapshot. Caller establishes quiescence;
 * this function deliberately does not claim concurrent IRQ safety. */
typedef int (*l9_sink)(void *, int, const l9_record *);
static inline int l9_export_quiescent(const l9_probe *p, l9_sink sink, void *ctx) {
    uint32_t i;
    l9_record expanded;
    if (!sink || p->main.used > L9_MAIN_CAP || p->irq.used > L9_IRQ_CAP ||
        p->main.lost || p->irq.lost) return 0;
    for (i = 0; i < p->main.used; ++i) {
        l9_expand(&p->main.records[i], i, &expanded);
        if (!sink(ctx, 0, &expanded)) return 0;
    }
    for (i = 0; i < p->irq.used; ++i) {
        l9_expand(&p->irq.records[i], i, &expanded);
        if (!sink(ctx, 1, &expanded)) return 0;
    }
    return 1;
}
#endif
