#include <stdint.h>

/* The caller supplies one layer's current fanout and acknowledged carry.
 * A replaced prior slot still belongs to the reader until release succeeds. */
static inline void mr_choose(const unsigned fan[24], const uint8_t *prior,
                             uint8_t *next, unsigned count)
{
    uint8_t saved[4];
    if (count < 2 || count > 4) return;
    for (unsigned i = 0; i < count; ++i) saved[i] = prior[i];
    uint32_t used = 0;
    for (unsigned i = 0; i < count; ++i) {
        const unsigned id = saved[i];
        next[i] = 24;
        if (id < 24 && fan[id]) {
            next[i] = (uint8_t)id;
            used |= 1u << id;
        }
    }
    for (unsigned i = 0; i < count; ++i) {
        if (next[i] < 24) continue;
        unsigned best = 24;
        for (unsigned id = 0; id < 24; ++id) {
            if (!fan[id] || (used & (1u << id))) continue;
            if (best == 24 || fan[id] > fan[best]) best = id;
        }
        if (best < 24) {
            next[i] = (uint8_t)best;
            used |= 1u << best;
        } else {
            next[i] = saved[i];
        }
    }
}

/* Author · packed-executor · Codex GPT-6.2 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79 */
