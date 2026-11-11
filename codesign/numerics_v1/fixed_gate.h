/* Candidate router gate, not enabled in the production runtime.
 * Q8.8 logits -> lowest-index argmax and unsigned Q16.16 selected probability.
 * exp(-x) uses a Q24 table at 1/16 intervals, linearly interpolated. */
#ifndef T64_NUMERICS_FIXED_GATE_H
#define T64_NUMERICS_FIXED_GATE_H
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include "gate_table.h"

static inline uint32_t t64_gate_exp(unsigned delta) {
    if (delta > 4096u) return 0;
    unsigned index = delta >> 4, fraction = delta & 15u;
    uint32_t a = t64_gate_exp_q24[index];
    uint32_t b = t64_gate_exp_q24[index < 256 ? index + 1 : 256];
    return ((16u - fraction) * a + fraction * b + 8u) >> 4;
}

static inline bool t64_gate_fixed(const int16_t *logits, size_t n,
                                  uint8_t *selected, uint32_t *gate_q16) {
    if (!logits || !selected || !gate_q16 || n == 0 || n > 255) return false;
    size_t best = 0;
    for (size_t i = 1; i < n; ++i)
        if (logits[i] > logits[best]) best = i;
    uint32_t sum = 0;
    for (size_t i = 0; i < n; ++i)
        sum += t64_gate_exp((unsigned)((int32_t)logits[best] - logits[i]));
    /* One max term is exactly 2^24; 255 terms fit uint32. */
    *selected = (uint8_t)best;
    *gate_q16 = (uint32_t)(((UINT64_C(1) << 40) + sum / 2) / sum);
    return true;
}
#endif
