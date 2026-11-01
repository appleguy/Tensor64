/* Host/RSP shared reduction of packed 128-position value-command outputs. */
#ifndef T64_E2E_ATTENTION_PARTIALS_H
#define T64_E2E_ATTENTION_PARTIALS_H
#include <stdbool.h>
#include <stdint.h>
#include <limits.h>

/* Each command writes groups of eight low halfwords followed by eight high
 * halfwords. Parts are contiguous, each holding 64 signed 32-bit results.
 * Validate all sums before writing so failure leaves the destination intact. */
static inline bool e_reduce_value_partials(const uint16_t *raw, unsigned parts,
                                           int32_t out[64]) {
    if (!raw || !out || (parts != 1 && parts != 2)) return false;
    int32_t result[64];
    for (unsigned d = 0; d < 64; d++) {
        int64_t sum = 0;
        for (unsigned p = 0; p < parts; p++) {
            const uint16_t *group = raw + p * 128 + (d / 8) * 16;
            uint32_t bits = ((uint32_t)group[8 + d % 8] << 16) | group[d % 8];
            /* Avoid implementation-defined unsigned-to-signed conversion. */
            int64_t signed_value = bits <= INT32_MAX ? (int64_t)bits : (int64_t)bits - 4294967296LL;
            sum += signed_value;
        }
        if (sum < INT32_MIN || sum > INT32_MAX) return false;
        result[d] = (int32_t)sum;
    }
    for (unsigned d = 0; d < 64; d++) out[d] = result[d];
    return true;
}
#endif
