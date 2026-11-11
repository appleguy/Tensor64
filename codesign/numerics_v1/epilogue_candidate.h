/* Standalone candidate: not enabled in the G3 shared oracle or guest. */
#ifndef T64_EPILOGUE_CANDIDATE_H
#define T64_EPILOGUE_CANDIDATE_H
#include <stdbool.h>
#include <stdint.h>
#include <limits.h>
/* s32 Q6 dot * unsigned Q0.31 activation scale -> signed Q16.16.
 * Signed round-to-nearest, ties away from zero; overflow returns false. */
static inline bool t64_epilogue_q16(int32_t dot, uint32_t scale_q31, int32_t *out) {
    if (!out || scale_q31 > INT32_MAX) return false;
    int64_t product = (int64_t)dot * scale_q31;
    uint64_t mag = product < 0 ? (uint64_t)-product : (uint64_t)product;
    uint64_t rounded = (mag + (UINT64_C(1)<<20)) >> 21;
    if (rounded > (product < 0 ? UINT64_C(2147483648) : UINT64_C(2147483647))) return false;
    int64_t signed_result = product < 0 ? -(int64_t)rounded : (int64_t)rounded;
    *out = (int32_t)signed_result;
    return true;
}
#endif
