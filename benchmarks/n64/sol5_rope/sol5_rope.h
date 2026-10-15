#ifndef SOL5_ROPE_H
#define SOL5_ROPE_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    SOL5_ROPE_HEAD_DIM = 64,
    SOL5_ROPE_HALF_DIM = 32,
    SOL5_ROPE_MAX_HEADS = 8
};

/*
 * Fixed contract for the portable integer reference:
 *   - heads is 2 or 8; x is contiguous [heads][64].
 *   - cos_q15 and sin_q15 have 32 signed Q15 entries each. For every pair,
 *     the VU-rounded Q15 norm c*c+s*s must be in [32700,32800].
 *   - A per-head exponent E=max(floor(log2(abs(x))))+1 is used, except an
 *     all-zero/subnormal head uses E=0. Normal x exponents must be in [-12,14].
 *     Subnormals round to zero. RNE conversion to signed Q14 must fit
 *     [-16384,16384]; an unrepresentable value rejects the whole vector.
 *   - Each product is VU VMULF: floor((a*b+16384)/32768), saturated to
 *     int16. Then out[j]=xq[j]*c[j]-xq[j+32]*s[j] and
 *     out[j+32]=xq[j+32]*c[j]+xq[j]*s[j], with signed 16-bit saturation.
 *   - Output fixed values are exactly restored to binary32 by multiplying by
 *     2^(E-14), using integer exponent packing. Invalid input leaves output
 *     and optional head_exponents unchanged.
 *
 * out must not overlap x/cos_q15/sin_q15. The target wrapper additionally
 * requires every buffer to be 8-byte aligned for SP DMA.
 */
bool sol5_rope_ref_fixed(const float *x, const int16_t *cos_q15,
                         const int16_t *sin_q15, unsigned heads, float *out,
                         int16_t *head_exponents);

/* Continuous FP32 oracle using the provided Q15 trigonometric values. */
bool sol5_rope_ref_float(const float *x, const int16_t *cos_q15,
                         const int16_t *sin_q15, unsigned heads,
                         double *out);

#ifdef __cplusplus
}
#endif

#endif
