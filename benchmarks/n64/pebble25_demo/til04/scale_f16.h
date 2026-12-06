#ifndef SCALE_F16_H
#define SCALE_F16_H

/* Exact IEEE binary16 -> FP32 expansion, integer only, no FPU.
 *
 * The TIL04 pack stores each 8-row record's scale tail as 8 big-endian
 * FP16 words (16 bytes) instead of the TIL03 8 big-endian FP32 words (32
 * bytes).  The VR4300 recombine path must expand each half to the exact
 * FP32 the TIL03 pack held.  This header does that with integer shifts,
 * masks and branches only, returning the FP32 *bit pattern* so no FPU
 * type-punning is required; the caller reinterprets the bits when it needs
 * a float.  The logic is the same as the read-only reference
 * pb_half_from_be (pebble_internal.h:30-56) but returns bits, not a float.
 *
 * Host is big-endian (VR4300); a halfword load yields the value directly.
 * The byte-oriented expand16 below assembles each half big-endian so it is
 * byte-exact on any host.
 *
 * Evidence class: HOST (unit test) + ESTIMATE (VR4300 cycles).
 */

#include <stdint.h>

/* Expand one half (as a native uint16 value) to an FP32 bit pattern. */
static inline uint32_t f16_to_f32_bits(uint16_t h)
{
    uint32_t sign = (uint32_t)(h >> 15) & 1u;
    uint32_t exp  = (uint32_t)(h >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)h & 0x3FFu;

    if (exp == 0u) {
        if (mant == 0u) {
            return sign << 31;                 /* +/- zero */
        }
        /* subnormal half: normalize into a normal FP32 */
        exp = 127u - 15u + 1u;
        while ((mant & 0x400u) == 0u) {
            mant <<= 1;
            exp -= 1u;
        }
        mant &= 0x3FFu;
        return (sign << 31) | (exp << 23) | (mant << 13);
    }
    if (exp == 31u) {
        /* inf (mant==0) or nan (mant!=0): FP32 keeps the payload in the
         * high mantissa bits, quiet signalling preserved as in the pack. */
        return (sign << 31) | 0x7F800000u | (mant << 13);
    }
    /* normal half: rebias exponent by (127-15) and place mantissa */
    return (sign << 31) | ((exp + 127u - 15u) << 23) | (mant << 13);
}

/* Reinterpret an FP32 bit pattern as a float (only place a union is used). */
static inline float f32_bits_to_float(uint32_t u)
{
    union { uint32_t u; float f; } v;
    v.u = u;
    return v.f;
}

/* Expand a 16-byte big-endian FP16 tail (8 halves) into 8 FP32 bit
 * patterns in out[8].  No FPU, byte-exact on any host. */
static inline void scale_f16_expand16(const uint8_t *tail_be, uint32_t out[8])
{
    uint32_t i;
    for (i = 0u; i < 8u; i++) {
        uint16_t h = (uint16_t)(((uint16_t)tail_be[2u * i] << 8) |
                                 (uint16_t)tail_be[2u * i + 1u]);
        out[i] = f16_to_f32_bits(h);
    }
}

#endif /* SCALE_F16_H */