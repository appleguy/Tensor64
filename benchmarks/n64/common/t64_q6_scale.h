#ifndef T64_Q6_SCALE_H
#define T64_Q6_SCALE_H

#include <float.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

_Static_assert(FLT_RADIX == 2 && FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128 &&
               sizeof(float) == sizeof(uint32_t), "requires IEEE binary32");

/* Encode a GGML binary16 scale in units of 2^-24. On failure the caller
 * must retain the original scale path. Negative zero has no integer code. */
static inline bool t64_q6_scale_pack(uint16_t half_bits, int16_t *out)
{
    const bool negative = (half_bits & 0x8000u) != 0;
    const unsigned exp = (half_bits >> 10) & 31u;
    const unsigned frac = half_bits & 1023u;

    if (exp > 6 || half_bits == 0x8000u)
        return false;
    const unsigned units = exp ? (1024u + frac) << (exp - 1) : frac;
    if (units > (negative ? 32768u : 32767u))
        return false;
    *out = (int16_t)(negative ? -(int)units : (int)units);
    return true;
}

static inline bool t64_q6_scale_pack_le(const uint8_t *half_bytes, int16_t *out)
{
    return t64_q6_scale_pack((uint16_t)(half_bytes[0] | (half_bytes[1] << 8)), out);
}

/* Prepare once per activation slab. Integer bit operations make the test
 * independent of the FPU rounding and underflow modes. The result can be
 * subnormal on IEEE hosts. Use the VR4300 wrapper for the native fast path. */
static inline bool t64_q6_scale_prepare(float alpha, float *out)
{
    uint32_t bits;
    memcpy(&bits, &alpha, sizeof bits);
    const unsigned exp = (bits >> 23) & 255u;
    const uint32_t sign = bits & UINT32_C(0x80000000);
    const uint32_t frac = bits & UINT32_C(0x007fffff);

    if (exp == 255u || (exp == 0 && frac))
        return false;
    if (exp > 24) {
        bits -= UINT32_C(24) << 23;
    } else if (exp) {
        const unsigned shift = 25u - exp;
        const uint32_t significand = UINT32_C(0x00800000) | frac;
        if (significand & ((UINT32_C(1) << shift) - 1))
            return false;
        bits = sign | (significand >> shift);
    }
    memcpy(out, &bits, sizeof bits);
    return true;
}

/* Require a normal or signed-zero coefficient on VR4300. An input outside
 * this contract must use the original reference coefficient/reducer. */
static inline bool t64_q6_scale_prepare_vr4300(float alpha, float *out)
{
    uint32_t bits;
    memcpy(&bits, &alpha, sizeof bits);
    const unsigned exp = (bits >> 23) & 255u;
    if (exp <= 24 && (bits & UINT32_C(0x7fffffff)))
        return false;
    return t64_q6_scale_prepare(alpha, out);
}

/* As with the reference, compile with FP reassociation and contraction off.
 * The slab order and the rounding of each of these three operations are
 * part of the caller's numerical contract. */
static inline float t64_q6_scale_add(float sum, int32_t dot, int16_t scale, float adjusted)
{
    const float coefficient = adjusted * (float)scale;
    const float contribution = (float)dot * coefficient;
    return sum + contribution;
}

#endif
