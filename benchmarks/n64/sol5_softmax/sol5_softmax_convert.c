#include "sol5_softmax.h"

#include <stdint.h>
#include <string.h>

static int finite_f32(float value)
{
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return ((bits >> 23) & 0xffu) != 0xffu;
}

int sol5_score_to_q8_8(float score, int16_t *out_q8_8)
{
    if (out_q8_8 == NULL || !finite_f32(score)) {
        return 1;
    }
    if (score < -128.0f || score > (32767.0f / 256.0f)) {
        return 1;
    }

    /* Multiplication by 256 is exact for binary32 values in this range. */
    float scaled = score * 256.0f;
    int32_t base = (int32_t)scaled;
    float fraction = scaled - (float)base;
    if (fraction > 0.5f ||
        (fraction == 0.5f && (base % 2) != 0)) {
        ++base;
    } else if (fraction < -0.5f ||
               (fraction == -0.5f && (base % 2) != 0)) {
        --base;
    }
    if (base < INT16_MIN || base > INT16_MAX) {
        return 1;
    }
    *out_q8_8 = (int16_t)base;
    return 0;
}

int sol5_score_from_dot(int32_t dot, float qscale, float kscale,
                        int16_t *out_q8_8)
{
    /* Existing CPU order, with binary32 rounding between each operation. */
    volatile float value = (float)dot * qscale;
    value = value * kscale;
    value = value * 0.125f;
    return sol5_score_to_q8_8(value, out_q8_8);
}

int sol5_vscale_from_f32(float value, uint16_t *mant_q15, int16_t *exp2)
{
    if (mant_q15 == NULL || exp2 == NULL || !finite_f32(value)) {
        return 1;
    }

    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    uint32_t magnitude = bits & 0x7fffffffu;
    if ((bits >> 31) != 0u && magnitude != 0u) {
        return 1;
    }
    if (magnitude == 0u) {
        *mant_q15 = 0u;
        *exp2 = 0;
        return 0;
    }

    uint32_t exponent_field = (magnitude >> 23) & 0xffu;
    uint32_t fraction = magnitude & 0x7fffffu;
    uint32_t significand;
    int32_t exponent;

    if (exponent_field != 0u) {
        significand = 0x800000u | fraction;
        exponent = (int32_t)exponent_field - 127;
    } else {
        unsigned top_bit = 0u;
        for (uint32_t scan = fraction; scan > 1u; scan >>= 1) {
            ++top_bit;
        }
        significand = fraction << (23u - top_bit);
        exponent = (int32_t)top_bit - 149;
    }

    uint32_t rounded = significand >> 8;
    uint32_t remainder = significand & 0xffu;
    if (remainder > 0x80u ||
        (remainder == 0x80u && (rounded & 1u) != 0u)) {
        ++rounded;
    }
    if (rounded == 0x10000u) {
        rounded = 0x8000u;
        ++exponent;
    }
    if (rounded < 0x8000u || rounded > 0xffffu ||
        exponent < INT16_MIN || exponent > INT16_MAX) {
        return 1;
    }
    *mant_q15 = (uint16_t)rounded;
    *exp2 = (int16_t)exponent;
    return 0;
}
