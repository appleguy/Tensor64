#include "sol5_rope.h"

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <string.h>

_Static_assert(sizeof(float) == 4, "SOL5 RoPE requires binary32 float");
_Static_assert(FLT_RADIX == 2 && FLT_MANT_DIG == 24,
               "SOL5 RoPE requires IEEE-754 binary32 float");

enum {
    ROPE_STATUS_OK = 0,
    ROPE_STATUS_INVALID = 1,
    ROPE_Q14_MIN = -16384,
    ROPE_Q14_MAX = 16384,
    ROPE_TRIG_NORM_MIN = 32700,
    ROPE_TRIG_NORM_MAX = 32800
};

static uint32_t float_bits(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

static float bits_float(uint32_t bits) {
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static uint32_t round_shift_even(uint32_t value, unsigned shift) {
    if (!shift) return value;
    if (shift > 24u) return 0u;
    const uint32_t base = value >> shift;
    const uint32_t mask = (UINT32_C(1) << shift) - 1u;
    const uint32_t rem = value & mask;
    const uint32_t half = UINT32_C(1) << (shift - 1u);
    return base + (uint32_t)(rem > half || (rem == half && (base & 1u)));
}

static int32_t float_to_q14(uint32_t bits, int max_exponent) {
    const unsigned exp_field = (bits >> 23) & 0xffu;
    if (!exp_field) return 0;
    const int exponent = (int)exp_field - 127;
    const unsigned shift = (unsigned)(10 + max_exponent - exponent);
    const uint32_t mantissa = (bits & 0x7fffffu) | 0x800000u;
    const int32_t magnitude = (int32_t)round_shift_even(mantissa, shift);
    return (bits >> 31) ? -magnitude : magnitude;
}

/* VU VMULF: signed product, add 0x4000, arithmetic high-word extraction. */
static int32_t vmulf_q15(int32_t a, int32_t b) {
    const int64_t adjusted = (int64_t)a * b + 16384;
    int64_t result;
    if (adjusted >= 0) result = adjusted / 32768;
    else result = -(((-adjusted) + 32767) / 32768);
    if (result > INT16_MAX) result = INT16_MAX;
    if (result < INT16_MIN) result = INT16_MIN;
    return (int32_t)result;
}

static int32_t sat16(int32_t value) {
    if (value > INT16_MAX) return INT16_MAX;
    if (value < INT16_MIN) return INT16_MIN;
    return value;
}

static uint32_t scaled_integer_to_float_bits(int32_t value,
                                             int scale_exponent) {
    if (!value) return 0u;
    const uint32_t sign = value < 0 ? 0x80000000u : 0u;
    const uint32_t magnitude = (uint32_t)(value < 0 ? -value : value);
    unsigned top = 0u;
    uint32_t t = magnitude;
    while (t >>= 1) ++top;
    const int exponent = scale_exponent + (int)top;
    const uint32_t biased = (uint32_t)(exponent + 127);
    const uint32_t leading = UINT32_C(1) << top;
    const uint32_t fraction = (magnitude - leading) << (23u - top);
    return sign | (biased << 23) | fraction;
}

static bool valid_shape(const float *x, const int16_t *cos_q15,
                        const int16_t *sin_q15, unsigned heads,
                        const void *out) {
    return x && cos_q15 && sin_q15 && out && (heads == 2u || heads == 8u);
}

static bool validate_tables(const int16_t *cos_q15,
                            const int16_t *sin_q15) {
    for (unsigned j = 0; j < SOL5_ROPE_HALF_DIM; ++j) {
        const int32_t c2 = vmulf_q15(cos_q15[j], cos_q15[j]);
        const int32_t s2 = vmulf_q15(sin_q15[j], sin_q15[j]);
        const int32_t norm = c2 + s2;
        if (norm < ROPE_TRIG_NORM_MIN || norm > ROPE_TRIG_NORM_MAX)
            return false;
    }
    return true;
}

static bool validate_inputs(const float *x, const int16_t *cos_q15,
                            const int16_t *sin_q15, unsigned heads,
                            int16_t *head_exponents) {
    int16_t staged_exponents[SOL5_ROPE_MAX_HEADS];
    if (!validate_tables(cos_q15, sin_q15)) return false;

    for (unsigned h = 0; h < heads; ++h) {
        int max_exponent = -1000;
        for (unsigned i = 0; i < SOL5_ROPE_HEAD_DIM; ++i) {
            const uint32_t bits = float_bits(x[h * SOL5_ROPE_HEAD_DIM + i]);
            const unsigned field = (bits >> 23) & 0xffu;
            if (field == 0xffu) return false;
            if (field) {
                const int exponent = (int)field - 127;
                if (exponent > max_exponent) max_exponent = exponent;
            }
        }

        if (max_exponent == -1000) {
            staged_exponents[h] = 0;
            continue;
        }
        if (max_exponent < -12 || max_exponent > 14) return false;

        for (unsigned i = 0; i < SOL5_ROPE_HEAD_DIM; ++i) {
            const uint32_t bits = float_bits(x[h * SOL5_ROPE_HEAD_DIM + i]);
            const int32_t q = float_to_q14(bits, max_exponent);
            if (q < ROPE_Q14_MIN || q > ROPE_Q14_MAX) return false;
        }
        staged_exponents[h] = (int16_t)(max_exponent + 1);
    }
    if (head_exponents)
        memcpy(head_exponents, staged_exponents,
               heads * sizeof(staged_exponents[0]));
    return true;
}

bool sol5_rope_ref_fixed(const float *x, const int16_t *cos_q15,
                         const int16_t *sin_q15, unsigned heads, float *out,
                         int16_t *head_exponents) {
    int16_t staged_exponents[SOL5_ROPE_MAX_HEADS];
    if (!valid_shape(x, cos_q15, sin_q15, heads, out) ||
        !validate_inputs(x, cos_q15, sin_q15, heads, staged_exponents))
        return false;

    for (unsigned h = 0; h < heads; ++h) {
        const int16_t exponent = staged_exponents[h];
        int16_t q[SOL5_ROPE_HEAD_DIM];
        int16_t rotated[SOL5_ROPE_HEAD_DIM];
        for (unsigned i = 0; i < SOL5_ROPE_HEAD_DIM; ++i) {
            const uint32_t bits = float_bits(x[h * SOL5_ROPE_HEAD_DIM + i]);
            q[i] = (int16_t)float_to_q14(bits, (int)exponent - 1);
        }
        for (unsigned j = 0; j < SOL5_ROPE_HALF_DIM; ++j) {
            const int32_t x0 = q[j];
            const int32_t x1 = q[j + SOL5_ROPE_HALF_DIM];
            const int32_t c = cos_q15[j];
            const int32_t s = sin_q15[j];
            const int32_t xc = vmulf_q15(x0, c);
            const int32_t ys = vmulf_q15(x1, s);
            const int32_t yc = vmulf_q15(x1, c);
            const int32_t xs = vmulf_q15(x0, s);
            rotated[j] = (int16_t)sat16(xc - ys);
            rotated[j + SOL5_ROPE_HALF_DIM] = (int16_t)sat16(yc + xs);
        }
        for (unsigned i = 0; i < SOL5_ROPE_HEAD_DIM; ++i) {
            const uint32_t bits = scaled_integer_to_float_bits(
                rotated[i], (int)exponent - 14);
            out[h * SOL5_ROPE_HEAD_DIM + i] = bits_float(bits);
        }
    }
    if (head_exponents)
        memcpy(head_exponents, staged_exponents,
               heads * sizeof(staged_exponents[0]));
    return true;
}

bool sol5_rope_ref_float(const float *x, const int16_t *cos_q15,
                         const int16_t *sin_q15, unsigned heads,
                         double *out) {
    if (!valid_shape(x, cos_q15, sin_q15, heads, out) ||
        !validate_inputs(x, cos_q15, sin_q15, heads, NULL)) return false;
    for (unsigned h = 0; h < heads; ++h) {
        for (unsigned j = 0; j < SOL5_ROPE_HALF_DIM; ++j) {
            const double x0 = x[h * SOL5_ROPE_HEAD_DIM + j];
            const double x1 = x[h * SOL5_ROPE_HEAD_DIM + j +
                                 SOL5_ROPE_HALF_DIM];
            const double c = (double)cos_q15[j] / 32768.0;
            const double s = (double)sin_q15[j] / 32768.0;
            out[h * SOL5_ROPE_HEAD_DIM + j] = x0 * c - x1 * s;
            out[h * SOL5_ROPE_HEAD_DIM + j + SOL5_ROPE_HALF_DIM] =
                x1 * c + x0 * s;
        }
    }
    return true;
}
