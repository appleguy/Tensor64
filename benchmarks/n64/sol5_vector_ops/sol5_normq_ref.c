#include "sol5_normq.h"

#include <float.h>
#include <math.h>
#include <string.h>

_Static_assert(sizeof(float) == 4, "SOL5 NormQ requires binary32 float");
_Static_assert(FLT_RADIX == 2 && FLT_MANT_DIG == 24,
               "SOL5 NormQ requires IEEE-754 binary32 float");

static const uint32_t k_epsilon_q28[27] = {
    1125899907u, 281474977u, 70368744u, 17592186u, 4398047u, 1099512u,
    274878u, 68719u, 17180u, 4295u, 1074u, 268u, 67u, 17u, 4u, 1u,
    0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u
};

enum {
    k_gamma_max_bits = 0x3ffffe00u,
    k_empty_scale_mantissa_q31 = 0xabd1d5a0u,
    k_empty_scale_exponent2 = -40
};

static bool valid_shape(const float *x, const float *gamma, unsigned n,
                        const int16_t *act, const int32_t *sums,
                        const sol5_normq_scale *scale) {
    return x != NULL && gamma != NULL && act != NULL && sums != NULL &&
           scale != NULL && (n == 128u || n == 256u || n == 512u);
}

static uint32_t float_bits(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

static uint32_t round_shift_even_u32(uint32_t value, unsigned shift) {
    if (shift == 0u) return value;
    if (shift > 24u) return 0u;
    const uint32_t base = value >> shift;
    const uint32_t mask = (UINT32_C(1) << shift) - 1u;
    const uint32_t remainder = value & mask;
    const uint32_t halfway = UINT32_C(1) << (shift - 1u);
    return base + (uint32_t)(remainder > halfway ||
                             (remainder == halfway && (base & 1u)));
}

static int32_t float_to_x_q14(uint32_t bits, int max_exponent) {
    const unsigned exponent = (bits >> 23) & 0xffu;
    if (exponent == 0u) return 0; /* signed zero and subnormals */
    const int unbiased = (int)exponent - 127;
    const unsigned shift = (unsigned)(10 + max_exponent - unbiased);
    const uint32_t mantissa = (bits & 0x7fffffu) | 0x800000u;
    int32_t magnitude = (int32_t)round_shift_even_u32(mantissa, shift);
    if (magnitude > 16383) magnitude = 16383;
    return (bits >> 31) ? -magnitude : magnitude;
}

static int32_t float_to_gamma_q14(uint32_t bits) {
    const unsigned exponent = (bits >> 23) & 0xffu;
    if (exponent == 0u) return 0;
    const unsigned shift = 136u - exponent;
    const uint32_t mantissa = (bits & 0x7fffffu) | 0x800000u;
    const int32_t magnitude = (int32_t)round_shift_even_u32(mantissa, shift);
    return (bits >> 31) ? -magnitude : magnitude;
}

/* VMULF adds half a unit before the arithmetic high-word extraction. */
static int32_t vmulf_round_shift(int32_t product, unsigned shift) {
    const int64_t divisor = INT64_C(1) << shift;
    const int64_t adjusted = (int64_t)product + divisor / 2;
    if (adjusted >= 0) return (int32_t)(adjusted / divisor);
    return (int32_t)-(((-adjusted) + divisor - 1) / divisor);
}

static uint32_t isqrt_u32(uint32_t value) {
    uint32_t root = 0u;
    uint32_t bit = UINT32_C(1) << 30;
    while (bit > value) bit >>= 2;
    while (bit != 0u) {
        if (value >= root + bit) {
            value -= root + bit;
            root = (root >> 1) + bit;
        } else {
            root >>= 1;
        }
        bit >>= 2;
    }
    return root;
}

static sol5_normq_scale scale_from_ratio(uint32_t numerator,
                                         uint32_t denominator,
                                         uint16_t status) {
    sol5_normq_scale out = {0u, 0, status};
    if (numerator == 0u || denominator == 0u) {
        out.mantissa_q31 = k_empty_scale_mantissa_q31;
        out.exponent2 = k_empty_scale_exponent2;
        return out;
    }

    int exponent2 = 0;
    uint32_t scaled = numerator;
    while (scaled < denominator) {
        scaled <<= 1;
        --exponent2;
    }
    while (scaled >= denominator * 2u) {
        scaled >>= 1;
        ++exponent2;
    }

    uint32_t remainder = scaled - denominator;
    uint32_t mantissa = UINT32_C(0x80000000);
    uint32_t bit = UINT32_C(0x40000000);
    for (unsigned i = 0; i < 31u; ++i) {
        remainder <<= 1;
        if (remainder >= denominator) {
            remainder -= denominator;
            mantissa |= bit;
        }
        bit >>= 1;
    }
    const uint32_t twice_remainder = remainder << 1;
    if (twice_remainder > denominator ||
        (twice_remainder == denominator && (mantissa & 1u))) {
        ++mantissa;
        if (mantissa == 0u) {
            mantissa = UINT32_C(0x80000000);
            ++exponent2;
        }
    }
    out.mantissa_q31 = mantissa;
    out.exponent2 = (int16_t)exponent2;
    return out;
}

bool sol5_normq_ref_fixed(const float *x, const float *gamma, unsigned n,
                          int16_t *act, int32_t *sums,
                          sol5_normq_scale *scale) {
    if (!valid_shape(x, gamma, n, act, sums, scale)) return false;

    int max_exponent = -1000;
    for (unsigned i = 0; i < n; ++i) {
        const uint32_t xb = float_bits(x[i]);
        const uint32_t gb = float_bits(gamma[i]);
        const unsigned xe = (xb >> 23) & 0xffu;
        const unsigned ge = (gb >> 23) & 0xffu;
        const uint32_t ga = gb & 0x7fffffffu;
        if (xe == 0xffu || ge == 0xffu || ga > k_gamma_max_bits) return false;
        if (xe != 0u) {
            const int e = (int)xe - 127;
            if (e > max_exponent) max_exponent = e;
        }
    }

    int16_t staged_t[SOL5_NORMQ_MAX];
    uint32_t sum_sq_q15 = 0u;
    uint32_t max_t = 0u;
    if (max_exponent == -1000) {
        for (unsigned i = 0; i < n; ++i) {
            act[i] = 0;
            if ((i & 63u) == 0u) sums[i >> 6] = 0;
        }
        scale->mantissa_q31 = k_empty_scale_mantissa_q31;
        scale->exponent2 = k_empty_scale_exponent2;
        scale->status = SOL5_NORMQ_STATUS_EMPTY;
        return true;
    }
    if (max_exponent < -12 || max_exponent > 14) return false;

    const int exponent = max_exponent + 1;
    for (unsigned i = 0; i < n; ++i) {
        const int32_t xq = float_to_x_q14(float_bits(x[i]), max_exponent);
        const int32_t gq = float_to_gamma_q14(float_bits(gamma[i]));
        const int32_t tq = vmulf_round_shift(xq * gq, 14u);
        staged_t[i] = (int16_t)tq;
        sum_sq_q15 += (uint32_t)vmulf_round_shift(xq * xq, 15u);
        const uint32_t at = (uint32_t)(tq < 0 ? -tq : tq);
        if (at > max_t) max_t = at;
    }

    const unsigned log2_n = n == 128u ? 7u : n == 256u ? 8u : 9u;
    /* Keep the division's fractional bits by shifting before the power-of-2
     * division: sum(q15 squares) * 2^(15-log2(n)) is Q28 mean-square. */
    const uint32_t mean_square_q28 = sum_sq_q15 << (15u - log2_n);
    const unsigned epsilon_index = (unsigned)(exponent + 11);
    const uint32_t rms_sq_q28 = mean_square_q28 +
                                k_epsilon_q28[epsilon_index];
    const uint32_t rms_q14 = isqrt_u32(rms_sq_q28);
    const uint32_t denominator = rms_q14 * SOL5_NORMQ_QMAX;
    *scale = scale_from_ratio(max_t, denominator, SOL5_NORMQ_STATUS_OK);
    if (max_t == 0u) scale->status = SOL5_NORMQ_STATUS_EMPTY;

    for (unsigned group = 0; group < n / SOL5_NORMQ_GROUP; ++group) {
        int32_t sum = 0;
        for (unsigned j = 0; j < SOL5_NORMQ_GROUP; ++j) {
            const unsigned i = group * SOL5_NORMQ_GROUP + j;
            const int32_t t = staged_t[i];
            const uint32_t magnitude = (uint32_t)(t < 0 ? -t : t);
            uint32_t q = 0u;
            if (max_t != 0u) {
                const uint32_t product = magnitude * SOL5_NORMQ_QMAX;
                q = product / max_t;
                const uint32_t rem = product % max_t;
                if (rem * 2u > max_t ||
                    (rem * 2u == max_t && (q & 1u))) ++q;
                if (q > SOL5_NORMQ_QMAX) q = SOL5_NORMQ_QMAX;
            }
            const int16_t code = (int16_t)(t < 0 ? -(int32_t)q : (int32_t)q);
            act[i] = code;
            sum += code;
        }
        sums[group] = sum;
    }
    return true;
}

float sol5_normq_scale_to_float(const sol5_normq_scale *scale) {
    if (scale == NULL || scale->mantissa_q31 == 0u) return 0.0f;
    return ldexpf((float)scale->mantissa_q31,
                  (int)scale->exponent2 - 31);
}

bool sol5_normq_ref_float(const float *x, const float *gamma, unsigned n,
                          int16_t *act, int32_t *sums, float *scale,
                          float *normalized) {
    if (x == NULL || gamma == NULL || act == NULL || sums == NULL ||
        scale == NULL || normalized == NULL ||
        (n != 128u && n != 256u && n != 512u)) return false;
    float sum_sq = 0.0f;
    for (unsigned i = 0; i < n; ++i) {
        if (!isfinite(x[i]) || !isfinite(gamma[i])) return false;
        sum_sq += x[i] * x[i];
    }
    const float inv = 1.0f / sqrtf(sum_sq / (float)n + 1.0e-6f);
    float amax = 1.0e-8f;
    for (unsigned i = 0; i < n; ++i) {
        normalized[i] = (x[i] * inv) * gamma[i];
        const float a = fabsf(normalized[i]);
        if (a > amax) amax = a;
    }
    *scale = amax / (float)SOL5_NORMQ_QMAX;
    for (unsigned g = 0; g < n / SOL5_NORMQ_GROUP; ++g) {
        int32_t group_sum = 0;
        for (unsigned j = 0; j < SOL5_NORMQ_GROUP; ++j) {
            const unsigned i = g * SOL5_NORMQ_GROUP + j;
            long q = lrintf(normalized[i] / *scale);
            if (q > SOL5_NORMQ_QMAX) q = SOL5_NORMQ_QMAX;
            if (q < -SOL5_NORMQ_QMAX) q = -SOL5_NORMQ_QMAX;
            act[i] = (int16_t)q;
            group_sum += (int32_t)q;
        }
        sums[g] = group_sum;
    }
    return true;
}
