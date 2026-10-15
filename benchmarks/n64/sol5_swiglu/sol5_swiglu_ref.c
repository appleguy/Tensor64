#include "sol5_swiglu.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <string.h>

#include "sol5_swiglu_lut.h"

_Static_assert(sizeof(float) == 4, "SOL5 SwiGLU requires binary32 float");
_Static_assert(FLT_RADIX == 2 && FLT_MANT_DIG == 24,
               "SOL5 SwiGLU requires IEEE-754 binary32 float");

enum {
    GATE_MAX_BITS = 0x41800000u, /* 16.0f */
    GATE_MIN_EXP = -12,
    GATE_MAX_EXP = 4,
    UP_MIN_EXP = -12,
    UP_MAX_EXP = 14,
    Q14_MAX = 16384,
    GATE_Q8_MAX = 4096
};

static uint32_t fbits(float value)
{
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

static uint32_t round_shift_even_u32(uint32_t value, unsigned shift)
{
    if (shift == 0u) return value;
    if (shift > 31u) return 0u;
    const uint32_t base = value >> shift;
    const uint32_t mask = (UINT32_C(1) << shift) - 1u;
    const uint32_t remainder = value & mask;
    const uint32_t halfway = UINT32_C(1) << (shift - 1u);
    return base + (uint32_t)(remainder > halfway ||
                             (remainder == halfway && (base & 1u)));
}

static int32_t round_shift_even_signed(int32_t value, unsigned shift)
{
    if (shift == 0u) return value;
    if (shift > 31u) return 0;
    const bool negative = value < 0;
    const uint32_t magnitude = negative ? (uint32_t)(-(int64_t)value) :
                                         (uint32_t)value;
    const uint32_t rounded = round_shift_even_u32(magnitude, shift);
    return negative ? -(int32_t)rounded : (int32_t)rounded;
}

static int32_t floor_shift_signed(int32_t value, unsigned shift)
{
    if (shift == 0u) return value;
    if (value >= 0) return (int32_t)((uint32_t)value >> shift);
    const int64_t divisor = INT64_C(1) << shift;
    return (int32_t)-(((-(int64_t)value) + divisor - 1) / divisor);
}

static int32_t float_to_q14(uint32_t bits, int max_floor_exp)
{
    const unsigned field = (bits >> 23) & 0xffu;
    if (field == 0u) return 0;
    const int unbiased = (int)field - 127;
    const unsigned shift = (unsigned)(10 + max_floor_exp - unbiased);
    const uint32_t mantissa = (bits & 0x7fffffu) | 0x800000u;
    const int32_t q = (int32_t)round_shift_even_u32(mantissa, shift);
    return (bits >> 31) ? -q : q;
}

static int32_t float_to_q8_8(uint32_t bits)
{
    const unsigned field = (bits >> 23) & 0xffu;
    if (field == 0u) return 0;
    const int unbiased = (int)field - 127;
    const int shift = 15 - unbiased;
    const uint32_t mantissa = (bits & 0x7fffffu) | 0x800000u;
    uint32_t q;
    if (shift >= 0) {
        q = round_shift_even_u32(mantissa, (unsigned)shift);
    } else {
        const unsigned left = (unsigned)-shift;
        if (left >= 8u) return INT32_MAX;
        q = mantissa << left;
    }
    return (bits >> 31) ? -(int32_t)q : (int32_t)q;
}

static int validate_vector(const float *v, unsigned n, int min_exp, int max_exp,
                           bool is_gate, int *max_floor_exp)
{
    int max_e = INT_MIN;
    for (unsigned i = 0; i < n; ++i) {
        const uint32_t bits = fbits(v[i]);
        const unsigned field = (bits >> 23) & 0xffu;
        if (field == 0xffu) return SOL5_SWIGLU_STATUS_NONFINITE;
        /* Subnormals are finite but outside this explicit block-scaling ABI. */
        if (field == 0u && (bits & 0x7fffffu) != 0u)
            return SOL5_SWIGLU_STATUS_UNSUPPORTED;
        const uint32_t abs_bits = bits & 0x7fffffffu;
        if (is_gate && abs_bits > GATE_MAX_BITS) return SOL5_SWIGLU_STATUS_RANGE;
        if (field != 0u) {
            const int e = (int)field - 127;
            if (e > max_e) max_e = e;
        }
    }
    if (max_e != INT_MIN && (max_e < min_exp || max_e > max_exp))
        return SOL5_SWIGLU_STATUS_RANGE;
    *max_floor_exp = max_e;
    return SOL5_SWIGLU_STATUS_OK;
}

int sol5_swiglu_prepare(const float *gate, const float *up, unsigned n,
                        int16_t *gate_q8_8, int16_t *gate_q14,
                        int16_t *up_q14, Sol5SwigluMeta *meta)
{
    if (!gate || !up || !gate_q8_8 || !gate_q14 || !up_q14 || !meta ||
        (n != 1024u && n != 2048u && n != 4096u))
        return SOL5_SWIGLU_STATUS_BAD_ARGUMENT;

    int ge, ue;
    int status = validate_vector(gate, n, GATE_MIN_EXP, GATE_MAX_EXP, true, &ge);
    if (status != SOL5_SWIGLU_STATUS_OK) return status;
    status = validate_vector(up, n, UP_MIN_EXP, UP_MAX_EXP, false, &ue);
    if (status != SOL5_SWIGLU_STATUS_OK) return status;

    const int gate_exp = ge == INT_MIN ? 0 : ge + 1;
    const int up_exp = ue == INT_MIN ? 0 : ue + 1;
    if (gate_exp < INT8_MIN || gate_exp > INT8_MAX ||
        up_exp < INT8_MIN || up_exp > INT8_MAX)
        return SOL5_SWIGLU_STATUS_RANGE;

    /* Reject nearest-even overflow instead of silently saturating Q14. */
    for (unsigned i = 0; i < n; ++i) {
        const int32_t gq = ge == INT_MIN ? 0 : float_to_q14(fbits(gate[i]), ge);
        const int32_t uq = ue == INT_MIN ? 0 : float_to_q14(fbits(up[i]), ue);
        if (gq < -Q14_MAX || gq > Q14_MAX ||
            uq < -Q14_MAX || uq > Q14_MAX)
            return SOL5_SWIGLU_STATUS_RANGE;
    }

    for (unsigned i = 0; i < n; ++i) {
        const uint32_t gb = fbits(gate[i]);
        const uint32_t ub = fbits(up[i]);
        const int32_t g8 = float_to_q8_8(gb);
        if (g8 < -GATE_Q8_MAX || g8 > GATE_Q8_MAX)
            return SOL5_SWIGLU_STATUS_RANGE;
        gate_q8_8[i] = (int16_t)g8;
        gate_q14[i] = (int16_t)(ge == INT_MIN ? 0 : float_to_q14(gb, ge));
        up_q14[i] = (int16_t)(ue == INT_MIN ? 0 : float_to_q14(ub, ue));
    }
    meta->gate_exp2 = (int16_t)gate_exp;
    meta->up_exp2 = (int16_t)up_exp;
    return SOL5_SWIGLU_STATUS_OK;
}

static bool sigmoid_negative_interpolated(unsigned magnitude_q8,
                                          int32_t *mant_q15,
                                          int32_t *exp2)
{
    if (magnitude_q8 > 4096u) return false;
    const unsigned index = magnitude_q8 >> 4;
    const unsigned fraction = magnitude_q8 & 15u;
    const Sol5SwigluSig a = sol5_swiglu_sigmoid_neg_lut[index];
    if (fraction == 0u || index == 256u) {
        *mant_q15 = a.mantissa_q15;
        *exp2 = a.exponent2;
        return true;
    }
    const Sol5SwigluSig b = sol5_swiglu_sigmoid_neg_lut[index + 1u];
    const int32_t common_exp = a.exponent2 > b.exponent2 ? a.exponent2 : b.exponent2;
    const unsigned ashift = (unsigned)(common_exp - a.exponent2);
    const unsigned bshift = (unsigned)(common_exp - b.exponent2);
    const int32_t ma = (int32_t)((uint32_t)a.mantissa_q15 >> ashift);
    const int32_t mb = (int32_t)((uint32_t)b.mantissa_q15 >> bshift);
    const int32_t delta = mb - ma;
    int32_t interpolated = ma + floor_shift_signed(delta * (int32_t)fraction, 4u);
    int32_t e = common_exp;
    while (interpolated < 16384) {
        interpolated <<= 1;
        --e;
    }
    if (interpolated >= 32768) {
        interpolated = round_shift_even_signed(interpolated, 1u);
        ++e;
    }
    if (e < -23 || e > 0) return false;
    *mant_q15 = interpolated;
    *exp2 = e;
    return true;
}

static bool sigmoid_bf(int16_t gate_q8_8, int32_t *sig_q15, int32_t *sig_exp)
{
    const int32_t signed_gate = gate_q8_8;
    const uint32_t magnitude = (uint32_t)(signed_gate < 0 ? -signed_gate : signed_gate);
    int32_t negative_mant, negative_exp;
    if (!sigmoid_negative_interpolated(magnitude, &negative_mant,
                                       &negative_exp)) return false;
    if (signed_gate < 0) {
        *sig_q15 = negative_mant;
        *sig_exp = negative_exp;
    } else {
        /* 1.0 is exactly {mantissa=16384, exponent=1} in this format. */
        int32_t q = 16384 - (negative_mant >> (unsigned)(1 - negative_exp));
        int32_t e = 1;
        while (q < 16384) {
            q <<= 1;
            --e;
        }
        if (q >= 32768) {
            q = round_shift_even_signed(q, 1u);
            ++e;
        }
        *sig_q15 = q;
        *sig_exp = e;
    }
    if (*sig_exp < -23 || *sig_exp > 1) return false;
    return true;
}

int sol5_swiglu_ref_fixed(const int16_t *gate_q8_8,
                          const int16_t *gate_q14,
                          const int16_t *up_q14, unsigned n,
                          const Sol5SwigluMeta *meta,
                          Sol5SwigluValue *output)
{
    if (!gate_q8_8 || !gate_q14 || !up_q14 || !meta || !output ||
        (n != 1024u && n != 2048u && n != 4096u) ||
        meta->gate_exp2 < -11 || meta->gate_exp2 > 5 ||
        meta->up_exp2 < -11 || meta->up_exp2 > 15)
        return SOL5_SWIGLU_STATUS_BAD_ARGUMENT;
    for (unsigned i = 0; i < n; ++i) {
        if (gate_q8_8[i] < -GATE_Q8_MAX || gate_q8_8[i] > GATE_Q8_MAX ||
            gate_q14[i] < -Q14_MAX || gate_q14[i] > Q14_MAX ||
            up_q14[i] < -Q14_MAX || up_q14[i] > Q14_MAX)
            return SOL5_SWIGLU_STATUS_RANGE;
    }

    for (unsigned i = 0; i < n; ++i) {
        int32_t sigmoid_q15, sigmoid_exp;
        if (!sigmoid_bf(gate_q8_8[i], &sigmoid_q15, &sigmoid_exp))
            return SOL5_SWIGLU_STATUS_RANGE;
        const int64_t product=(int64_t)gate_q14[i]*up_q14[i]*sigmoid_q15;
        const int64_t m=product>=0?product/32768:-((-product+32767)/32768);
        const int exponent=meta->gate_exp2+meta->up_exp2+sigmoid_exp-28;
        if(m<INT32_MIN||m>INT32_MAX||exponent<SOL5_SWIGLU_OUTPUT_EXP_MIN||exponent>SOL5_SWIGLU_OUTPUT_EXP_MAX)return SOL5_SWIGLU_STATUS_RANGE;
        output[i].mantissa_q28=(int32_t)m;
        output[i].exponent2 = (int8_t)exponent;
        output[i].reserved = 0;
    }
    return SOL5_SWIGLU_STATUS_OK;
}
