#include "t64_q6_scale.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>

static uint32_t bits(float value)
{
    uint32_t word;
    memcpy(&word, &value, sizeof word);
    return word;
}

static float from_bits(uint32_t word)
{
    float value;
    memcpy(&value, &word, sizeof value);
    return value;
}

static float ieee_half(uint16_t field)
{
#if defined(__FLT16_MANT_DIG__)
    _Float16 half;
    memcpy(&half, &field, sizeof half);
    return (float)half;
#else
    const int exp = (field >> 10) & 31;
    const int frac = field & 1023;
    const float value = exp == 31 ? (frac ? NAN : INFINITY)
        : exp == 0 ? ldexpf(frac, -24) : ldexpf(1024 + frac, exp - 25);
    return field & 0x8000 ? -value : value;
#endif
}

int main(void)
{
    const uint32_t alphas[] = {
        0, 0x80000000, 0x00000001, 0x007fffff, 0x00800000,
        0x00ffffff, 0x01000000, 0x0c000001, 0x0c800000, 0x0c7ffffe,
        0x80800000, 0x81000000, 0x3c010204, 0xbc010204, 0x3f800000,
        0xbf800000, 0x7f7fffff, 0xff7fffff, 0x7f800000, 0x7fc00000,
    };
    const int32_t dots[] = { -134217728, -16777217, -12345, -1, 0, 1, 12345, 134217728 };
    unsigned accepted = 0, reduction_checks = 0;

    for (unsigned field = 0; field <= UINT16_MAX; ++field) {
        const float half = ieee_half(field);
        const double units = ldexp((double)half, 24);
        const bool expected = units >= INT16_MIN && units <= INT16_MAX && field != 0x8000;
        const uint8_t le[] = { field & 255, field >> 8 };
        int16_t packed = 123;
        assert(t64_q6_scale_pack_le(le, &packed) == expected);
        if (!expected) {
            assert(packed == 123);
            continue;
        }
        ++accepted;
        assert((double)packed == units);
        assert(bits((float)packed * 0x1p-24f) == bits(half));

        for (unsigned i = 0; i < sizeof alphas / sizeof *alphas; ++i) {
            const float alpha = from_bits(alphas[i]);
            const double exact = (double)alpha * 0x1p-24;
            const float rounded = (float)exact;
            const bool available = isfinite(alpha) && (double)rounded == exact;
            const bool native = available && fpclassify(rounded) != FP_SUBNORMAL;
            float adjusted = 42.0f;
            assert(t64_q6_scale_prepare_vr4300(alpha, &adjusted) == native);
            assert(bits(adjusted) == bits(native ? rounded : 42.0f));
            adjusted = 42.0f;
            assert(t64_q6_scale_prepare(alpha, &adjusted) == available);
            assert(bits(adjusted) == bits(available ? rounded : 42.0f));
            if (!available)
                continue;
            assert(bits(adjusted * (float)packed) == bits(alpha * half));
            for (unsigned j = 0; j < sizeof dots / sizeof *dots; ++j) {
                const float prior = (j & 1) ? -0.0f : 0x1.21p-11f;
                const float want = prior + (float)dots[j] * (alpha * half);
                float got = t64_q6_scale_add(prior, dots[j], packed, adjusted);
                assert(bits(got) == bits(want) || (isnan(got) && isnan(want)));
                ++reduction_checks;
            }
        }
    }
    assert(accepted == 12288);
    printf("Q6SCALE,HOST,fields=65536,accepted=%u,reductions=%u,ok=1\n",
           accepted, reduction_checks);
}
