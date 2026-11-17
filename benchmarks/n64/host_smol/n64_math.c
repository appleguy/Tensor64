/*
 * Falcon host-oracle adapters for Newlib 4.4.0's VR4300 expf/log1pf.
 * Algorithms and constants are from newlib/libm/math/ef_exp.c and
 * newlib/libm/common/sf_log1p.c. This keeps the native oracle's libm path in
 * step with the N64 runtime; it does not change the N64 implementation.
 *
 * Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
 * Developed at SunSoft, a Sun Microsystems, Inc. business.
 * Permission to use, copy, modify, and distribute this software is freely
 * granted, provided that this notice is preserved.
 */
#include "n64_math.h"
#include "falcon_rope_table.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

_Static_assert(sizeof(float) == sizeof(uint32_t), "binary32 float required");

static int32_t n64_math_float_word(float x)
{
    int32_t word;
    memcpy(&word, &x, sizeof(word));
    return word;
}

static uint32_t n64_math_float_uword(float x)
{
    uint32_t word;
    memcpy(&word, &x, sizeof(word));
    return word;
}

static float n64_math_word_float(uint32_t word)
{
    float x;
    memcpy(&x, &word, sizeof(x));
    return x;
}

bool t64_n64_falcon_rope(float theta, uint32_t i, uint32_t pos,
    float *cos_out, float *sin_out)
{
    uint32_t theta_bits;
    if (!cos_out || !sin_out || i >= 32u || pos >= 160u) return false;
    memcpy(&theta_bits, &theta, sizeof(theta_bits));
    if (theta_bits != UINT32_C(0x51ba43b7)) return false;
    uint32_t index = (pos * 32u + i) * 2u;
    *cos_out = n64_math_word_float(t64_falcon_rope_cs[index]);
    *sin_out = n64_math_word_float(t64_falcon_rope_cs[index + 1u]);
    return true;
}

float t64_n64_expf(float x)
{
    static const float one = 1.0f, half[2] = {0.5f, -0.5f};
    static const float huge = 1.0e30f, twom100 = 7.8886090522e-31f;
    static const float ln2hi[2] = {0.69313812256f, -0.69313812256f};
    static const float ln2lo[2] = {9.0580006145e-06f, -9.0580006145e-06f};
    static const float invln2 = 1.4426950216f;
    static const float p1 = 1.6666667163e-01f, p2 = -2.7777778450e-03f;
    static const float p3 = 6.6137559770e-05f, p4 = -1.6533901999e-06f;
    static const float p5 = 4.1381369442e-08f;
    float y, hi, lo, c, t;
    int32_t k = 0;
    uint32_t sx = n64_math_float_uword(x), xsb = sx >> 31;
    uint32_t hx = sx & 0x7fffffffU;

    if (hx > 0x7f800000U) return x + x;
    if (hx == 0x7f800000U) return xsb ? 0.0f : x;
    if ((int32_t)sx > 0x42b17217) return INFINITY;
    if ((int32_t)sx < 0 && hx > 0x42cff1b5U) return 0.0f;

    if (hx > 0x3eb17218U) {
        if (hx < 0x3f851592U) {
            hi = x - ln2hi[xsb]; lo = ln2lo[xsb]; k = 1 - (int32_t)xsb - (int32_t)xsb;
        } else {
            k = (int32_t)(invln2 * x + half[xsb]);
            t = (float)k;
            hi = x - t * ln2hi[0];
            lo = t * ln2lo[0];
        }
        x = hi - lo;
    } else if (hx < 0x34000000U && huge + x > one) {
        return one + x;
    }

    t = x * x;
    c = x - t * (p1 + t * (p2 + t * (p3 + t * (p4 + t * p5))));
    if (k == 0) {
        return one - ((x * c) / (c - 2.0f) - x);
    }
    y = one - ((lo - (x * c) / (2.0f - c)) - hi);
    if (k >= -125) {
        uint32_t hy = n64_math_float_uword(y);
        return n64_math_word_float(hy + ((uint32_t)k << 23));
    }
    uint32_t hy = n64_math_float_uword(y);
    y = n64_math_word_float(hy + ((uint32_t)(k + 100) << 23));
    return y * twom100;
}

float t64_n64_log1pf(float x)
{
    static const float ln2hi = 0.69313812256f, ln2lo = 9.0580006145e-06f;
    static const float two25 = 3.355443200e+07f;
    static const float lp1 = 6.6666668653e-01f, lp2 = 4.0000000596e-01f;
    static const float lp3 = 2.8571429849e-01f, lp4 = 2.2222198546e-01f;
    static const float lp5 = 1.8183572590e-01f, lp6 = 1.5313838422e-01f;
    static const float lp7 = 1.4798198640e-01f, zero = 0.0f;
    float hfsq, f, c, s, z, r, u;
    int32_t k = 1, hx = n64_math_float_word(x), hu = 1, ax = hx & 0x7fffffff;

    if ((n64_math_float_uword(x) & 0x7f800000U) == 0x7f800000U) return x + x;
    if (hx < 0x3ed413d7) {
        if ((uint32_t)ax >= 0x3f800000U) {
            if (x == -1.0f) return -INFINITY;
            return NAN;
        }
        if ((uint32_t)ax < 0x31000000U) {
            if (two25 + x > zero && (uint32_t)ax < 0x24800000U) return x;
            return x - x * x * 0.5f;
        }
        if (hx > 0 || hx <= (int32_t)0xbe95f61fU) { k = 0; f = x; hu = 1; }
    }
    if (k != 0) {
        if (hx < 0x5a000000) {
            u = 1.0f + x;
            hu = n64_math_float_word(u);
            k = (hu >> 23) - 127;
            c = (k > 0) ? 1.0f - (u - x) : x - (u - 1.0f);
            c /= u;
        } else {
            u = x;
            hu = n64_math_float_word(u);
            k = (hu >> 23) - 127;
            c = 0.0f;
        }
        hu &= 0x007fffff;
        if (hu < 0x3504f7) {
            u = n64_math_word_float((uint32_t)hu | 0x3f800000U);
        } else {
            k += 1;
            u = n64_math_word_float((uint32_t)hu | 0x3f000000U);
            hu = (0x00800000 - hu) >> 2;
        }
        f = u - 1.0f;
    }
    hfsq = 0.5f * f * f;
    if (hu == 0) {
        if (f == zero) {
            if (k == 0) return zero;
            c += k * ln2lo;
            return k * ln2hi + c;
        }
        r = hfsq * (1.0f - 0.66666666666666666f * f);
        if (k == 0) return f - r;
        return k * ln2hi - ((r - (k * ln2lo + c)) - f);
    }
    s = f / (2.0f + f);
    z = s * s;
    r = z * (lp1 + z * (lp2 + z * (lp3 + z * (lp4 + z * (lp5 + z * (lp6 + z * lp7))))));
    if (k == 0) return f - (hfsq - s * (hfsq + r));
    return k * ln2hi - ((hfsq - (s * (hfsq + r) + (k * ln2lo + c))) - f);
}
