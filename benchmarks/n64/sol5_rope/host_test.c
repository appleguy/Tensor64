#include "sol5_rope.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#define CHECK(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition); \
        return 1; \
    } \
} while (0)

static void make_corner_tables(int16_t cos_q15[32], int16_t sin_q15[32]) {
    static const int16_t c[8] = {
        32767, 0, -32768, 0, 23170, 23170, -23170, -23170
    };
    static const int16_t s[8] = {
        0, 32767, 0, -32768, 23170, -23170, 23170, -23170
    };
    for (unsigned j = 0; j < 32; ++j) {
        cos_q15[j] = c[j & 7u];
        sin_q15[j] = s[j & 7u];
    }
}

static int test_gold_axes_and_zero(void) {
    float x[128], out[128];
    int16_t cos_q15[32], sin_q15[32], exponents[2];
    make_corner_tables(cos_q15, sin_q15);

    for (unsigned i = 0; i < 128; ++i)
        x[i] = (i & 1u) ? -1.0f : 1.0f;
    for (unsigned j = 0; j < 32; ++j) {
        cos_q15[j] = 32767;
        sin_q15[j] = 0;
    }
    CHECK(sol5_rope_ref_fixed(x, cos_q15, sin_q15, 2, out, exponents));
    CHECK(exponents[0] == 1 && exponents[1] == 1);
    for (unsigned i = 0; i < 128; ++i) CHECK(out[i] == x[i]);

    for (unsigned j = 0; j < 32; ++j) {
        cos_q15[j] = 0;
        sin_q15[j] = 32767;
    }
    for (unsigned i = 0; i < 128; ++i)
        x[i] = (float)((int)(i % 7u) - 3) * 0.5f;
    CHECK(sol5_rope_ref_fixed(x, cos_q15, sin_q15, 2, out, exponents));
    for (unsigned h = 0; h < 2; ++h) {
        for (unsigned j = 0; j < 32; ++j) {
            CHECK(out[h * 64u + j] == -x[h * 64u + j + 32u]);
            CHECK(out[h * 64u + j + 32u] == x[h * 64u + j]);
        }
    }

    memset(x, 0, sizeof(x));
    CHECK(sol5_rope_ref_fixed(x, cos_q15, sin_q15, 2, out, exponents));
    CHECK(exponents[0] == 0 && exponents[1] == 0);
    for (unsigned i = 0; i < 128; ++i) CHECK(out[i] == 0.0f);

    for (unsigned i = 0; i < 128; ++i) x[i] = 0x1p-149f;
    CHECK(sol5_rope_ref_fixed(x, cos_q15, sin_q15, 2, out, exponents));
    CHECK(exponents[0] == 0 && exponents[1] == 0);
    for (unsigned i = 0; i < 128; ++i) CHECK(out[i] == 0.0f);
    return 0;
}

static void make_input_case(float *x, unsigned heads, int seed) {
    static const int head_exp[8] = {-12, -8, -1, 0, 1, 8, 13, 14};
    static const float factors[4] = {1.0f, 1.125f, 1.25f, 1.5f};
    for (unsigned h = 0; h < heads; ++h) {
        const int exponent = head_exp[h];
        for (unsigned i = 0; i < 64; ++i) {
            float value;
            if (((i + h + (unsigned)seed) % 13u) == 0u) {
                value = 0.0f;
            } else if (((i + (unsigned)seed) % 7u) == 0u) {
                value = ldexpf(1.0f, exponent - 20);
            } else {
                const float magnitude = factors[(i + h + (unsigned)seed) & 3u];
                value = ldexpf(magnitude, exponent);
                if ((i + h) & 1u) value = -value;
            }
            x[h * 64u + i] = value;
        }
        /* Ensure each head has its intended maximum exponent. */
        x[h * 64u + (h % 64u)] = ldexpf(1.5f, exponent);
    }
}

static int test_bounded_float_stress(void) {
    float x[8 * 64], fixed[8 * 64];
    double oracle[8 * 64];
    int16_t cos_q15[32], sin_q15[32], exponents[8];
    float max_abs_error = 0.0f;
    float max_error_steps = 0.0f;
    unsigned tested_heads = 0;
    make_corner_tables(cos_q15, sin_q15);

    const unsigned sizes[] = {2u, 8u};
    for (unsigned si = 0; si < sizeof(sizes) / sizeof(sizes[0]); ++si) {
        const unsigned heads = sizes[si];
        make_input_case(x, heads, (int)si);
        CHECK(sol5_rope_ref_fixed(x, cos_q15, sin_q15, heads, fixed,
                                  exponents));
        CHECK(sol5_rope_ref_float(x, cos_q15, sin_q15, heads, oracle));
        for (unsigned h = 0; h < heads; ++h) {
            const float step = ldexpf(1.0f, (int)exponents[h] - 14);
            for (unsigned i = 0; i < 64; ++i) {
                const unsigned at = h * 64u + i;
                const float error = (float)fabs((double)fixed[at] - oracle[at]);
                const float steps = error / step;
                if (error > max_abs_error) max_abs_error = error;
                if (steps > max_error_steps) max_error_steps = steps;
            }
        }
        tested_heads += heads;
    }
    printf("rope-f32: cases=2, heads=%u, max_abs_error=%.8g, "
           "max_error=%.6g Q14 steps\n",
           tested_heads, max_abs_error, max_error_steps);
    CHECK(max_error_steps <= 2.0f);
    return 0;
}

static int test_positive_q14_endpoint(void) {
    float x[128],out[128];double ref[128];int16_t c[32],sn[32],e[2];
    make_corner_tables(c,sn);
    for(unsigned i=0;i<128;i++)x[i]=(i&1)?32767.0f:-32767.0f;
    CHECK(sol5_rope_ref_fixed(x,c,sn,2,out,e));
    CHECK(sol5_rope_ref_float(x,c,sn,2,ref));
    for(unsigned h=0;h<2;h++)for(unsigned j=0;j<64;j++)CHECK(fabs((double)out[h*64+j]-ref[h*64+j])<=2.0*ldexp(1.0,e[h]-14));
    return 0;
}

static int test_rejection_is_transactional(void) {
    float x[128], out[128];
    int16_t cos_q15[32], sin_q15[32], exponents[2];
    make_corner_tables(cos_q15, sin_q15);
    for (unsigned i = 0; i < 128; ++i) {
        x[i] = 1.0f;
        out[i] = -123.0f;
    }

    for (unsigned i = 0; i < 128; ++i) x[i] = 0x1p-13f;
    CHECK(!sol5_rope_ref_fixed(x, cos_q15, sin_q15, 2, out, exponents));
    CHECK(out[0] == -123.0f && out[127] == -123.0f);

    for (unsigned i = 0; i < 128; ++i) x[i] = 1.0f;
    x[19] = 0x1p15f;
    CHECK(!sol5_rope_ref_fixed(x, cos_q15, sin_q15, 2, out, exponents));
    CHECK(out[0] == -123.0f && out[127] == -123.0f);


    x[19] = INFINITY;
    CHECK(!sol5_rope_ref_fixed(x, cos_q15, sin_q15, 2, out, exponents));
    CHECK(out[0] == -123.0f && out[127] == -123.0f);

    x[19] = 1.0f;
    for (unsigned j = 0; j < 32; ++j) {
        cos_q15[j] = 0;
        sin_q15[j] = 0;
    }
    CHECK(!sol5_rope_ref_fixed(x, cos_q15, sin_q15, 2, out, exponents));
    CHECK(out[0] == -123.0f && out[127] == -123.0f);

    for (unsigned j = 0; j < 32; ++j) {
        cos_q15[j] = 32767;
        sin_q15[j] = 32767;
    }
    CHECK(!sol5_rope_ref_fixed(x, cos_q15, sin_q15, 2, out, exponents));
    CHECK(out[0] == -123.0f && out[127] == -123.0f);
    return 0;
}

int main(void) {
    CHECK(test_gold_axes_and_zero() == 0);
    CHECK(test_bounded_float_stress() == 0);
    CHECK(test_positive_q14_endpoint() == 0);
    CHECK(test_rejection_is_transactional() == 0);
    puts("SOL5 RoPE fixed-contract host checks PASS");
    return 0;
}
