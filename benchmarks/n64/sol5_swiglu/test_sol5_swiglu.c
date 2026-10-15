#include "sol5_swiglu.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { \
    fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); return 1; \
} } while (0)

static uint32_t rng_state = 0x675431u;
static uint32_t rng(void)
{
    rng_state = rng_state * 1664525u + 1013904223u;
    return rng_state;
}

static float unit_signed(void)
{
    return ((float)(rng() & 0x00ffffffu) / 8388608.0f) - 1.0f;
}

static float bounded_unit(void)
{
    float value = unit_signed();
    if (value > 0.98f) value = 0.98f;
    if (value < -0.98f) value = -0.98f;
    return value;
}

static double sigmoid_ref(double x)
{
    if (x >= 0.0) return 1.0 / (1.0 + exp(-x));
    const double e = exp(x);
    return e / (1.0 + e);
}

static float fixed_value(const Sol5SwigluValue *v)
{
    return ldexpf((float)v->mantissa_q28, v->exponent2);
}

static void fill_case(float *g, float *u, unsigned n, unsigned kind)
{
    for (unsigned i = 0; i < n; ++i) {
        if (kind == 0) {
            g[i] = bounded_unit() * 8.0f;
            u[i] = bounded_unit() * 32.0f;
        } else if (kind == 1) {
            static const float edge[] = {
                -16.0f, -8.0f, -2.0f, -0.0625f, -0.001953125f,
                0.0f, 0.001953125f, 0.0625f, 2.0f, 8.0f, 16.0f
            };
            g[i] = edge[i % (sizeof(edge) / sizeof(edge[0]))];
            u[i] = bounded_unit() * 16.0f;
        } else {
            const int e = -12 + (int)(rng() % 27u);
            float m = 0.5f + (float)(rng() & 0xffffu) / 131072.0f;
            if (m > 0.98f) m = 0.98f;
            u[i] = ldexpf((i & 1u) ? -m : m, e);
            g[i] = unit_signed() * 4.0f;
            if ((i & 31u) == 0u) g[i] = 0.0f;
        }
    }
}

static int run_case(unsigned n, unsigned kind, double *worst_rel_l1,
                    double *worst_max_abs)
{
    float *g = calloc(n, sizeof(*g));
    float *u = calloc(n, sizeof(*u));
    int16_t *g8 = calloc(n, sizeof(*g8));
    int16_t *g14 = calloc(n, sizeof(*g14));
    int16_t *u14 = calloc(n, sizeof(*u14));
    Sol5SwigluValue *out = calloc(n, sizeof(*out));
    if (!g || !u || !g8 || !g14 || !u14 || !out) return 1;

    fill_case(g, u, n, kind);
    Sol5SwigluMeta meta;
    const int prepare_status = sol5_swiglu_prepare(g, u, n, g8, g14, u14, &meta);
    if (prepare_status != SOL5_SWIGLU_STATUS_OK)
        fprintf(stderr, "prepare rejected n=%u kind=%u status=%d\n",
                n, kind, prepare_status);
    CHECK(prepare_status == SOL5_SWIGLU_STATUS_OK);
    CHECK(sol5_swiglu_ref_fixed(g8, g14, u14, n, &meta, out) ==
          SOL5_SWIGLU_STATUS_OK);

    double error_l1 = 0.0, reference_l1 = 0.0, max_abs = 0.0;
    for (unsigned i = 0; i < n; ++i) {
        const double ref = (double)g[i] * sigmoid_ref(g[i]) * (double)u[i];
        const double got = fixed_value(&out[i]);
        const double err = fabs(got - ref);
        error_l1 += err;
        reference_l1 += fabs(ref);
        if (err > max_abs) max_abs = err;
    }
    const double rel_l1 = error_l1 / fmax(reference_l1, 1.0e-30);
    if (rel_l1 > *worst_rel_l1) *worst_rel_l1 = rel_l1;
    if (max_abs > *worst_max_abs) *worst_max_abs = max_abs;
    printf("stress n=%u kind=%u gate_exp=%d up_exp=%d rel_l1=%.8g max_abs=%.8g\n",
           n, kind, meta.gate_exp2, meta.up_exp2, rel_l1, max_abs);

    free(g); free(u); free(g8); free(g14); free(u14); free(out);
    return 0;
}

static int test_reject_is_transactional(void)
{
    const unsigned n = 1024;
    float *g = calloc(n, sizeof(*g));
    float *u = calloc(n, sizeof(*u));
    int16_t *g8 = calloc(n, sizeof(*g8));
    int16_t *g14 = calloc(n, sizeof(*g14));
    int16_t *u14 = calloc(n, sizeof(*u14));
    Sol5SwigluValue *out = calloc(n, sizeof(*out));
    CHECK(g && u && g8 && g14 && u14 && out);
    Sol5SwigluMeta meta = {2, 3};
    for (unsigned i = 0; i < n; ++i) {
        g[i] = 1.0f;
        u[i] = -2.0f;
        out[i] = (Sol5SwigluValue){123, 7, 9};
    }
    g[19] = 16.5f;
    CHECK(sol5_swiglu_prepare(g, u, n, g8, g14, u14, &meta) ==
          SOL5_SWIGLU_STATUS_RANGE);
    CHECK(g8[0] == 0 && g14[0] == 0 && u14[0] == 0);
    g[19] = INFINITY;
    CHECK(sol5_swiglu_prepare(g, u, n, g8, g14, u14, &meta) ==
          SOL5_SWIGLU_STATUS_NONFINITE);
    g[19] = NAN;
    CHECK(sol5_swiglu_prepare(g, u, n, g8, g14, u14, &meta) ==
          SOL5_SWIGLU_STATUS_NONFINITE);
    CHECK(meta.gate_exp2 == 2 && meta.up_exp2 == 3);

    g[19] = 1.0f;
    u[37] = 0x1p-140f;
    CHECK(sol5_swiglu_prepare(g, u, n, g8, g14, u14, &meta) ==
          SOL5_SWIGLU_STATUS_UNSUPPORTED);
    u[37] = -2.0f;
    CHECK(sol5_swiglu_prepare(g, u, n, g8, g14, u14, &meta) ==
          SOL5_SWIGLU_STATUS_OK);
    g8[19] = 4097;
    CHECK(sol5_swiglu_ref_fixed(g8, g14, u14, n, &meta, out) ==
          SOL5_SWIGLU_STATUS_RANGE);
    CHECK(out[0].mantissa_q28 == 123 && out[0].exponent2 == 7 &&
          out[0].reserved == 9);
    free(g); free(u); free(g8); free(g14); free(u14); free(out);
    return 0;
}

static int test_signed_exponent_extremes(void)
{
    const unsigned n = 1024;
    int16_t *g8 = calloc(n, sizeof(*g8));
    int16_t *g14 = calloc(n, sizeof(*g14));
    int16_t *u14 = calloc(n, sizeof(*u14));
    Sol5SwigluValue *out = calloc(n, sizeof(*out));
    CHECK(g8 && g14 && u14 && out);

    Sol5SwigluMeta meta = {-11, -11};
    for (unsigned i = 0; i < n; ++i) {
        g8[i] = -4096;
        g14[i] = -16383;
        u14[i] = -16383;
    }
    CHECK(sol5_swiglu_ref_fixed(g8, g14, u14, n, &meta, out) ==
          SOL5_SWIGLU_STATUS_OK);
    CHECK(out[0].exponent2 == SOL5_SWIGLU_OUTPUT_EXP_MIN);
    CHECK(out[0].mantissa_q28 > 0);

    meta.gate_exp2 = 5;
    meta.up_exp2 = 15;
    for (unsigned i = 0; i < n; ++i) {
        g8[i] = 4096;
        g14[i] = 16383;
        u14[i] = 16383;
    }
    CHECK(sol5_swiglu_ref_fixed(g8, g14, u14, n, &meta, out) ==
          SOL5_SWIGLU_STATUS_OK);
    CHECK(out[0].exponent2 == SOL5_SWIGLU_OUTPUT_EXP_MAX);
    CHECK(out[0].mantissa_q28 > 0);
    free(g8); free(g14); free(u14); free(out);
    return 0;
}

static int test_q14_endpoints(void)
{
    const unsigned n=1024;float g[1024],u[1024];int16_t g8[1024],g14[1024],u14[1024];Sol5SwigluMeta meta;
    for(unsigned i=0;i<n;i++){g[i]=1;u[i]=(i&1)?nextafterf(32768.0f,0.0f):-nextafterf(32768.0f,0.0f);}
    CHECK(sol5_swiglu_prepare(g,u,n,g8,g14,u14,&meta)==SOL5_SWIGLU_STATUS_OK);
    CHECK(u14[0]==-16384&&u14[1]==16384);
    return 0;
}

int main(void)
{
    double worst_rel_l1 = 0.0, worst_max_abs = 0.0;
    CHECK(test_reject_is_transactional() == 0);
    CHECK(test_signed_exponent_extremes() == 0);
    CHECK(test_q14_endpoints() == 0);
    const unsigned ns[] = {1024, 2048, 4096};
    for (unsigned ni = 0; ni < sizeof(ns) / sizeof(ns[0]); ++ni)
        for (unsigned kind = 0; kind < 3; ++kind)
            CHECK(run_case(ns[ni], kind, &worst_rel_l1, &worst_max_abs) == 0);
    printf("summary worst_relative_l1=%.8g worst_absolute_error=%.8g\n",
           worst_rel_l1, worst_max_abs);
    CHECK(worst_rel_l1 <= 0.01);
    return 0;
}
