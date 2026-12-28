/* Standalone C11, -fno-fast-math -ffp-contract=off. For the optional Flux
 * comparison, prepend weight_affine.cpp through project() and define
 * TB_V8_AFFINE_REFERENCE against llama.cpp 79513e8f. */
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static inline float scale_of(const uint8_t *p)
{
    const unsigned h = p[0] | ((unsigned)p[1] << 8);
    const int exp = (h >> 10) & 31;
    const int frac = h & 1023;
    const float f = exp ? ldexpf((float)(1024 + frac), exp - 25)
                        : ldexpf((float)frac, -24);
    return h & 0x8000 ? -f : f;
}

#include "v8_affine.h"

static uint32_t bits(float value)
{
    uint32_t result;
    memcpy(&result, &value, sizeof result);
    return result;
}

/* Search backwards with >= to keep the earliest signed maximum. Use the
 * C library rounding function independently of the production bit trick. */
static float check_quant(const float *x, const tb_v8_input *q, int b)
{
    float peak = 0;
    for (int i = 255; i >= 0; --i)
        if (fabsf(x[i]) >= fabsf(peak)) peak = x[i];
    const float inv = peak == 0 ? 0.0f : -127.0f / peak;
    const float d = peak == 0 ? 0.0f : 1.0f / inv;
    assert(bits(q->d[b]) == bits(d));
    for (int g = 0; g < 8; ++g) {
        int sum = 0;
        for (int j = 32*g; j < 32*(g+1); ++j) {
            const int v = (int)nearbyintf(x[j] * inv);
            assert(q->qs[b][j] == v);
            sum += v;
        }
        assert(q->sums[b][g] == sum);
    }
    return d;
}

/* Construct groups from unpacked values. The oracle never decodes a nibble
 * or a packed scale and applies both affine terms separately per element. */
static float make_block(uint8_t *w, const int8_t *x, float d, int seed)
{
    static const struct { uint16_t h; float f; } scales[] = {
        {0, 0}, {1, 0x1p-24f}, {0x3ff, 1023 * 0x1p-24f},
        {0x400, 0x1p-14f}, {0x3555, 1365.0f / 4096.0f},
        {0x3c00, 1.0f}, {0xbc00, -1.0f}, {0x7bff, 65504.0f}
    };
    const int a = seed % 8, m = (seed / 8) % 8;
    memset(w, 0, 144);
    w[0] = (uint8_t)scales[a].h;
    w[1] = (uint8_t)(scales[a].h >> 8);
    w[2] = (uint8_t)scales[m].h;
    w[3] = (uint8_t)(scales[m].h >> 8);
    int64_t positive = 0, negative = 0;
    for (int g = 0; g < 8; ++g) {
        const int scale = (seed + 17*g) % 64;
        const int minval = (seed*5 + 13*g) % 64;
        if (g < 4) {
            w[4+g] = (uint8_t)scale;
            w[8+g] = (uint8_t)minval;
        } else {
            w[g] |= (uint8_t)((scale >> 4) << 6);
            w[4+g] |= (uint8_t)((minval >> 4) << 6);
            w[8+g] = (uint8_t)((scale & 15) | ((minval & 15) << 4));
        }
        for (int j = 0; j < 32; ++j) {
            const int nibble = (seed + 5*j + 7*g) % 16;
            w[16 + (g/2)*32 + j] |= (uint8_t)(nibble << (4*(g%2)));
            positive += scale * nibble * x[32*g+j];
            negative += minval * x[32*g+j];
        }
    }
    const float p = scales[a].f * (float)positive;
    const float n = scales[m].f * (float)negative;
    return d * (p - n);
}

static void check_rows(const float *x, int cols)
{
    tb_v8_input q;
    memset(&q, 0xa5, sizeof q);
    tb_v8_prepare(x, cols, &q);
    const int blocks = cols / 256;
    float d[3];
    for (int b = 0; b < blocks; ++b)
        d[b] = check_quant(x + 256*b, &q, b);
#ifdef TB_V8_AFFINE_REFERENCE
    block_q8_K ref[3];
    memset(ref, 0, sizeof ref);
    quantize_row_q8_K_ref(x, ref, cols);
    for (int b = 0; b < blocks; ++b) {
        assert(bits(q.d[b]) == bits(ref[b].d));
        assert(memcmp(q.qs[b], ref[b].qs, 256) == 0);
        for (int g = 0; g < 8; ++g)
            assert(q.sums[b][g] == ref[b].bsums[2*g] + ref[b].bsums[2*g+1]);
    }
#endif
    for (int seed = 0; seed < 64; ++seed) {
        uint8_t scratch[3*144 + 1];
        uint8_t *row = scratch + 1;  /* No aligned halfword loads. */
        float expected = 0;
        for (int b = 0; b < blocks; ++b)
            expected += make_block(row + 144*b, q.qs[b], d[b], seed + 29*b);
        const float got = tb_v8_affine(row, &q, cols);
        assert(bits(got) == bits(expected));
#ifdef TB_V8_AFFINE_REFERENCE
        block_q4_K weights[3];
        memcpy(weights, row, (size_t)blocks * 144);
        assert(bits(got) == bits(project(weights, ref, blocks)));
#endif
    }
}

int main(void)
{
    float x[768] = {0};
    x[0] = -0.0f;
    check_rows(x, 768);
    for (int b = 0; b < 2; ++b) {
        float *v = x + 256*b;
        v[0] = b ? -127.0f : 127.0f;
        v[1] = -v[0];
        for (int i = 2; i < 256; ++i)
            v[i] = (float)(i-129) + 0.5f;
    }
    /* Tiny float inputs and a subnormal block scale with finite inverse. */
    x[512] = 127.0f * 0x1p-127f;
    x[513] = -0x1p-149f;
    x[767] = -x[512];
    check_rows(x, 768);
    uint32_t rng = 0x56384146u;
    for (int k = 0; k < 32; ++k) {
        for (int j = 0; j < 768; ++j) {
            rng = rng * 1664525u + 1013904223u;
            x[j] = ((int)(rng >> 8) - 8388608) / (float)(700001 + j);
        }
        if (k == 0) memset(x + 256, 0, 256 * sizeof(float));
        check_rows(x, 256);
        check_rows(x, 512);
        check_rows(x, 768);
    }
    puts("V8 affine: 6272 bit-exact rows");
    return 0;
}
