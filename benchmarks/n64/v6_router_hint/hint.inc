#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

enum {
    ROWS = 24, COLS = 768, K = 8, REPS = 4, CASES = 12,
    LANES = 8, GROUP = 32, STRIP = 256, STRIPS = 3, TILES = 3,
    GROUPS = STRIP/GROUP, ACT_AT = 0x800, OUT_AT = 0xa00, GUARD_AT = 0xb00,
    DOT_BOUND = COLS*127*2047, GROUP_BOUND = GROUP*127*2047
};
_Static_assert(DOT_BOUND == 199656192 && GROUP_BOUND < (1<<23), "signed exact range");

typedef struct { uint16_t hi[LANES], mid[LANES]; } Slice;
static _Alignas(64) float residual[COLS], row_scale[ROWS];
static _Alignas(64) int8_t weight[STRIPS][TILES][STRIP][LANES];
static _Alignas(64) int16_t act[STRIPS][STRIP];
static _Alignas(64) struct {
    uint8_t pre[64];
    Slice tiles[STRIPS][TILES][GROUPS];
    uint8_t post[64];
} raw;
static _Alignas(64) struct {
    uint8_t pre[64];
    int32_t dots[ROWS];
    float scores[ROWS];
    unsigned ids[K];
    uint8_t post[64];
} out;
_Static_assert(sizeof(Slice)*GROUPS == 256 && sizeof weight == 18432 &&
               sizeof act == 1536 && sizeof row_scale == 96, "transport extent");

static uint32_t bits(float f)
{
    uint32_t u;
    memcpy(&u,&f,sizeof u);
    return u;
}

static float abs_f(float f)
{
    return f < 0.0f ? -f : f;
}

static int quant(float f, float scale, int limit)
{
    if (scale == 0.0f)
        return 0;
    const float units = f/scale;
    const int q = (int)(units + (units < 0.0f ? -0.5f : 0.5f));
    return q < -limit ? -limit : q > limit ? limit : q;
}

static uint32_t mix(uint32_t i)
{
    i ^= i>>16;
    i *= UINT32_C(0x7feb352d);
    i ^= i>>15;
    i *= UINT32_C(0x846ca68b);
    return i ^ (i>>16);
}

static float folded(unsigned fixture, unsigned e, unsigned i)
{
    if (fixture == 1) {
        if (e >= 16)
            return 0.0f; // zero-scale rows
        const float x = (i&1 ? -1.0f : 1.0f);
        return e < 8 ? x : -x;
    }
    const float norm = ((int)(mix(i+73)&511)-256)*0x1p-8f;
    const float router = ((int)(mix(e*COLS+i+149)&2047)-1024)*0x1p-12f;
    return norm*router;
}

static float fixture_input(unsigned fixture, unsigned i)
{
    if (fixture == 2)
        return i&1 ? -0.0f : 0.0f;
    if (fixture == 1) {
        if (i == 2 || i == 3)
            return i&1 ? -0.5f : 0.5f;
        if (i == 4 || i == 5)
            return i&1 ? -0.0f : 0.0f;
        return i&1 ? -2047.0f : 2047.0f;
    }
    return ((int)(mix(i+21)&4095)-2048)*0x1p-9f;
}

/* Synthetic fixture encoder. The wire bytes per column are eight signed W8
 * lanes in expert order. N64 float and halfword memory is big-endian. */
static void fixture_pack(unsigned fixture)
{
    for (unsigned i = 0; i < COLS; ++i)
        residual[i] = fixture_input(fixture,i);
    for (unsigned e = 0; e < ROWS; ++e) {
        float max = 0.0f;
        for (unsigned i = 0; i < COLS; ++i) {
            const float v = abs_f(folded(fixture,e,i));
            if (v > max)
                max = v;
        }
        row_scale[e] = max/127.0f;
        for (unsigned i = 0; i < COLS; ++i)
            weight[i/STRIP][e/LANES][i%STRIP][e%LANES] =
                (int8_t)quant(folded(fixture,e,i),row_scale[e],127);
    }
}

static __attribute__((noinline)) void prepare_act(void)
{
    float max = 0.0f;
    for (unsigned i = 0; i < COLS; ++i) {
        const float v = abs_f(residual[i]);
        if (v > max)
            max = v;
    }
    const float scale = max/2047.0f;
    if (scale == 0.0f) {
        memset(act,0,sizeof act);
        return;
    }
    for (unsigned s = 0; s < STRIPS; ++s)
        for (unsigned i = 0; i < STRIP; ++i)
            act[s][i] = (int16_t)quant(residual[s*STRIP+i],scale,2047);
}

static int32_t unpack(const Slice *v, unsigned lane)
{
    /* ACC = dot << 24. Reconstruct signed bits 47:24 without signed shifts. */
    const uint32_t top = ((uint32_t)v->hi[lane]<<8) | (v->mid[lane]>>8);
    return (int32_t)top - ((top & 0x800000) ? 0x1000000 : 0);
}

static __attribute__((noinline)) void rank_hint(void)
{
    for (unsigned t = 0; t < TILES; ++t)
        for (unsigned l = 0; l < LANES; ++l) {
            int32_t dot = 0;
            for (unsigned s = 0; s < STRIPS; ++s)
                for (unsigned g = 0; g < GROUPS; ++g)
                    dot += unpack(&raw.tiles[s][t][g],l);
            const unsigned e = t*LANES+l;
            out.dots[e] = dot;
            out.scores[e] = (float)dot*row_scale[e];
        }
    uint32_t used = 0;
    for (unsigned j = 0; j < K; ++j) {
        unsigned best = ROWS;
        for (unsigned e = 0; e < ROWS; ++e)
            if (!(used & (1u<<e)) && (best == ROWS || out.scores[e] > out.scores[best]))
                best = e;
        out.ids[j] = best;
        used |= 1u<<best;
    }
}

typedef struct { unsigned act, partial, dot, score, rank, guard; } Errors;

static int oracle_code(float x, float scale)
{
    if (scale == 0.0f)
        return 0;
    volatile float units = abs_f(x)/scale;
    volatile float rounded = units+0.5f;
    const int magnitude = (int)rounded;
    return x < 0.0f ? -magnitude : magnitude;
}

static unsigned guard_bad(const uint8_t *p, unsigned n)
{
    unsigned bad = 0;
    for (unsigned i = 0; i < n; ++i)
        bad += p[i] != 0xa5;
    return bad;
}

static Errors verify(unsigned fixture)
{
    Errors bad = {0};
    int16_t codes[COLS];
    float scores[ROWS], max = 0.0f;
    unsigned order[ROWS];
    for (unsigned i = 0; i < COLS; ++i) {
        const float magnitude = abs_f(fixture_input(fixture,i));
        if (magnitude > max)
            max = magnitude;
    }
    volatile float a_scale = max/2047.0f;
    for (unsigned i = 0; i < COLS; ++i) {
        codes[i] = (int16_t)oracle_code(fixture_input(fixture,i),a_scale);
        bad.act += act[i/STRIP][i%STRIP] != codes[i];
    }
    for (unsigned e = 0; e < ROWS; ++e) {
        float row_max = 0.0f;
        for (unsigned i = 0; i < COLS; ++i) {
            const float v = abs_f(folded(fixture,e,i));
            if (v > row_max)
                row_max = v;
        }
        volatile float scale = row_max/127.0f;
        bad.score += bits(row_scale[e]) != bits(scale);
        int64_t dot = 0;
        for (unsigned s = 0; s < STRIPS; ++s)
            for (unsigned g = 0; g < GROUPS; ++g) {
                int64_t partial = 0;
                for (unsigned c = 0; c < GROUP; ++c) {
                    const unsigned col = g*GROUP+c;
                    const unsigned i = s*STRIP+col;
                    const int q = oracle_code(folded(fixture,e,i),scale);
                    bad.partial += weight[s][e/LANES][col][e%LANES] != q;
                    partial += q*codes[i];
                }
                const Slice *slice = &raw.tiles[s][e/LANES][g];
                const uint32_t expected = (uint32_t)partial<<8;
                bad.partial += slice->hi[e%LANES] != (expected>>16) ||
                               slice->mid[e%LANES] != (expected&0xffff);
                dot += partial;
            }
        bad.dot += dot != out.dots[e];
        volatile float score = (float)dot*scale;
        scores[e] = score;
        bad.score += bits(out.scores[e]) != bits(score);
        unsigned j = e;
        while (j && scores[order[j-1]] < score) {
            order[j] = order[j-1];
            --j;
        }
        order[j] = e;
    }
    for (unsigned j = 0; j < K; ++j)
        bad.rank += out.ids[j] != order[j];
    if (fixture == 1) {
        bad.act += act[0][0] != 2047 || act[0][1] != -2047 ||
                   act[0][2] != 1 || act[0][3] != -1;
        bad.dot += out.dots[0] != 198616570 || out.dots[8] != -198616570;
    }
    bad.guard = guard_bad(raw.pre,sizeof raw.pre) + guard_bad(raw.post,sizeof raw.post) +
                guard_bad(out.pre,sizeof out.pre) + guard_bad(out.post,sizeof out.post);
    return bad;
}

static bool passed(Errors e)
{
    return !(e.act|e.partial|e.dot|e.score|e.rank|e.guard);
}
