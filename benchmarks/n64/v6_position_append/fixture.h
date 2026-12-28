#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum { HEADS = 12, LAYERS = 12, KV_HEADS = 4, DIM = 64,
       D = HEADS * DIM, KV = KV_HEADS * DIM, CAP = 128, BLOCK = 64, GUARD = 64 };
static const int positions[] = {0, 31, 63, 64, 127};
static const char arms[] = "rhfssfhr";
enum { CASES = sizeof positions / sizeof *positions * 2 * (sizeof arms - 1) };
static _Alignas(16) float phase_cos[DIM / 2], phase_sin[DIM / 2], frequency[DIM / 2];
#include "numerics.inc"

typedef float wide_block[2][KV_HEADS][BLOCK][DIM];
typedef struct {
    uint8_t pre[GUARD];
    union {
        uint16_t half[2][KV_HEADS][CAP][DIM];
        struct {
            wide_block low;
            uint8_t seam[GUARD];
            wide_block high;
        } wide;
    } data;
    uint8_t post[GUARD];
} layer_cache;

typedef struct {
    uint8_t pre[GUARD];
    float q[D], k[KV], v[KV];
    uint8_t post[GUARD];
} projected;

static _Alignas(64) layer_cache cache[LAYERS];
static _Alignas(64) projected input[LAYERS];
_Static_assert(sizeof cache[0].data.half[0] == 65536, "FP16 K/V distance");
_Static_assert(sizeof cache[0].data.wide.low[0] == 65536, "expanded K/V distance");
_Static_assert(sizeof(layer_cache) == 262336, "c128 two-block layout");

typedef void (*append_fn)(int, int);

static __attribute__((noinline)) void append_half(int layer, int pos)
{
    for (int h = 0; h < KV_HEADS; ++h)
        for (int i = 0; i < DIM; ++i) {
            cache[layer].data.half[0][h][pos][i] = to_half(input[layer].k[h * DIM + i]);
            cache[layer].data.half[1][h][pos][i] = to_half(input[layer].v[h * DIM + i]);
        }
}

static inline wide_block *wide(int layer, int pos)
{
    return pos < BLOCK ? &cache[layer].data.wide.low : &cache[layer].data.wide.high;
}

static __attribute__((noinline)) void append_wide(int layer, int pos)
{
    wide_block *dst = wide(layer, pos);
    const int row = pos % BLOCK;
    for (int h = 0; h < KV_HEADS; ++h)
        for (int i = 0; i < DIM; ++i) {
            (*dst)[0][h][row][i] = from_half(to_half(input[layer].k[h * DIM + i]));
            (*dst)[1][h][row][i] = from_half(to_half(input[layer].v[h * DIM + i]));
        }
}

static __attribute__((noinline)) void append_split(int layer, int pos)
{
    wide_block *dst = wide(layer, pos);
    const int row = pos % BLOCK;
    for (int h = 0; h < KV_HEADS; ++h)
        for (int i = 0; i < DIM; ++i)
            (*dst)[0][h][row][i] = from_half(to_half(input[layer].k[h * DIM + i]));
    for (int h = 0; h < KV_HEADS; ++h)
        for (int i = 0; i < DIM; ++i)
            (*dst)[1][h][row][i] = from_half(to_half(input[layer].v[h * DIM + i]));
}

static append_fn select_append(char arm)
{
    return arm == 's' ? append_split : arm == 'f' ? append_wide : append_half;
}

static void transform(int layer, int pos, bool query, append_fn push)
{
    if (query)
        rotate(input[layer].q, D);
    rotate(input[layer].k, KV);
    push(layer, pos);
}

static bool has_query(int layer, int lastq)
{
    return layer < LAYERS - 1 || lastq;
}

static float sample(unsigned layer, unsigned pos, unsigned side, unsigned i)
{
    static const uint32_t edges[] = {0, 0x80000000, 0x33000000, 0xb3000000,
        0x33000001, 0xb3000001, 0x33800000, 0xb3800000, 0x387fc000, 0xb87fc000,
        0x38800000, 0xb8800000, 0x3f801000, 0xbf801000, 0x3f803000, 0xbf803000};
    if (i < sizeof edges / sizeof *edges)
        return from_bits(edges[i]);
    uint32_t x = 0x527d8b13u + 0x9e3779b9u * ((layer * CAP + pos) * 5u * D + side * D + i);
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    x ^= x >> 16;
    return ((int)(x & 0xffffu) - 32768) * 0x1p-16f;
}

static void prepare_input(int layer, int pos)
{
    projected *s = &input[layer];
    memset(s->pre, 0xa5, GUARD);
    memset(s->post, 0xa5, GUARD);
    for (int i = 0; i < D; ++i)
        s->q[i] = sample(layer, pos, 0, i);
    for (int i = 0; i < KV; ++i) {
        s->k[i] = sample(layer, pos, 1, i);
        s->v[i] = sample(layer, pos, 2, i);
    }
}

/* The untouched adjacent logical rows are local guards, including across
 * the wide block boundary. The global objects and wide seam also have guards. */
static void *row_ptr(int layer, int pos, bool fp32, int side, int head)
{
    if (fp32)
        return (*wide(layer, pos))[side][head][pos % BLOCK];
    return cache[layer].data.half[side][head][pos];
}

typedef void (*span_fn)(void *, size_t);
static void touch_rows(int layer, int pos, bool fp32, span_fn fun)
{
    const size_t bytes = DIM * (fp32 ? sizeof(float) : sizeof(uint16_t));
    for (int p = pos - 1; p <= pos + 1; ++p) {
        if (p < 0 || p >= CAP)
            continue;
        for (int side = 0; side < 2; ++side)
            for (int head = 0; head < KV_HEADS; ++head)
                fun(row_ptr(layer, p, fp32, side, head), bytes);
    }
}

static void poison(void *p, size_t n) { memset(p, 0xa5, n); }

static void prepare(int pos, bool fp32)
{
    for (int l = 0; l < LAYERS; ++l) {
        poison(cache[l].pre, GUARD);
        poison(cache[l].post, GUARD);
        if (fp32)
            poison(cache[l].data.wide.seam, GUARD);
        touch_rows(l, pos, fp32, poison);
    }
}

/* Independent oracle quantizes in units of the destination half ULP. */
static uint16_t oracle_half(float v)
{
    const unsigned bits = bits_of(v);
    const unsigned sign = bits >> 16 & 0x8000u;
    const unsigned mag = bits & 0x7fffffffu;
    if (mag <= 0x33000000u)
        return sign;
    if (mag >= 0x477fe000u)
        return sign | 0x7bffu;
    const int e = (int)(mag >> 23) - 127;
    const int half_exp = e < -14 ? 0 : e + 15;
    const float inverse_ulp = e < -14 ? 0x1p24f : from_bits((unsigned)(137 - e) << 23);
    const float code = from_bits(mag) * inverse_ulp;
    unsigned whole = (unsigned)code;
    const float fraction = code - whole;
    whole += fraction > 0.5f || (fraction == 0.5f && (whole & 1));
    return sign | (half_exp ? (unsigned)(half_exp - 1) * 1024 + whole : whole);
}

static float oracle_expand(uint16_t h)
{
    const unsigned exp = h >> 10 & 31u;
    const unsigned sig = (h & 1023u) + (exp ? 1024u : 0u);
    const float unit = from_bits((exp ? exp + 102u : 103u) << 23);
    const float value = sig * unit;
    return h & 0x8000u ? -value : value;
}

static float oracle_rotate(int layer, int pos, int side, int i, const float *cs, const float *sn)
{
    const int j = (i % DIM) / 2;
    const float a = sample(layer, pos, side, i & ~1);
    const float b = sample(layer, pos, side, i | 1);
    if (i & 1) {
        volatile float x = a * sn[j], y = b * cs[j];
        return x + y;
    }
    volatile float x = a * cs[j], y = b * sn[j];
    return x - y;
}

static unsigned guard_bad(const void *data, size_t len)
{
    const uint8_t *p = data;
    unsigned bad = 0;
    for (size_t i = 0; i < len; ++i)
        bad += p[i] != 0xa5;
    return bad;
}

typedef struct { unsigned q, kv, guard, phase; } checks;

static checks verify(int pos, bool fp32, int lastq)
{
    checks c = {0};
    float cs[DIM/2], sn[DIM/2];
    for (int j = 0; j < DIM / 2; ++j) {
        const float angle = pos * frequency[j];
        cs[j] = cosf(angle);
        sn[j] = sinf(angle);
        c.phase += bits_of(cs[j]) != bits_of(phase_cos[j]);
        c.phase += bits_of(sn[j]) != bits_of(phase_sin[j]);
    }
    for (int l = 0; l < LAYERS; ++l) {
        for (int i = 0; i < D; ++i) {
            const float want = has_query(l, lastq) ? oracle_rotate(l, pos, 0, i, cs, sn) : sample(l, pos, 0, i);
            c.q += bits_of(input[l].q[i]) != bits_of(want);
        }
        for (int side = 0; side < 2; ++side)
            for (int h = 0; h < KV_HEADS; ++h) {
                const void *row = row_ptr(l, pos, fp32, side, h);
                for (int i = 0; i < DIM; ++i) {
                    const int k = h * DIM + i;
                    const float want = side ? sample(l, pos, 2, k) : oracle_rotate(l, pos, 1, k, cs, sn);
                    const float got = side ? input[l].v[k] : input[l].k[k];
                    c.kv += bits_of(got) != bits_of(want);
                    const uint16_t half = oracle_half(want);
                    c.kv += fp32 ? bits_of(((const float *)row)[i]) != bits_of(oracle_expand(half))
                                 : ((const uint16_t *)row)[i] != half;
                }
                const size_t bytes = DIM * (fp32 ? sizeof(float) : sizeof(uint16_t));
                if (pos > 0)
                    c.guard += guard_bad(row_ptr(l, pos - 1, fp32, side, h), bytes);
                if (pos + 1 < CAP)
                    c.guard += guard_bad(row_ptr(l, pos + 1, fp32, side, h), bytes);
            }
        c.guard += guard_bad(cache[l].pre, GUARD) + guard_bad(cache[l].post, GUARD)
                   + guard_bad(input[l].pre, GUARD) + guard_bad(input[l].post, GUARD);
        if (fp32)
            c.guard += guard_bad(cache[l].data.wide.seam, GUARD);
    }
    return c;
}

static bool ok(checks c) { return !(c.q | c.kv | c.guard | c.phase); }
