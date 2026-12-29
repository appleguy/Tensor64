/* Opt-in extension of the packed bare-SP translation unit. */
#ifdef TB_PK_SW_WITH_ATTENTION
#include "attention.c"
#else
#include "packed_kernels.c"
#endif
#include "swiglu.h"

/* round(32768 / (1 + exp(i / 32))) for i = 0..512. The zero tail is
 * implicit. Keep a complete final cache line. Verified by the fixture. */
static const _Alignas(16) uint16_t sw_knots[520] = {
    16384, 16128, 15872, 15617, 15361, 15107, 14852, 14599, 14347, 14095, 13845, 13595,
    13348, 13101, 12856, 12613, 12371, 12132, 11894, 11658, 11424, 11193, 10964, 10737,
    10513, 10291, 10072, 9855, 9641, 9430, 9221, 9015, 8813, 8613, 8416, 8222,
    8031, 7843, 7658, 7476, 7297, 7122, 6949, 6780, 6613, 6450, 6289, 6132,
    5978, 5827, 5678, 5533, 5391, 5252, 5115, 4982, 4851, 4723, 4599, 4476,
    4357, 4240, 4126, 4015, 3906, 3800, 3696, 3595, 3496, 3400, 3306, 3214,
    3124, 3037, 2952, 2869, 2789, 2710, 2633, 2558, 2486, 2415, 2346, 2279,
    2213, 2150, 2088, 2028, 1969, 1912, 1856, 1802, 1750, 1699, 1649, 1601,
    1554, 1508, 1464, 1421, 1379, 1338, 1299, 1260, 1223, 1187, 1152, 1117,
    1084, 1052, 1021, 990, 961, 932, 904, 877, 851, 825, 800, 776,
    753, 730, 708, 687, 666, 646, 627, 608, 589, 572, 554, 537,
    521, 505, 490, 475, 461, 447, 433, 420, 407, 395, 383, 371,
    360, 349, 338, 328, 318, 308, 299, 290, 281, 272, 264, 256,
    248, 241, 233, 226, 219, 213, 206, 200, 194, 188, 182, 176,
    171, 166, 161, 156, 151, 146, 142, 138, 133, 129, 125, 121,
    118, 114, 111, 107, 104, 101, 98, 95, 92, 89, 86, 84,
    81, 79, 76, 74, 72, 69, 67, 65, 63, 61, 59, 57,
    56, 54, 52, 51, 49, 48, 46, 45, 43, 42, 41, 40,
    38, 37, 36, 35, 34, 33, 32, 31, 30, 29, 28, 27,
    26, 26, 25, 24, 23, 23, 22, 21, 21, 20, 19, 19,
    18, 18, 17, 16, 16, 15, 15, 15, 14, 14, 13, 13,
    12, 12, 12, 11, 11, 11, 10, 10, 10, 9, 9, 9,
    9, 8, 8, 8, 8, 7, 7, 7, 7, 6, 6, 6,
    6, 6, 6, 5, 5, 5, 5, 5, 5, 4, 4, 4,
    4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1,
};

struct sw_packet {
    uint16_t pair[64][2][8];
    uint16_t factor[16][2];
};
static _Alignas(16) struct sw_packet sw_io;
_Static_assert(sizeof sw_io == 2112 && sizeof sw_io.pair == 2048, "SwiGLU DMA");
_Static_assert(sizeof sw_knots <= 0x480 && 0x480 + sizeof sw_io == 0xcc0, "SwiGLU DMEM");

static float sw_factor(int e, uint32_t fraction)
{
    uint32_t u = (uint32_t)(e + 127) << 23 | fraction;
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

/* Scale the bias once per block instead of multiplying every input by
 * a power of two. The FP32 spacing at the bias is exactly the desired
 * quantization step. Its low 16 bits are zero. */
static uint16_t sw_round(float f, float bias)
{
    float biased = f + bias;
    uint32_t code;
    memcpy(&code, &biased, sizeof code);
    return (uint16_t)code;
}

/* Word-aligned float inputs. A memcpy from a pointer otherwise becomes
 * eight byte loads and eight stack stores per pair on the N64 toolchain. */
typedef uint32_t sw_word __attribute__((__may_alias__));

/* A single huge inactive lane should not set the scale of 31 active ones.
 * The reader's sigmoid is exactly zero below -80. Suppress zero products
 * on wide blocks only. Keep the original array intact for CPU fallback. */
static _Alignas(16) float sw_clean[2][32];
static bool sw_wide(const float *gate, const float *up, uint32_t *gm, uint32_t *um)
{
    *gm = *um = 0;
    for (unsigned i = 0; i < 32; ++i) {
        bool dead = gate[i] < -80.f || gate[i] == 0.f || up[i] == 0.f;
        sw_clean[0][i] = dead ? 0.f : gate[i];
        sw_clean[1][i] = dead ? 0.f : up[i];
        uint32_t g = *(const sw_word *)&sw_clean[0][i] & 0x7fffffff;
        uint32_t u = *(const sw_word *)&sw_clean[1][i] & 0x7fffffff;
        if (g > *gm) *gm = g;
        if (u > *um) *um = u;
    }
    return *gm < 0x43000000 && *um < 0x43000000;
}

static bool sw_pack(const float *gate, const float *up, float *out_scale)
{
    for (unsigned b = 0; b < 16; ++b, gate += 32, up += 32) {
        uint32_t gmax = 0, umax = 0, invalid = 0;
        for (unsigned i = 0; i < 32; ++i) {
            uint32_t g = *(const sw_word *)(gate + i) & 0x7fffffff;
            uint32_t u = *(const sw_word *)(up + i) & 0x7fffffff;
            if (g > gmax) gmax = g;
            if (u > umax) umax = u;
            invalid |= (g != 0) & (g < 0x2b800000);
            invalid |= (u != 0) & (u < 0x2b800000);
        }
        if (invalid || gmax > 0x477fe000 || umax > 0x477fe000)
            return false;
        const float *gsrc = gate, *usrc = up;
        if (gmax >= 0x43000000 || umax >= 0x43000000) {
            if (!sw_wide(gate, up, &gmax, &umax))
                return false;
            gsrc = sw_clean[0];
            usrc = sw_clean[1];
        }
        /* Raise the exponent if a peak would round to 32768. */
        int ge = gmax ? (int)((gmax + 256) >> 23) - 126 : 0;
        int ue = umax ? (int)((umax + 256) >> 23) - 126 : 0;
        /* g_code * 2^(ge-4) is Q11. For ge < -12 this rounds to zero. */
        sw_io.factor[b][0] = ge >= -12 && ge < 4 ? 1u << (ge + 12) : 0;
        sw_io.factor[b][1] = ge >= 4 ? 1u << (ge - 4) : 0;
        out_scale[b] = sw_factor(ge + ue - 30, 0);
        const float gi = sw_factor(ge + 8, 0x400000), ui = sw_factor(ue + 8, 0x400000);
        for (unsigned j = 0; j < 4; ++j) {
            volatile uint16_t (*pair)[8] = sw_io.pair[4 * b + j];
            for (unsigned i = 0; i < 8; ++i) {
                pair[0][i] = sw_round(gsrc[8 * j + i], gi);
                pair[1][i] = sw_round(usrc[8 * j + i], ui);
            }
        }
    }
    return true;
}

#ifdef TB_PK_HOST_TEST
static void sw_model(void)
{
    for (unsigned i = 0; i < 512; ++i) {
        uint16_t (*p)[8] = sw_io.pair[i / 8];
        const uint16_t *f = sw_io.factor[i / 32];
        int g = signed_half(p[0][i % 8]), u = signed_half(p[1][i % 8]);
        int mag = g < 0 ? -g : g;
        int x = mag * f[1] + ((mag * f[0] + 32768) >> 16);
        if (x > 32767) x = 32767;
        int a = sw_knots[x >> 6], b = sw_knots[(x >> 6) + 1];
        int c = (a * (64 - x % 64) + b * (x % 64) + 32) >> 6;
        int s = (g > 0 ? g : 0) - ((mag * c + 16384) >> 15);
        uint32_t product = (uint32_t)(s * u);
        p[0][i % 8] = product >> 16;
        p[1][i % 8] = (uint16_t)product;
    }
}
#else
extern const uint8_t tb_pk_sw_start[], tb_pk_sw_end[];
enum { CODE_SWIGLU = CODE_Q8 + 2 }; /* CODE_Q8+1 belongs to attention. */
#endif

#if defined(TB_PK_SW_CLOCK) && !defined(TB_PK_HOST_TEST)
struct tb_pk_sw_stamps tb_pk_sw_times;
#define SW_MARK(field) (tb_pk_sw_times.field = pk_count())
#else
#define SW_MARK(field) ((void)0)
#endif

#ifdef TB_PK_SW_AUDIT
/* Read-only fixture view. Verify after the caller's closing stamp. */
const uint16_t (*tb_pk_sw_audit(const uint16_t **knots))[2][8]
{
    *knots = sw_knots;
    return sw_io.pair;
}
#endif

enum tb_pk_sw_result tb_pk_swiglu(struct tb_pk_sp *sp, const float *gate, float *up)
{
    SW_MARK(start);
    if (!sp || sp->failed || !gate || !up || gate == up)
        return TB_PK_SW_ERROR;
    float scales[16];
    if (!sw_pack(gate, up, scales))
        return TB_PK_SW_CPU;
    SW_MARK(prepared);
#ifdef TB_PK_HOST_TEST
    sw_model();
#else
    if (sp->loaded != CODE_SWIGLU) {
        const size_t size = (uintptr_t)tb_pk_sw_end - (uintptr_t)tb_pk_sw_start;
        if (!size || size > 4096 || (size & 7) || ((uintptr_t)tb_pk_sw_start & 7) ||
            !transfer(0x1000, tb_pk_sw_start, size, false) ||
            !transfer(0, sw_knots, sizeof sw_knots, false))
            goto fault;
        sp->loaded = CODE_SWIGLU;
    }
    SW_MARK(loaded);
    data_cache_hit_writeback_invalidate(&sw_io, sizeof sw_io);
    if (!transfer(0x480, &sw_io, sizeof sw_io, false))
        goto fault;
    SW_MARK(staged);
    start_tile(0);
    SW_MARK(launched);
    const unsigned done = SP_STATUS_HALTED | SP_STATUS_BROKE;
    if (!wait_sp(done | DMA_MASK, done))
        goto fault;
    SW_MARK(halted);
    if (!transfer(0x480, sw_io.pair, sizeof sw_io.pair, true))
        goto fault;
    data_cache_hit_invalidate(sw_io.pair, sizeof sw_io.pair);
    SW_MARK(returned);
#endif
    for (unsigned t = 0; t < 64; ++t) {
        const uint16_t (*p)[8] = sw_io.pair[t];
        const float scale = scales[t / 4];
        for (unsigned i = 0; i < 8; ++i) {
            int32_t product = (int32_t)((uint32_t)p[0][i] << 16 | p[1][i]);
            up[t * 8 + i] = (float)product * scale;
        }
    }
    SW_MARK(end);
    return TB_PK_SW_OK;
#ifndef TB_PK_HOST_TEST
fault:
    sp->failed = true;
    return TB_PK_SW_ERROR;
#endif
}
#undef SW_MARK
