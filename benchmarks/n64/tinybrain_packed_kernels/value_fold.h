#ifndef TB_PK_VALUE_FOLD_H
#define TB_PK_VALUE_FOLD_H

#include <stdint.h>
#include <string.h>

/* Opt-in CPU return half of the packed V RSP projection. Same ABI as
 * fold_q8. The original Q8_0 trailer is finite, little-endian binary16.
 * All 11 significand bits convert exactly to float. One exact binary
 * shift also recovers either zero sign and the entire subnormal bin.
 * Non-finite trailers are outside the packet contract. */
struct tb_pk_half_parts {
    int32_t base;
    float unit;
};

#define TB_V_FOUR(b,p) {b,p}, {b+256,p}, {b+512,p}, {b+768,p}
#define TB_V_NORMAL(p) TB_V_FOUR(1024,p)
#define TB_V_SIGN(s) \
    TB_V_FOUR(0,s 0x1p-24f), TB_V_NORMAL(s 0x1p-24f), \
    TB_V_NORMAL(s 0x1p-23f), TB_V_NORMAL(s 0x1p-22f), \
    TB_V_NORMAL(s 0x1p-21f), TB_V_NORMAL(s 0x1p-20f), \
    TB_V_NORMAL(s 0x1p-19f), TB_V_NORMAL(s 0x1p-18f), \
    TB_V_NORMAL(s 0x1p-17f), TB_V_NORMAL(s 0x1p-16f), \
    TB_V_NORMAL(s 0x1p-15f), TB_V_NORMAL(s 0x1p-14f), \
    TB_V_NORMAL(s 0x1p-13f), TB_V_NORMAL(s 0x1p-12f), \
    TB_V_NORMAL(s 0x1p-11f), TB_V_NORMAL(s 0x1p-10f), \
    TB_V_NORMAL(s 0x1p-9f), TB_V_NORMAL(s 0x1p-8f), \
    TB_V_NORMAL(s 0x1p-7f), TB_V_NORMAL(s 0x1p-6f), \
    TB_V_NORMAL(s 0x1p-5f), TB_V_NORMAL(s 0x1p-4f), \
    TB_V_NORMAL(s 0x1p-3f), TB_V_NORMAL(s 0x1p-2f), \
    TB_V_NORMAL(s 0x1p-1f), TB_V_NORMAL(s 0x1p+0f), \
    TB_V_NORMAL(s 0x1p+1f), TB_V_NORMAL(s 0x1p+2f), \
    TB_V_NORMAL(s 0x1p+3f), TB_V_NORMAL(s 0x1p+4f), \
    TB_V_NORMAL(s 0x1p+5f), TB_V_FOUR(0,__builtin_nanf(""))

static const _Alignas(16) struct tb_pk_half_parts tb_pk_value_parts[256] = {
    TB_V_SIGN(+), TB_V_SIGN(-)
};
#undef TB_V_SIGN
#undef TB_V_NORMAL
#undef TB_V_FOUR

static inline float tb_pk_value_half(const uint8_t *p)
{
    const struct tb_pk_half_parts *part = tb_pk_value_parts + p[1];
    return (float)(part->base + p[0]) * part->unit;
}

static inline float tb_pk_value_term(float scale, const uint8_t *meta, const uint16_t *words)
{
    /* Raw HI and MD are in host halfword order. Concatenation gives
     * signed dot * 256. The RSP returns zero in the bottom eight bits. */
    int16_t hi;
    memcpy(&hi, words, sizeof hi);
    const int32_t dot = 256 * (int32_t)hi + (words[8] >> 8);
    const float combined = scale * tb_pk_value_half(meta);
    return (float)dot * combined;
}

/* Eight independent output rows. Preserve each row's eight ordered
 * contributions per slab, including the prior slab's rounded sum.
 * Build with -fno-fast-math -ffp-contract=off. No input aliases output. */
static __attribute__((noinline)) void tb_pk_value_fold(
    const float *scale, const uint8_t *meta, const uint16_t *words, float *out)
{
    for (unsigned j = 0; j < 8; j += 4) {
        float a = out[j], b = out[j+1], c = out[j+2], d = out[j+3];
        for (unsigned g = 0; g < 8; ++g) {
            const uint8_t *m = meta + 16*g + 2*j;
            const uint16_t *w = words + 16*g + j;
            a += tb_pk_value_term(scale[g], m, w);
            b += tb_pk_value_term(scale[g], m+2, w+1);
            c += tb_pk_value_term(scale[g], m+4, w+2);
            d += tb_pk_value_term(scale[g], m+6, w+3);
        }
        out[j] = a;
        out[j+1] = b;
        out[j+2] = c;
        out[j+3] = d;
    }
}
#endif
