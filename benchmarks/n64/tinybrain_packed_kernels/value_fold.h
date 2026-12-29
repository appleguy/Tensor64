#ifndef TB_PK_VALUE_FOLD_H
#define TB_PK_VALUE_FOLD_H

#include <stdint.h>
#include <string.h>

/* Opt-in CPU return half of the packed V RSP projection. Same ABI as
 * fold_q8. The original Q8_0 trailer is finite, little-endian binary16.
 * For normal scales a 1 KiB table supplies sign, rebased exponent and
 * the first two fraction bits. OR in the remaining 8 bits directly.
 * Zero and subnormal mantissas are exact integers times signed 2^-24. */
/* Preserve the stock e=31 bit expansion too. Arithmetic on such
 * payloads still lies outside the finite-input contract. */
#define TB_V_BASE(i) (((uint32_t)(i) << 21) + (((i) >= 124 ? 224u : 112u) << 23))
#define TB_V_FOUR(s,i) ((s)|TB_V_BASE(i)), ((s)|TB_V_BASE(i+1)), \
                       ((s)|TB_V_BASE(i+2)), ((s)|TB_V_BASE(i+3))
#define TB_V_BIN(s,i) TB_V_FOUR(s,i), TB_V_FOUR(s,i+4), \
                      TB_V_FOUR(s,i+8), TB_V_FOUR(s,i+12)
#define TB_V_SIGN(s) TB_V_BIN(s,0), TB_V_BIN(s,16), TB_V_BIN(s,32), TB_V_BIN(s,48), \
                     TB_V_BIN(s,64), TB_V_BIN(s,80), TB_V_BIN(s,96), TB_V_BIN(s,112)
static const _Alignas(16) uint32_t tb_pk_value_parts[256] = {
    TB_V_SIGN(0u), TB_V_SIGN(0x80000000u)
};
#undef TB_V_SIGN
#undef TB_V_BIN
#undef TB_V_FOUR
#undef TB_V_BASE

static inline float tb_pk_value_half(const uint8_t *p)
{
    const unsigned hi = p[1], lo = p[0];
    if (__builtin_expect((hi & 124u) == 0, 0)) {
        const int frac = ((hi & 3u) << 8) | lo;
        return (float)frac * (hi & 128u ? -0x1p-24f : 0x1p-24f);
    }
    const uint32_t bits = tb_pk_value_parts[hi] | (lo << 13);
    float result;
    memcpy(&result, &bits, sizeof result);
    return result;
}

static inline float tb_pk_value_term(float scale, const uint8_t *meta, const uint16_t *words)
{
    /* Raw HI and MD are in host halfword order. Concatenation gives
     * signed dot * 256. The RSP returns zero in the bottom eight bits. */
    int16_t hi;
    memcpy(&hi, words, sizeof hi);
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    const int low = *(const unsigned char *)(words + 8);
#else
    const int low = words[8] >> 8;
#endif
    const int32_t dot = 256 * (int32_t)hi + low;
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
