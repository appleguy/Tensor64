#ifndef TB_V6_FP16_ATTENTION_H
#define TB_V6_FP16_ATTENTION_H

#include <stdint.h>
#include <string.h>

/* Include after from_half and softmax. Use strict FP32, with contraction off.
 * KV layout is [4][capacity][64], with 1 <= live <= capacity. q and
 * attended are [12][64]. All buffers are disjoint. */
enum { TB_V6_ATTN_DIM = 64, TB_V6_ATTN_KV = 4, TB_V6_ATTN_GROUP = 3 };

static inline void tb_v6_scalar_qk(const float *q, const uint16_t *keys,
                                  int live, float *score)
{
    for (int prior = 0; prior < live; ++prior) {
        float a = 0;
        for (int i = 0; i < TB_V6_ATTN_DIM; ++i)
            a += q[i] * from_half(keys[i]);
        score[prior] = a * 0.125f;
        keys += TB_V6_ATTN_DIM;
    }
}

static inline void tb_v6_scalar_av(const uint16_t *values, int live,
                                  float *dst, const float *score)
{
    memset(dst, 0, TB_V6_ATTN_DIM * sizeof(float));
    for (int prior = 0; prior < live; ++prior) {
        for (int i = 0; i < TB_V6_ATTN_DIM; ++i)
            dst[i] += score[prior] * from_half(values[i]);
        values += TB_V6_ATTN_DIM;
    }
}

static inline void tb_v6_scalar(const float *q, const uint16_t *keys0,
                               const uint16_t *values0, int capacity, int live,
                               float *attended, float *scores3)
{
    for (int kv = 0; kv < TB_V6_ATTN_KV; ++kv) {
        for (int h = 0; h < TB_V6_ATTN_GROUP; ++h) {
            tb_v6_scalar_qk(q, keys0, live, scores3);
            softmax(scores3, live);
            tb_v6_scalar_av(values0, live, attended, scores3);
            q += TB_V6_ATTN_DIM;
            attended += TB_V6_ATTN_DIM;
        }
        keys0 += capacity * TB_V6_ATTN_DIM;
        values0 += capacity * TB_V6_ATTN_DIM;
    }
}

static inline void tb_v6_grouped_qk(const float *restrict q,
                                   const uint16_t *restrict keys, int live,
                                   int capacity, float *restrict score)
{
    float *s1 = score + capacity, *s2 = s1 + capacity;
    for (int prior = 0; prior < live; ++prior) {
        float a0 = 0, a1 = 0, a2 = 0;
        for (int i = 0; i < TB_V6_ATTN_DIM; ++i) {
            const float k = from_half(keys[i]);
            a0 += q[i] * k;
            a1 += q[TB_V6_ATTN_DIM + i] * k;
            a2 += q[2 * TB_V6_ATTN_DIM + i] * k;
        }
        score[prior] = a0 * 0.125f;
        s1[prior] = a1 * 0.125f;
        s2[prior] = a2 * 0.125f;
        keys += TB_V6_ATTN_DIM;
    }
}

static inline void tb_v6_grouped_softmax(float *score, int capacity, int live)
{
    for (int h = 0; h < TB_V6_ATTN_GROUP; ++h)
        softmax(score + h * capacity, live);
}

static inline void tb_v6_grouped_av(const uint16_t *restrict values,
                                   int live, int capacity, float *restrict dst,
                                   const float *restrict score)
{
    float *d1 = dst + TB_V6_ATTN_DIM, *d2 = d1 + TB_V6_ATTN_DIM;
    const float *s1 = score + capacity, *s2 = s1 + capacity;
    memset(dst, 0, TB_V6_ATTN_GROUP * TB_V6_ATTN_DIM * sizeof(float));
    for (int prior = 0; prior < live; ++prior) {
        const float p0 = score[prior], p1 = s1[prior], p2 = s2[prior];
        for (int i = 0; i < TB_V6_ATTN_DIM; ++i) {
            const float v = from_half(values[i]);
            dst[i] += p0 * v;
            d1[i] += p1 * v;
            d2[i] += p2 * v;
        }
        values += TB_V6_ATTN_DIM;
    }
}

static inline void tb_v6_grouped(const float *q, const uint16_t *keys0,
                                const uint16_t *values0, int capacity, int live,
                                float *attended, float *scores3)
{
    for (int kv = 0; kv < TB_V6_ATTN_KV; ++kv) {
        tb_v6_grouped_qk(q, keys0, live, capacity, scores3);
        tb_v6_grouped_softmax(scores3, capacity, live);
        tb_v6_grouped_av(values0, live, capacity, attended, scores3);
        q += TB_V6_ATTN_GROUP * TB_V6_ATTN_DIM;
        attended += TB_V6_ATTN_GROUP * TB_V6_ATTN_DIM;
        keys0 += capacity * TB_V6_ATTN_DIM;
        values0 += capacity * TB_V6_ATTN_DIM;
    }
}

#endif
