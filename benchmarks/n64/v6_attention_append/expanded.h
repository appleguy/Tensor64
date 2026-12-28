#ifndef V6_ATTENTION_EXPANDED_H
#define V6_ATTENTION_EXPANDED_H

/* This helper is included after the unchanged V6 FP16 attention header. */
enum { BLOCK = 64, CAP = 2*BLOCK, WIDTH = TB_V6_ATTN_DIM,
       KV = TB_V6_ATTN_KV, GROUP = TB_V6_ATTN_GROUP };

typedef float block_kv[2][KV][BLOCK][WIDTH];

/* Constant unroll selection in the lean callers eliminates the branch in
 * the loops. The expanded paths use the same three ordered scalar QK sums. */
static inline __attribute__((always_inline)) void expanded_qk(
    const float *restrict q, const float *restrict k, int n, float *restrict score, int unroll)
{
    for (int prior = 0; prior < n; ++prior, k += WIDTH) {
        float a0 = 0, a1 = 0, a2 = 0;
#define ACCUM_QK(i) do {                 \
    const float key = k[i];              \
    a0 += q[i]*key;                      \
    a1 += q[WIDTH+(i)]*key;              \
    a2 += q[2*WIDTH+(i)]*key;            \
} while (0)
        if (unroll) {
            for (int i = 0; i < WIDTH; i += 4) {
                ACCUM_QK(i);
                ACCUM_QK(i+1);
                ACCUM_QK(i+2);
                ACCUM_QK(i+3);
            }
        } else {
            for (int i = 0; i < WIDTH; ++i)
                ACCUM_QK(i);
        }
#undef ACCUM_QK
        score[prior] = a0*0.125f;
        score[CAP+prior] = a1*0.125f;
        score[2*CAP+prior] = a2*0.125f;
    }
}

/* Initialize once in the caller, then retain each FP32 accumulator across
 * the seam. The second block continues the original increasing token order. */
static inline __attribute__((always_inline)) void expanded_av(
    const float *restrict v, int n, float *restrict dst, const float *restrict score, int unroll)
{
    for (int prior = 0; prior < n; ++prior, v += WIDTH) {
        const float p0 = score[prior], p1 = score[CAP+prior], p2 = score[2*CAP+prior];
#define ACCUM_AV(i) do {                      \
    const float value = v[i];                 \
    dst[i] += p0*value;                       \
    dst[WIDTH+(i)] += p1*value;               \
    dst[2*WIDTH+(i)] += p2*value;             \
} while (0)
        if (unroll) {
            for (int i = 0; i < WIDTH; i += 4) {
                ACCUM_AV(i);
                ACCUM_AV(i+1);
                ACCUM_AV(i+2);
                ACCUM_AV(i+3);
            }
        } else {
            for (int i = 0; i < WIDTH; ++i)
                ACCUM_AV(i);
        }
#undef ACCUM_AV
    }
}
#endif
