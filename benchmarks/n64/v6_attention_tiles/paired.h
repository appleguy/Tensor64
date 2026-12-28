
#line 1 "paired.h"
static __attribute__((noinline)) void append_split(int pos)
{
    block_kv *target = pos < BLOCK ? &arena.data.wide.low : &arena.data.wide.high;
    for (int side = 0; side < 2; ++side)
        for (int h = 0; h < KV; ++h)
            for (int i = 0; i < WIDTH; ++i)
                (*target)[side][h][pos%BLOCK][i] = from_half(to_half(incoming[side][h][i]));
}

/* Each score accumulates the original ascending channels. Two scores for
 * the same head share each Q load, without joining their FP chains. */
static __attribute__((noinline)) void paired_qk(
    const float *restrict q, const float *restrict k, int live, float *restrict score)
{
    const float *q1 = q+WIDTH, *q2 = q+2*WIDTH;
    int i = 0;
    for (; i+1 < live; i += 2, k += 2*WIDTH) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, b0 = 0.0f, b1 = 0.0f, b2 = 0.0f;
        for (int j = 0; j < WIDTH; ++j) {
            const float x = k[j], y = k[WIDTH+j];
            const float r0 = q[j], r1 = q1[j], r2 = q2[j];
            a0 += r0*x;
            b0 += r0*y;
            a1 += r1*x;
            b1 += r1*y;
            a2 += r2*x;
            b2 += r2*y;
        }
        score[i] = a0*0.125f;
        score[i+1] = b0*0.125f;
        score[CAP+i] = a1*0.125f;
        score[CAP+i+1] = b1*0.125f;
        score[2*CAP+i] = a2*0.125f;
        score[2*CAP+i+1] = b2*0.125f;
    }
    if (i < live)
        expanded_qk(q,k,1,score+i,0);
}

/* Keep two successive contributions in the same destination register.
 * Both additions stay explicit, left to right, before the one store. */
static __attribute__((noinline)) void paired_av(
    const float *restrict v, int live, float *restrict dst, const float *restrict score)
{
    float *d1 = dst+WIDTH, *d2 = dst+2*WIDTH;
    int i = 0;
    for (; i+1 < live; i += 2, v += 2*WIDTH) {
        const float p0 = score[i], p1 = score[CAP+i], p2 = score[2*CAP+i];
        const float q0 = score[i+1], q1 = score[CAP+i+1], q2 = score[2*CAP+i+1];
        for (int j = 0; j < WIDTH; ++j) {
            const float x = v[j], y = v[WIDTH+j];
            float a = dst[j], b = d1[j], c = d2[j];
            a += p0*x;
            a += q0*y;
            b += p1*x;
            b += q1*y;
            c += p2*x;
            c += q2*y;
            dst[j] = a;
            d1[j] = b;
            d2[j] = c;
        }
    }
    if (i < live)
        expanded_av(v,1,dst,score+i,0);
}

static inline void tiled_keys(const float *q, int kv, int live)
{
    paired_qk(q,arena.data.wide.low[0][kv][0],live > BLOCK ? BLOCK : live,scores);
    if (live > BLOCK)
        paired_qk(q,arena.data.wide.high[0][kv][0],live-BLOCK,scores+BLOCK);
}

static inline void tiled_values(float *dst, int kv, int live)
{
    memset(dst,0,GROUP*WIDTH*sizeof(float));
    paired_av(arena.data.wide.low[1][kv][0],live > BLOCK ? BLOCK : live,dst,scores);
    if (live > BLOCK)
        paired_av(arena.data.wide.high[1][kv][0],live-BLOCK,dst,scores+BLOCK);
}

static __attribute__((noinline)) void lean_t(int live)
{
    for (int kv = 0; kv < KV; ++kv) {
        tiled_keys(query+kv*GROUP*WIDTH,kv,live);
        tb_v6_grouped_softmax(scores,CAP,live);
        tiled_values(result+kv*GROUP*WIDTH,kv,live);
    }
}
