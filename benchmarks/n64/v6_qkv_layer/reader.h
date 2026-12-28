#include <math.h>

enum { DIM=64, D=768, LIVE=34, KV_LOW=0x15d3e0, SCORES=0x5f1ac0 };
static _Alignas(16) float phase_cos[DIM/2],phase_sin[DIM/2],frequency[DIM/2];
#include "numerics.inc"

_Static_assert(sizeof(block_kv)==131072 && (int)LIVE<=(int)KV_BLOCK,"one true low KV block");

static __attribute__((noinline)) void append_rounded(const float *keys,const float *values,block_kv *kv)
{
    for (int h=0;h<KV;++h)
        for (int j=0;j<WIDTH;++j)
            (*kv)[0][h][LIVE-1][j]=from_half(to_half(keys[h*WIDTH+j]));
    for (int h=0;h<KV;++h)
        for (int j=0;j<WIDTH;++j)
            (*kv)[1][h][LIVE-1][j]=from_half(to_half(values[h*WIDTH+j]));
}

/* The same tiled t reader as V6KT, with direct head pointers and one live block. */
static __attribute__((noinline)) void reader_t(const float *q,const block_kv *kv,float *out,float *score)
{
    for (int h=0;h<KV;++h) {
        paired_qk(q+h*ATTN_GROUP*WIDTH,(*kv)[0][h][0],LIVE,score);
        tb_v6_grouped_softmax(score,CAP,LIVE);
        float *dst=out+h*ATTN_GROUP*WIDTH;
        memset(dst,0,ATTN_GROUP*WIDTH*sizeof(float));
        paired_av((*kv)[1][h][0],LIVE,dst,score);
    }
}
