#include "v8_affine.h"
#include <stdbool.h>
#include <stdio.h>

enum { ROWS=64, BATCH=4, BMAX=3, GGUF=144, GROUPS=8, WIDTH=256,
       ACT=0x700, RAW=0xd40, PARAM=0xf00, DMEM=4096, GUARD=16 };
_Static_assert(BATCH*BMAX*GGUF <= ACT && ACT+BMAX*WIDTH*2 <= RAW &&
               RAW+BATCH*BMAX*GROUPS*4 <= PARAM && PARAM+8 <= DMEM,
               "DMEM ownership");
typedef struct { int16_t halves[GROUPS][2]; } BlockRaw;
_Static_assert(sizeof(BlockRaw)==32, "return geometry");

static _Alignas(16) float input[BMAX*WIDTH];
static _Alignas(16) uint8_t weights[ROWS*BMAX*GGUF];
static _Alignas(16) float cpu[ROWS];
static _Alignas(16) struct {
    uint8_t pre[GUARD];
    float value[ROWS];
    uint8_t post[GUARD];
} scores;
static tb_v8_input quant;
static _Alignas(16) int16_t act[BMAX][WIDTH];
static _Alignas(16) struct {
    uint8_t pre[GUARD];
    BlockRaw blocks[BATCH*BMAX];
    uint8_t post[GUARD];
} raw;

static uint32_t mix(uint32_t x)
{
    x ^= x>>16;
    x *= UINT32_C(0x7feb352d);
    x ^= x>>15;
    return x;
}

static void make_fixture(unsigned cols, unsigned variant)
{
    for (unsigned i=0;i<cols;++i) {
        const unsigned g=(i/32)%8, b=i/256;
        input[i]=variant==2 ? (i&1 ? -0.0f : 0.0f) : variant==1 ?
            (((g^b)&1) ? -1.0f : 1.0f) :
            ((int)(mix(i+11)&2047)-1024)*0x1p-10f;
    }
    for (unsigned r=0;r<ROWS;++r) {
        for (unsigned b=0;b<cols/256;++b) {
            uint8_t *w=weights+(r*(cols/256)+b)*GGUF;
            static const uint16_t ds[]={0x3a10,0xba10,0x0001,0x8001,0x8000,0x7bff};
            unsigned key=r+b*19;
            const uint16_t d=ds[key%6], m=ds[(key*3+1)%6];
            w[0]=d; w[1]=d>>8;
            w[2]=m; w[3]=m>>8;
            for (unsigned i=4;i<GGUF;++i)
                w[i]=variant==1 && r%4==0 ? 255 : (uint8_t)mix(173*key+i);
        }
    }
}

static void shifted(unsigned blocks)
{
    for (unsigned b=0;b<blocks;++b)
        for (unsigned j=0;j<WIDTH;++j)
            act[b][j]=quant.qs[b][j] * ((j&32) ? 16 : 256);
}

typedef struct { int32_t pos, neg; } AffineTerms;

static inline AffineTerms terms(const uint8_t *w, unsigned b, const BlockRaw *ret)
{
    AffineTerms t={0};
    for (unsigned g=0;g<GROUPS;++g) {
        const int16_t *s=ret->halves[g];
        t.pos+=(int32_t)tb_v8_q4_scale(w+4,g)*((int)s[0]+s[1]);
        t.neg+=(int32_t)tb_v8_q4_min(w+4,g)*quant.sums[b][g];
    }
    return t;
}

static unsigned check_raw(const uint8_t *w, unsigned blocks, const BlockRaw *ret)
{
    unsigned bad=0;
    for (unsigned r=0;r<BATCH;++r)
        for (unsigned b=0;b<blocks;++b,++ret,w+=GGUF) {
            int32_t pos=0,neg=0;
            for (unsigned g=0;g<GROUPS;++g) {
                int expected[2]={0}, xsum=0;
                for (unsigned j=0;j<32;++j) {
                    const unsigned packed=w[16+(g/2)*32+j];
                    const int x=quant.qs[b][g*32+j];
                    expected[(j%8)/4]+=(int)((packed>>((g&1)*4))&15)*x;
                    xsum+=x;
                }
                bad+=ret->halves[g][0]!=expected[0];
                bad+=ret->halves[g][1]!=expected[1];
                pos+=tb_v8_q4_scale(w+4,g)*(expected[0]+expected[1]);
                neg+=tb_v8_q4_min(w+4,g)*xsum;
            }
            const AffineTerms t=terms(w,b,ret);
            bad+=(t.pos!=pos)+(t.neg!=neg);
        }
    return bad;
}

static __attribute__((noinline)) void consume(const uint8_t *w, unsigned blocks,
                                               unsigned row)
{
    for (unsigned r=0;r<BATCH;++r) {
        float sum=0.0f;
        for (unsigned b=0;b<blocks;++b,w+=GGUF) {
            const AffineTerms t=terms(w,b,&raw.blocks[r*blocks+b]);
            const float pos=scale_of(w)*(float)t.pos;
            const float neg=scale_of(w+2)*(float)t.neg;
            const float contribution=quant.d[b]*(pos-neg);
            sum+=contribution;
        }
        scores.value[row+r]=sum;
    }
}

static __attribute__((noinline)) void scalar(unsigned cols)
{
    const unsigned row_bytes=cols/256*GGUF;
    for (unsigned r=0;r<ROWS;++r)
        cpu[r]=tb_v8_affine(weights+r*row_bytes,&quant,cols);
}

static unsigned float_errors(void)
{
    unsigned bad=0;
    for (unsigned i=0;i<ROWS;++i)
        bad+=memcmp(cpu+i,scores.value+i,sizeof(float))!=0;
    return bad;
}
