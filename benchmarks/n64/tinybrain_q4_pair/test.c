#include <stdint.h>
#include <stdio.h>
#include <string.h>
#ifdef TB_Q4_N64
#include <libdragon.h>
#define REPORT debugf
#else
#define REPORT printf
#endif

static inline float scale_of(const uint8_t *p)
{
    uint16_t h = p[0] | (uint16_t)p[1] << 8;
    uint32_t mag = h & 32767;
    if (mag < 1024)
        return (int)mag * ((h & 32768) ? -0x1p-24f : 0x1p-24f);
    uint32_t bits = (uint32_t)(h & 32768) << 16 | ((mag << 13) + 0x38000000u);
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

#include "q4_pair.h"

enum { COLS=768, WEIGHT_BYTES=432, ROWS=64, INPUTS=23 };
/* Native TB_V8 token_state attention offsets and size. Only x and q are
 * touched. The rest keeps the physical activation/output stride matched. */
struct slot {
    float residual[COLS], x[COLS], q[COLS];
    uint8_t unused[22560-3*COLS*sizeof(float)];
};
_Static_assert(sizeof(struct slot)==22560, "token stride");
static _Alignas(64) struct slot slots[INPUTS];
static _Alignas(64) uint8_t weights[16+ROWS*WEIGHT_BYTES];
static uint32_t expected[INPUTS][ROWS];

__attribute__((noinline))
static float scalar768(const uint8_t *w, const float *x)
{
    return tb_v8_dot_q4(w, x, COLS);
}

__attribute__((noinline))
static void pair768(const uint8_t *w, const float *x, const float *y, float *a, float *b)
{
    tb_v8_dot_q4_pair(w, x, y, COLS, a, b);
}

static uint32_t code(float f)
{
    uint32_t bits;
    memcpy(&bits,&f,sizeof bits);
    return bits;
}

static uint32_t rand32(uint32_t *s)
{
    *s = *s*1664525u + 1013904223u;
    return *s;
}

static void init(uint8_t *dest, unsigned phase)
{
    static const uint16_t scales[] = {
        0,0x8000,1,0x8001,0x03ff,0x83ff,0x0400,0x8400,
        0x3c00,0xbc00,0x3555,0xb555,0x7bff,0xfbff
    };
    uint32_t seed=123+phase;
    for (int i=0; i<ROWS*WEIGHT_BYTES; ++i)
        dest[i] = rand32(&seed)>>24;
    for (int b=0; b<ROWS*3; ++b) {
        uint8_t *p=dest+b*144;
        for (int h=0; h<2; ++h) {
            unsigned k=(b+7*h+phase) % (sizeof scales/sizeof scales[0]);
            p[2*h]=scales[k]&255;
            p[2*h+1]=scales[k]>>8;
        }
    }
    for (int t=0; t<INPUTS; ++t)
        for (int j=0; j<COLS; ++j) {
            int v=(int)(rand32(&seed)>>16)-32768;
            slots[t].x[j] = t==0 ? -0.0f : v*0x1p-13f;
        }
}

static void project(const uint8_t *w, int n, int paired)
{
    for (int r=0; r<ROWS; ++r) {
        const uint8_t *row=w+r*WEIGHT_BYTES;
        int i=0;
        if (paired)
            for (; i+1<n; i+=2)
                pair768(row,slots[i].x,slots[i+1].x,&slots[i].q[r],&slots[i+1].q[r]);
        for (; i<n; ++i)
            slots[i].q[r]=scalar768(row,slots[i].x);
    }
}

static uint64_t stamp(void)
{
#ifdef TB_Q4_N64
    return get_ticks();
#else
    return 0;
#endif
}

static int compare(const uint8_t *w, int n, unsigned offset)
{
    uint64_t start=stamp();
    project(w,n,0);
    uint64_t scalar=stamp()-start;
    for (int t=0;t<n;++t)
        for (int r=0;r<ROWS;++r)
            expected[t][r]=code(slots[t].q[r]);
    start=stamp();
    project(w,n,1);
    uint64_t pair=stamp()-start;
    unsigned errors=0;
    for (int t=0;t<n;++t)
        for (int r=0;r<ROWS;++r)
            errors+=expected[t][r]!=code(slots[t].q[r]);
    REPORT("Q4PAIR,CASE,n=%d,offset=%u,words=%d,scalar=%llu,pair=%llu,errors=%u\n",
           n,offset,n*ROWS,(unsigned long long)scalar,(unsigned long long)pair,errors);
    return errors;
}

int main(void)
{
#ifdef TB_Q4_N64
    debug_init_isviewer();
    debug_init_usblog();
    timer_init();
#endif
    unsigned errors=0;
    static const unsigned offsets[]={0,1,2,15};
    for (unsigned i=0; i<sizeof offsets/sizeof offsets[0]; ++i) {
        uint8_t *w=weights+offsets[i];
        init(w,i);
        errors+=compare(w,1,offsets[i]);
        errors+=compare(w,2,offsets[i]);
        errors+=compare(w,23,offsets[i]);
        float a,b;
        pair768(w,slots[1].x,slots[1].x,&a,&b);
        errors+=code(a)!=code(b) || code(a)!=code(scalar768(w,slots[1].x));
    }
    REPORT("Q4PAIR,END,cases=12,errors=%u\n",errors);
#ifdef TB_Q4_N64
    for (;;) {}
#endif
    return errors!=0;
}
