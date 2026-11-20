/* Compile: cc -O2 -std=c11 -Wall -Wextra -pedantic test_fixed_attention.c -lm -o /tmp/g3-fixed-test && /tmp/g3-fixed-test
 * The score and product expectations follow ares's RSP VMULF and VMUDN
 * definitions; the generated RSP overlay still needs independent execution.
 */
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "g3_fixed_attention.h"
static uint32_t rng=0x7485ab3d;
static uint32_t next(void){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return rng;}
static int32_t ares_vmulf(int16_t a,int16_t b) {
    int64_t p=(int64_t)a*b*2+32768;
    int64_t v=p>>16;
    if(v>32767)v=32767;if(v<-32768)v=-32768;
    return (int32_t)v;
}
int main(void){
    unsigned tests=0;
    for(unsigned i=0;i<100000;i++){
        int32_t dot=(int32_t)(next()%80000001u)-40000000;
        int16_t gain=(int16_t)(next()%20000u);
        int32_t dhi=(int32_t)(((int64_t)dot+1024)>>11);
        assert(dhi>=-32768&&dhi<=32767);
        assert(g3_score_q8(dot,gain)==16*ares_vmulf((int16_t)dhi,gain));
        tests++;
    }
    for(unsigned d=1;d<4096;d++)
        assert(g3_exp_delta_q15(d)<=g3_exp_delta_q15(d-1));
    assert(g3_exp_delta_q15(0)==32767);
    assert(g3_exp_delta_q15(4096)==0);
    for(unsigned n=1;n<=G3_HEAD_CTX;n++){
        int32_t dots[G3_HEAD_CTX];
        float ks[G3_HEAD_CTX],vs[G3_HEAD_CTX];
        for(unsigned t=0;t<n;t++){
            dots[t]=(int32_t)(next()%80000000)-40000000;
            ks[t]=0.008f+0.015f*(next()%1000u)/1000.f;
            vs[t]=0.012f+0.032f*(next()%1000u)/1000.f;
        }
        g3_head_ref out={0};
        assert(g3_head_fixed_ref(dots,ks,vs,0.005f,n,&out));
        assert(out.sum_exp_q15>=32767u);
        assert(out.max_exp_value_q31>0u);
        assert(isfinite(out.value_scale) && out.value_scale>0);
        unsigned m=0;
        for(unsigned t=0;t<n;t++){
            assert(out.codes[t]<=32767u);
            assert(out.scores_q8[t]%16==0);
            uint32_t p=(uint32_t)out.exp_q15[t]*out.vs_q16[t];
            unsigned sh=out.ratio_shift;
            uint32_t half=sh?(1u<<(sh-1)):0;
            assert(out.codes[t] == (p+half)>>sh || out.codes[t]==32767u);
            assert(out.codes[t]==0 || out.exp_q15[t]!=0);
            if(out.exp_q15[t]>m)m=out.exp_q15[t];
        }
        assert(m==32767u);
        for(unsigned t=n;t<G3_HEAD_CTX;t++)assert(out.codes[t]==0);
        /* All-value-zero test is blocked before quantizing to avoid div0. */
        tests++;
    }
    printf("PASS: %u VMULF and softmax vectors, 4096 LUT monotonic points, 256 softmax widths\n", tests);
    return 0;
}
