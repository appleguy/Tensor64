#include "quant_adapter.h"
#include "../sol5_vector_ops/sol5_quant.h"
#include "../kernels/t64_kernels.h"
#include <math.h>
#include <string.h>
#include <stdlib.h>
#ifdef SOL5_QUANT_RSP
#include <libdragon.h>
#else
#include <stdio.h>
static unsigned checked;
static double max_l1;
#endif
bool sol5_quant_adapter(const float *x,unsigned n,e_quant *q) {
    static sol5_normq_scale scale __attribute__((aligned(64)));
#ifdef SOL5_QUANT_RSP
    if (!sol5_quant_rsp_run(x,n,q->act,q->sums,&scale)) return false;
#else
    if (!sol5_quant_ref_fixed(x,n,q->act,q->sums,&scale)) return false;
#endif
    q->scale=sol5_quant_scale_to_float(&scale);
    if (!isfinite(q->scale)||q->scale<=0) return false;
#ifndef SOL5_QUANT_RSP
    int16_t codes[4096];int32_t sums[64];
    t64_quant baseline={codes,sums,0,n};
    if(!t64_quantize_act(x,n,&baseline))return false;
    double err=0,den=0;unsigned max_delta=0;
    for (unsigned i=0;i<n;i++) {
        double target=(double)codes[i]*baseline.scale;
        err+=fabs((double)q->act[i]*q->scale-target);den+=fabs(target);
        unsigned delta=(unsigned)abs((int)q->act[i]-codes[i]);if(delta>max_delta)max_delta=delta;
    }
    double rel=den?err/den:err;if (rel>max_l1) max_l1=rel;checked++;
    if (rel>0.006||max_delta>2) {
        float mx=0;for(unsigned i=0;i<n;i++)if(fabsf(x[i])>mx)mx=fabsf(x[i]);
        fprintf(stderr,"SOL5_QUANT_REJECT,relative_l1_vs_legacy=%.10g,bound=0.006,max_code_delta=%u,n=%u,call=%u,max_abs=%.10g,scale=%.10g,legacy_scale=%.10g,den=%.10g\n",rel,max_delta,n,checked,mx,q->scale,baseline.scale,den);
        return false;
    }
#endif
    return true;
}
bool sol5_quant_canary(void) {
#ifdef SOL5_QUANT_RSP
    static float x[4096] __attribute__((aligned(64)));
    static int16_t got[4104] __attribute__((aligned(64))),ref[4096] __attribute__((aligned(64)));
    static int32_t gs[68] __attribute__((aligned(64))),rs[64] __attribute__((aligned(64)));
    static sol5_normq_scale a __attribute__((aligned(64))),b __attribute__((aligned(64)));
    sol5_quant_rsp_init();
    for (unsigned k=0;k<8;k++) {
        unsigned n=k<6?128u<<k:k==6?128u:4096u;
        for (unsigned i=0;i<n;i++) x[i]=k==7?0:k==6?(float)((int)(i*127%16383)-8191)*(1e-8f/8192.0f):ldexpf((float)((int)(i*127%8193)-4096)/4096.0f,(int)k-3);
        if (!sol5_quant_ref_fixed(x,n,ref,rs,&b)) return false;
        for(unsigned i=0;i<8;i++)got[n+i]=0x5a5a;
        for(unsigned i=0;i<4;i++)gs[n/64+i]=0x5a5a5a5a;
        data_cache_hit_writeback_invalidate(got+n,16);
        data_cache_hit_writeback_invalidate(gs+n/64,16);
        if (!sol5_quant_rsp_run(x,n,got,gs,&a))return false;
        data_cache_hit_invalidate(got+n,16);
        /* n=128 has two sums, so its tail starts within a cache line. */
        uintptr_t edge=(uintptr_t)(gs+n/64)&~(uintptr_t)15;
        uintptr_t end=((uintptr_t)(gs+n/64)+16+15)&~(uintptr_t)15;
        data_cache_hit_invalidate((void*)edge,end-edge);
        unsigned bad=memcmp(got,ref,n*2)!=0 || memcmp(gs,rs,n/16)!=0 || memcmp(&a,&b,8)!=0;
        for(unsigned i=0;i<8;i++)bad+=got[n+i]!=0x5a5a;
        for(unsigned i=0;i<4;i++)bad+=gs[n/64+i]!=0x5a5a5a5a;
        debugf("SOL5,QUANT_CANARY,n=%u,bad=%u,gm=%08x,rm=%08x,ge=%d,re=%d\n",n,bad,(unsigned)a.mantissa_q31,(unsigned)b.mantissa_q31,a.exponent2,b.exponent2);
        if(bad)return false;
    }
    /* Last-element rejection must preserve the entire published result. */
    uint32_t nan=0x7fc00000;memcpy(x+4095,&nan,4);
    if(sol5_quant_rsp_run(x,4096,got,gs,&a)||a.status!=2||memcmp(got,ref,8192)||memcmp(gs,rs,256))return false;
#endif
    return true;
}
void sol5_quant_host_metrics(void) {
#ifndef SOL5_QUANT_RSP
    fprintf(stderr,"SOL5_QUANT_PARITY,calls=%u,max_relative_l1=%.10g,bound=0.006\n",checked,max_l1);
#endif
}
