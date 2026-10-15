/* Prepared-input prototype: CPU conversion and reconstruction are explicitly timed in S_ACT. */
#include "swiglu_adapter.h"
#include "../sol5_swiglu/sol5_swiglu.h"
#include <math.h>
#include <string.h>
#ifdef SOL5_SWIGLU_RSP
#include <libdragon.h>
#include <libdragon.h>
#include "../sol5_swiglu/sol5_swiglu_rsp.h"
#ifdef SOL5_SWIGLU_DIRECT_RSP
#include "../sol5_swiglu/sol5_swiglu_direct_rsp.h"
#endif
#else
#include <stdio.h>
static unsigned checked;static double max_l1;
#endif
static int16_t g8[4096] __attribute__((aligned(64))),g14[4096] __attribute__((aligned(64))),u14[4096] __attribute__((aligned(64)));
static int32_t result[4100] __attribute__((aligned(64)));
static int8_t exponent[4112] __attribute__((aligned(64)));
static Sol5SwigluValue reference[4096];
static float restore(int32_t m,int8_t e){
    /* Proven e range [-73,-7]: exact normal power of two, no per-element libm call. */
    uint32_t bits=(uint32_t)((int)e+127)<<23;float power;memcpy(&power,&bits,4);return (float)m*power;
}
bool sol5_swiglu_adapter(const float *g,const float *u,unsigned n,float *out){
    if(n!=1024&&n!=2048&&n!=4096)return false;
#ifdef SOL5_SWIGLU_DIRECT_RSP
    return sol5_swiglu_direct_rsp_run(g,u,n,out);
#else
    Sol5SwigluMeta meta;
    if(sol5_swiglu_prepare(g,u,n,g8,g14,u14,&meta)!=SOL5_SWIGLU_STATUS_OK)return false;
#ifdef SOL5_SWIGLU_RSP
    if(!sol5_swiglu_rsp_run(g8,g14,u14,n,&meta,result,exponent))return false;
    for(unsigned i=0;i<n;i++){
        if(exponent[i]<SOL5_SWIGLU_OUTPUT_EXP_MIN||exponent[i]>SOL5_SWIGLU_OUTPUT_EXP_MAX)return false;
        out[i]=restore(result[i],exponent[i]);
    }
#else
    if(sol5_swiglu_ref_fixed(g8,g14,u14,n,&meta,reference)!=SOL5_SWIGLU_STATUS_OK)return false;
    double err=0,den=0;
    for(unsigned i=0;i<n;i++){
        out[i]=restore(reference[i].mantissa_q28,reference[i].exponent2);
        float na=-g[i];if(na>87.0f)na=87.0f;float ref=(g[i]/(1.0f+e_expf(na)))*u[i];
        err+=fabs((double)out[i]-ref);den+=fabs((double)ref);
    }
    double rel=den?err/den:err;if(rel>max_l1)max_l1=rel;checked++;
    if(rel>0.006){fprintf(stderr,"SOL5_SWIGLU_REJECT,relative_l1=%.10g,bound=0.006\n",rel);return false;}
#endif
    return true;
#endif
}
bool sol5_swiglu_canary(void){
#ifdef SOL5_SWIGLU_RSP
    static float gate[4096] __attribute__((aligned(64))),up[4096] __attribute__((aligned(64)));sol5_swiglu_rsp_init();
    for(unsigned test=0;test<3;test++){
        unsigned n=1024u<<test;
        for(unsigned i=0;i<n;i++){gate[i]=(float)((int)(i*73%8193)-4096)/256.0f;up[i]=(float)((int)(i*31%8193)-4096)/512.0f;}
        Sol5SwigluMeta meta;
        if(sol5_swiglu_prepare(gate,up,n,g8,g14,u14,&meta)!=SOL5_SWIGLU_STATUS_OK||sol5_swiglu_ref_fixed(g8,g14,u14,n,&meta,reference)!=SOL5_SWIGLU_STATUS_OK)return false;
        for(unsigned i=0;i<4;i++)result[n+i]=0x5a5a5a5a;
        for(unsigned i=0;i<16;i++)exponent[n+i]=0x5a;
        /* Publish poison and evict it so a DMA overrun cannot hide in cached tails. */
        data_cache_hit_writeback_invalidate(result+n,16);
        data_cache_hit_writeback_invalidate(exponent+n,16);
        if(!sol5_swiglu_rsp_run(g8,g14,u14,n,&meta,result,exponent)){debugf("SOL5,SWIGLU_CANARY_CALL_FAILED,n=%u\n",n);return false;}
        data_cache_hit_invalidate(result+n,16);
        data_cache_hit_invalidate(exponent+n,16);
        unsigned bad=0,first=n,guards=0;
        for(unsigned i=0;i<n;i++)if(result[i]!=reference[i].mantissa_q28||exponent[i]!=reference[i].exponent2){bad++;if(first==n)first=i;}
        for(unsigned i=0;i<4;i++)guards+=result[n+i]!=0x5a5a5a5a;
        for(unsigned i=0;i<16;i++)guards+=exponent[n+i]!=0x5a;
        debugf("SOL5,SWIGLU_CANARY,n=%u,bad=%u,first=%u,got=%d,ref=%d,ge=%d,re=%d,guard_bad=%u\n",n,bad,first,first<n?(int)result[first]:0,first<n?(int)reference[first].mantissa_q28:0,first<n?exponent[first]:0,first<n?reference[first].exponent2:0,guards);
        if(bad||guards)return false;
#ifdef SOL5_SWIGLU_DIRECT_RSP
        static float direct[4100] __attribute__((aligned(64)));
        for(unsigned i=0;i<4;i++){uint32_t poison=0x5a5a5a5a;memcpy(direct+n+i,&poison,4);}
        data_cache_hit_writeback_invalidate(direct+n,16);
        if(!sol5_swiglu_direct_rsp_run(gate,up,n,direct))return false;
        data_cache_hit_invalidate(direct+n,16);
        unsigned dbad=0;
        for(unsigned i=0;i<n;i++){float expected=restore(reference[i].mantissa_q28,reference[i].exponent2);if(memcmp(direct+i,&expected,4))dbad++;}
        for(unsigned i=0;i<4;i++){uint32_t poison;memcpy(&poison,direct+n+i,4);dbad+=poison!=0x5a5a5a5a;}
        debugf("SOL5,SWIGLU_DIRECT_CANARY,n=%u,bad=%u\n",n,dbad);
        if(dbad)return false;
        if(test==2){
            uint32_t nan=0x7fc00000;memcpy(gate+n-1,&nan,4);
            if(sol5_swiglu_direct_rsp_run(gate,up,n,direct))return false;
            for(unsigned i=0;i<n;i++){float expected=restore(reference[i].mantissa_q28,reference[i].exponent2);if(memcmp(direct+i,&expected,4))return false;}
            debugf("SOL5,SWIGLU_DIRECT_INVALID,accepted=0,modified=0\n");
        }
#endif
    }
#endif
    return true;
}
void sol5_swiglu_host_metrics(void){
#ifndef SOL5_SWIGLU_RSP
    fprintf(stderr,"SOL5_SWIGLU_PARITY,calls=%u,max_relative_l1=%.10g,bound=0.006\n",checked,max_l1);
#endif
}
