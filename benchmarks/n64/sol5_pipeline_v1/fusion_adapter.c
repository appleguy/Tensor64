#include "fusion_adapter.h"
#include "swiglu_adapter.h"
#include "quant_adapter.h"
#include "../sol5_swiglu/sol5_swiglu.h"
#include "../sol5_vector_ops/sol5_quant.h"
#include <math.h>
#include <string.h>
#ifdef SOL5_FUSION_RSP
#include <libdragon.h>
#include <rspq.h>
DEFINE_RSP_UCODE(rsp_sol5_swiglu_bfp);
DEFINE_RSP_UCODE(rsp_sol5_quant_bfp);
static uint32_t producer,consumer;
static bool ready;
/* Per tile: 64 signed normalized significands + 64 signed exponent bytes. CPU never reads the
 * staging payload in the decoder. Extra cache lines belong to this buffer. */
static uint8_t stage[4096*5+64] __attribute__((aligned(64)));
static uint32_t status[16] __attribute__((aligned(64)));
static sol5_normq_scale scale __attribute__((aligned(64)));
static void init(void) {
    if(!ready){rspq_init();producer=rspq_overlay_register(&rsp_sol5_swiglu_bfp);
        consumer=rspq_overlay_register(&rsp_sol5_quant_bfp);ready=true;}
}
static bool disjoint(const void *a,unsigned na,const void *b,unsigned nb) {
    uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;
    return x<y?y-x>=na:x-y>=nb;
}
#else
static float restored[4096] __attribute__((aligned(64)));
#endif
#ifdef SOL5_FUSION_RSP
static bool run(const float *g,const float *u,unsigned n,int16_t *act,int32_t *sums,float *out_scale) {
    if(!g||!u||!act||!sums||!out_scale||(n!=1024&&n!=2048&&n!=4096))return false;
    if(((uintptr_t)g|(uintptr_t)u|(uintptr_t)act|(uintptr_t)sums)&15)return false;
    if(!disjoint(g,n*4,act,n*2)||!disjoint(u,n*4,act,n*2)||
       !disjoint(g,n*4,sums,n/16)||!disjoint(u,n*4,sums,n/16)||!disjoint(act,n*2,sums,n/16))return false;
    init();
    status[0]=2;scale.status=2;
    data_cache_hit_writeback((void*)g,n*4);data_cache_hit_writeback((void*)u,n*4);
    data_cache_hit_writeback_invalidate(stage,n*5);
    data_cache_hit_writeback_invalidate(status,sizeof status);
    data_cache_hit_writeback_invalidate(&scale,sizeof scale);
    data_cache_hit_writeback_invalidate(act,n*2);
    data_cache_hit_writeback_invalidate(sums,n/16);
    rspq_write(producer,0,PhysicalAddr(g)&0xffffff,PhysicalAddr(u)&0xffffff,
               PhysicalAddr(stage)&0xffffff,PhysicalAddr(status)&0xffffff,n,0,0,0);
    rspq_write(consumer,0,PhysicalAddr(stage)&0xffffff,n,PhysicalAddr(act)&0xffffff,
               PhysicalAddr(sums)&0xffffff,PhysicalAddr(&scale)&0xffffff,
               PhysicalAddr(status)&0xffffff,0,0);
    rspq_flush();rspq_wait();
    data_cache_hit_invalidate(act,n*2);data_cache_hit_invalidate(sums,n/16);
    data_cache_hit_invalidate(status,sizeof status);data_cache_hit_invalidate(&scale,16);
    if(status[0]||scale.status)return false;
    float fs=sol5_quant_scale_to_float(&scale);
    if(!isfinite(fs)||fs<=0)return false;
    *out_scale=fs;return true;
}
#endif
bool sol5_fusion_adapter(const float *g,const float *u,unsigned n,e_quant *q) {
    if(!g||!u||!q||(n!=1024&&n!=2048&&n!=4096)||n>E_MAXCOLS)return false;
#ifdef SOL5_FUSION_RSP
    return run(g,u,n,q->act,q->sums,&q->scale);
#else
    return sol5_swiglu_adapter(g,u,n,restored)&&sol5_quant_adapter(restored,n,q);
#endif
}
bool sol5_fusion_canary(void) {
#ifdef SOL5_FUSION_RSP
    static float g[4096] __attribute__((aligned(64))),u[4096] __attribute__((aligned(64))),y[4096];
    static int16_t g8[4096],g14[4096],u14[4096],codes[4096];
    static int32_t sums[64];static Sol5SwigluValue values[4096];
    static int16_t got[4104] __attribute__((aligned(64)));
    static int32_t gs[68] __attribute__((aligned(64)));
    float fs=-1;
    for(unsigned test=0;test<6;test++) {
        unsigned n=test<3?1024u<<test:4096;
        for(unsigned i=0;i<n;i++) {
            g[i]=test==3?0:ldexpf((float)((int)(i*73%8193)-4096)/256.0f,test==4?-15:0);
            u[i]=test==3?0:ldexpf((float)((int)(i*31%8193)-4096)/512.0f,test==4?-13:test==5?11:(int)test-1);
        }
        Sol5SwigluMeta meta;sol5_normq_scale ref;
        if(sol5_swiglu_prepare(g,u,n,g8,g14,u14,&meta)||sol5_swiglu_ref_fixed(g8,g14,u14,n,&meta,values))return false;
        for(unsigned i=0;i<n;i++)y[i]=ldexpf((float)values[i].mantissa_q28,values[i].exponent2);
        if(!sol5_quant_ref_fixed(y,n,codes,sums,&ref))return false;
        memset(stage+n*5,0x5a,64);data_cache_hit_writeback_invalidate(stage+n*5,64);
        for(unsigned i=0;i<8;i++)got[n+i]=0x5a5a;
        for(unsigned i=0;i<4;i++)gs[n/64+i]=0x5a5a5a5a;
        data_cache_hit_writeback_invalidate(got+n,16);data_cache_hit_writeback_invalidate(gs+n/64,16);
        if(!run(g,u,n,got,gs,&fs)||memcmp(got,codes,n*2)||memcmp(gs,sums,n/16)||memcmp(&scale,&ref,8)||fs!=sol5_quant_scale_to_float(&ref))return false;
        data_cache_hit_invalidate(got+n,16);data_cache_hit_invalidate(gs+n/64,16);
        for(unsigned i=0;i<8;i++)if(got[n+i]!=0x5a5a)return false;
        for(unsigned i=0;i<4;i++)if(gs[n/64+i]!=0x5a5a5a5a)return false;
        data_cache_hit_invalidate(stage+n*5,64);
        for(unsigned i=0;i<64;i++)if(stage[n*5+i]!=0x5a)return false;
        /* Validate the intermediate precision independently of final codes.
         * Losing a significand bit can hide behind quantization rounding. */
        data_cache_hit_invalidate(stage,n*5);
        for(unsigned i=0;i<n;i++) {
            unsigned block=(i/64)*320,lane=i%64;
            int32_t m;memcpy(&m,stage+block+lane*4,4);
            int e=(int8_t)stage[block+256+lane];
            uint32_t mag=m<0?(uint32_t)-m:(uint32_t)m;
            if((mag&&(mag<0x800000||mag>0xffffff||e < -73||e > 22))||(!mag&&e))return false;
            float restored=ldexpf((float)m,e-23);
            if(memcmp(&restored,y+i,4))return false;
        }
        debugf("SOL5,FUSION_CANARY,n=%u,test=%u,bad=0\n",n,test);
    }
    /* Late input failure must leave every public code/sum/scale unchanged. */
    uint32_t nan=0x7fc00000;memcpy(g+4095,&nan,4);
    float previous=fs;
    if(run(g,u,4096,got,gs,&fs)||memcmp(got,codes,8192)||memcmp(gs,sums,256)||fs!=previous)return false;
    debugf("SOL5,FUSION_INVALID,accepted=0,modified=0\n");
#endif
    return true;
}
