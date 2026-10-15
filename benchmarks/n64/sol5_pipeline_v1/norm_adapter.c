#include "norm_adapter.h"
#include "../sol5_vector_ops/sol5_normq.h"
#include <math.h>
#include <string.h>
#ifdef SOL5_NORM_RSP
#include <libdragon.h>
#include "../sol5_vector_ops/sol5_normq_rsp.h"
#else
#include <stdio.h>
static unsigned checked;static double max_l1;
#endif
bool sol5_norm_adapter(const float *x,const float *g,unsigned n,t64_quant *q,float *unused_y){
    /* Private core transform proves y is never consumed; no normalized vector roundtrip. */
    (void)unused_y;static sol5_normq_scale scale __attribute__((aligned(64)));
#ifdef SOL5_NORM_RSP
    if(!sol5_normq_rsp_run(x,g,n,q->act,q->sums,&scale))return false;
#else
    if(!sol5_normq_ref_fixed(x,g,n,q->act,q->sums,&scale))return false;
#endif
    q->cols=n;q->scale=sol5_normq_scale_to_float(&scale);if(!isfinite(q->scale))return false;
#ifndef SOL5_NORM_RSP
    int16_t a[512];int32_t sums[8];float fs,y[512];
    if(!sol5_normq_ref_float(x,g,n,a,sums,&fs,y))return false;
    double err=0,den=0;
    for(unsigned i=0;i<n;i++){float got=(float)q->act[i]*q->scale;err+=fabs((double)got-y[i]);den+=fabs((double)y[i]);}
    double rel=den?err/den:err;if(rel>max_l1)max_l1=rel;checked++;
    if(rel>0.006){fprintf(stderr,"SOL5_NORM_REJECT,relative_l1=%.10g,bound=0.006\n",rel);return false;}
#endif
    return true;
}
bool sol5_norm_canary(const e_model *m){
#ifdef SOL5_NORM_RSP
    static float x[512] __attribute__((aligned(64)));
    static int16_t got[512] __attribute__((aligned(64))),ref[512] __attribute__((aligned(64)));
    static int32_t gs[8] __attribute__((aligned(64))),rs[8] __attribute__((aligned(64)));
    static sol5_normq_scale gscale __attribute__((aligned(64))),rscale __attribute__((aligned(64)));
    sol5_normq_rsp_init();
    for(unsigned k=0;k<7;k++){
        const float *gamma=k<3?m->attn_norm[k]:k<6?m->ffn_norm[k-3]:m->final_norm;
        for(unsigned i=0;i<512;i++)x[i]=ldexpf((float)((int)(i*127%511)-255)/256.0f,(int)k-3);
        if(!sol5_normq_ref_fixed(x,gamma,512,ref,rs,&rscale)){debugf("SOL5,NORM_CANARY_REF_REJECT,k=%u\n",k);return false;}
        bool ran=sol5_normq_rsp_run(x,gamma,512,got,gs,&gscale);
        unsigned bad=0,first=512,sbad=0,sfirst=8;
        for(unsigned i=0;i<512;i++)if(got[i]!=ref[i]){bad++;if(first==512)first=i;}
        for(unsigned i=0;i<8;i++)if(gs[i]!=rs[i]){sbad++;if(sfirst==8)sfirst=i;}
        debugf("SOL5,NORM_CANARY,k=%u,ran=%u,bad=%u,first=%u,got=%d,ref=%d,sum_bad=%u,sum_first=%u,sum_got=%d,sum_ref=%d,gm=%08x,rm=%08x,ge=%d,re=%d,gstatus=%u,rstatus=%u\n",k,(unsigned)ran,bad,first,first<512?got[first]:0,first<512?ref[first]:0,sbad,sfirst,sfirst<8?(int)gs[sfirst]:0,sfirst<8?(int)rs[sfirst]:0,(unsigned)gscale.mantissa_q31,(unsigned)rscale.mantissa_q31,gscale.exponent2,rscale.exponent2,(unsigned)gscale.status,(unsigned)rscale.status);
        if(!ran||bad||sbad||memcmp(&gscale,&rscale,sizeof(gscale)))return false;
    }
#else
    (void)m;
#endif
    return true;
}
void sol5_norm_host_metrics(void){
#ifndef SOL5_NORM_RSP
    fprintf(stderr,"SOL5_NORM_PARITY,calls=%u,max_relative_l1=%.10g,bound=0.006\n",checked,max_l1);
#endif
}
