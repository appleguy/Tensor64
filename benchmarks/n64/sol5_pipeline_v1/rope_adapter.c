#include "rope_adapter.h"
#include "../sol5_rope/sol5_rope.h"
#include <math.h>
#include <string.h>
#ifdef SOL5_ROPE_RSP
#include <libdragon.h>
#include "../sol5_rope/sol5_rope_rsp.h"
#else
#include <stdio.h>
static unsigned checked;static double max_l1;
#endif
static int16_t cq[128][32] __attribute__((aligned(64))),sq[128][32] __attribute__((aligned(64)));
static float temp[512] __attribute__((aligned(64)));
static const e_model *prepared;
bool sol5_rope_prepare(const e_model *m){
    for(unsigned p=0;p<128;p++)for(unsigned j=0;j<32;j++){
        float c=m->rope_cos[p][j],s=m->rope_sin[p][j];
        if(!isfinite(c)||!isfinite(s)||fabsf(c)>1||fabsf(s)>1)return false;
        long a=lrintf(c*32768.0f),b=lrintf(s*32768.0f);
        /* Q1.15 represents +1 as its nearest available value. */
        if(a==32768) { a=32767; }
        if(b==32768) { b=32767; }
        cq[p][j]=(int16_t)a;sq[p][j]=(int16_t)b;
    }
    prepared=m;
#ifdef SOL5_ROPE_RSP
    sol5_rope_rsp_init();
#endif
    return true;
}
bool sol5_rope_adapter(const e_model *m,unsigned pos,float *x,unsigned heads){
    if(prepared!=m||pos>=128||(heads!=2&&heads!=8))return false;
#ifdef SOL5_ROPE_RSP
    if(!sol5_rope_rsp_run(x,cq[pos],sq[pos],heads,temp))return false;
#else
    if(!sol5_rope_ref_fixed(x,cq[pos],sq[pos],heads,temp,NULL))return false;
    double err=0,den=0;
    for(unsigned h=0;h<heads;h++)for(unsigned j=0;j<32;j++){
        float a=x[h*64+j],b=x[h*64+j+32],c=m->rope_cos[pos][j],sn=m->rope_sin[pos][j];
        float ac=a*c,bs=b*sn,bc=b*c,as=a*sn;
        float y0=ac-bs,y1=bc+as;err+=fabs((double)temp[h*64+j]-y0)+fabs((double)temp[h*64+j+32]-y1);den+=fabs((double)y0)+fabs((double)y1);
    }
    double rel=den?err/den:err;if(rel>max_l1)max_l1=rel;checked++;
    if(rel>0.006){fprintf(stderr,"SOL5_ROPE_REJECT,pos=%u,relative_l1=%.10g,bound=0.006\n",pos,rel);return false;}
#endif
    memcpy(x,temp,heads*64*sizeof(float));return true;
}
bool sol5_rope_canary(const e_model *m){
    if(!sol5_rope_prepare(m)){
#ifdef SOL5_ROPE_RSP
        debugf("SOL5,ROPE_PREP_FAILED\n");
#endif
        return false;
    }
#ifdef SOL5_ROPE_RSP
    static float x[512] __attribute__((aligned(64))),ref[512] __attribute__((aligned(64))),out[512] __attribute__((aligned(64)));
    for(unsigned test=0;test<4;test++){
        unsigned heads=test<2?2:8,pos=test*31;
        for(unsigned i=0;i<heads*64;i++)x[i]=(float)((int)(i*47%257)-128)/128.0f;
        if(!sol5_rope_ref_fixed(x,cq[pos],sq[pos],heads,ref,NULL)){debugf("SOL5,ROPE_REF_FAILED,test=%u\n",test);return false;}
        bool ran=sol5_rope_rsp_run(x,cq[pos],sq[pos],heads,out);
        unsigned bad=0,first=heads*64;uint32_t gb=0,rb=0;
        for(unsigned i=0;i<heads*64;i++)if(memcmp(out+i,ref+i,4)){bad++;if(first==heads*64){first=i;memcpy(&gb,out+i,4);memcpy(&rb,ref+i,4);}}
        debugf("SOL5,ROPE_CANARY,test=%u,heads=%u,pos=%u,ran=%u,bad=%u,first=%u,got=%08x,ref=%08x\n",test,heads,pos,(unsigned)ran,bad,first,(unsigned)gb,(unsigned)rb);
        if(!ran||bad)return false;
    }
    /* Actual target-side rejection protects BE status decoding and transactional output. */
    uint32_t nan=0x7fc00000u;memcpy(x+511,&nan,4);for(unsigned i=0;i<512;i++)out[i]=123.0f;
    bool accepted=sol5_rope_rsp_run(x,cq[0],sq[0],8,out);unsigned modified=0;
    for(unsigned i=0;i<512;i++)modified+=out[i]!=123.0f;
    debugf("SOL5,ROPE_INVALID_CANARY,accepted=%u,modified=%u\n",(unsigned)accepted,modified);
    if(accepted||modified)return false;
#endif
    return true;
}
void sol5_rope_host_metrics(void){
#ifndef SOL5_ROPE_RSP
    fprintf(stderr,"SOL5_ROPE_PARITY,calls=%u,max_relative_l1=%.10g,bound=0.006\n",checked,max_l1);
#endif
}
