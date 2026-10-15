/* All conversions, the eight-head fence, and scale materialization belong in S_ASOFT. */
#include "softmax_adapter.h"
#include "../sol5_softmax/sol5_softmax.h"
#include <math.h>
#include <string.h>
#ifdef SOL5_SOFTMAX_RSP
#include "../sol5_softmax/sol5_softmax_rsp.h"
#else
#include <stdio.h>
static double max_l1;static unsigned checked_heads;
#endif
static Sol5SoftmaxInput input[8];
static Sol5SoftmaxOutput output[8];
static float scalar(const Sol5SoftmaxOutput *o){
    if(!o->scale_mant_q15)return 0.0f;
    return ldexpf((float)o->scale_mant_q15,(int)o->scale_exp2-7)/(float)o->sum_exp_q23;
}
bool sol5_softmax_attention(e_state *s,unsigned l){
    unsigned n=s->pos+1;
    uint16_t vm[2][128];int16_t ve[2][128];
    for(unsigned h=0;h<2;h++)for(unsigned t=0;t<n;t++)
        if(sol5_vscale_from_f32(s->vs[l][h][t],&vm[h][t],&ve[h][t]))return false;
    memset(input,0,sizeof(input));
    for(unsigned h=0;h<8;h++){
        input[h].n=n;
        for(unsigned t=0;t<n;t++){
            Sol5SoftmaxToken *p=&input[h].token[t];p->flags=SOL5_TOKEN_VALID;
            if(sol5_score_from_dot(s->kdots[h*128+t],s->qscale[h],s->ks[l][h/4][t],&p->score_q8)){
#ifndef SOL5_SOFTMAX_RSP
                fprintf(stderr,"SOL5_SOFTMAX_REJECT,reason=score_range,pos=%u,l=%u,h=%u,t=%u,dot=%d,qs=%g,ks=%g\n",s->pos,l,h,t,s->kdots[h*128+t],s->qscale[h],s->ks[l][h/4][t]);
#endif
                return false;
            }
            p->vscale_mant_q15=vm[h/4][t];p->vscale_exp2=ve[h/4][t];
        }
    }
#ifdef SOL5_SOFTMAX_RSP
    if(sol5_softmax_run8(input,output)!=SOL5_STATUS_OK)return false;
#else
    if(sol5_softmax_reference8(input,output)!=SOL5_STATUS_OK)return false;
#endif
    for(unsigned h=0;h<8;h++){
        s->wscale[h]=scalar(&output[h]);
        if(!isfinite(s->wscale[h]))return false;
        memcpy(s->wcodes+h*128,output[h].weight,128*sizeof(int16_t));
#ifndef SOL5_SOFTMAX_RSP
        /* Host-only local parity gate against the original FP32 softmax coefficients. */
        float scores[128],mx=-INFINITY,sum=0;
        for(unsigned t=0;t<n;t++){
            float x=(float)s->kdots[h*128+t]*s->qscale[h];x=x*s->ks[l][h/4][t];x=x*0.125f;
            scores[t]=x;if(x>mx)mx=x;
        }
        for(unsigned t=0;t<n;t++){scores[t]=e_expf(scores[t]-mx);sum=sum+scores[t];}
        double err=0,den=0;
        for(unsigned t=0;t<n;t++){
            float ref=(scores[t]/sum)*s->vs[l][h/4][t];
            float got=(float)s->wcodes[h*128+t]*s->wscale[h];err+=fabs((double)got-ref);den+=fabs((double)ref);
        }
        double rel=den?err/den:err;if(rel>max_l1)max_l1=rel;checked_heads++;
        if(rel>0.006){fprintf(stderr,"SOL5_SOFTMAX_REJECT,reason=coefficient_l1,pos=%u,l=%u,h=%u,relative_l1=%.10g\n",s->pos,l,h,rel);return false;}
#endif
    }
    if(s->pos>=128)return false;
    /* The caller writes back wcodes inside S_ASOFT before the value command. */
    return true;
}
bool sol5_softmax_canary(void){
#ifdef SOL5_SOFTMAX_RSP
    static Sol5SoftmaxOutput ref[8];
    if(sol5_softmax_rsp_init()!=SOL5_STATUS_OK)return false;
    for(unsigned test=0;test<4;test++){
        memset(input,0,sizeof(input));
        for(unsigned h=0;h<8;h++){
            input[h].n=test==0?1:test==1?8:128;
            for(unsigned t=0;t<input[h].n;t++){
                Sol5SoftmaxToken *p=&input[h].token[t];p->flags=(test==3&&(t%7==0))?0:1;
                p->score_q8=(int16_t)((int)((t*733+h*97)%8192)-4096);
                p->vscale_mant_q15=32768u+(t*977u%32768u);p->vscale_exp2=(int16_t)((int)(t%17)-20);
            }
        }
        if(sol5_softmax_reference8(input,ref)!=SOL5_STATUS_OK||sol5_softmax_run8(input,output)!=SOL5_STATUS_OK||memcmp(ref,output,sizeof(ref)))return false;
    }
#endif
    return true;
}
void sol5_softmax_host_metrics(void){
#ifndef SOL5_SOFTMAX_RSP
    fprintf(stderr,"SOL5_SOFTMAX_PARITY,heads=%u,max_relative_l1=%.10g,bound=0.006\n",checked_heads,max_l1);
#endif
}
