#include "batch_adapter.h"
#include <string.h>
static int32_t dots[3][E_F];
#ifdef SOL5_BATCH_RSP
extern bool sol5_rsp_batch_raw(const e_mat *const *mat,unsigned n,const e_quant *q,int32_t *const *out);
#endif
bool sol5_batch_linears(e_state *s,const e_backend *be,const e_mat *const *mat,
                       unsigned count,const e_quant *q,float *const *out){
    if(!count||count>3)return false;
    int32_t *dst[3]={dots[0],dots[1],dots[2]};
    for(unsigned k=0;k<count;k++)if(mat[k]->rows>E_F||mat[k]->cols!=mat[0]->cols)return false;
    uint32_t start=s->clock?s->clock():0;bool ok=true;
#ifdef SOL5_BATCH_RSP
    (void)be;ok=sol5_rsp_batch_raw(mat,count,q,dst);
#else
    for(unsigned k=0;k<count&&ok;k++)ok=be->gemv(be->ctx?be->ctx:s,mat[k],q,dst[k]);
#endif
    if(s->clock)s->ticks[S_GEMV]+=(uint32_t)(s->clock()-start);
    if(!ok)return false;
    start=s->clock?s->clock():0;
    float f=q->scale/64.0f;
    for(unsigned k=0;k<count;k++)for(unsigned r=0;r<mat[k]->rows;r++)out[k][r]=(float)dots[k][r]*f;
    if(s->clock)s->ticks[S_EPI]+=(uint32_t)(s->clock()-start);
    return true;
}
bool sol5_batch_canary(const e_model *m,e_state *s){
#ifdef SOL5_BATCH_RSP
    int32_t *dst[3]={dots[0],dots[1],dots[2]};static int32_t ref[E_F];
    memset(&s->quant,0,sizeof(s->quant));
    for(unsigned i=0;i<512;i++){int a=(int)(i*73%16383)-8191;s->quant.act[i]=a;s->quant.sums[i/64]+=a;}
    for(unsigned test=0;test<2;test++){
        const e_mat *ms[3];unsigned count=test?2:3;
        ms[0]=&m->w[0][test?M_WG:M_WQ];ms[1]=&m->w[0][test?M_WU:M_WK];ms[2]=&m->w[0][M_WV];
        if(!sol5_rsp_batch_raw(ms,count,&s->quant,dst))return false;
        for(unsigned k=0;k<count;k++){
            if(!e_cpu_backend.gemv(NULL,ms[k],&s->quant,ref))return false;
            for(unsigned r=0;r<ms[k]->rows;r++)if(dst[k][r]!=ref[r])return false;
        }
    }
#else
    (void)m;(void)s;
#endif
    return true;
}
