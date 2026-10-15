#include "stream_contract.h"
#include <string.h>
#include <math.h>
static uint32_t be32(const uint8_t *p) {return (uint32_t)p[0]<<24|(uint32_t)p[1]<<16|(uint32_t)p[2]<<8|p[3];}
static float bef(const uint8_t *p) {uint32_t u=be32(p);float x;memcpy(&x,&u,4);return x;}
bool sol5_core_load(e_model *m,const uint8_t *b,size_t n) {
    if(n<1024||memcmp(b,"T64SOLK1",8)||be32(b+8)!=50)return false;
    unsigned off[50],sz[50];
    for(unsigned i=0;i<50;i++){
        off[i]=be32(b+16+8*i);sz[i]=be32(b+20+8*i);
        if(off[i]<1024||off[i]%64||off[i]>n||sz[i]>n-off[i])return false;
        if(i&&off[i]<off[i-1]+sz[i-1])return false;
    }
    const unsigned rows[7]={512,128,128,512,1024,1024,512};
    const unsigned cols[7]={512,512,512,512,512,512,1024};
    for(unsigned i=0;i<22;i++) {
        unsigned r=i<21?rows[i%7]:8,c=i<21?cols[i%7]:512;
        if(sz[2*i]!=r*c/2||sz[2*i+1]!=r*c/256)return false;
        e_mat *a=i<21?&m->w[i/7][i%7]:&m->emb;
        *a=(e_mat){r,c,b+off[2*i],b+off[2*i+1]};
    }
    const struct{float *p;unsigned n;} f[6]={
        {(float*)m->attn_norm,1536},{(float*)m->ffn_norm,1536},{m->final_norm,512},
        {(float*)m->step_embed,6144},{(float*)m->rope_cos,4096},{(float*)m->rope_sin,4096}};
    for(unsigned i=0;i<6;i++){
        if(sz[44+i]!=f[i].n*4)return false;
        for(unsigned j=0;j<f[i].n;j++){
            float x=bef(b+off[44+i]+4*j);if(!isfinite(x))return false;f[i].p[j]=x;
        }
    }
    return true;
}
static unsigned rng(unsigned *x){*x=*x*1664525u+1013904223u;return *x>>8;}
void sol5_initial_state(e_state *s){
    memset(s,0,sizeof(*s));unsigned seed=0x54153u;s->pos=127;
    for(unsigned l=0;l<3;l++)for(unsigned h=0;h<2;h++){
        for(unsigned i=0;i<128*64;i++){
            s->kc[l][h][i]=(int8_t)((int)(rng(&seed)%255)-127);
            s->vc[l][h][i]=(int8_t)((int)(rng(&seed)%255)-127);
        }
        for(unsigned t=0;t<128;t++){
            s->ks[l][h][t]=(float)(1+rng(&seed)%32)/8192.0f;
            s->vs[l][h][t]=(float)(1+rng(&seed)%32)/8192.0f;
        }
    }
}
bool sol5_cpu_wide(const e_mat *m,const t64_quant *q,int32_t *out){
    t64_mat a={m->rows,m->cols,m->codes,m->scales};return t64_gemv_i4_q6(&a,q,out);
}
#define WT(field,...) do{uint32_t t=s->clock?s->clock():0;__VA_ARGS__;if(s->clock)w->field+=(uint32_t)(s->clock()-t);}while(0)
static bool linear(e_state *s,sol5_wide *w,const e_mat *m,const float *x,float *out,sol5_wide_gemv_fn gemv){
    t64_quant q={w->act,w->sums,0,m->cols};bool ok;
    WT(quant_ticks,ok=t64_quantize_act(x,m->cols,&q));if(!ok)return false;
    WT(gemv_ticks,ok=gemv(m,&q,w->q6));if(!ok)return false;
    WT(epilogue_ticks,float f=q.scale/64.0f;for(unsigned i=0;i<m->rows;i++)out[i]=(float)w->q6[i]*f);
    return true;
}
bool sol5_knowledge(e_state *s,sol5_wide *w,const uint8_t *bank,unsigned width,sol5_wide_gemv_fn gemv){
    if(width!=2048&&width!=4096)return false;
    e_mat a[3];unsigned off=0;
    for(unsigned i=0;i<3;i++){
        unsigned r=i<2?width:512,c=i<2?512:width;
        a[i]=(e_mat){r,c,bank+off,bank+off+r*c/2};off+=r*c/2+r*c/256;
    }
    /* Explicit knowledge-layer contract: RMSNorm with unit gamma, then SwiGLU + residual. */
    float gamma[512];
    WT(norm_ticks,for(unsigned i=0;i<512;i++)gamma[i]=1.0f;t64_rmsnorm(s->x,gamma,512,w->norm));
    if(!linear(s,w,&a[0],w->norm,w->gate,gemv)||!linear(s,w,&a[1],w->norm,w->up,gemv))return false;
    WT(act_ticks,t64_swiglu(w->gate,w->up,width,w->ff));
    if(!linear(s,w,&a[2],w->ff,w->down,gemv))return false;
    WT(act_ticks,t64_vec_add(s->x,w->down,512));
    for(unsigned i=0;i<512;i++)if(!isfinite(s->x[i]))return false;
    return true;
}
