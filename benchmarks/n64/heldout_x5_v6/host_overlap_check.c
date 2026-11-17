/* HOST: bit-exact control vs W7 P1 + 7x192 P2 on all four timed tokens.
 * Fake RSP commands execute the same integer kernel synchronously; this
 * validates arithmetic and scheduling dependencies, NOT elapsed N64 time.
 */
#include "e2e_core.h"
#include "w7_pipe.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

enum { O_ROWS = 192, O_CHUNKS = E_F / O_ROWS };
_Static_assert(E_F == 1344 && O_CHUNKS == 7, "F1344 pipeline");
static uint32_t be32(const uint8_t *p) { return ((uint32_t)p[0]<<24)|((uint32_t)p[1]<<16)|((uint32_t)p[2]<<8)|p[3]; }
static uint8_t *load(const char *path, size_t *n) {
    FILE *f=fopen(path,"rb"); if(!f)return NULL;
    if(fseek(f,0,SEEK_END)){fclose(f);return NULL;} long z=ftell(f);
    if(z<=0||fseek(f,0,SEEK_SET)){fclose(f);return NULL;}
    uint8_t *p=aligned_alloc(64,((size_t)z+63u)&~63u);
    if(!p||fread(p,1,(size_t)z,f)!=(size_t)z){free(p);fclose(f);return NULL;}
    fclose(f);*n=z;return p;
}
typedef struct { e_state *s; unsigned layer; bool ready; } actx;
static bool ki(void *p,unsigned h) {
    actx *a=p;
    if(!h&&!a->ready){if(!e_cpu_backend.key_dots(a->s,a->layer,a->s->qcodes,a->s->kdots))return false;a->ready=true;}
    return true;
}
static bool kw(void *p,unsigned h) {actx *a=p;(void)h;return a->ready;}
static bool sm(void *p,unsigned h) {actx *a=p;w7_softmax_head(a->s,a->layer,h);return true;}
static bool vi(void *p,unsigned h) {
    actx *a=p; e_state *s=a->s; const int8_t *v=s->vc[a->layer][h/4];
    for(unsigned d=0;d<E_HD;d++){
        int64_t sum=0;
        for(unsigned t=0;t<E_CTX;t++)sum+=(int64_t)v[t*E_HD+d]*s->wcodes[h*E_CTX+t];
        if(sum<INT32_MIN||sum>INT32_MAX)return false;
        s->vdots[h*E_HD+d]=(int32_t)sum;
    }
    return true;
}
static bool vw(void *p,unsigned h){(void)p;(void)h;return true;}
static bool attn(void *ctx,void *state,unsigned layer){
    (void)ctx;actx a={(e_state*)state,layer,false};
    w7_attn_ops ops={&a,ki,kw,sm,vi,vw};
    return w7_attn_pipeline(&ops);
}
typedef struct { e_state *s; const e_mat *g,*u; bool issue_done[O_CHUNKS][2]; } fctx;
static bool f_issue(fctx *p,unsigned c,bool up){
    const e_mat *m=up?p->u:p->g;unsigned off=c*O_ROWS;
    e_mat part={O_ROWS,m->cols,m->codes+(size_t)off*m->cols/2,m->scales+(size_t)off*m->cols/256,m->scale_exp};
    t64_quant tq={(int16_t*)p->s->quant.act,(int32_t*)p->s->quant.sums,p->s->quant.scale,part.cols};
    int32_t *dst=p->s->q6+(up?E_F:0)+off;
    bool ok=t64_gemv_i4_q6_exp((const t64_mat*)&part,&tq,part.scale_exp,dst);
    p->issue_done[c][up]=ok;
    return ok;
}
static bool ff(void *ctx,const void *model,void *state,unsigned layer){
    (void)ctx;
    const e_model *m=model; e_state *s=state;
    fctx f={.s=s,.g=&m->w[layer][M_WG],.u=&m->w[layer][M_WU]};
    for(unsigned c=0;c<O_CHUNKS;c++)
        if(!f_issue(&f,c,false)||!f_issue(&f,c,true))return false;
    for(unsigned c=0;c<O_CHUNKS;c++){
        if(!f.issue_done[c][0]||!f.issue_done[c][1])return false;
        unsigned off=c*O_ROWS;float qscale=s->quant.scale/64.0f;
        w7_epilogue(s->q6+off,qscale,s->gate+off,O_ROWS);
        w7_epilogue(s->q6+E_F+off,qscale,s->up+off,O_ROWS);
        t64_swiglu(s->gate+off,s->up+off,O_ROWS,s->ff+off);
    }
    return true;
}
int main(int argc,char**argv){
    if(argc!=4)return 2;
    size_t wn=0,pn=0;uint8_t *weights=load(argv[1],&wn),*prompts=load(argv[3],&pn);
    size_t cn=0;uint8_t *chunked=load(argv[2],&cn);
    if(!weights||!chunked||!prompts||pn<276||memcmp(prompts,"T64PRM01",8)||be32(prompts+16)!=128)return 3;
    static e_model m, m_chunk;static e_state ctrl,pipe;
    if(!e_model_load(&m,weights,wn)||!e_model_load(&m_chunk,chunked,cn)||
       m.n_layers!=2*X5V6_G||m_chunk.n_layers!=m.n_layers)return 4;
    e_state_reset(&ctrl);e_state_reset(&pipe);
    e_backend piped=e_cpu_backend;
    piped.attention_core=attn;piped.ffn_gate_up=ff;
    const uint8_t *ids=prompts+20;
    for(unsigned i=0;i<128;i++){
        unsigned token=((unsigned)ids[2*i]<<8)|ids[2*i+1];
        bool timed=i>=124;
        int a=e_step(&m,&ctrl,&e_cpu_backend,token,timed);
        int b=e_step(&m_chunk,&pipe,&piped,token,timed);
        if(a<0||b<0||a!=b||memcmp(ctrl.ff,pipe.ff,sizeof(ctrl.ff))||
            (timed&&memcmp(ctrl.logits,pipe.logits,sizeof(ctrl.logits)))){
            fprintf(stderr,"FAIL position=%u id=%d piped=%d ctrl_crc=%08x pipe_crc=%08x\n",
                    i,a,b,e_crc32_be_floats(ctrl.logits,E_VOCAB),e_crc32_be_floats(pipe.logits,E_VOCAB));
            return 5;
        }
        if(timed)printf("HOST-EXACT,pos=%u,id=%u,crc=%08x,ffn_rows=%u,chunk_rows=%u\n",
                       i,(unsigned)a,e_crc32_be_floats(pipe.logits,E_VOCAB),E_F,O_ROWS);
    }
    puts("host_overlap_check: PASS 4/4 timed logits and 128/128 FFN outputs bit-exact");
    free(weights);free(chunked);free(prompts);return 0;
}
