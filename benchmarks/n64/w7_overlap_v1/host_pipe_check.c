/* Host numerical oracle for the same W7 scheduling helpers used by the ROM. Fake RSP commands execute the target's
 * integer kernels synchronously on the host; this checks arithmetic and split-blob row ownership, not overlap timing. */
#include "e2e_core.h"
#include "../kernels/t64_kernels.h"
#include "w7_pipe.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef enum { C_CTRL, C_P1, C_P2, C_P3, C_P6, C_P3_ROWS32 } check_case;
typedef struct {
    e_model *model; e_state *state; check_case which; unsigned pass, op;
    int32_t rsp_q6[E_F > E_VOCAB ? E_F : E_VOCAB]; unsigned rsp_rows;
    const e_mat *wg, *wu;
} host_ctx;

static uint32_t rd32(const uint8_t*p){return ((uint32_t)p[0]<<24)|((uint32_t)p[1]<<16)|((uint32_t)p[2]<<8)|p[3];}
static uint8_t *read_file(const char*path,size_t*n){FILE*f=fopen(path,"rb");if(!f)return NULL;if(fseek(f,0,SEEK_END)){fclose(f);return NULL;}long z=ftell(f);if(z<=0||fseek(f,0,SEEK_SET)){fclose(f);return NULL;}size_t a=((size_t)z+63u)&~63u;uint8_t*p=aligned_alloc(64,a);if(!p||fread(p,1,(size_t)z,f)!=(size_t)z){free(p);fclose(f);return NULL;}fclose(f);*n=(size_t)z;return p;}
static bool host_gemv(void*p,const e_mat*m,const e_quant*q,int32_t*out){(void)p;return e_cpu_backend.gemv(NULL,m,q,out);}
static bool host_key(void*p,unsigned l,const int16_t*q,int32_t*out){host_ctx*c=p;return e_cpu_backend.key_dots(c->state,l,q,out);}
static bool host_val(void*p,unsigned l,const int16_t*q,int32_t*out){host_ctx*c=p;return e_cpu_backend.value_dots(c->state,l,q,out);}

/* The fake pipeline computes all key dots when the first per-head command is issued. The ROM submits one command/head;
 * only its command ordering is observed here, while the exact same CPU arithmetic feeds the shared softmax helper. */
typedef struct { host_ctx*c; unsigned layer; bool keys_ready; } attn_ctx;
static bool hk_issue(void*p,unsigned h){attn_ctx*a=p;if(!h&&!a->keys_ready){if(!e_cpu_backend.key_dots(a->c->state,a->layer,a->c->state->qcodes,a->c->state->kdots))return false;a->keys_ready=true;}return true;}
static bool hk_wait(void*p,unsigned h){attn_ctx*a=p;(void)h;return a->keys_ready;}
static bool hk_soft(void*p,unsigned h){attn_ctx*a=p;w7_softmax_head(a->c->state,a->layer,h);return true;}
static bool hv_issue(void*p,unsigned h){
    attn_ctx*a=p; e_state*s=a->c->state; const int8_t*v=s->vc[a->layer][h/4];
    for(unsigned d=0;d<E_HD;d++){
        int64_t sum=0;
        for(unsigned t=0;t<E_CTX;t++)sum+=(int64_t)v[t*E_HD+d]*s->wcodes[h*E_CTX+t];
        if(sum<INT32_MIN||sum>INT32_MAX)return false;
        s->vdots[h*E_HD+d]=(int32_t)sum;
    }
    return true;
}
static bool hv_wait(void*p,unsigned h){(void)p;(void)h;return true;}
static bool host_attention(void*p,void*state,unsigned layer){host_ctx*c=p;c->state=state;attn_ctx a={c,layer,false};w7_attn_ops o={&a,hk_issue,hk_wait,hk_soft,hv_issue,hv_wait};return w7_attn_pipeline(&o);}

typedef struct {host_ctx*c;const e_mat*m;const e_quant*q;unsigned chunk;bool up;} ffn_ctx;
static bool hf_issue(void*p,unsigned chunk,bool up){ffn_ctx*f=p;const e_mat*base=up?f->c->wu:f->c->wg;unsigned off=chunk*W7_FFN_CHUNK_ROWS;e_mat part={W7_FFN_CHUNK_ROWS,base->cols,base->codes+(size_t)off*base->cols/2,base->scales+(size_t)off*base->cols/256,base->scale_exp};t64_quant tq={(int16_t*)f->q->act,(int32_t*)f->q->sums,f->q->scale,part.cols};int32_t*dst=f->c->state->q6+(up?E_F:0)+off;return t64_gemv_i4_q6_exp((const t64_mat*)&part,&tq,part.scale_exp,dst);}
static bool hf_wait(void*p,unsigned chunk){(void)p;(void)chunk;return true;}
static bool hf_finish(void*p,unsigned chunk){ffn_ctx*f=p;e_state*s=f->c->state;unsigned off=chunk*W7_FFN_CHUNK_ROWS;float scale=s->quant.scale/64.0f;w7_epilogue(s->q6+off,scale,s->gate+off,W7_FFN_CHUNK_ROWS);w7_epilogue(s->q6+E_F+off,scale,s->up+off,W7_FFN_CHUNK_ROWS);t64_swiglu(s->gate+off,s->up+off,W7_FFN_CHUNK_ROWS,s->ff+off);return true;}
static bool host_ffn(void*p,const void*model,void*state,unsigned layer){host_ctx*c=p;e_state*s=state;const e_model*m=model;ffn_ctx f={c,NULL,NULL,0,false};c->wg=&m->w[layer][M_WG];c->wu=&m->w[layer][M_WU];f.c=c;f.q=&s->quant;w7_ffn_ops o={&f,hf_issue,hf_wait,hf_finish};return w7_ffn_pipeline(&o);}

static unsigned pass_ops(unsigned pass,unsigned out[7]){unsigned loop=pass/3,n=0;out[n++]=M_WQ;if(loop==0){out[n++]=M_WK;out[n++]=M_WV;}out[n++]=M_WO;out[n++]=M_WG;out[n++]=M_WU;out[n++]=M_WD;return n;}
static bool locate_mat(host_ctx*c,const e_mat*m,unsigned*layer,unsigned*kind){for(unsigned l=0;l<c->model->n_layers;l++)for(unsigned k=0;k<E_NMAT;k++)if(m==&c->model->w[l][k]){*layer=l;*kind=k;return true;}return false;}
static unsigned choose_cpu_rows(host_ctx*c,unsigned loop,unsigned kind){if(c->which==C_P3_ROWS32)return 32;if(c->which!=C_P3)return 0;if(kind==M_WG||kind==M_WU)return 32;if((kind==M_WQ||kind==M_WO||kind==M_WD)&&(loop==0||loop==2))return 32;return 0;}
static bool fake_rsp_issue(void*p,const e_mat*m,const e_quant*q,unsigned rows){host_ctx*c=p;if(rows>1024)return false;e_mat part={rows,m->cols,m->codes,m->scales,m->scale_exp};t64_quant tq={(int16_t*)q->act,(int32_t*)q->sums,q->scale,m->cols};if(!t64_gemv_i4_q6_exp((const t64_mat*)&part,&tq,part.scale_exp,c->rsp_q6))return false;c->rsp_rows=rows;return true;}
static void fake_cpu_timing(void*p,bool begin){(void)p;(void)begin;}
static bool fake_rsp_finish(void*p,unsigned rows,int32_t*out){host_ctx*c=p;if(rows!=c->rsp_rows)return false;memcpy(out,c->rsp_q6,rows*sizeof(*out));return true;}
static bool host_p3_gemv(void*p,const e_mat*m,const e_quant*q,int32_t*out){host_ctx*c=p;if(m==&c->model->emb)return host_gemv(p,m,q,out);unsigned layer,kind;if(!locate_mat(c,m,&layer,&kind)||layer!=c->pass%3)return false;unsigned ops_expected[7],n=pass_ops(c->pass,ops_expected);if(c->op>=n||ops_expected[c->op]!=kind)return false;unsigned loop=c->pass/3,cpu=choose_cpu_rows(c,loop,kind);w7_split_ops ops={c,NULL,fake_rsp_issue,fake_cpu_timing,fake_rsp_finish};bool ok=cpu?w7_split_gemv_rows(&ops,m,q,out,cpu):w7_full_split_gemv(&ops,m,q,out);if(!ok)return false;if(++c->op==n){c->op=0;c->pass++;}return true;}

static bool parse_case(const char*s,check_case*c){const char*names[]={"control","p1","p2","p3","p6","p3_cpu_rows32"};for(unsigned i=0;i<6;i++)if(!strcmp(s,names[i])){*c=(check_case)i;return true;}return false;}
int main(int argc,char**argv){if(argc!=7){fprintf(stderr,"usage: host_pipe_check <control|p1|p2|p3|p6|p3_cpu_rows32> <weights> <prompts> <prompt_len> <expected_id> <expected_crc_hex>\n");return 2;}check_case which;if(!parse_case(argv[1],&which))return 2;unsigned prompt_len=(unsigned)strtoul(argv[4],NULL,10),expected=(unsigned)strtoul(argv[5],NULL,10);uint32_t expected_crc=(uint32_t)strtoul(argv[6],NULL,16);size_t wn=0,pn=0;uint8_t*w=read_file(argv[2],&wn),*p=read_file(argv[3],&pn);if(!w||!p||pn<20||memcmp(p,"T64PRM01",8)){fprintf(stderr,"bad weight/prompt file\n");return 3;}unsigned encoded=rd32(p+16);if(!prompt_len)prompt_len=encoded;if(prompt_len<1||prompt_len>encoded||pn<20+2u*prompt_len){fprintf(stderr,"prompt length outside encoded prompt\n");return 3;}static e_model m;static e_state s;host_ctx c={.model=&m,.state=&s,.which=which};if(!e_model_load(&m,w,wn)){fprintf(stderr,"model load failed\n");return 4;}e_state_reset(&s);e_backend be={0};be.ctx=&c;be.gemv=which==C_P3||which==C_P3_ROWS32?host_p3_gemv:host_gemv;be.key_dots=host_key;be.value_dots=host_val;if(which==C_P1||which==C_P6)be.attention_core=host_attention;if(which==C_P2||which==C_P6)be.ffn_gate_up=host_ffn;const uint8_t*ids=p+20;int token=0;for(unsigned i=0;i+1<prompt_len;i++){c.pass=c.op=0;unsigned id=((unsigned)ids[i*2]<<8)|ids[i*2+1];token=e_step(&m,&s,&be,id,false);if(token<0){fprintf(stderr,"prefill failed at %u\n",i);return 5;}}c.pass=c.op=0;unsigned id=((unsigned)ids[(prompt_len-1)*2]<<8)|ids[(prompt_len-1)*2+1];token=e_step(&m,&s,&be,id,true);uint32_t crc=e_crc32_be_floats(s.logits,E_VOCAB);if(token<0||(unsigned)token!=expected||crc!=expected_crc){fprintf(stderr,"%s mismatch token=%d expected=%u crc=%08x expected_crc=%08x\n",argv[1],token,expected,crc,expected_crc);return 6;}printf("host_pipe_check: %s PASS tokens=%u id=%u crc=%08x\n",argv[1],prompt_len,expected,crc);free(w);free(p);return 0;}
