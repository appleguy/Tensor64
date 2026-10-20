#include "e2e_core.h"
#include "moe_contract.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Host oracle for the four v3 cases. Arguments: weights1024 weights512 weights256 prompts router banks_dir. */
typedef struct { const char *name; const char *prefix; unsigned shared, top_k, f_e; bool moe; } host_case;
static const host_case CASES[4]={
    {"ctrl_resident","",1024,0,0,false},
    {"t2_moe8","t2_",512,2,256,true},
    {"t2_moe8_cr","t2_",512,2,256,true},
    {"x3w_moe8","w_",256,1,768,true}};
static uint8_t *all_banks;
static unsigned max_inflight_seen;
static void issue(void *opaque,unsigned l,unsigned e,void *dst){t64_moe_context *m=opaque;memcpy(dst,all_banks+((size_t)(l*T64_MOE_EXPERTS+e)*m->slot_bytes),m->slot_bytes);}
static void wait_noop(void *p){(void)p;}
static uint32_t clock_noop(void *p){(void)p;return 0;}
static uint8_t *read_file(const char *p,size_t *n){FILE*f=fopen(p,"rb");if(!f)return NULL;if(fseek(f,0,SEEK_END)){fclose(f);return NULL;}long z=ftell(f);rewind(f);if(z<=0){fclose(f);return NULL;}uint8_t*b=malloc((size_t)z);if(!b||fread(b,1,(size_t)z,f)!=(size_t)z){free(b);fclose(f);return NULL;}fclose(f);*n=(size_t)z;return b;}
static unsigned be32(const uint8_t*p){return (unsigned)p[0]<<24|(unsigned)p[1]<<16|(unsigned)p[2]<<8|p[3];}
static bool load_banks(const char *dir,const char *prefix,unsigned bank_bytes){char path[512],name[48];size_t n;free(all_banks);all_banks=malloc((size_t)3*T64_MOE_EXPERTS*bank_bytes);if(!all_banks)return false;for(unsigned l=0;l<3;l++)for(unsigned e=0;e<T64_MOE_EXPERTS;e++){snprintf(name,sizeof name,"%sl%u_e%02u.bin",prefix,l,e);snprintf(path,sizeof path,"%s/%s",dir,name);uint8_t*b=read_file(path,&n);if(!b||n!=bank_bytes)return false;memcpy(all_banks+((size_t)(l*T64_MOE_EXPERTS+e)*bank_bytes),b,n);free(b);}return true;}
int main(int argc,char **argv){
    if(argc!=7)return 2;size_t w_n[3],p_n,r_n;uint8_t *w[3]={read_file(argv[1],&w_n[0]),read_file(argv[2],&w_n[1]),read_file(argv[3],&w_n[2])},*p=read_file(argv[4],&p_n),*router=read_file(argv[5],&r_n);
    if(!w[0]||!w[1]||!w[2]||!p||!router||p_n<16||memcmp(p,"T64PRM01",8)||r_n!=3*T64_MOE_EXPERTS*512)return 3;
    unsigned prompt_count=be32(p+8),gen=be32(p+12);if(!prompt_count||!gen)return 4;
    e_model *model=calloc(1,sizeof(*model));e_state *state=calloc(1,sizeof(*state));if(!model||!state)return 5;
    const uint8_t *cur=p+16;
    for(unsigned prompt=0;prompt<prompt_count;prompt++){
        unsigned prompt_len=be32(cur);const uint8_t *tok=cur+4;cur+=4+((prompt_len*2+3)&~3u);if(prompt_len+gen!=129)return 6;
        for(unsigned c=0;c<4;c++){
            const host_case *hc=&CASES[c];const unsigned wi=hc->shared==1024?0:hc->shared==512?1:2;
            if(!e_model_load_width(model,w[wi],w_n[wi],hc->shared)){fprintf(stderr,"host oracle model load failed case=%s\n",hc->name);return 7;}e_state_reset(state);
            t64_moe_context moe;memset(&moe,0,sizeof moe);
            uint8_t *slots[3][T64_MOE_MAX_TOPK]={{0}};
            e_backend be=e_cpu_backend;
            if(hc->moe){
                unsigned bank=t64_moe_bank_bytes(hc->f_e);
                if(!load_banks(argv[6],hc->prefix,bank))return 8;
                moe.experts=T64_MOE_EXPERTS;moe.top_k=hc->top_k;moe.f_e=hc->f_e;moe.slot_bytes=bank;moe.router=router;moe.all_banks=all_banks;
                for(unsigned l=0;l<3;l++)for(unsigned k=0;k<hc->top_k;k++){slots[l][k]=malloc(bank);if(!slots[l][k])return 5;moe.slots[l][k]=slots[l][k];}
                moe.io=(t64_moe_io){issue,wait_noop,NULL,NULL,clock_noop,&moe};t64_moe_reset(&moe);
                be.extension_ctx=&moe;be.ffn_override=t64_moe_ffn_override;be.after_layer=t64_moe_after_layer;
            }
            for(unsigned i=0;i+1<prompt_len;i++){t64_moe_set_prefetch_next(&moe,hc->moe&&i+2==prompt_len);if(e_step(model,state,&be,((unsigned)tok[2*i]<<8)|tok[2*i+1],false)<0)return 9;t64_moe_set_prefetch_next(&moe,false);}
            unsigned token=((unsigned)tok[2*(prompt_len-1)]<<8)|tok[2*(prompt_len-1)+1];
            for(unsigned j=0;j<gen;j++){
                if(hc->moe){t64_moe_begin_token(&moe);if(!moe.decode_active)return 10;t64_moe_set_prefetch_next(&moe,j+1<gen);}
                int id=e_step(model,state,&be,token,true);if(id<0)return 11;
                uint32_t vc=e_crc32_be_floats(state->x,E_D),lc=e_crc32_be_floats(state->logits,E_VOCAB);
                unsigned r[2][3]={{0}};if(hc->moe)for(unsigned l=0;l<3;l++)for(unsigned k=0;k<hc->top_k;k++)r[k][l]=moe.route_cur[l][k];
                printf("case=%s,rep=0,prompt=%u,gen=%u,id=%u,vector_crc=%08x,logit_crc=%08x,r0=%u,r1=%u,r2=%u,s0=%u,s1=%u,s2=%u,reuse=%u,src=%u\n",hc->name,prompt,j,(unsigned)id,vc,lc,r[0][0],r[0][1],r[0][2],r[1][0],r[1][1],r[1][2],hc->moe?moe.current_token_reuse_saved:0u,hc->moe?(unsigned)moe.current_from_first:0u);
                token=(unsigned)id;if(hc->moe)t64_moe_set_prefetch_next(&moe,false);
            }
            if(hc->moe){if(moe.dma_pending&&!t64_moe_finish_pending(&moe,&moe.io))return 12;if(moe.max_inflight>max_inflight_seen)max_inflight_seen=moe.max_inflight;}
            for(unsigned l=0;l<3;l++)for(unsigned k=0;k<T64_MOE_MAX_TOPK;k++)free(slots[l][k]);
        }
    }
    if(max_inflight_seen>1){fprintf(stderr,"more than one DMA in flight\n");return 13;}
    free(model);free(state);free(w[0]);free(w[1]);free(w[2]);free(p);free(router);free(all_banks);return 0;
}
