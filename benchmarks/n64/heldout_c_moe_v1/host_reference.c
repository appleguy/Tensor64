#include "e2e_core.h"
#include "moe_contract.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint8_t *all_banks;
static void issue(void *opaque,unsigned l,unsigned e,void *dst){t64_moe_context *m=opaque;memcpy(dst,all_banks+((l*m->experts+e)*T64_MOE_EXPERT_BYTES),T64_MOE_EXPERT_BYTES);}
static void wait_noop(void *p){(void)p;}
static uint32_t clock_noop(void *p){(void)p;return 0;}
static uint8_t *read_file(const char *p,size_t *n){FILE*f=fopen(p,"rb");if(!f)return NULL;if(fseek(f,0,SEEK_END)){fclose(f);return NULL;}long z=ftell(f);rewind(f);if(z<=0){fclose(f);return NULL;}uint8_t*b=malloc((size_t)z);if(!b||fread(b,1,(size_t)z,f)!=(size_t)z){free(b);fclose(f);return NULL;}fclose(f);*n=(size_t)z;return b;}
static unsigned be32(const uint8_t*p){return (unsigned)p[0]<<24|(unsigned)p[1]<<16|(unsigned)p[2]<<8|p[3];}
static bool load_banks(const char *dir,unsigned experts){char path[512],name[32];size_t n;all_banks=malloc((size_t)3*experts*T64_MOE_EXPERT_BYTES);if(!all_banks)return false;for(unsigned l=0;l<3;l++)for(unsigned e=0;e<experts;e++){snprintf(name,sizeof name,"l%u_e%02u.bin",l,e);snprintf(path,sizeof path,"%s/%s",dir,name);uint8_t*b=read_file(path,&n);if(!b||n!=T64_MOE_EXPERT_BYTES)return false;memcpy(all_banks+((l*experts+e)*T64_MOE_EXPERT_BYTES),b,n);free(b);}return true;}
int main(int argc,char **argv){
    if(argc!=6)return 2;size_t a_n,b_n,p_n,r_n;uint8_t *a=read_file(argv[1],&a_n),*b=read_file(argv[2],&b_n),*p=read_file(argv[3],&p_n),*router=read_file(argv[4],&r_n);if(!a||!b||!p||!router||p_n<16||memcmp(p,"T64PRM01",8)||r_n!=3*32*512)return 3;
    unsigned prompt_count=be32(p+8),gen=be32(p+12);if(!prompt_count||gen!=3)return 4;
    e_model *model=calloc(1,sizeof(*model));e_state *state=calloc(1,sizeof(*state));uint8_t *slots[3]={malloc(T64_MOE_EXPERT_BYTES),malloc(T64_MOE_EXPERT_BYTES),malloc(T64_MOE_EXPERT_BYTES)};if(!model||!state||!slots[0]||!slots[1]||!slots[2])return 5;
    const char *case_name[4]={"ctrl_resident","x3_moe8","x4_moe32","x3_moe8_sd8"};const uint8_t *cur=p+16;
    for(unsigned rep=0;rep<1;rep++)for(unsigned prompt=0;prompt<prompt_count;prompt++){
        unsigned prompt_len=be32(cur);const uint8_t *tok=cur+4;cur+=4+((prompt_len*2+3)&~3u);if(prompt_len!=126)return 6;
        for(unsigned c=0;c<4;c++){
            unsigned ffn=c?512:1024,experts=c==2?32:8;const uint8_t *blob=c?b:a;size_t blob_n=c?b_n:a_n;
            if(!e_model_load_width(model,blob,blob_n,ffn)){fprintf(stderr,"host oracle model load failed case=%s ffn=%u bytes=%zu\n",case_name[c],ffn,blob_n);return 7;}e_state_reset(state);
            t64_moe_context moe;memset(&moe,0,sizeof moe);moe.experts=experts;moe.slot_bytes=T64_MOE_EXPERT_BYTES;moe.router=router;moe.slots[0]=slots[0];moe.slots[1]=slots[1];moe.slots[2]=slots[2];moe.io=(t64_moe_io){issue,wait_noop,clock_noop,&moe};
            e_backend be=e_cpu_backend;if(c){if(!load_banks(argv[5],experts))return 8;moe.all_banks=all_banks;be.extension_ctx=&moe;be.ffn_override=t64_moe_ffn_override;be.after_layer=t64_moe_after_layer;}
            for(unsigned i=0;i+1<prompt_len;i++){t64_moe_set_prefetch_next(&moe,c&&i+2==prompt_len);if(e_step(model,state,&be,((unsigned)tok[2*i]<<8)|tok[2*i+1],false)<0)return 9;t64_moe_set_prefetch_next(&moe,false);}
            unsigned token=((unsigned)tok[2*(prompt_len-1)]<<8)|tok[2*(prompt_len-1)+1];
            for(unsigned j=0;j<gen;j++){if(c){t64_moe_begin_token(&moe);if(!moe.decode_active)return 10;t64_moe_set_prefetch_next(&moe,j+1<gen);}int id=e_step(model,state,&be,token,true);if(id<0)return 11;uint32_t vc=e_crc32_be_floats(state->x,E_D),lc=e_crc32_be_floats(state->logits,E_VOCAB);printf("case=%s,rep=%u,prompt=%u,gen=%u,id=%u,vector_crc=%08x,logit_crc=%08x\n",case_name[c],rep,prompt,j,(unsigned)id,vc,lc);token=(unsigned)id;if(c)t64_moe_set_prefetch_next(&moe,false);}
            free(all_banks);all_banks=NULL;
        }
    }
    free(slots[0]);free(slots[1]);free(slots[2]);free(model);free(state);free(a);free(b);free(p);free(router);return 0;
}
