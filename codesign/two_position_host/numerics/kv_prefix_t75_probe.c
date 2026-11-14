/* Eight-token prefix selection plus bounded host replay and shared head probe. Files are native-endian private
 * diagnostics; sampler and Q6 always come from the archived C implementation. */
#define main archived_main
#include "host_engram_replay.c"
#undef main
#include "g3_rank_head.h"
#include <math.h>

static e_model model;
static e_state state;
static e_backend backend;
static bool dump(const char *prefix, const char *suffix, const void *p, size_t size) {
    char path[4096];
    if (snprintf(path,sizeof path,"%s.%s",prefix,suffix)>=(int)sizeof path) return false;
    FILE *f=fopen(path,"wb"); if (!f) return false;
    bool ok=fwrite(p,1,size,f)==size;
    return fclose(f)==0 && ok;
}
static bool emit(const char *prefix, const float *hidden, const t64_t75 *sampler, unsigned winner) {
    return dump(prefix,"hidden",hidden,E_D*sizeof(float)) &&
        dump(prefix,"q6",state.q6,E_VOCAB*sizeof(int32_t)) &&
        dump(prefix,"logits",state.logits,E_VOCAB*sizeof(float)) &&
        dump(prefix,"seen",sampler->seen,sizeof sampler->seen) &&
        dump(prefix,"winner",&winner,sizeof winner);
}
int main(int argc,char **argv) {
    /* mode weights prompt fused norms bank experts prefix [hidden-file history-file] */
    if (argc!=9 && argc!=11) return 2;
    bool prefix_head=!strcmp(argv[1],"prefix-head");
    bool head=!strcmp(argv[1],"head") || prefix_head, replay=!strcmp(argv[1],"replay");
    if ((!head && !replay) || (head && argc!=11) || (replay && argc!=9)) return 2;
    size_t wn=0,pn=0,fn=0,nn=0;
    uint8_t *weights=read_file(argv[2],&wn), *prompts=read_file(argv[3],&pn);
    uint8_t *fused=read_file(argv[4],&fn), *norms=read_file(argv[5],&nn);
    if (!weights || !prompts || !fused || !norms || pn!=276 ||
        memcmp(prompts,"T64PRM01",8) || rd32be(prompts+8)!=1 ||
        rd32be(prompts+12)!=1 || rd32be(prompts+16)!=128 ||
        fn!=X5R_KV_BYTES || nn!=2*X5E_VEC*4) return 3;
    for(unsigned i=0;i<2*X5E_VEC;i++) { uint32_t u=rd32be(norms+4*i); memcpy(&g_norms[i],&u,4); }
    g_fused=fused; g_rows=sustained_rows;
    if(!e_model_load(&model,weights,wn) || model.n_layers!=E_LAYERS || !g3_host_setup(&model) || !load_experts(argv[7],model.n_layers)) return 4;
    model.is_streamed=true; backend=e_cpu_backend; backend.prepare_layer=replay_prepare_layer; backend.moe_select=select_expert;
    t64_t75 sampler; if(!t64_t75_init(&sampler,E_VOCAB)) return 5;
    for(unsigned i=0;i<(prefix_head ? 8u : 128u);i++) if(!t64_t75_observe(&sampler,((unsigned)prompts[20+2*i]<<8)|prompts[21+2*i])) return 5;
    e_state_reset(&state);
    if (head) {
        size_t hn=0,tn=0; uint8_t *h=read_file(argv[9],&hn), *t=read_file(argv[10],&tn);
        /* History is one byte count followed by big-endian committed IDs. */
        if(!h || hn!=E_D*sizeof(float) || !t || tn!=1+2*(size_t)t[0] || t[0]>4) return 6;
        for(unsigned i=0;i<t[0];i++) if(!t64_t75_observe(&sampler,((unsigned)t[1+2*i]<<8)|t[2+2*i])) return 6;
        memcpy(state.x,h,hn);
        for(unsigned i=0;i<E_D;i++) if(!isfinite(state.x[i])) return 6;
        t64_quant tq={state.quant.act,state.quant.sums,0.0f,E_D};
        if(!t64_norm_quant(state.x,model.final_norm,E_D,&tq,state.n)) return 7;
        state.quant.scale=tq.scale;
        float rank[G3_HEAD_RANK];
        if(g3_rank_head(&backend,&state,&model.g3_head_a,&model.g3_head_b,&state.quant,state.q6,rank,state.logits)<0) return 7;
        unsigned chosen; if(!t64_t75_select(&sampler,state.q6,E_VOCAB,&chosen) || !emit(argv[8],state.x,&sampler,chosen)) return 8;
        return 0;
    }
    sustained_bank=fopen(argv[6],"rb"); if(!sustained_bank) return 9;
    memcpy(sustained_ids,prompts+20,256);
    for(unsigned pos=0;pos<129;pos++) {
        unsigned id=((unsigned)sustained_ids[2*pos]<<8)|sustained_ids[2*pos+1];
        if(!sustained_load_rows(pos)) return 9;
        g_state=&state; g_tok_pass=0; g_timed=0;
        if(e_step(&model,&state,&backend,id,pos==7 || pos>=127)<0) return 10;
        if(pos==7) {
            t64_t75 prefix_sampler; unsigned chosen; char prefix[4096];
            if(!t64_t75_init(&prefix_sampler,E_VOCAB)) return 13;
            for(unsigned i=0;i<8;i++) if(!t64_t75_observe(&prefix_sampler,((unsigned)prompts[20+2*i]<<8)|prompts[21+2*i])) return 13;
            if(!t64_t75_select(&prefix_sampler,state.q6,E_VOCAB,&chosen)) return 13;
            if(snprintf(prefix,sizeof prefix,"%s.prefix",argv[8])>=(int)sizeof prefix || !emit(prefix,state.x,&prefix_sampler,chosen)) return 13;
        }
        if(pos>=127) {
            unsigned chosen; char prefix[4096];
            if(!t64_t75_select(&sampler,state.q6,E_VOCAB,&chosen)) return 11;
            if(snprintf(prefix,sizeof prefix,"%s.%u",argv[8],pos-127)>=(int)sizeof prefix || !emit(prefix,state.x,&sampler,chosen)) return 12;
            printf("step=%u input=%u chosen=%u logits_crc=%08x q6_crc=%08x\n",pos-127,id,chosen,e_crc32_be_floats(state.logits,E_VOCAB),crc_i32be(state.q6,E_VOCAB)); fflush(stdout);
            if(!t64_t75_observe(&sampler,chosen)) return 11;
            sustained_ids[2*(pos+1)]=(uint8_t)(chosen>>8); sustained_ids[2*(pos+1)+1]=(uint8_t)chosen;
        }
    }
    fclose(sustained_bank); return 0;
}
