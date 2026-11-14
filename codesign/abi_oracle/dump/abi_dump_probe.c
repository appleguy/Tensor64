/* Host replay of the real T75 e_step path with dump hooks; pos 0..255 (steps 0..128). args: weights prompts fused norms bank experts outdir */
#define main archived_main
#include "host_engram_replay.c"
#undef main
#include "g3_rank_head.h"
#include <math.h>
FILE *g_abi_dump; unsigned g_abi_pos;
static e_model model; static e_state state; static e_backend backend;
int main(int argc, char **argv) {
    if (argc != 8) return 2;
    size_t wn=0,pn=0,fn=0,nn=0;
    uint8_t *weights=read_file(argv[1],&wn), *prompts=read_file(argv[2],&pn), *fused=read_file(argv[3],&fn), *norms=read_file(argv[4],&nn);
    if (!weights || !prompts || !fused || !norms || pn!=276 || memcmp(prompts,"T64PRM01",8) || fn!=X5R_KV_BYTES || nn!=2*X5E_VEC*4) return 3;
    for (unsigned i=0;i<2*X5E_VEC;i++) { uint32_t u=rd32be(norms+4*i); memcpy(&g_norms[i],&u,4); }
    g_fused=fused; g_rows=sustained_rows;
    if (!e_model_load(&model,weights,wn) || model.n_layers!=E_LAYERS || !g3_host_setup(&model) || !load_experts(argv[6],model.n_layers)) return 4;
    model.is_streamed=true; backend=e_cpu_backend; backend.prepare_layer=replay_prepare_layer; backend.moe_select=select_expert;
    t64_t75 sampler; if (!t64_t75_init(&sampler,E_VOCAB)) return 5;
    for (unsigned i=0;i<128;i++) if (!t64_t75_observe(&sampler,((unsigned)prompts[20+2*i]<<8)|prompts[21+2*i])) return 5;
    e_state_reset(&state);
    char path[4096]; snprintf(path,sizeof path,"%s/trace.bin",argv[7]);
#ifdef T64_ABI_DUMP
    g_abi_dump=fopen(path,"wb"); if (!g_abi_dump) return 6;
#endif
    sustained_bank=fopen(argv[5],"rb"); if (!sustained_bank) return 9;
    memcpy(sustained_ids,prompts+20,256);
    for (unsigned pos=0; pos<256; pos++) {
        unsigned id=((unsigned)sustained_ids[2*pos]<<8)|sustained_ids[2*pos+1];
        if (!sustained_load_rows(pos)) return 9;
        g_state=&state; g_tok_pass=0; g_timed=0; g_abi_pos=pos;
        if (e_step(&model,&state,&backend,id,pos>=127)<0) return 10;
        if (pos>=127) {
            unsigned chosen; if (!t64_t75_select(&sampler,state.q6,E_VOCAB,&chosen)) return 11;
            ABI_REC(11,0,0,0,0,E_D,state.x); ABI_REC(12,0,0,0,0,E_VOCAB,state.logits);
            ABI_REC(13,0,0,0,1,E_VOCAB,state.q6); ABI_REC(14,0,0,0,1,1,&chosen);
            printf("step=%u input=%u chosen=%u logits_crc=%08x q6_crc=%08x\n",pos-127,id,chosen,e_crc32_be_floats(state.logits,E_VOCAB),crc_i32be(state.q6,E_VOCAB)); fflush(stdout);
            if (!t64_t75_observe(&sampler,chosen)) return 11;
            if (pos+1<256) { sustained_ids[2*(pos+1)]=(uint8_t)(chosen>>8); sustained_ids[2*(pos+1)+1]=(uint8_t)chosen; }
        }
    }
    if (g_abi_dump) fclose(g_abi_dump);
    fclose(sustained_bank); return 0;
}
