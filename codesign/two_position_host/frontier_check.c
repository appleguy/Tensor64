/* Experimental host-only prefix probe; never modifies the archived core. */
#define T64_RESUME_NO_MAIN
#include "resume_check.c"

static struct snapshot candidate;
static e_state speculative[2], serial_prefix;
static bool prefix_hit, inject_first_interference;
static unsigned prefix_token, prefix_pos, prefix_selects;
static void prefix_stop(void *ctx,unsigned pos,const uint8_t *routes,unsigned n) {
    (void)ctx;
    if(pos==prefix_pos+1 && n==E_LAYERS && routes && select_calls==1 && select_trace[0].layer==0) {
        prefix_selects=select_calls; prefix_hit=true;
        if(inject_first_interference) owned.state.pos ^= 1; /* test only */
    }
    /* This known CPU path has no cleanup callbacks, as in resume_check.c. */
    pthread_exit(NULL);
}
static void *run_prefix(void *unused) {
    (void)unused;
    (void)e_step(&model,&candidate.state,&backend,prefix_token,true);
    return NULL;
}
/* Restore the first worker's exclusive state before letting it run again. */
static bool restore_owner(void) {
    bool first_intact=same_snapshot(&owned,&guard_state);
    model=guard_model; backend=guard_backend;
    memcpy(sustained_ids,guard_ids,sizeof guard_ids); memcpy(sustained_rows,guard_rows,sizeof guard_rows);
    memcpy(g_norms,guard_norms,sizeof guard_norms); memcpy(g_crc,guard_crc,sizeof guard_crc);
    g_rewritten=guard_rewritten; g_tok_pass=guard_tok; g_timed=guard_timed;
    select_calls=guard_select; expected_publish_pos=guard_expected; publish_count=guard_count;
    publish_after_selects=guard_after; published_pos=guard_pos; publish_invalid=guard_invalid;
    memcpy(published_routes,guard_published,sizeof guard_published); memcpy(select_trace,guard_trace,sizeof guard_trace);
    g_state=guard_g_state; g_fused=guard_fused; g_rows=guard_g_rows; sustained_bank=guard_bank;
    moe_bank=guard_moe; moe_bytes=guard_moe_bytes; moe_record=guard_moe_record; e_stage_hook=guard_hook;
    bool seek_ok=guard_offset>=0 && !fseek(sustained_bank,guard_offset,SEEK_SET);
    return first_intact && seek_ok && guard_ok();
}
/* Work runs alone while the first worker waits. The only admitted candidate
 * ends at layer 0's route callback, before any second expert or later layer. */
static bool prefix(const struct snapshot *source,unsigned pos,unsigned token,e_state *out) {
    if(token>=E_VOCAB || token==eos_id || pos>=E_CTX || source->stopped || !guard_ok()) return false;
    if(phase==PAUSED) {
        if(source->state.pos+1!=pos || published_pos!=pos || publish_after_selects!=1 ||
           select_calls!=1 || select_trace[0].layer!=0 ||
           memcmp(&source->state,&guard_state.state,sizeof source->state) ||
           memcmp(source->ids,guard_ids,sizeof source->ids)) return false;
    } else if(phase!=IDLE || source!=&reference || source->state.pos!=pos) return false;
    candidate=*source; candidate.state.pos=pos;
    memcpy(sustained_ids,candidate.ids,sizeof sustained_ids);
    sustained_ids[2*pos]=(uint8_t)(token>>8); sustained_ids[2*pos+1]=(uint8_t)token;
    bool loaded=sustained_load_rows(pos);
    bool ok=false;
    if(loaded) {
        g_state=&candidate.state; g_tok_pass=0; g_timed=0; select_calls=0;
        backend.moe_routes_ready=prefix_stop;
        prefix_hit=false; prefix_token=token; prefix_pos=pos; prefix_selects=0;
        pthread_t thread;
        if(!pthread_create(&thread,NULL,run_prefix,NULL)) {
            if(pthread_join(thread,NULL)) _Exit(18); /* Never restore while it may still execute. */
            if(prefix_hit) ok=true;
        }
    }
    bool restored=restore_owner();
    if(!restored || !ok) return false;
    *out=candidate.state;
    return true;
}
#define EQ_FIELD(a,b,f) (!memcmp(&(a)->f,&(b)->f,sizeof((a)->f)))
static bool same_prefix(const e_state *a,const e_state *b) {
    return a->pos==b->pos && EQ_FIELD(a,b,x) && EQ_FIELD(a,b,n) && EQ_FIELD(a,b,q) &&
      EQ_FIELD(a,b,k) && EQ_FIELD(a,b,v) && EQ_FIELD(a,b,a) && EQ_FIELD(a,b,o) &&
      EQ_FIELD(a,b,gate) && EQ_FIELD(a,b,up) && EQ_FIELD(a,b,ff) && EQ_FIELD(a,b,down) &&
      EQ_FIELD(a,b,qcodes) && EQ_FIELD(a,b,wcodes) && EQ_FIELD(a,b,qscale) && EQ_FIELD(a,b,wscale) &&
      EQ_FIELD(a,b,kdots) && EQ_FIELD(a,b,vdots) && EQ_FIELD(a,b,quant) &&
      !memcmp(a->kc[0],b->kc[0],sizeof a->kc[0]) && !memcmp(a->vc[0],b->vc[0],sizeof a->vc[0]) &&
      !memcmp(a->ks[0],b->ks[0],sizeof a->ks[0]) && !memcmp(a->vs[0],b->vs[0],sizeof a->vs[0]) &&
      EQ_FIELD(a,b,moe_current) && EQ_FIELD(a,b,moe_next) && EQ_FIELD(a,b,g3_gate_current) &&
      EQ_FIELD(a,b,g3_gate_next) && EQ_FIELD(a,b,g3_shared);
}
static bool abort_first(void) {
    struct result r;
    if(guard_ok()) owned.state.pos ^= 1;
    return !finish(&actual,&r) && phase==POISONED;
}
#ifndef T64_FRONTIER_NO_MAIN
int main(int argc,char **argv) {
    if(argc!=9 || strcmp(argv[1],"--run")) return 2;
    char *end; unsigned long parsed=strtoul(argv[8],&end,10);
    if(!*argv[8] || *end || parsed>=E_VOCAB) return 2; eos_id=(unsigned)parsed;
    size_t wn=0,pn=0,fn=0,nn=0;
    uint8_t *weights=read_file(argv[2],&wn), *prompts=read_file(argv[3],&pn);
    uint8_t *fused=read_file(argv[4],&fn), *norms=read_file(argv[5],&nn);
    sustained_bank=fopen(argv[6],"rb");
    if(!weights || !prompts || !fused || !norms || !sustained_bank || pn<276 ||
       memcmp(prompts,"T64PRM01",8) || rd32be(prompts+8)!=1 || rd32be(prompts+12)!=1 ||
       rd32be(prompts+16)!=128 || fn!=X5R_KV_BYTES || nn!=2*X5E_VEC*4) return 3;
    for(unsigned i=0;i<2*X5E_VEC;i++) { uint32_t u=rd32be(norms+4*i); memcpy(&g_norms[i],&u,4); }
    g_fused=fused; g_rows=sustained_rows;
    if(!e_model_load(&model,weights,wn) || model.n_layers!=E_LAYERS || !g3_host_setup(&model) || !load_experts(argv[7],model.n_layers)) return 4;
    model.is_streamed=true; backend=e_cpu_backend; backend.prepare_layer=replay_prepare_layer; backend.moe_select=tracked_select;
    e_state_reset(&base.state); memcpy(base.ids,prompts+20,256);
    if(!t64_t75_init(&base.sampler,E_VOCAB)) return 5;
    for(unsigned i=0;i<128;i++) { unsigned id=((unsigned)base.ids[2*i]<<8)|base.ids[2*i+1]; if(!t64_t75_observe(&base.sampler,id)) return 5; }
    memcpy(sustained_ids,base.ids,sizeof base.ids);
    for(unsigned pos=0;pos<127;pos++) {
        if((pos&15u)==0) fprintf(stderr,"prefill_position=%u\n",pos);
        unsigned id=((unsigned)base.ids[2*pos]<<8)|base.ids[2*pos+1];
        if(!sustained_load_rows(pos)) return 6;
        g_state=&base.state; g_tok_pass=0; g_timed=0; select_calls=0;
        if(e_step(&model,&base.state,&backend,id,false)<0) return 7;
    }
    unsigned input=((unsigned)base.ids[254]<<8)|base.ids[255];
    const unsigned drafts[2]={468,469}; /* controlled fixture; not a prediction API */
    backend.moe_routes_ready=tracked_routes_ready;
    if(!start(&base,input)) return 8;
    if(base.state.pos+1>=E_CTX || !guard_ok()) { abort_first(); return 9; }
    struct snapshot paused_source=owned;
    memcpy(paused_source.ids,sustained_ids,sizeof paused_source.ids);
    serial_prefix=owned.state;
    if(prefix(&paused_source,base.state.pos+1,eos_id,&serial_prefix) ||
       prefix(&paused_source,E_CTX,drafts[0],&serial_prefix) ||
       memcmp(&serial_prefix,&owned.state,sizeof serial_prefix) || !guard_ok()) { abort_first(); return 10; }
    paused_source.state.kc[0][0][0] ^= 1;
    if(prefix(&paused_source,base.state.pos+1,drafts[0],&serial_prefix) ||
       memcmp(&serial_prefix,&owned.state,sizeof serial_prefix) || !guard_ok()) { abort_first(); return 10; }
    paused_source.state.kc[0][0][0] ^= 1;
    for(unsigned i=0;i<2;i++) {
        if(!prefix(&paused_source,base.state.pos+1,drafts[i],&speculative[i]) || !guard_ok()) { abort_first(); return 11; }
    }
    if(!finish(&actual,&actual_result)) return 12;
    serial_model=model;
    memcpy(serial_ids,sustained_ids,sizeof serial_ids); memcpy(serial_rows,sustained_rows,sizeof serial_rows);
    memcpy(serial_crc,g_crc,sizeof serial_crc); serial_rewritten=g_rewritten; serial_tok=g_tok_pass; serial_timed=g_timed;
    backend.moe_routes_ready=tracked_routes_ready;
    reference=base;
    if(!step(&reference,input,&serial_result) || !emit(&reference,serial_result.winner) ||
       !same_result(&actual_result,&serial_result) || !same_snapshot(&actual,&reference) ||
       memcmp(&serial_model,&model,sizeof model) || memcmp(serial_ids,sustained_ids,sizeof serial_ids) ||
       memcmp(serial_rows,sustained_rows,sizeof serial_rows) || memcmp(serial_crc,g_crc,sizeof serial_crc) ||
       serial_rewritten!=g_rewritten || serial_tok!=g_tok_pass || serial_timed!=g_timed ||
       serial_result.winner!=468 || serial_result.logits!=0x9e56d48b) return 13;
    capture_guard();
    for(unsigned i=0;i<2;i++) {
        if(!prefix(&reference,reference.state.pos,drafts[i],&serial_prefix) ||
           !same_prefix(&speculative[i],&serial_prefix)) return 14;
        bool later_diff=memcmp(speculative[i].kc[1],serial_prefix.kc[1],sizeof serial_prefix.kc[1]) ||
                        memcmp(speculative[i].vc[1],serial_prefix.vc[1],sizeof serial_prefix.vc[1]) ||
                        memcmp(speculative[i].ks[1],serial_prefix.ks[1],sizeof serial_prefix.ks[1]) ||
                        memcmp(speculative[i].vs[1],serial_prefix.vs[1],sizeof serial_prefix.vs[1]);
        if(!later_diff) return 15;
        printf("draft=%u first_winner=%u accepted=%u second_pos=%u layer0_prefix=identical layer0_kv=identical later_layer_kv=unavailable selected=%u second_expert=not_run discarded_prefix=%u\n",
               drafts[i],serial_result.winner,drafts[i]==serial_result.winner,reference.state.pos,prefix_selects,drafts[i]!=serial_result.winner);
    }
    backend.moe_routes_ready=tracked_routes_ready;
    if(!start(&reference,serial_result.winner)) return 16;
    before=actual; saved_result=actual_result; serial_prefix=speculative[0];
    paused_source=owned; memcpy(paused_source.ids,sustained_ids,sizeof paused_source.ids);
    owned.state.pos ^= 1;
    if(prefix(&paused_source,reference.state.pos+1,drafts[0],&serial_prefix) || guard_ok()) return 17;
    owned.state.pos ^= 1;
    inject_first_interference=true;
    if(prefix(&paused_source,reference.state.pos+1,drafts[0],&serial_prefix) ||
       memcmp(&serial_prefix,&speculative[0],sizeof serial_prefix) ||
       finish(&actual,&actual_result) || !same_snapshot(&before,&actual) ||
       memcmp(&saved_result,&actual_result,sizeof saved_result) || phase!=POISONED ||
       start(&reference,serial_result.winner)) return 17;
    printf("first_full_state_result=identical eos_capacity_forged_kv_rejected=pass owner_restored=pass interference_abort=pass no_second_commit=pass\n");
    return 0;
}

#endif
