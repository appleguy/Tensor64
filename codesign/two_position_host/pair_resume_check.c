/* Private CPU experiment: two sleeping stacks, one active backend owner. */
#define T64_FRONTIER_NO_MAIN
#include "frontier_check.c"

enum cphase { C_IDLE, C_RUNNING, C_ROUTE, C_KV_WAIT, C_RESUME, C_ABORT, C_DONE };
static pthread_mutex_t c_lock=PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t c_changed=PTHREAD_COND_INITIALIZER;
static pthread_t c_thread;
static enum cphase cphase;
static bool c_ok, inject_candidate_interference, first_ready[E_LAYERS];
static unsigned c_token, c_visits[E_LAYERS];
static struct result c_result;
static struct snapshot c_saved, first_ref, second_ref;
static struct result first_result, second_result;
static e_state wrong_prefix, route_snapshot;
static e_model starting_model, second_model;
struct replay_context {
    e_model model; e_backend backend;
    uint8_t ids[sizeof sustained_ids], rows[sizeof sustained_rows];
    float norms[sizeof g_norms / sizeof *g_norms];
    uint32_t crc[4], rewritten;
    unsigned tok, select, expected, count, after, pos;
    int timed; bool invalid;
    uint8_t published[E_LAYERS]; struct select_event trace[MAX_SELECT_TRACE];
    e_state *state; const uint8_t *fused,*grows; FILE *bank; long offset;
    uint8_t *moe; size_t bytes,record; void (*hook)(unsigned,unsigned);
};
static struct replay_context cc;
static void save_candidate_context(void) {
    cc.model=model; cc.backend=backend;
    memcpy(cc.ids,sustained_ids,sizeof cc.ids); memcpy(cc.rows,sustained_rows,sizeof cc.rows);
    memcpy(cc.norms,g_norms,sizeof cc.norms); memcpy(cc.crc,g_crc,sizeof cc.crc);
    cc.rewritten=g_rewritten; cc.tok=g_tok_pass; cc.timed=g_timed; cc.select=select_calls;
    cc.expected=expected_publish_pos; cc.count=publish_count; cc.after=publish_after_selects; cc.pos=published_pos;
    cc.invalid=publish_invalid; memcpy(cc.published,published_routes,sizeof cc.published);
    memcpy(cc.trace,select_trace,sizeof cc.trace); cc.state=g_state; cc.fused=g_fused; cc.grows=g_rows;
    cc.bank=sustained_bank; cc.offset=ftell(sustained_bank); cc.moe=moe_bank; cc.bytes=moe_bytes;
    cc.record=moe_record; cc.hook=e_stage_hook;
}
static bool restore_candidate_context(void) {
    model=cc.model; backend=cc.backend;
    memcpy(sustained_ids,cc.ids,sizeof cc.ids); memcpy(sustained_rows,cc.rows,sizeof cc.rows);
    memcpy(g_norms,cc.norms,sizeof cc.norms); memcpy(g_crc,cc.crc,sizeof cc.crc);
    g_rewritten=cc.rewritten; g_tok_pass=cc.tok; g_timed=cc.timed; select_calls=cc.select;
    expected_publish_pos=cc.expected; publish_count=cc.count; publish_after_selects=cc.after; published_pos=cc.pos;
    publish_invalid=cc.invalid; memcpy(published_routes,cc.published,sizeof cc.published);
    memcpy(select_trace,cc.trace,sizeof cc.trace); g_state=cc.state; g_fused=cc.fused; g_rows=cc.grows;
    sustained_bank=cc.bank; moe_bank=cc.moe; moe_bytes=cc.bytes; moe_record=cc.record; e_stage_hook=cc.hook;
    return cc.offset>=0 && !fseek(sustained_bank,cc.offset,SEEK_SET);
}
static void candidate_routes(void *ctx,unsigned pos,const uint8_t *routes,unsigned n) {
    tracked_routes_ready(ctx,pos,routes,n);
    pthread_mutex_lock(&c_lock);
    if(cphase!=C_RUNNING || publish_invalid || select_calls!=1) { cphase=C_DONE; pthread_cond_signal(&c_changed); pthread_mutex_unlock(&c_lock); pthread_exit(NULL); }
    cphase=C_ROUTE; pthread_cond_signal(&c_changed);
    while(cphase==C_ROUTE) pthread_cond_wait(&c_changed,&c_lock);
    if(cphase!=C_RESUME) { pthread_mutex_unlock(&c_lock); pthread_exit(NULL); }
    cphase=C_RUNNING; pthread_mutex_unlock(&c_lock);
}
static bool candidate_prepare(void *ctx,e_model *m,unsigned group,unsigned l) {
    unsigned per=m->n_layers/m->n_groups, layer=group*per+l;
    if(layer>=E_LAYERS) return false;
    pthread_mutex_lock(&c_lock);
    if(!first_ready[layer]) {
        cphase=C_KV_WAIT; pthread_cond_signal(&c_changed);
        while(cphase==C_KV_WAIT) pthread_cond_wait(&c_changed,&c_lock);
        if(cphase!=C_RESUME) { pthread_mutex_unlock(&c_lock); pthread_exit(NULL); }
        cphase=C_RUNNING;
    }
    if(!first_ready[layer]) { pthread_mutex_unlock(&c_lock); return false; }
    c_visits[layer]++;
    pthread_mutex_unlock(&c_lock);
    return replay_prepare_layer(ctx,m,group,l);
}
static void *candidate_worker(void *unused) {
    (void)unused;
    bool ok=step(&candidate,c_token,&c_result);
    pthread_mutex_lock(&c_lock); c_ok=ok; cphase=C_DONE; pthread_cond_signal(&c_changed); pthread_mutex_unlock(&c_lock);
    return NULL;
}
static bool wait_candidate(enum cphase target) {
    pthread_mutex_lock(&c_lock);
    while(cphase==C_RUNNING || cphase==C_RESUME) pthread_cond_wait(&c_changed,&c_lock);
    bool ok=cphase==target;
    pthread_mutex_unlock(&c_lock); return ok;
}
static bool signal_candidate(enum cphase expected,enum cphase next) {
    pthread_mutex_lock(&c_lock);
    bool ok=cphase==expected;
    if(ok) { cphase=next; pthread_cond_signal(&c_changed); }
    pthread_mutex_unlock(&c_lock); return ok;
}
static bool join_candidate(void) { if(pthread_join(c_thread,NULL)) _Exit(18); return true; }
static bool candidate_admit(const struct snapshot *first,unsigned draft) {
    return !first->stopped && first->state.pos>0 && first->state.pos+1<E_CTX && draft<E_VOCAB && draft!=eos_id;
}
static bool run_pair(unsigned input,unsigned draft,bool accepted) {
    model=starting_model; backend=e_cpu_backend; backend.prepare_layer=replay_prepare_layer;
    backend.moe_select=tracked_select; backend.moe_routes_ready=tracked_routes_ready;
    if(!candidate_admit(&base,draft) || !start(&base,input)) return false;
    if(!guard_ok() || published_pos!=base.state.pos+1 || publish_after_selects!=1) { abort_first(); return false; }
    candidate=owned; memcpy(candidate.ids,guard_ids,sizeof candidate.ids); candidate.state.pos++;
    memset(first_ready,0,sizeof first_ready); first_ready[0]=true; memset(c_visits,0,sizeof c_visits);
    backend.prepare_layer=candidate_prepare; backend.moe_routes_ready=candidate_routes;
    c_token=draft; c_ok=false; cphase=C_RUNNING;
    if(pthread_create(&c_thread,NULL,candidate_worker,NULL)) { restore_owner(); abort_first(); return false; }
    if(!wait_candidate(C_ROUTE)) { join_candidate(); restore_owner(); abort_first(); return false; }
    route_snapshot=candidate.state; c_saved=candidate; intruder_rejected=false;
    pthread_t other;
    if(pthread_create(&other,NULL,intruder,NULL) || pthread_join(other,NULL) ||
       !intruder_rejected || !same_snapshot(&candidate,&c_saved)) _Exit(23);
    if(!signal_candidate(C_ROUTE,C_RESUME) || !wait_candidate(C_KV_WAIT)) _Exit(19);
    /* It must not run the next layer until its first-position KV is ready. */
    if(first_ready[1] || c_visits[0]!=1 || c_visits[1] || select_calls!=1 ||
       memcmp(&candidate.sampler,&base.sampler,sizeof base.sampler)) _Exit(20);
    c_saved=candidate; save_candidate_context();
    if(!restore_owner()) { signal_candidate(C_KV_WAIT,C_ABORT); join_candidate(); abort_first(); return false; }
    if(!finish(&actual,&actual_result)) { signal_candidate(C_KV_WAIT,C_ABORT); join_candidate(); return false; }
    if(inject_candidate_interference) candidate.state.pos ^= 1; /* controlled guard test */
    if(!same_snapshot(&actual,&first_ref) || !same_result(&actual_result,&first_result) ||
       !same_snapshot(&candidate,&c_saved) || (actual_result.winner==draft)!=accepted) {
        signal_candidate(C_KV_WAIT,C_ABORT); join_candidate(); phase=POISONED; return false;
    }
    if(actual.stopped) {
        if(!signal_candidate(C_KV_WAIT,C_ABORT)) _Exit(21);
        join_candidate();
        if(!same_snapshot(&candidate,&c_saved)) return false;
        printf("controlled_first_eos=pass candidate_aborted_before_resume=1 sampler_no_draft_observation=1\n");
        return true;
    }
    if(!accepted) {
        if(!signal_candidate(C_KV_WAIT,C_ABORT)) _Exit(21);
        join_candidate();
        if(!same_prefix(&route_snapshot,&wrong_prefix) || !same_snapshot(&candidate,&c_saved)) return false;
        printf("draft=%u accepted=0 committed=first_serial second_resumed=0 discarded_layer0_expert=1 prefix_serial=identical\n",draft);
        return true;
    }
    /* The first token completed all layer KV stores; keep candidate layer 0,
       which already contains both positions, and import later causal layers. */
    for(unsigned l=1;l<E_LAYERS;l++) {
        memcpy(candidate.state.kc[l],actual.state.kc[l],sizeof candidate.state.kc[l]);
        memcpy(candidate.state.vc[l],actual.state.vc[l],sizeof candidate.state.vc[l]);
        memcpy(candidate.state.ks[l],actual.state.ks[l],sizeof candidate.state.ks[l]);
        memcpy(candidate.state.vs[l],actual.state.vs[l],sizeof candidate.state.vs[l]);
    }
    candidate.sampler=actual.sampler; /* first accepted token was observed exactly once */
    if(!restore_candidate_context()) { signal_candidate(C_KV_WAIT,C_ABORT); join_candidate(); return false; }
    pthread_mutex_lock(&c_lock);
    for(unsigned l=1;l<E_LAYERS;l++) first_ready[l]=true;
    pthread_mutex_unlock(&c_lock);
    if(!signal_candidate(C_KV_WAIT,C_RESUME)) _Exit(22);
    join_candidate();
    if(!c_ok || !emit(&candidate,c_result.winner) || !same_snapshot(&candidate,&second_ref) ||
       !same_result(&c_result,&second_result) || memcmp(&model,&second_model,sizeof model)) return false;
    unsigned visits=0;
    for(unsigned l=0;l<E_LAYERS;l++) { if(c_visits[l]!=2) return false; visits+=c_visits[l]; }
    printf("draft=%u accepted=1 committed=two_serial second_winner=%u logits_crc=%08x q6_crc=%08x full_state_sampler_routes_kv=identical kv_gated_visits=%u\n",
           draft,c_result.winner,c_result.logits,c_result.q6,visits);
    return true;
}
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
    starting_model=model; backend.moe_routes_ready=tracked_routes_ready;
    first_ref=base;
    if(!step(&first_ref,input,&first_result) || !emit(&first_ref,first_result.winner) ||
       first_result.winner!=468 || first_result.logits!=0x9e56d48b) return 8;
    second_ref=first_ref;
    if(!step(&second_ref,first_result.winner,&second_result) || !emit(&second_ref,second_result.winner) ||
       second_result.winner!=1416 || second_result.logits!=0x671f6a47) return 9;
    second_model=model;
    reference=first_ref; capture_guard();
    if(!prefix(&reference,reference.state.pos,469,&wrong_prefix)) return 10;
    before=base;
    if(candidate_admit(&base,eos_id) || candidate_admit(&base,E_VOCAB) || !same_snapshot(&before,&base)) return 11;
    trial=base; trial.state.pos=E_CTX-1;
    if(candidate_admit(&trial,468)) return 11;
    trial=base; trial.stopped=true;
    if(candidate_admit(&trial,468)) return 11;
    if(!run_pair(input,468,true)) return 12;
    if(!run_pair(input,469,false)) return 13;
    /* Controlled EOS fixture: the real bound EOS remains unchanged after this test. */
    unsigned bound_eos=eos_id; eos_id=468; first_ref.stopped=true;
    if(!run_pair(input,469,false)) return 14;
    eos_id=bound_eos; first_ref.stopped=false;
    inject_candidate_interference=true;
    if(run_pair(input,468,true) || phase!=POISONED || !same_snapshot(&actual,&first_ref) ||
       start(&base,input)) return 15;
    printf("admission_eos_capacity_stopped=pass candidate_interference_abort=pass foreign_owner_rejected=pass wrong_draft_not_observed=pass no_concurrent_backend=pass\n");
    return 0;
}
