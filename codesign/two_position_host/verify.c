/* Host-only reference: include the preserved target replay without modifying it.
 * This is a serial speculative correctness scaffold, not layer-major batching. */
#define main t64_preserved_replay_main
#include "host_engram_replay.c"
#undef main
#include <inttypes.h>

struct snapshot { e_state state; t64_t75 sampler; uint8_t ids[sizeof sustained_ids]; };
/* Keep the ordered selection trace, not just the last per-layer route and a
 * call count: a future backend may select more than once per layer. */
#define MAX_SELECT_TRACE 256
struct select_event { uint8_t layer, expert; };
struct result { unsigned winner; uint32_t logits, q6; uint8_t routes[E_LAYERS]; float gates[E_LAYERS]; unsigned calls; struct select_event trace[MAX_SELECT_TRACE]; };
static struct snapshot base, trial, after_first, reference;
static e_model model;
static unsigned select_calls;
static struct select_event select_trace[MAX_SELECT_TRACE];
static bool tracked_select(void *ctx,e_model *m,void *state,unsigned layer) {
    e_state *s = state;
    if (select_calls >= MAX_SELECT_TRACE || layer >= E_LAYERS || layer > UINT8_MAX) return false;
    select_trace[select_calls++] = (struct select_event){(uint8_t)layer,s->moe_current[layer]};
    return select_expert(ctx,m,state,layer);
}
static e_backend backend;
static void save_ids(struct snapshot *p) { memcpy(p->ids,sustained_ids,sizeof p->ids); }
static bool step(struct snapshot *p,unsigned token,struct result *out) {
    unsigned pos=p->state.pos;
    if(pos>=E_CTX || token>=E_VOCAB) return false;
    memcpy(sustained_ids,p->ids,sizeof p->ids);
    sustained_ids[2*pos]=(uint8_t)(token>>8); sustained_ids[2*pos+1]=(uint8_t)token;
    if(!sustained_load_rows(pos)) return false;
    g_state=&p->state; g_tok_pass=0; g_timed=0; select_calls=0;
    if(e_step(&model,&p->state,&backend,token,true)<0) return false;
    if(!t64_t75_select(&p->sampler,p->state.q6,E_VOCAB,&out->winner)) return false;
    out->logits=e_crc32_be_floats(p->state.logits,E_VOCAB);
    out->q6=crc_i32be(p->state.q6,E_VOCAB);
    memcpy(out->routes,p->state.moe_current,sizeof out->routes);
    memcpy(out->gates,p->state.g3_gate_current,sizeof out->gates);
    out->calls=select_calls;
    memcpy(out->trace,select_trace,select_calls*sizeof select_trace[0]);
    save_ids(p);
    return true;
}
static bool same_result(const struct result *a,const struct result *b) {
    return a->winner==b->winner && a->logits==b->logits && a->q6==b->q6 &&
      a->calls==b->calls && !memcmp(a->trace,b->trace,a->calls*sizeof a->trace[0]) &&
      !memcmp(a->routes,b->routes,sizeof a->routes) &&
      !memcmp(a->gates,b->gates,sizeof a->gates);
}
static bool same_snapshot(const struct snapshot *a,const struct snapshot *b) {
    return !memcmp(&a->state,&b->state,sizeof a->state) &&
      !memcmp(&a->sampler,&b->sampler,sizeof a->sampler) &&
      !memcmp(a->ids,b->ids,sizeof a->ids);
}
static bool run_case(const char *name,unsigned input,unsigned draft1,unsigned draft2) {
    struct result t0,t1,r0,r1,tn,rn;
    trial=base;
    if(!step(&trial,input,&t0)) return false;
    after_first=trial;
    /* Evaluate the proposed continuation even if draft1 is wrong, using a
       private sampler that has observed that proposed token. */
    if(!t64_t75_observe(&trial.sampler,draft1) || !step(&trial,draft1,&t1)) return false;
    bool accept1=(draft1==t0.winner), accept2=accept1 && draft2==t1.winner;
    if(!accept1) { trial=after_first; if(!t64_t75_observe(&trial.sampler,t0.winner)) return false; }
    else if(!t64_t75_observe(&trial.sampler,t1.winner)) return false;
    reference=base;
    if(!step(&reference,input,&r0) || !t64_t75_observe(&reference.sampler,r0.winner) || !same_result(&t0,&r0)) return false;
    unsigned next=r0.winner;
    if(accept1) {
        if(!step(&reference,r0.winner,&r1) || !t64_t75_observe(&reference.sampler,r1.winner) || !same_result(&t1,&r1)) return false;
        next=r1.winner;
    }
    if(!same_snapshot(&trial,&reference)) return false;
    if(!step(&trial,next,&tn) || !step(&reference,next,&rn) || !same_result(&tn,&rn) || !same_snapshot(&trial,&reference)) return false;
    unsigned different=0; for(unsigned i=0;i<E_LAYERS;i++) different += t0.routes[i]!=t1.routes[i];
    printf("case=%s accepted=%u,%u first=%u second=%u crc=%08x q6=%08x expert_calls=%u,%u different_route_layers=%u rollback_next=pass state=pass\n",
           name,accept1,accept2,t0.winner,t1.winner,t0.logits,t0.q6,t0.calls,t1.calls,different);
    return true;
}
/* Exercise the actual resident KV context limit, without fabricating an
 * almost-full state: advance a serial real-bank trajectory to the last slot. */
static bool run_context_boundary(unsigned input) {
    struct result a,b,c,d;
    trial=base;
    while (trial.state.pos < E_CTX-2) {
        if (!step(&trial,input,&a) || !t64_t75_observe(&trial.sampler,a.winner)) return false;
        input=a.winner;
    }
    if (trial.state.pos != E_CTX-2) return false;
    reference=trial;
    if (!step(&trial,input,&a)) return false;
    after_first=trial;
    if (!t64_t75_observe(&trial.sampler,a.winner) || !step(&trial,a.winner,&b) ||
        !t64_t75_observe(&trial.sampler,b.winner)) return false;
    if (!step(&reference,input,&c) || !t64_t75_observe(&reference.sampler,c.winner) ||
        !step(&reference,c.winner,&d) || !t64_t75_observe(&reference.sampler,d.winner) ||
        !same_result(&a,&c) || !same_result(&b,&d) || !same_snapshot(&trial,&reference) ||
        trial.state.pos!=E_CTX) return false;
    reference=trial;
    if (step(&trial,b.winner,&c) || !same_snapshot(&trial,&reference)) return false;
    /* A wrong first draft may fill the last slot speculatively. Discard it,
       then replay the accepted winner and compare with the serial state. */
    trial=after_first;
    unsigned wrong=(a.winner+1)%E_VOCAB;
    if (!t64_t75_observe(&trial.sampler,wrong) || !step(&trial,wrong,&c)) return false;
    trial=after_first;
    if (!t64_t75_observe(&trial.sampler,a.winner) || !step(&trial,a.winner,&c) ||
        !t64_t75_observe(&trial.sampler,c.winner) || !same_result(&b,&c) ||
        !same_snapshot(&trial,&reference)) return false;
    if (step(&trial,c.winner,&d) || !same_snapshot(&trial,&reference)) return false;
    printf("context_boundary=pass positions=%u,%u next_position=%u accept_and_rollback=pass rejected_without_mutation=1\n",E_CTX-2,E_CTX-1,E_CTX);
    return true;
}
int main(int argc,char **argv) {
    if (argc==2 && !strcmp(argv[1],"--sizes")) { printf("state=%zu sampler=%zu snapshot=%zu four_snapshots=%zu\n",sizeof(e_state),sizeof(t64_t75),sizeof(struct snapshot),4*sizeof(struct snapshot)); return 0; }
    if((argc!=8 && argc!=9) || strcmp(argv[1],"--run") || (argc==9 && strcmp(argv[8],"--boundary"))) { fprintf(stderr,"usage: %s --run weights prompts fused norms bank experts [--boundary]\n",argv[0]); return 2; }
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
    model.is_streamed=true;
    backend=e_cpu_backend; backend.prepare_layer=replay_prepare_layer; backend.moe_select=tracked_select;
    e_state_reset(&base.state); memcpy(base.ids,prompts+20,256);
    if(!t64_t75_init(&base.sampler,E_VOCAB)) return 5;
    for(unsigned i=0;i<128;i++) {
        unsigned id=((unsigned)base.ids[2*i]<<8)|base.ids[2*i+1];
        if(!t64_t75_observe(&base.sampler,id)) return 5;
    }
    memcpy(sustained_ids,base.ids,sizeof base.ids);
    for(unsigned pos=0;pos<127;pos++) {
        if ((pos & 15u)==0) fprintf(stderr,"prefill_position=%u\n",pos);
        unsigned id=((unsigned)base.ids[2*pos]<<8)|base.ids[2*pos+1];
        if(!sustained_load_rows(pos)) return 6;
        /* Each prefill step has its own bounded trace, just like step(). */
        g_state=&base.state; g_tok_pass=0; g_timed=0; select_calls=0;
        if(e_step(&model,&base.state,&backend,id,false)<0) return 7;
    }
    unsigned input=((unsigned)base.ids[254]<<8)|base.ids[255];
    struct result a,b; trial=base;
    if(!step(&trial,input,&a) || !t64_t75_observe(&trial.sampler,a.winner) || !step(&trial,a.winner,&b)) return 8;
    printf("target_first=%u logits_crc=%08x q6_crc=%08x target_second=%u logits_crc=%08x q6_crc=%08x state_bytes=%zu sampler_bytes=%zu snapshot_bytes=%zu\n",
           a.winner,a.logits,a.q6,b.winner,b.logits,b.q6,sizeof(e_state),sizeof(t64_t75),sizeof(struct snapshot));
    if(a.winner!=468 || a.logits!=0x9e56d48b || b.winner!=1416 || b.logits!=0x671f6a47) {
        fprintf(stderr,"preserved T75 first two output anchors mismatch\n"); return 9;
    }
    unsigned wrong1=(a.winner+1)%E_VOCAB, wrong2=(b.winner+1)%E_VOCAB;
    if(!run_case("accept_both",input,a.winner,b.winner) ||
       !run_case("reject_first",input,wrong1,b.winner) ||
       !run_case("reject_second",input,a.winner,wrong2)) return 10;
    if(argc==9 && !run_context_boundary(input)) return 11;
    return 0;
}
