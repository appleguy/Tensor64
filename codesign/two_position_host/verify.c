/* Host-only reference: include the preserved target replay without modifying it.
 * This is a serial speculative correctness scaffold, not layer-major batching. */
#define main t64_preserved_replay_main
#include "host_engram_replay.c"
#undef main
#include <inttypes.h>
#include "pair.h"
static unsigned eos_id;
static bool lease_trace, causality_trace;

struct snapshot { e_state state; t64_t75 sampler; uint8_t ids[sizeof sustained_ids]; bool stopped; };
/* Keep the ordered selection trace, not just the last per-layer route and a
 * call count: a future backend may select more than once per layer. */
#define MAX_SELECT_TRACE 256
struct select_event { uint8_t layer, expert; };
struct result { unsigned winner; uint32_t logits, q6; uint8_t routes[E_LAYERS]; float gates[E_LAYERS]; unsigned calls; struct select_event trace[MAX_SELECT_TRACE]; uint8_t published[E_LAYERS]; unsigned published_pos, publish_after_selects; };
static struct snapshot base, trial, after_first, reference, eos_scratch, eos_saved;
static e_model model;
static unsigned select_calls, expected_publish_pos, publish_count, publish_after_selects, published_pos;
static uint8_t published_routes[E_LAYERS];
static bool publish_invalid;
static void tracked_routes_ready(void *ctx,unsigned next_pos,const uint8_t *routes,unsigned n) {
    (void)ctx;
    if(++publish_count!=1 || next_pos!=expected_publish_pos || n!=E_LAYERS || !routes) { publish_invalid=true; return; }
    published_pos=next_pos; publish_after_selects=select_calls;
    memcpy(published_routes,routes,E_LAYERS);
}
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
    if(p->stopped || pos>=E_CTX || token>=E_VOCAB) return false;
    memcpy(sustained_ids,p->ids,sizeof p->ids);
    sustained_ids[2*pos]=(uint8_t)(token>>8); sustained_ids[2*pos+1]=(uint8_t)token;
    if(!sustained_load_rows(pos)) return false;
    g_state=&p->state; g_tok_pass=0; g_timed=0; select_calls=0;
    expected_publish_pos=pos+1; publish_count=0; publish_invalid=false;
    if(e_step(&model,&p->state,&backend,token,true)<0 || publish_invalid || publish_count!=1) return false;
    if(!t64_t75_select(&p->sampler,p->state.q6,E_VOCAB,&out->winner)) return false;
    out->logits=e_crc32_be_floats(p->state.logits,E_VOCAB);
    out->q6=crc_i32be(p->state.q6,E_VOCAB);
    memcpy(out->routes,p->state.moe_current,sizeof out->routes);
    memcpy(out->gates,p->state.g3_gate_current,sizeof out->gates);
    memcpy(out->published,published_routes,sizeof out->published);
    out->published_pos=published_pos; out->publish_after_selects=publish_after_selects;
    out->calls=select_calls;
    memcpy(out->trace,select_trace,select_calls*sizeof select_trace[0]);
    save_ids(p);
    return true;
}
static bool emit(struct snapshot *p,unsigned token) {
    if(p->stopped || !t64_t75_observe(&p->sampler,token)) return false;
    if(token==eos_id) p->stopped=true;
    return true;
}
static bool pair_stopped(const void *p) { return ((const struct snapshot *)p)->stopped; }
static size_t pair_remaining(const void *p) {
    const struct snapshot *s=p; return s->state.pos<E_CTX ? E_CTX-s->state.pos : 0;
}
static bool pair_step(void *p,unsigned token,void *out,unsigned *winner) {
    if(!step(p,token,out)) return false;
    *winner=((struct result *)out)->winner; return true;
}
static bool pair_observe(void *p,unsigned token) { return emit(p,token); }
static bool same_result(const struct result *a,const struct result *b) {
    return a->winner==b->winner && a->logits==b->logits && a->q6==b->q6 &&
      a->published_pos==b->published_pos && a->publish_after_selects==b->publish_after_selects &&
      !memcmp(a->published,b->published,sizeof a->published) &&
      a->calls==b->calls && !memcmp(a->trace,b->trace,a->calls*sizeof a->trace[0]) &&
      !memcmp(a->routes,b->routes,sizeof a->routes) &&
      !memcmp(a->gates,b->gates,sizeof a->gates);
}
static bool same_snapshot(const struct snapshot *a,const struct snapshot *b) {
    return a->stopped==b->stopped && !memcmp(&a->state,&b->state,sizeof a->state) &&
      !memcmp(&a->sampler,&b->sampler,sizeof a->sampler) &&
      !memcmp(a->ids,b->ids,sizeof a->ids);
}
static void print_routes(const char *name,unsigned slot,const struct result *r) {
    printf("lease_routes case=%s slot=%u selects=",name,slot);
    for(unsigned i=0;i<r->calls;i++)
        printf("%s%u:%u",i?",":"",r->trace[i].layer,r->trace[i].expert);
    putchar('\n');
}
static bool run_case(const char *name,unsigned input,unsigned draft1,unsigned draft2) {
    struct result t0,t1,r0,r1,tn,rn;
    pair_ops ops={sizeof trial,pair_stopped,pair_remaining,pair_step,pair_observe}; pair_result pr;
    trial=base;
    if(!pair_run(&ops,&trial,&reference,&after_first,input,draft1,draft2,eos_id,&t0,&t1,&pr)) return false;
    reference=base;
    if(!step(&reference,input,&r0) || !emit(&reference,r0.winner) || !same_result(&t0,&r0)) return false;
    unsigned next=r0.winner;
    if(pr.accept1 && !reference.stopped) {
        if(!pr.evaluated_second || !step(&reference,r0.winner,&r1) || !emit(&reference,r1.winner) || !same_result(&t1,&r1)) return false;
        next=r1.winner;
    }
    if(!same_snapshot(&trial,&reference)) return false;
    if(pr.evaluated_second && memcmp(t0.published,t1.routes,E_LAYERS)) return false;
    if(!trial.stopped && (!step(&trial,next,&tn) || !step(&reference,next,&rn) || !same_result(&tn,&rn) || !same_snapshot(&trial,&reference))) return false;
    if(trial.stopped && (step(&trial,next,&tn) || !same_snapshot(&trial,&reference))) return false;
    unsigned different=0; if(pr.evaluated_second) for(unsigned i=0;i<E_LAYERS;i++) different += t0.routes[i]!=t1.routes[i];
    printf("case=%s accepted=%u,%u first=%u second=%u second_evaluated=%u stopped=%u crc=%08x q6=%08x expert_calls=%u,%u different_route_layers=%u rollback_next=pass state=pass\n",
           name,pr.accept1,pr.accept2,t0.winner,pr.evaluated_second?t1.winner:0,pr.evaluated_second,pr.stopped,t0.logits,t0.q6,t0.calls,pr.evaluated_second?t1.calls:0,different);
    if(causality_trace) {
        if(t0.publish_after_selects!=1 || !t0.calls || t0.trace[0].layer!=0) return false;
        printf("causal_case name=%s draft1=%u winner0=%u accepted1=%u evaluated_second=%u published_pos=%u publish_after_selects=%u first_current=",
               name,draft1,t0.winner,pr.accept1,pr.evaluated_second,t0.published_pos,t0.publish_after_selects);
        for(unsigned i=0;i<E_LAYERS;i++) printf("%s%u",i?",":"",t0.routes[i]);
        printf(" published=");
        for(unsigned i=0;i<E_LAYERS;i++) printf("%s%u",i?",":"",t0.published[i]);
        printf(" second_current=");
        if(pr.evaluated_second) for(unsigned i=0;i<E_LAYERS;i++) printf("%s%u",i?",":"",t1.routes[i]);
        else printf("none");
        putchar('\n');
    }
    if(lease_trace) {
        printf("lease_case case=%s accepted1=%u accepted2=%u evaluated_second=%u stopped=%u snapshot_bytes=%zu snapshot_count=6\n",
               name,pr.accept1,pr.accept2,pr.evaluated_second,pr.stopped,sizeof(struct snapshot));
        print_routes(name,0,&t0);
        if(pr.evaluated_second) print_routes(name,1,&t1);
    }
    return true;
}
/* Exercise the actual resident KV context limit, without fabricating an
 * almost-full state: advance a serial real-bank trajectory to the last slot. */
static bool run_context_boundary(unsigned input) {
    struct result a,b,c,d;
    trial=base;
    while (trial.state.pos < E_CTX-2) {
        reference=trial;
        if (!step(&trial,input,&a) || !emit(&trial,a.winner)) return false;
        if(trial.stopped) {
            pair_ops ops={sizeof trial,pair_stopped,pair_remaining,pair_step,pair_observe};
            pair_result pr; struct result first,second;
            after_first=reference;
            for(unsigned accepted=0;accepted<2;accepted++) {
                unsigned draft=accepted?eos_id:(eos_id+1)%E_VOCAB;
                reference=after_first;
                if(!pair_run(&ops,&reference,&eos_scratch,&eos_saved,input,draft,0,eos_id,&first,&second,&pr) ||
                   pr.accept1!=(bool)accepted || pr.evaluated_second || !pr.stopped ||
                   !same_result(&a,&first) || !same_snapshot(&trial,&reference)) return false;
                if(!pair_run(&ops,&reference,&eos_scratch,&eos_saved,input,draft,0,eos_id,&first,&second,&pr) ||
                   !pr.stopped || !same_snapshot(&trial,&reference) || emit(&reference,eos_id) ||
                   !same_snapshot(&trial,&reference)) return false;
            }
            fprintf(stderr,"real_eos_pair=pass accepted_and_rejected=1 sticky=1 position=%u\n",trial.state.pos-1);
            fprintf(stderr,"context_boundary=not_reached emitted_eos_at_position=%u\n",trial.state.pos-1); return false;
        }
        input=a.winner;
    }
    if (trial.state.pos != E_CTX-2) return false;
    reference=trial;
    if (!step(&trial,input,&a)) return false;
    after_first=trial;
    if (!emit(&trial,a.winner) || !step(&trial,a.winner,&b) ||
        !emit(&trial,b.winner)) return false;
    if (!step(&reference,input,&c) || !emit(&reference,c.winner) ||
        !step(&reference,c.winner,&d) || !emit(&reference,d.winner) ||
        !same_result(&a,&c) || !same_result(&b,&d) || !same_snapshot(&trial,&reference) ||
        trial.state.pos!=E_CTX) return false;
    reference=trial;
    if (step(&trial,b.winner,&c) || !same_snapshot(&trial,&reference)) return false;
    /* A wrong first draft may fill the last slot speculatively. Discard it,
       then replay the accepted winner and compare with the serial state. */
    trial=after_first;
    unsigned wrong=(a.winner+1)%E_VOCAB;
    if(wrong==eos_id) wrong=(wrong+1)%E_VOCAB;
    if (!emit(&trial,wrong) || !step(&trial,wrong,&c)) return false;
    trial=after_first;
    if (!emit(&trial,a.winner) || !step(&trial,a.winner,&c) ||
        !emit(&trial,c.winner) || !same_result(&b,&c) ||
        !same_snapshot(&trial,&reference)) return false;
    if (step(&trial,c.winner,&d) || !same_snapshot(&trial,&reference)) return false;
    printf("context_boundary=pass positions=%u,%u next_position=%u accept_and_rollback=pass rejected_without_mutation=1\n",E_CTX-2,E_CTX-1,E_CTX);
    return true;
}
/* Teacher-forced prompt extension, not a natural generated trajectory.
 * Each appended non-EOS token is prompt history; target winners computed while
 * building it are discarded, never emitted. All KV entries are genuinely run. */
static bool controlled_boundary(unsigned input) {
    if(input==eos_id) return false;
    trial=base;
    while(trial.state.pos<E_CTX-1) {
        struct result ignored;
        if(!step(&trial,input,&ignored) || !t64_t75_observe(&trial.sampler,input)) return false;
    }
    after_first=trial; /* one slot remains and input is already in the prompt sampler */
    struct result serial,first,second;
    if(!step(&trial,input,&serial) || !emit(&trial,serial.winner) || trial.state.pos!=E_CTX) return false;
    pair_ops ops={sizeof trial,pair_stopped,pair_remaining,pair_step,pair_observe};
    pair_result pr;
    unsigned wrong=(serial.winner+1)%E_VOCAB;
    for(unsigned accepted=0;accepted<2;accepted++) {
        unsigned draft=accepted?serial.winner:wrong;
        reference=after_first;
        if(!pair_run(&ops,&reference,&eos_scratch,&eos_saved,input,draft,0,eos_id,&first,&second,&pr) ||
           !pr.capacity_limited || pr.evaluated_second || pr.accept1!=(bool)accepted || pr.accept2 ||
           pr.stopped!=(serial.winner==eos_id) || !same_result(&serial,&first) ||
           !same_snapshot(&trial,&reference)) return false;
        bool ok=pair_run(&ops,&reference,&eos_scratch,&eos_saved,input,draft,0,eos_id,&first,&second,&pr);
        /* At EOS the sticky no-op succeeds; at a non-EOS full context admission fails. */
        if(ok!=trial.stopped || !same_snapshot(&trial,&reference)) return false;
        if(step(&reference,input,&first) || !same_snapshot(&trial,&reference)) return false;
    }
    printf("controlled_real_bank_boundary=pass history=teacher_forced input=%u position=%u winner=%u winner_eos=%u accepted_and_rejected=1 second_evaluated=0 full_no_mutation=1\n",
           input,E_CTX-1,serial.winner,trial.stopped);
    return true;
}
int main(int argc,char **argv) {
    if (argc==2 && !strcmp(argv[1],"--sizes")) { printf("state=%zu sampler=%zu snapshot=%zu six_snapshots=%zu\n",sizeof(e_state),sizeof(t64_t75),sizeof(struct snapshot),6*sizeof(struct snapshot)); return 0; }
    if((argc!=9 && argc!=10) || strcmp(argv[1],"--run") || (argc==10 && strcmp(argv[9],"--boundary") && strcmp(argv[9],"--controlled-boundary") && strcmp(argv[9],"--lease-trace") && strcmp(argv[9],"--causality"))) { fprintf(stderr,"usage: %s --run weights prompts fused norms bank experts eos_id [--boundary|--controlled-boundary|--lease-trace|--causality]\n",argv[0]); return 2; }
    lease_trace=argc==10 && !strcmp(argv[9],"--lease-trace");
    causality_trace=argc==10 && !strcmp(argv[9],"--causality");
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
    backend.moe_routes_ready=tracked_routes_ready; /* observational, after prefill */
    unsigned input=((unsigned)base.ids[254]<<8)|base.ids[255];
    struct result a,b; trial=base;
    if(!step(&trial,input,&a) || !emit(&trial,a.winner) || !step(&trial,a.winner,&b)) return 8;
    printf("target_first=%u logits_crc=%08x q6_crc=%08x target_second=%u logits_crc=%08x q6_crc=%08x state_bytes=%zu sampler_bytes=%zu snapshot_bytes=%zu\n",
           a.winner,a.logits,a.q6,b.winner,b.logits,b.q6,sizeof(e_state),sizeof(t64_t75),sizeof(struct snapshot));
    if(a.winner!=468 || a.logits!=0x9e56d48b || b.winner!=1416 || b.logits!=0x671f6a47) {
        fprintf(stderr,"preserved T75 first two output anchors mismatch\n"); return 9;
    }
    unsigned wrong1=(a.winner+1)%E_VOCAB, wrong2=(b.winner+1)%E_VOCAB;
    if(!run_case("accept_both",input,a.winner,b.winner) ||
       !run_case("reject_first",input,wrong1,b.winner) ||
       !run_case("reject_second",input,a.winner,wrong2) ||
       !run_case("reject_first_eos_draft",input,eos_id,b.winner) ||
       !run_case("reject_second_eos_draft",input,a.winner,eos_id)) return 10;
    if(argc==10 && !strcmp(argv[9],"--boundary") && !run_context_boundary(input)) return 11;
    if(argc==10 && !strcmp(argv[9],"--controlled-boundary") && !controlled_boundary(input)) return 12;
    return 0;
}
