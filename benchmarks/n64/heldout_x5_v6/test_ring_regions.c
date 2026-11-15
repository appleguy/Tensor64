/* Host test for the split shared/expert ownership fence and ISR/poll ordering. */
#define G3_RING_REGIONS 1
#define W7_CHAIN_TRACE_EDGES 1
#include <stdint.h>
static void chain_observed(unsigned event, uint32_t id, unsigned detail);
static void ring_observed(unsigned event, uint32_t id);
#define W7_CHAIN_OBSERVE(event, id, detail) chain_observed((event), (id), (detail))
#define W7_RING_OBSERVE(event, id) ring_observed((event), (id))
#include "x5v6_chain.h"
#include <assert.h>
#include <stdio.h>
static unsigned phase_enter, phase_exit, shared_retired, retired, blocked_expert;
static void chain_observed(unsigned event, uint32_t id, unsigned detail) {
    if (event == W7_EDGE_PHASE3_ENTER) { assert(id == 3); ++phase_enter; }
    if (event == W7_EDGE_PHASE3_EXIT) { assert(id == 3); ++phase_exit; }
    if (event == W7_EDGE_NO_ISSUE && detail == W7_NO_EXPERT_SLOT) ++blocked_expert;
}
static void ring_observed(unsigned event, uint32_t id) {
    assert(id == 0);
    if (event == W7_RING_SHARED_RETIRED) ++shared_retired;
    if (event == W7_RING_RETIRED) ++retired;
}
typedef struct { bool busy; unsigned shared, expert, done; } pi;
static bool start(void *p, uint64_t k) { pi *x=p; assert(k==3 && !x->busy); x->busy=true; x->shared++; return true; }
static bool busy(void *p) { return ((pi *)p)->busy; }
static bool second(void *p, uint64_t k) { pi *x=p; assert(k==3 && !x->busy); x->busy=true; x->expert++; return true; }
static void done(void *p, uint64_t k) { pi *x=p; assert(k==3 && !x->busy); x->done++; }
int main(void) {
    w7_chain c; pi p={0}; w7_chain_hw h={&p,start,busy,done,second};
    w7_chain_init(&c,4); c.next_load=c.finalized=3;
    ring_pass_start(&c.ring,0,0,0,0); ring_retire_shared(&c.ring);
    w7_chain_poll(&c,&h); assert(!p.shared); /* first visit remains live */
    ring_pass_start(&c.ring,0,0,1,0); ring_retire_shared(&c.ring);
    c.sd_hold=1; w7_chain_poll(&c,&h); assert(!p.shared); /* hold gates new issue */
#if X5V6_EXPERT_SLOTS < 3
    /* split ring: load 3 needs load 3-ES retired before any issue */
    c.sd_hold=0; w7_chain_poll(&c,&h); assert(!p.shared && !c.pending);
    for (unsigned l=3-X5V6_EXPERT_SLOTS; l<3; ++l) c.ring.finished[l%3]=(int64_t)l;
#else
    c.sd_hold=0;
#endif
    w7_chain_poll(&c,&h); assert(p.shared==1 && c.pending && p.busy);
    p.busy=false; w7_chain_isr(&c,&h);
#if X5V6_EXPERT_SLOTS < 3
    /* expert slot already free: the expert DMA follows the shared one without a phase-3 block */
    if (!p.expert) { c.sd_hold=1; w7_chain_poll(&c,&h); }
    assert(p.expert==1 && p.busy && c.pending && c.finalized==3 && blocked_expert==0);
#else
    assert(c.pending && c.dma_phase==3 && !p.expert && c.finalized==3);
    for (int i=0;i<10;i++) { w7_chain_poll(&c,&h); assert(!p.expert && c.finalized==3); }
    assert(phase_enter==1 && phase_exit==0 && shared_retired==1 && retired==0 && blocked_expert==10);
    ring_retire_prev(&c.ring); c.sd_hold=1; w7_chain_poll(&c,&h);
    assert(phase_enter==1 && phase_exit==1 && shared_retired==1 && retired==1);
    assert(p.expert==1 && p.busy && c.pending && c.finalized==3);
#endif
    p.busy=false; w7_chain_isr(&c,&h);
    assert(p.done==1 && c.finalized==4 && !c.pending && c.max_in_flight==1);
    puts("ring regions: ok");
}
