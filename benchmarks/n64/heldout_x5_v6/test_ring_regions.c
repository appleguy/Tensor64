/* Host test for the split shared/expert ownership fence and ISR/poll ordering. */
#define G3_RING_REGIONS 1
#include "x5v6_chain.h"
#include <assert.h>
#include <stdio.h>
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
    c.sd_hold=0; w7_chain_poll(&c,&h); assert(p.shared==1 && c.pending && p.busy);
    p.busy=false; w7_chain_isr(&c,&h);
    assert(c.pending && c.dma_phase==3 && !p.expert && c.finalized==3);
    for (int i=0;i<10;i++) { w7_chain_poll(&c,&h); assert(!p.expert && c.finalized==3); }
    ring_retire_prev(&c.ring); c.sd_hold=1; w7_chain_poll(&c,&h);
    assert(p.expert==1 && p.busy && c.pending && c.finalized==3);
    p.busy=false; w7_chain_isr(&c,&h);
    assert(p.done==1 && c.finalized==4 && !c.pending && c.max_in_flight==1);
    puts("ring regions: ok");
}
