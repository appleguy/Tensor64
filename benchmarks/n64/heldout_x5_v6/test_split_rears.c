#define G3_RING_REGIONS 1
#define G3_SPLIT_REARS 1
#include "x5v6_chain.h"
#include <assert.h>
#include <stdio.h>

typedef struct { bool busy; unsigned first, second, done; } pi;
static bool start(void *p, uint64_t k) { pi *x=p; assert(k==2 && !x->busy); x->busy=true; ++x->first; return true; }
static bool busy(void *p) { return ((pi *)p)->busy; }
static bool second(void *p, uint64_t k) { pi *x=p; assert(k==2 && !x->busy); x->busy=true; ++x->second; return true; }
static void done(void *p, uint64_t k) { pi *x=p; assert(k==2 && !x->busy); ++x->done; }
int main(void) {
    w7_chain c; pi p={0}; w7_chain_hw h={&p,start,busy,done,second};
    w7_chain_init(&c,3); c.next_load=c.finalized=2;
    ring_pass_start(&c.ring,0,0,1,0);
    ring_retire_shared(&c.ring); /* prefix retirement must not free rear 0 */
    assert(!ring_rear_free(&c.ring,2));
    w7_chain_poll(&c,&h); assert(p.first==1 && p.busy);
    p.busy=false; w7_chain_isr(&c,&h);
    assert(c.pending && c.dma_phase==3 && !p.second && c.finalized==2);
    ring_retire_prev(&c.ring);
    assert(ring_rear_free(&c.ring,2) && !ring_rear_free(&c.ring,3));
    w7_chain_poll(&c,&h); assert(p.second==1 && p.busy && c.pending);
    p.busy=false; w7_chain_isr(&c,&h);
    assert(p.done==1 && c.finalized==3 && !c.pending);
    assert(!ring_rear_free(&c.ring,4)); /* generation 2 has not retired */
    puts("split rear ownership: ok");
}
