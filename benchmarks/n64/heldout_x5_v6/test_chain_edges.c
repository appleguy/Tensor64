#include <stdint.h>
#include <assert.h>
#include <stdio.h>
static void observed(unsigned event, uint32_t id, unsigned detail);
#define W7_CHAIN_OBSERVE(event, id, detail) observed((event), (id), (detail))
#include "x5v6_chain.h"
static struct { unsigned event, id, detail; } logbuf[32];
static unsigned n;
static void observed(unsigned e, uint32_t id, unsigned d) {
    assert(n < 32); logbuf[n].event=e; logbuf[n].id=id; logbuf[n++].detail=d;
}
typedef struct { bool busy, defer; } fake;
static bool start(void *p, uint64_t k) { (void)k; ((fake *)p)->busy=true; return true; }
static bool busy(void *p) { return ((fake *)p)->busy; }
static bool second(void *p, uint64_t k) {
    (void)k; fake *f=p; if (f->defer) { f->defer=false; return false; }
    f->busy=true; return true;
}
static void done(void *p, uint64_t k) { (void)p; (void)k; }
int main(void) {
    fake f={false,true}; w7_chain c; w7_chain_hw h={&f,start,busy,done,second};
    w7_chain_init(&c,1); w7_chain_poll(&c,&h);
    assert(n==1 && logbuf[0].event==W7_EDGE_SHARED_ISSUE);
    f.busy=false; w7_chain_isr(&c,&h);
    assert(n==2 && logbuf[1].event==W7_EDGE_SHARED_COMPLETE && c.dma_phase==2);
    w7_chain_poll(&c,&h);
    assert(n==4 && logbuf[2].event==W7_EDGE_EXPERT_ISSUE &&
           logbuf[3].event==W7_EDGE_NO_ISSUE && logbuf[3].detail==W7_NO_PENDING);
    f.busy=false; w7_chain_isr(&c,&h);
    assert(n==6 && logbuf[4].event==W7_EDGE_EXPERT_COMPLETE &&
           logbuf[5].event==W7_EDGE_NO_ISSUE && logbuf[5].detail==W7_NO_ALL_ISSUED);
    puts("chain edges: PASS");
}
