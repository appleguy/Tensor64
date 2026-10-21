/* MoE logical load = two PI DMAs, with no slot-finalization gap. Host-only. */
#include "x5v6_chain.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    int busy, shared, expert, finished, defer_second, completion_seen;
    uint8_t phases[8];
} fake;
static bool start(void *ctx, uint64_t k) {
    fake *f=ctx; assert(!f->busy && k<3); f->busy=1; f->shared++; f->phases[k]=1; return true;
}
static bool busy(void *ctx) { return ((fake *)ctx)->busy != 0; }
static bool second(void *ctx, uint64_t k) {
    fake *f=ctx; assert(!f->busy && k<3 && f->phases[k]==1);
    if (f->defer_second) { f->defer_second=0; return false; }
    f->busy=1; f->expert++; f->phases[k]=2; return true;
}
static void done(void *ctx, uint64_t k) {
    fake *f=ctx; assert(!f->busy && k<3 && f->phases[k]==2);
    f->phases[k]=3; f->finished++;
}
int main(void) {
    w7_chain c; fake f={0}; f.defer_second=1;
    w7_chain_hw hw={&f,start,busy,done,second};
    w7_chain_init(&c,3);
    w7_chain_poll(&c,&hw);
    assert(c.pending && c.finalized==0 && f.shared==1 && f.expert==0);
    f.busy=0;
    w7_chain_isr(&c,&hw);
    assert(c.pending && c.dma_phase==2 && c.finalized==0);
    w7_chain_poll(&c,&hw);
    assert(c.pending && c.dma_phase==1 && c.finalized==0 && f.expert==1);
    f.busy=0;
    w7_chain_isr(&c,&hw);
    assert(c.finalized==1 && f.finished==1 && f.shared==2 && c.max_in_flight==1);
    for (int i=0; i<4; ++i) {
        assert(c.pending && f.busy);
        f.busy=0;
        w7_chain_isr(&c,&hw);
    }
    assert(!c.pending && !c.in_flight && c.finalized==3 && c.next_load==3);
    assert(f.shared==3 && f.expert==3 && f.finished==3 && c.max_in_flight==1);
    for (int i=0; i<3; ++i) assert(f.phases[i]==3);
    puts("x5v6 MoE two-phase PI chain: PASS");
    return 0;
}
