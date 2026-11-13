#include "producer.h"
#include <assert.h>
#include <stdio.h>
static l9_probe p, burst;
static int sink(void *ctx, int irq, const l9_record *r) {
    unsigned *n = ctx; assert(r->seq == 0); assert(irq == (int)*n); ++*n; return 1;
}
int main(void) {
    unsigned n = 0;
    assert(l9_emit(&p, 0, 1, L9_STAMP, 16, l9_key(9,L9_Q,L9_DONE), UINT64_C(0x100000004),5,6,7));
    assert(p.main.records[0].tick == 4 && p.main.records[0].reserved == 1);
    assert(!l9_emit(&p, 0, 0, L9_STAMP, 16, l9_key(9,L9_Q,L9_DONE), 4,5,6,7));
    assert(!l9_valid_key(l9_key(10,L9_SHARED,L9_DONE),0,0));
    assert(!l9_valid_key(1u << 12,0,0));
    assert(l9_emit(&p, 1, 1, L9_NULL, 115, l9_key(0,0,L9_IRQ), 4,5,6,7));
    assert(l9_export_quiescent(&p,sink,&n) && n == 2);
    p.irq.lost = 1; assert(!l9_export_quiescent(&p,sink,&n));
    assert(l9_valid_key(l9_key(9,L9_Q,L9_DONE),1,1));
    assert(!l9_valid_key(l9_key(9,L9_Q,L9_DONE),1,0));
    /* Three physical IRQs, each bracketed, and phase callbacks per load;
     * this does not bound retries/refusals or prove a physical trace fits. */
    for (unsigned slot = 0; slot < 8; ++slot) {
        unsigned token = slot < 4 ? 16 + slot : 112 + slot - 4;
        for (unsigned load = 0; load < 10; ++load) {
            for (unsigned phase = L9_Q; phase <= L9_EXPERT; ++phase) {
                assert(l9_emit(&burst, 1, 1, L9_STAMP, token, l9_key(0,0,L9_IRQ), 4,5,6,7));
                assert(l9_emit(&burst, 1, 1, L9_STAMP, token, l9_key(load,phase,L9_DONE), 4,5,6,7));
                assert(l9_emit(&burst, 1, 1, L9_STAMP, token, l9_key(0,0,L9_IRQ_EXIT), 4,5,6,7));
            }
            for (unsigned i = 0; i < 6; ++i)
                assert(l9_emit(&burst, 1, 1, L9_STAMP, token, l9_key(load,L9_EXPERT,L9_ISSUE), 4,5,6,7));
        }
    }
    assert(burst.irq.used == 1200 && burst.irq.lost == 0);
    puts("producer tests passed");
}
