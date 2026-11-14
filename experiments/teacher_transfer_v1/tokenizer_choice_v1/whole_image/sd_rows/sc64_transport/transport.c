#include "transport.h"
#include <stdint.h>

static int admitted(const model_admission *a, uint32_t lba, uintptr_t stage, size_t n) {
    return a && a->ownership_exclusive && a->card_block_addressed &&
        a->allocated_first <= a->allocated_last &&
        a->protected_first <= a->protected_last &&
        (a->allocated_last < a->protected_first || a->protected_last < a->allocated_first) &&
        lba >= a->allocated_first && lba <= a->allocated_last &&
        a->cart_first <= T64_SC_BRAM && a->cart_last >= T64_SC_BRAM &&
        a->cart_last - T64_SC_BRAM >= 511u &&
        stage && !(stage & 15u) && n >= 512u && stage <= UINTPTR_MAX - 511u;
}
static model_poll wait_for(model_transport *t, unsigned budget, const model_ops *o) {
    model_poll p = P_BUSY;
    while (budget-- && p == P_BUSY) p = o->poll(o->ctx, t->state);
    return p;
}
/* No assumption that error or timeout means stop. The abstract abort must be
 * followed by a separate positive ALL-writers quiescence observation. */
static int fail(model_transport *t, unsigned budget, const model_ops *o) {
    o->event(o->ctx, E_ABORT, 0, 0);
    if (wait_for(t, budget, o) == P_QUIESCENT) { t->state=M_IDLE; t->owned=0; }
    else t->state=M_RETAINED;
    return 0;
}
int model_begin(model_transport *t, const model_admission *a, uint32_t lba,
                uintptr_t stage, size_t n, unsigned budget, const model_ops *o) {
    model_poll p;
    if (!t || !o || !o->event || !o->poll || !budget || t->state!=M_IDLE || t->owned ||
        !admitted(a,lba,stage,n)) return 0;
    t->owned=1;
    t->state=M_SET_WAIT; o->event(o->ctx,E_SET,lba,T64_SC_SECTOR);
    p=wait_for(t,budget,o); if (p!=P_OK) return fail(t,budget,o);
    t->state=M_READ_WAIT; o->event(o->ctx,E_READ,T64_SC_BRAM,T64_SC_READ);
    p=wait_for(t,budget,o); if (p!=P_QUIESCENT) return fail(t,budget,o);
    o->event(o->ctx,E_CACHE_PRE,0,512);
    t->state=M_PI_WAIT; o->event(o->ctx,E_PI,T64_SC_BRAM,512);
    p=wait_for(t,budget,o); if (p!=P_QUIESCENT) return fail(t,budget,o);
    o->event(o->ctx,E_CACHE_POST,0,512);
    t->state=M_IDLE; t->owned=0; return 1;
}
int model_recover(model_transport *t, int proof) {
    if (!t || t->state!=M_RETAINED || !t->owned || proof!=1) return 0;
    t->state=M_IDLE; t->owned=0; return 1;
}
t64_row_status sc64_fetch_refused(void *ctx, uint32_t lba, uint8_t *dst, size_t n,
                                   uint32_t ms, size_t *bytes) {
    (void)ctx; (void)lba; (void)dst; (void)n; (void)ms;
    if (bytes) *bytes=0;
    return T64_ROW_BACKEND;
}
