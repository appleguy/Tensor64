/* Host-only fail-closed SD stage gating, no libdragon or console. */
#include <assert.h>
#include <stdio.h>
#include "x5v6_sd_stage_gate.h"

typedef struct {
    bool scheduled, pending, held, dma_pending, failed, started;
    unsigned service_calls, issued;
} harness;

static void stage(harness *h, bool begin, bool inject_failure) {
    if (!x5v6_stage_can_service(begin, h->scheduled, h->pending,
                                h->held, h->dma_pending, h->failed)) return;
    h->service_calls++;
    assert(h->held && !h->dma_pending);
    if (inject_failure) { h->failed = true; return; }
    h->pending = false;
    h->held = false;
    h->issued++;
}
static bool prepare(harness *h) { return !h->failed; }
static bool token_end(harness *h) { return !h->failed; }

int main(void) {
    harness h = {.scheduled=true,.pending=true,.held=true,.dma_pending=true};
    stage(&h,true,false); assert(h.service_calls==0 && h.issued==0);
    h.dma_pending=false;
    stage(&h,false,false); assert(h.service_calls==0);
    stage(&h,true,false); assert(h.service_calls==1 && h.issued==1);
    stage(&h,true,false); assert(h.service_calls==1);
    h=(harness){.scheduled=true,.pending=true,.held=true};
    stage(&h,true,true);
    assert(h.failed && h.service_calls==1 && h.issued==0);
    stage(&h,true,false); assert(h.service_calls==1);
    assert(!prepare(&h) && !token_end(&h));
    h=(harness){.scheduled=false,.pending=true,.held=true};
    stage(&h,true,false); assert(h.service_calls==0);
    h.scheduled=true; h.held=false;
    stage(&h,true,false); assert(h.service_calls==0);
    puts("x5v6 stage gate: PASS");
    return 0;
}
