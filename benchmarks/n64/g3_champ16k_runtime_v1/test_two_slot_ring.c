/* Compile against the staged 2-slot header, not the upstream 3-slot header. */
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include "x5v6_ring_sched.h"

int main(void) {
    _Static_assert(RING_SLOTS == 2, "this test requires the staged 2-slot ring");
    enum { STEPS = 256, GROUPS = X5V6_G, LOADS = STEPS * GROUPS * 2 };
    int64_t owner[2] = {-1, -1};
    ring_sched ring;
    ring_init(&ring);
    uint64_t next=0;
#define PREFETCH() do { \
    while (ring_may_issue(&ring,next,LOADS,false)) { \
        unsigned slot=ring_slot(next); \
        assert(owner[slot] < 0 || ring.finished[slot] >= owner[slot]); \
        owner[slot]=(int64_t)next++; \
    } \
} while (0)
    PREFETCH();
    for (unsigned t=0;t<STEPS;t++) {
        for (unsigned g=0;g<GROUPS;g++) {
            for (unsigned loop=0;loop<X5V6_R;loop++) {
                for (unsigned layer=0;layer<2;layer++) {
                    uint64_t k=ring_load_id(t,g,layer);
                    assert(owner[ring_slot(k)] == (int64_t)k);
                    ring_pass_start(&ring,t,g,loop,layer);
                    PREFETCH();
                }
            }
        }
        ring_token_end(&ring);
        PREFETCH();
    }
    assert(next == LOADS);
    puts("two-slot ring: 256 tokens, no overwrite or scheduling deadlock: PASS");
}
