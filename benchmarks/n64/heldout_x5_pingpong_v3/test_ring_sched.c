/* Host test: drives ring_sched exactly like main.c's poll/fence loop under random DMA latencies and checks that a
 * slot is never reused before its previous layer finished its last pass, loads stay in order, one DMA in flight,
 * and every layer's load is complete when its first pass starts. */
#include <stdio.h>
#include <stdlib.h>
#include "x5_ring_sched.h"

enum { STEPS = 6, GROUPS = 3, LAYERS = 2, LOOPS = 2 };
static ring_sched rs;
static uint64_t next_load, total_loads, finalized, pending_k;
static bool pending;
static unsigned countdown, in_flight, max_in_flight;
static int64_t slot_holder[RING_SLOTS];       /* load currently occupying slot (issued), -1 none */
static int64_t slot_passes_left[RING_SLOTS];  /* ground truth, independent of ring_sched */
static unsigned rngs = 12345;
static unsigned rnd(unsigned n) { rngs = rngs * 1664525u + 1013904223u; return (rngs >> 8) % n; }
static void die(const char *m, unsigned long long k) { fprintf(stderr, "FAIL: %s (load %llu)\n", m, k); exit(1); }

static void issue(uint64_t k) {
    unsigned s = ring_slot(k);
    if (slot_holder[s] >= 0 && slot_passes_left[s] != 0) die("slot reused before last pass", k);
    if (pending) die("second DMA in flight", k);
    if (k != next_load) die("out of order", k);
    slot_holder[s] = (int64_t)k; slot_passes_left[s] = LOOPS; pending = true; pending_k = k; next_load++;
    countdown = rnd(40); if (++in_flight > max_in_flight) max_in_flight = in_flight;
}
static void fence(void) { pending = false; in_flight--; finalized++; }
static void poll(void) {
    if (pending && countdown == 0) fence();
    if (ring_may_issue(&rs, next_load, total_loads, pending)) issue(next_load);
}
static void tick_time(unsigned n) { countdown = countdown > n ? countdown - n : 0; }

int main(void) {
    total_loads = (uint64_t)STEPS * RING_LOADS_PER_STEP; ring_init(&rs);
    for (unsigned i = 0; i < RING_SLOTS; ++i) slot_holder[i] = -1;
    for (unsigned step = 0; step < STEPS; ++step) {
        for (unsigned g = 0; g < GROUPS; ++g) for (unsigned r = 0; r < LOOPS; ++r) for (unsigned l = 0; l < LAYERS; ++l) {
            uint64_t k = ring_load_id(step, g, l);
            ring_pass_start(&rs, step, g, r, l);
            poll();
            if (r == 0) {
                while (k >= finalized) {
                    if (!pending) { poll(); if (!pending) die("deadlock: load neither pending nor issuable", k); }
                    countdown = 0; fence(); poll();
                }
            }
            if (k >= finalized) die("layer pass started before its load completed", k);
            unsigned s = ring_slot(k);
            if (slot_holder[s] != (int64_t)k) die("slot overwritten while layer still has passes", k);
            tick_time(rnd(30));   /* the layer-pass runs; DMA proceeds */
            slot_passes_left[s]--;
        }
        ring_token_end(&rs); poll();
        tick_time(rnd(30));
    }
    if (pending) { countdown = 0; fence(); }
    if (finalized != total_loads || next_load != total_loads) die("load count mismatch", finalized);
    if (max_in_flight != 1) die("max in flight != 1", max_in_flight);
    printf("ring_sched ok loads=%llu max_in_flight=%u\n", (unsigned long long)total_loads, max_in_flight);
    return 0;
}
