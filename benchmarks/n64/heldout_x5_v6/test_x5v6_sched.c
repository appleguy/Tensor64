/* Host-only tests for the X5 v6 chain, built once per (G, R) with -DX5V6_G=.. -DX5V6_R=.. (default 3 x 2): the v3/v4 ISR/poll regressions plus the SD-pending flag (`sd_hold`)
 * with `sd8_deferred` and `sd8_hold` policies, random ISR interleavings and ISR calls placed inside single `if`
 * conditions (the v3 false-deadlock was a read-after-ISR race), and an explicit invariant test that load 2Gt+2 is
 * never issued between step t-1 token_end and the completion of step t's SD job (generalized: load 2Gt+2), and
 * that every load is issued exactly once and no slot is overwritten before its occupant's last pass. */
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "x5v6_chain.h"

enum { GROUPS = X5V6_G, LAYERS = 2, LOOPS = X5V6_R, LOADS_STEP = GROUPS * LAYERS };
#define MAX_TRACK_LOADS (128 * LOADS_STEP)

typedef struct {
    bool track;                              /* slot-integrity bookkeeping (test_slot_integrity_exactly_once) */
    int occ_left[RING_SLOTS];                /* passes the slot's occupant still has to retire */
    unsigned issue_count[MAX_TRACK_LOADS];
    bool busy;
    unsigned starts, done, generation, issue_generation, sd_running, dma_during_sd, sd_with_dma;
    w7_chain *chain;
} fake_pi;

static bool dma_start(void *p, uint64_t k) {
    fake_pi *f = p; if (f->busy) return false;
    assert(k == f->starts);
    if (f->track) {
        unsigned sl = (unsigned)(k % RING_SLOTS);
        assert(k < MAX_TRACK_LOADS && f->occ_left[sl] == 0);   /* previous occupant retired its last pass */
        f->occ_left[sl] = LOOPS; f->issue_count[k]++;
    }
    if (f->chain->sd_hold || f->sd_running) f->dma_during_sd++;       /* must stay 0 */
    f->busy = true; f->issue_generation = f->generation; f->starts++; return true;
}
static bool dma_busy(void *p) { fake_pi *f = p; return f->busy || f->generation != f->issue_generation; }
static void dma_done(void *p, uint64_t k) { fake_pi *f = p; assert(!f->busy && k == f->done); f->done++; }
static unsigned rng_state = 0x98a6f31u;
static unsigned rnd(unsigned n) { rng_state ^= rng_state << 13; rng_state ^= rng_state >> 17; rng_state ^= rng_state << 5; return rng_state % n; }

static void progress(fake_pi *f, w7_chain *c, const w7_chain_hw *h) {
    if (f->busy && rnd(4) == 0) { f->busy = false; if (rnd(2) == 0) w7_chain_isr(c, h); }
    if (rnd(3) == 0) w7_chain_poll(c, h);
}

/* Deferred SD job: runs only with no chain DMA pending and the PI idle; holds issue meanwhile. */
static bool sd_service(fake_pi *f, w7_chain *c, const w7_chain_hw *h, bool force) {
    if (!c->sd_hold) return false;
    w7_chain_poll(c, h);
    if (c->pending) {
        if (!force) return false;
        unsigned g = 0;
        while (c->pending) { progress(f, c, h); assert(++g < 100000); }
    }
    assert(!f->busy && !c->pending);
    f->sd_running = 1;
    for (unsigned i = 0; i < 1 + rnd(3); ++i) progress(f, c, h);       /* ISR/poll fire during the SD reads */
    assert(!f->busy);                                                    /* nothing may have started a DMA */
    f->sd_running = 0; c->sd_hold = 0; w7_chain_poll(c, h);
    return true;
}

static void test_random_with_sd_hold(void) {
    enum { STEPS = 128 };
    w7_chain c; fake_pi f = {0}; f.chain = &c; w7_chain_hw h = {&f, dma_start, dma_busy, dma_done, NULL};
    uint32_t loads = STEPS * LOADS_STEP; w7_chain_init(&c, loads);
    int holder[RING_SLOTS] = {-1, -1, -1}; unsigned left[RING_SLOTS] = {0};
    unsigned jobs = 0, forced = 0;
    w7_chain_poll(&c, &h);
    unsigned next_policy = rnd(3);   /* 0: no SD, 1: deferred, 2: hold */
    for (unsigned step = 0; step < STEPS; step++) {
        unsigned policy = next_policy;
        next_policy = (step + 1 < STEPS) ? rnd(3) : 0;

        if (policy == 1) {
            c.sd_hold = 1;                                     /* deferred: token start arms the job */
        } else if (policy == 2) {
            if (step == 0) c.sd_hold = 1;                      /* hold: step 0 arms at token start */
            else assert(c.sd_hold == 1);                       /* hold: step > 0 already armed at step-1 token_end */
            if (!c.pending) {
                /* tokstart_idle: run immediately */
                f.sd_running = 1;
                for (unsigned i = 0; i < 1 + rnd(3); ++i) progress(&f, &c, &h);
                assert(!f.busy);
                f.sd_running = 0; c.sd_hold = 0; w7_chain_poll(&c, &h);
                jobs++;
            }
        }

        unsigned pass = 0;
        for (unsigned g = 0; g < GROUPS; g++) for (unsigned loop = 0; loop < LOOPS; loop++) for (unsigned l = 0; l < LAYERS; l++, pass++) {
            progress(&f, &c, &h);
            if (pass == 1 && c.sd_hold) { assert(sd_service(&f, &c, &h, true)); jobs++; forced++; }   /* deadline */
            ring_pass_start(&c.ring, step, g, loop, l); w7_chain_poll(&c, &h);
            uint64_t k = ring_load_id(step, g, l); unsigned guard = 0;
            while (c.finalized <= k) {
                progress(&f, &c, &h);
                if (c.sd_hold && sd_service(&f, &c, &h, false)) jobs++;
                /* ISR runs inside the condition, between the pending read and the stall verdict */
                if (!c.pending && c.finalized <= k && (rnd(2) ? (f.busy = false, w7_chain_isr(&c, &h), false) : false)) {}
                if (w7_chain_stalled(&c, (uint32_t)k)) assert(0);        /* sd_hold must never read as a stall */
                assert(++guard < 100000);
            }
            unsigned sl = ring_slot(k);
            if (loop == 0) { holder[sl] = (int)k; left[sl] = LOOPS; }
            assert(holder[sl] == (int)k && left[sl]); left[sl]--;
            for (unsigned t = 0; t < rnd(6); t++) progress(&f, &c, &h);
        }
        if (c.sd_hold) { assert(sd_service(&f, &c, &h, true)); jobs++; forced++; }
        if (next_policy == 2) {
            /* sd8_hold: arm hold in step t-1 token_end BEFORE ring_token_end retires the last pass */
            c.sd_hold = 1;
        }
        ring_token_end(&c.ring); w7_chain_poll(&c, &h);
    }
    unsigned guard = 0;
    while (c.finalized < loads || c.pending) { progress(&f, &c, &h); assert(++guard < 100000); }
    assert(c.next_load == loads && f.starts == loads && f.done == loads && c.max_in_flight == 1 && c.in_flight == 0);
    assert(f.dma_during_sd == 0 && jobs > 0 && c.isr_issued > 0);
    (void)forced;
}

/* Explicit test that load 2Gt+2 is never issued between step t-1 token_end hook and the end of step t's SD job. */
static void test_sd8_hold_prevents_load_2Gt_plus_2(void) {
    enum { STEPS = 8 };
    w7_chain c; fake_pi f = {0}; f.chain = &c; w7_chain_hw h = {&f, dma_start, dma_busy, dma_done, NULL};
    uint32_t loads = STEPS * LOADS_STEP; w7_chain_init(&c, loads);
    w7_chain_poll(&c, &h);
    for (unsigned step = 0; step < STEPS; step++) {
        if (step == 0) {
            c.sd_hold = 1;
        } else {
            /* Hold was armed at step - 1 token_end BEFORE the last pass was retired */
            assert(c.sd_hold == 1);
            /* Assert load 2G*step + 2 has NOT been issued (at most loads 0..2G*step+1 started) */
            assert(f.starts <= LOADS_STEP * step + 2);
            assert(c.next_load <= LOADS_STEP * step + 2);
        }

        /* Token start: SD job runs while hold is active */
        if (!c.pending) {
            f.sd_running = 1;
            /* Interleave polls/ISRs while SD job is running */
            for (unsigned i = 0; i < 5; ++i) progress(&f, &c, &h);
            assert(!f.busy);
            /* Invariant check: load 2G*step + 2 still not issued during SD job */
            assert(f.starts <= LOADS_STEP * step + 2);
            assert(c.next_load <= LOADS_STEP * step + 2);
            f.sd_running = 0;
            c.sd_hold = 0;
            w7_chain_poll(&c, &h);
            /* Once hold is released, load 2G*step + 2 can now issue */
            if (step > 0) {
#if X5V6_EXPERT_SLOTS == RING_SLOTS
                assert(f.starts >= LOADS_STEP * step + 3);
#else
                assert(f.starts >= LOADS_STEP * step + 2);   /* split ring: expert slot fence may defer load +2 */
#endif
            }
        }

        /* Execute all passes */
        for (unsigned g = 0; g < GROUPS; g++) for (unsigned loop = 0; loop < LOOPS; loop++) for (unsigned l = 0; l < LAYERS; l++) {
            if (c.sd_hold && !c.pending) {
                f.sd_running = 1;
                assert(f.starts <= LOADS_STEP * step + 2);
                assert(c.next_load <= LOADS_STEP * step + 2);
                f.sd_running = 0; c.sd_hold = 0;
                w7_chain_poll(&c, &h);
            }
            ring_pass_start(&c.ring, step, g, loop, l); w7_chain_poll(&c, &h);
            uint64_t k = ring_load_id(step, g, l);
            while (c.finalized <= k) {
                if (f.busy) { f.busy = false; w7_chain_isr(&c, &h); }
                w7_chain_poll(&c, &h);
                if (c.sd_hold && !c.pending) {
                    f.sd_running = 1;
                    assert(f.starts <= LOADS_STEP * step + 2);
                    assert(c.next_load <= LOADS_STEP * step + 2);
                    f.sd_running = 0; c.sd_hold = 0;
                    w7_chain_poll(&c, &h);
                }
            }
            if (f.busy) { f.busy = false; w7_chain_isr(&c, &h); }
            w7_chain_poll(&c, &h);
        }

        assert(!c.sd_hold);
        /* Step token_end: arm hold BEFORE ring_token_end retires the last pass */
        if (step + 1 < STEPS) {
            c.sd_hold = 1;
            ring_token_end(&c.ring);
            w7_chain_poll(&c, &h);
            /* Finish any in-flight DMA from prefetch */
            while (c.pending) {
                if (f.busy) { f.busy = false; w7_chain_isr(&c, &h); }
                w7_chain_poll(&c, &h);
            }
            /* Assert load 6*(step+1) + 2 has NOT been started */
            assert(f.starts <= LOADS_STEP * (step + 1) + 2);
            assert(c.next_load <= LOADS_STEP * (step + 1) + 2);
        } else {
            ring_token_end(&c.ring);
            w7_chain_poll(&c, &h);
        }
    }
    while (c.finalized < loads || c.pending) {
        if (f.busy) { f.busy = false; w7_chain_isr(&c, &h); }
        w7_chain_poll(&c, &h);
    }
    assert(f.starts == loads && f.done == loads && f.dma_during_sd == 0);
}

/* Every load is issued exactly once, in order, and no slot is overwritten before its occupant's last pass has been
 * retired (the pass that started most recently is still reading its slot until the next pass starts or token_end).
 * Random PI/ISR/poll interleavings, with and without an armed SD hold. */
static void test_slot_integrity_exactly_once(void) {
    enum { STEPS = 128 };
    static fake_pi f;
    memset(&f, 0, sizeof f);
    w7_chain c; f.chain = &c; f.track = true; w7_chain_hw h = {&f, dma_start, dma_busy, dma_done, NULL};
    uint32_t loads = STEPS * LOADS_STEP; assert(loads <= MAX_TRACK_LOADS); w7_chain_init(&c, loads);
    w7_chain_poll(&c, &h);
    bool have_prev = false; uint64_t prev_k = 0;
    for (unsigned step = 0; step < STEPS; step++) {
        bool hold = rnd(3) == 0;
        if (hold) c.sd_hold = 1;
        for (unsigned g = 0; g < GROUPS; g++) for (unsigned loop = 0; loop < LOOPS; loop++) for (unsigned l = 0; l < LAYERS; l++) {
            progress(&f, &c, &h);
            if (have_prev) f.occ_left[prev_k % RING_SLOTS]--;                     /* previous pass retired by this start */
            ring_pass_start(&c.ring, step, g, loop, l); w7_chain_poll(&c, &h);
            uint64_t k = ring_load_id(step, g, l); have_prev = true; prev_k = k;
            unsigned guard = 0;
            while (c.finalized <= k) {
                progress(&f, &c, &h);
                if (c.sd_hold) { c.sd_hold = 0; w7_chain_poll(&c, &h); }   /* SD job done: release */
                assert(++guard < 100000);
            }
            assert(f.occ_left[k % RING_SLOTS] > 0);                                /* the pass's data is still resident */
            for (unsigned t = 0; t < rnd(6); t++) progress(&f, &c, &h);
        }
        if (c.sd_hold) c.sd_hold = 0;
        f.occ_left[prev_k % RING_SLOTS]--; have_prev = false;                     /* token_end retires the last pass */
        ring_token_end(&c.ring); w7_chain_poll(&c, &h);
    }
    unsigned guard = 0;
    while (c.finalized < loads || c.pending) { progress(&f, &c, &h); assert(++guard < 100000); }
    assert(f.starts == loads && f.done == loads && c.max_in_flight == 1);
    for (unsigned k = 0; k < loads; ++k) assert(f.issue_count[k] == 1);
    for (unsigned k = loads; k < MAX_TRACK_LOADS; ++k) assert(f.issue_count[k] == 0);
    for (unsigned sl = 0; sl < RING_SLOTS; ++sl) assert(f.occ_left[sl] == 0);
}

static void test_hold_blocks_issue_and_is_not_a_stall(void) {
    w7_chain c; fake_pi f = {0}; f.chain = &c; w7_chain_hw h = {&f, dma_start, dma_busy, dma_done, NULL};
    w7_chain_init(&c, 4); c.sd_hold = 1;
    w7_chain_poll(&c, &h); assert(!c.pending && f.starts == 0);          /* poll does not issue under hold */
    assert(!w7_chain_isr(&c, &h));
    assert(!w7_chain_stalled(&c, 0));                                    /* hold is not a stall */
    c.sd_hold = 0; w7_chain_poll(&c, &h); assert(c.pending && f.starts == 1);
    c.sd_hold = 1; f.busy = false;                                       /* DMA completes while the hold is set */
    assert(!w7_chain_isr(&c, &h)); assert(c.finalized == 1 && !c.pending && f.starts == 1);   /* completes, issues nothing */
    c.sd_hold = 0; w7_chain_poll(&c, &h); assert(f.starts == 2);
    w7_chain s; w7_chain_init(&s, 1); s.stopped = 1; assert(w7_chain_stalled(&s, 0));           /* a real stall still fails */
}
static void test_last_load_completion_is_not_stall(void) {
    w7_chain c; fake_pi f = {0}; f.chain = &c; w7_chain_hw h = {&f, dma_start, dma_busy, dma_done, NULL};
    w7_chain_init(&c, 1); w7_chain_poll(&c, &h); assert(c.pending && c.next_load == 1 && !w7_chain_may_issue(&c));
    uint64_t k = 0; assert(c.finalized <= k);
    f.busy = false; assert(!w7_chain_isr(&c, &h));
    assert(c.finalized == 1 && !c.pending && !w7_chain_stalled(&c, (uint32_t)k));
}
static void test_pi_reset_is_not_completion(void) {
    w7_chain c; fake_pi f = {0}; f.chain = &c; w7_chain_hw h = {&f, dma_start, dma_busy, dma_done, NULL};
    w7_chain_init(&c, 1); w7_chain_poll(&c, &h); assert(c.pending);
    f.busy = false; f.generation++;
    assert(!w7_chain_isr(&c, &h)); assert(c.finalized == 0 && c.pending && c.in_flight == 1);
}

/* SOL10: consume the earliest PI-idle gap on a main-thread RSP completion.
 * The ISR may finalize while held, but must not issue. Then the SD burst
 * completes, and a poll resumes exactly the next load without violating slots. */
static void test_sched_early_gap_and_resume(void) {
    w7_chain c; fake_pi f = {0}; f.chain = &c;
    w7_chain_hw h = {&f, dma_start, dma_busy, dma_done, NULL};
    w7_chain_init(&c, LOADS_STEP * 2);
    w7_chain_poll(&c, &h);
    assert(c.pending && f.starts == 1);
    c.sd_hold = 1;
    assert(!w7_chain_sd_gap_ready(&c));
    f.busy = false;
    assert(!w7_chain_isr(&c, &h)); /* ISR completes, cannot start load 1 */
    assert(c.finalized == 1 && c.next_load == 1 && f.starts == 1);
    assert(w7_chain_sd_gap_ready(&c));
    f.sd_running = 1;
    for (unsigned n = 0; n < 10; ++n) {
        w7_chain_poll(&c, &h); w7_chain_isr(&c, &h);
        assert(!c.pending && f.starts == 1 && !f.busy);
    }
    f.sd_running = 0; c.sd_hold = 0;
    assert(!w7_chain_sd_gap_ready(&c));
    w7_chain_poll(&c, &h);
    assert(c.pending && c.pending_k == 1 && c.next_load == 2 && f.starts == 2);
    f.busy = false; w7_chain_isr(&c, &h);
#if X5V6_EXPERT_SLOTS < RING_SLOTS
    /* split ring: load 2 reuses expert slot 0 and waits for load 0 to retire */
    assert(!c.pending && c.next_load == 2 && f.starts == 2);
    c.ring.finished[0] = 0;
    w7_chain_poll(&c, &h);
    assert(c.pending && c.pending_k == 2 && f.starts == 3);
    assert(f.dma_during_sd == 0 && c.max_in_flight == 1);
    return;
#endif
    assert(c.pending && c.pending_k == 2 && f.starts == 3);
    f.busy = false; w7_chain_isr(&c, &h);
    assert(!c.pending && c.next_load == 3); /* slot 0 still owned by load 0 */
    for (unsigned loop = 0; loop < LOOPS; ++loop) {
        ring_pass_start(&c.ring, 0, 0, loop, 0);
        w7_chain_poll(&c, &h);
        assert(c.next_load == 3);
    }
    ring_pass_start(&c.ring, 0, 0, 0, 1); /* finally retire load 0 */
    w7_chain_poll(&c, &h);
    assert(c.pending && c.pending_k == 3 && c.next_load == 4);
    assert(f.dma_during_sd == 0 && c.max_in_flight == 1);
}

int main(void) {
    static_assert(RING_LOADS_PER_STEP == LOADS_STEP && RING_LOOPS_PER_GROUP == LOOPS, "ring macros follow G and R");
    for (unsigned i = 0; i < 40; ++i) test_random_with_sd_hold();
    for (unsigned i = 0; i < 40; ++i) test_slot_integrity_exactly_once();
    test_sd8_hold_prevents_load_2Gt_plus_2();
    test_sched_early_gap_and_resume();
    test_hold_blocks_issue_and_is_not_a_stall();
    test_last_load_completion_is_not_stall();
    test_pi_reset_is_not_completion();
    printf("x5v6 schedule tests: PASS (G=%d R=%d)\n", GROUPS, LOOPS); return 0;
}
