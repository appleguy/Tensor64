#define _POSIX_C_SOURCE 200809L
#include "packed_trace.h"
#include <assert.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Scripted stamps for edge cases only. No reader or device activity. */
static const struct tpe_key k = {
    1, 17, 42, UINT32_MAX, 5, TPE_PHASE_gate, 1
};
static const struct tpe_identity id = { "linked_band_major", "unit", "synthetic",
    "no-grant", "unit", "none", "none", "none", "none", "scripted-count" };
static struct tpe_trace t;
enum { N = 2048 };
static struct tpe_row rows[N];
static unsigned calls;

static int output(void *ctx, const char *s, unsigned n)
{
    ++calls;
    return ctx && fwrite(s, 1, n, ctx) != n;
}

static int broken(void *ctx, const char *s, unsigned n)
{
    (void)ctx; (void)s; (void)n;
    ++calls;
    return -1;
}

static void scripted(unsigned capacity)
{
    uint64_t origin = UINT64_C(0x4fffffff0);
    assert(tpe_begin(&t, rows, capacity, 1, origin, 46875000));
#define STAMP(low, event, rail, reason, detail) \
    tpe_emit(&t, tpe_extend(&t, low), &k, TPE_##event, TPE_RAIL_##rail, \
             TPE_CAUSE_##reason, detail)
    STAMP(0xfffffff0, dependency, reader, none, 1);
    STAMP(0xfffffff2, idle_begin, reader, rdram_lease, 23);
    STAMP(0xfffffff2, wait_begin, cpu, sd_ready, 17);
    STAMP(0x00000001, wait_end, cpu, sd_ready, 17);
    STAMP(0x00000001, control_begin, cpu, poll, 0);
    STAMP(0x00000002, status_sample, sd, none, 0x80000001);
    STAMP(0x00000002, control_end, cpu, poll, 0);
    STAMP(0x00000004, idle_end, reader, rdram_lease, 23);
    STAMP(0x00000004, wait_begin, cpu, pi_idle, 17);
    STAMP(0x00000007, wait_end, cpu, pi_idle, 17);
    STAMP(0x00000007, dispatch, sp, none, 1);
    STAMP(0x00000008, busy_sample, sp, none, 3);
    STAMP(0x00000009, wait_begin, cpu, sp_completion, 1);
    STAMP(0x0000000a, wait_end, cpu, sp_completion, 1);
    STAMP(0x0000000a, completion_observed, sp, none, 1);
    STAMP(0x0000000b, join, sp, none, 1);
    STAMP(0x0000000c, issue, sp_dma, none, 64);
    STAMP(0x0000000e, ready_observed, sp_dma, none, 0);
    STAMP(0xfffffff0, idle_begin, reader, route_pending, 2);
    STAMP(0x00000005, idle_end, reader, route_pending, 2);
#undef STAMP
    assert(!tpe_export_tsv(&t, true, &id, output, NULL));
    tpe_finish(&t, TPE_CAUSE_none);
    assert(!tpe_export_tsv(&t, false, &id, output, NULL));
    assert(calls == 0);
}

static void check_edges(void)
{
    assert(!tpe_begin(&t, rows, 1, 1, 0, 0));
    assert(!tpe_begin(&t, NULL, 1, 1, 0, 1));
    assert(!tpe_emit(NULL, 0, &k, TPE_publish, TPE_RAIL_sp, TPE_CAUSE_none, 0));
    scripted(20);
    assert(tpe_complete(&t) && t.emitted == 20 && !t.lost);
    assert(!rows[0].count && rows[1].count == rows[2].count);
    assert(rows[3].count == 17 && rows[5].detail == UINT32_C(0x80000001));
    assert(rows[19].count == UINT64_C(0x100000015));
    assert(rows[9].key.lease_id == UINT32_MAX && rows[9].cause == TPE_CAUSE_pi_idle);
    assert(!tpe_emit(&t, t.last, &k, TPE_join, TPE_RAIL_pi, TPE_CAUSE_none, 0));
    assert(t.emitted == 20 && !t.lost);

    rows[3].detail = 99; /* canary after the retained prefix */
    scripted(3);
    assert(!tpe_complete(&t) && t.emitted == 3 && t.lost == 17);
    assert(rows[2].event == TPE_wait_begin && rows[3].detail == 99);
    struct tpe_identity invalid = id;
    invalid.plan_id = "bad\tfield";
    assert(!tpe_export_tsv(&t, true, &invalid, output, NULL) && !calls);
    assert(!tpe_export_tsv(&t, true, &id, broken, NULL) && calls == 1);
    assert(tpe_begin(&t, NULL, 0, 1, 0, 1));
    assert(!tpe_emit(&t, 0, &k, TPE_failure, TPE_RAIL_reader, TPE_CAUSE_no_grant, 0));
    tpe_finish(&t, TPE_CAUSE_no_grant);
    assert(t.terminal == TPE_CAUSE_no_grant && !t.emitted && t.lost == 1);
    assert(tpe_export_tsv(&t, true, &id, output, NULL));

    assert(tpe_begin(&t, rows, N, 1, 90, 1));
    assert(tpe_emit(&t, 91, &k, TPE_acquire, TPE_RAIL_cart, TPE_CAUSE_none, 0));
    assert(!tpe_emit(&t, 90, &k, TPE_publish, TPE_RAIL_cart, TPE_CAUSE_none, 0));
    assert(!tpe_emit(&t, 92, &k, TPE_release, TPE_RAIL_cart, TPE_CAUSE_none, 0));
    tpe_finish(&t, TPE_CAUSE_timeout);
    assert(t.clock_error && t.emitted == 1 && t.lost == 2 && !tpe_complete(&t));
    assert(tpe_begin(&t, rows, N, 1, 0, 1));
    tpe_finish(&t, TPE_CAUSE_cancelled);
    assert(!tpe_complete(&t) && t.lost == 0);
}

static uint64_t ns(void)
{
    struct timespec x;
    assert(clock_gettime(CLOCK_MONOTONIC, &x) == 0);
    return (uint64_t)x.tv_sec * UINT64_C(1000000000) + x.tv_nsec;
}

static int compare(const void *a, const void *b)
{
    int64_t x = *(const int64_t *)a, y = *(const int64_t *)b;
    return (x > y) - (x < y);
}

static void overhead(void)
{
    /* Paired host diagnostic. Same clock reads and checksum in both loops.
     * Consume every retained record after timing. No timing threshold. */
    enum { PAIRS = 9 };
    int64_t delta[PAIRS];
    uint64_t checksum = 0;
    for (int i = -1; i < PAIRS; ++i) {
        int64_t elapsed[2];
        for (int pass = 0; pass < 2; ++pass) {
            int enabled = pass ^ (i & 1);
            const uint64_t origin = ns();
            assert(tpe_begin(&t, rows, N, 1, origin, 1000000000));
            uint64_t start = ns();
            for (unsigned j = 0; j < N; ++j) {
                uint64_t now = ns();
                checksum ^= now;
                if (enabled)
                    tpe_emit(&t, now, &k, TPE_status_sample, TPE_RAIL_reader,
                             TPE_CAUSE_none, j);
            }
            elapsed[enabled] = (int64_t)(ns() - start);
            tpe_finish(&t, TPE_CAUSE_none);
            if (enabled) {
                assert(t.emitted == N);
                for (unsigned j = 0; j < N; ++j)
                    checksum ^= rows[j].count + rows[j].detail + rows[j].key.op_id;
            }
        }
        if (i >= 0) delta[i] = elapsed[1] - elapsed[0];
    }
    qsort(delta, PAIRS, sizeof delta[0], compare);
    printf("host paired median incremental %.2f ns/row (range %.2f..%.2f); "
           "%u x %u stamps, row=%zu state=%zu bytes, checksum=%" PRIu64 "\n",
           (double)delta[PAIRS/2]/N, (double)delta[0]/N, (double)delta[PAIRS-1]/N,
           (unsigned)PAIRS, (unsigned)N, sizeof *rows, sizeof t, checksum);
}

int main(int argc, char **argv)
{
    if (argc == 2) {
        scripted(!strcmp(argv[1], "prefix") ? 3 : 20);
        return !tpe_export_tsv(&t, true, &id, output, stdout);
    }
    check_edges();
    puts("wrap, ties, prefix, loss, terminal, exporter errors and handback OK");
    overhead();
    return 0;
}
/* packed-emitter · Codex GPT-6 · 01a2bfff-2bdd-7d91-a448-e3a175253fd0 · trial-r79 */
