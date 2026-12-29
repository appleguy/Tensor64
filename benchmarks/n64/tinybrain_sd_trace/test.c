#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static uint64_t now;
static uint64_t tick(void) { return ++now; }

#include "trace.inc"


static void populate(unsigned arm)
{
    trace_arm = arm;
    tracing = true;
    trace_arms[arm].lo = tick();
    for (unsigned i = 0; i < 3; ++i) {
        unsigned page = i % 2;
        struct trace_request *r = trace_request((void *)(uintptr_t)(0x80402000 + 0x20000 * page),
                                               17 + 128 * i, 128,
                                               0x12000200 + 0x20000 * page, i ? i - 1 : 0);
        assert(r == &trace_ring[arm][i]);
        for (unsigned e = SD_LO; e <= PI_JOIN; ++e)
            trace_stamp(r, (enum event)e);
        r->pi_result = 1;
        trace_pending_pi = trace_live_pi = r;
        trace_bind((int)page, r);
        tb_trace_consume(page, 0);
        tb_trace_consume(page, 1);
        tb_trace_consume(page, 2);
        assert(r->time[USE_HI] < r->time[LAST_USE]);
    }
    trace_arms[arm].hi = tick();
    if (arm) {
        struct trace_request *r = trace_ring[arm];
        r[2].edge = 2;
        trace_ring[0][2].edge = 2;
        for (unsigned i = 1; i < 3; ++i) {
            r[i].time[SD_LO] = r[i - 1].time[PI_JOIN] - 1;
            r[i].time[SD_HI] = r[i - 1].time[PI_JOIN];
        }
    }
    tracing = false;
}

int main(void)
{
    assert(!trace_request(NULL, 0, 0, 0, 0));
    populate(0);
    populate(1);
    trace_match = true;
    assert(trace_validate());
    assert(trace_arms[1].local == 1 && trace_arms[1].expert == 1);
    assert(!strcmp(event_name[PI_IDLE], "pi_idle"));
    const uint64_t old = trace_live_pi->time[PI_IDLE];
    trace_stamp(trace_live_pi, PI_IDLE);
    assert(trace_pending_pi->time[PI_IDLE] == old);

    trace_ring[1][2].status = 0x40000000;
    assert(!trace_validate());
    trace_ring[1][2].status = 0;
    trace_ring[1][2].dram ^= 16;
    assert(!trace_validate());
    trace_ring[1][2].dram ^= 16;
    trace_ring[1][2].mask &= ~(1u << PI_IDLE);
    assert(!trace_validate());
    trace_ring[1][2].mask |= 1u << PI_IDLE;
    trace_ring[1][2].time[PI_IDLE] = trace_ring[1][2].time[PI_JOIN] + 1;
    assert(!trace_validate());

    trace_arm = 1;
    tracing = true;
    trace_arms[1].count = TRACE_CAP;
    assert(!trace_request(NULL, 0, 0, 0, 0));
    assert(trace_arms[1].lost == 1);
    assert(!trace_validate());
    puts("TBTR_HOST request parity, raw ordering, error and overflow checked");
}
