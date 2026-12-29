#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

static uint64_t now;
static uint64_t tick(void) { return ++now; }

#include "record.inc"

int main(void)
{
    assert(!trace_request(NULL, 0, 0, 0, 0));
    tracing = true;
    trace_input = 31928;
    trace_lo = tick();
    struct trace_request *sdk = trace_request(NULL, 1, 1, 0, 0);
    trace_stamp(sdk, SDK_LO);
    trace_stamp(sdk, SDK_HI);
    struct trace_request *r = trace_request((void *)(uintptr_t)0x80240000, 50, 100, 0x12000200, 2);
    for (int e = SD_LO; e <= PI_JOIN; ++e) trace_stamp(r, (enum trace_event)e);
    trace_pending_pi = trace_live_pi = r;
    r->pi_result = 1;
    trace_bind(0, r);
    for (unsigned e = 0; e < 3; ++e) tb_trace_consume(0, e);
    const uint64_t first_pi_idle = r->time[PI_IDLE];
    trace_stamp(trace_live_pi, PI_IDLE);
    assert(first_pi_idle == trace_pending_pi->time[PI_IDLE]);
    for (unsigned i = 0; i < 26; ++i) {
        tb_token_phase(i % 4, i / 4, false);
        tb_token_phase(i % 4, i / 4, true);
    }
    trace_hi = tick();
    trace_output = 21661;
    trace_polls_sd = 7;
    trace_polls_pi = 19;
    trace_progress = 42;
    trace_tail = 11;
    assert(trace_complete());
    assert(trace_input != trace_output && trace_progress > trace_tail && trace_polls_pi > trace_polls_sd);

    r->status = 0x40000000;
    assert(!trace_complete());
    r->status = 0;
    sdk->pi_result = -1;
    assert(!trace_complete());
    sdk->pi_result = 0;
    r->time[PI_IDLE] = r->time[PI_JOIN] + 1;
    assert(!trace_complete());
    r->time[PI_IDLE] = first_pi_idle;
    tb_token_phase(0, 0, false);
    tb_token_phase(1, 0, true);
    assert(!trace_complete() && phase_lost == 1);
    trace_count = TRACE_CAP;
    assert(!trace_request(NULL, 0, 0, 0, 0) && trace_lost == 1);
    puts("TBTP_HOST staged/SDK bounds, phase, error and overflow pass");
}
