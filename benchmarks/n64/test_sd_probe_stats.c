/* Host-only pure C test: cc -std=c11 -Wall -Wextra -Werror ... */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <limits.h>
#include "sd_probe_stats.h"

int main(void)
{
    uint32_t samples[1000], scratch[1000];
    t64_sd_stats_t s;
    for (uint32_t i = 0; i < 1000; ++i) samples[i] = 1000u - i;
    assert(t64_sd_stats(samples, 1000, scratch, &s));
    assert(s.attempts == 1000 && s.successful == 1000 && s.failures == 0);
    assert(s.min_ticks == 1 && s.max_ticks == 1000 && s.mean_ticks == 500);
    assert(s.p50_ticks == 500 && s.p90_ticks == 900);
    assert(s.p95_ticks == 950 && s.p99_ticks == 990);
    samples[0] = UINT32_MAX;
    assert(t64_sd_stats(samples, 1000, scratch, &s));
    assert(s.successful == 999 && s.failures == 1);
    assert(s.p95_ticks == 950 && s.p99_ticks == 990);
    for (uint32_t i = 0; i < 1000; ++i) samples[i] = UINT32_MAX;
    assert(!t64_sd_stats(samples, 1000, scratch, &s));
    assert(s.successful == 0 && s.failures == 1000);
    assert(!t64_sd_stats(samples, 0, scratch, &s));
    samples[0] = 123;
    assert(t64_sd_stats(samples, 1, scratch, &s));
    assert(s.p99_ticks == 123 && s.p50_ticks == 123);
    puts("PASS sd_probe_stats: quantiles, failures, degenerate cases");
    return 0;
}
