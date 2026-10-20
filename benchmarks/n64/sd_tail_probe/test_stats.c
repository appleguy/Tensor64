#include <assert.h>
#include <stdint.h>
#include <stdio.h>

#include "sd_tail_stats.h"

int main(void)
{
    static t64_sd_tail_stats_t stats;
    t64_sd_tail_reset(&stats, 0u);
    for (uint32_t i = 1; i <= 1000u; ++i) {
        uint32_t lbas[1] = {8192u + i};
        t64_sd_tail_add(&stats, i - 1u, UINT32_MAX, 0u, i,
                        i * 2u, i * 2u + i, lbas, 1u);
    }
    t64_sd_tail_add_failure(&stats);
    assert(stats.attempts == 1001u);
    assert(stats.successful == 1000u);
    assert(stats.failures == 1u);
    assert(stats.min_ticks == 1u && stats.max_ticks == 1000u);

    uint32_t value = 0;
    assert(t64_sd_tail_percentile_upper(&stats, 500u, &value) && value == 500u);
    assert(t64_sd_tail_percentile_upper(&stats, 950u, &value) && value == 950u);
    assert(t64_sd_tail_percentile_upper(&stats, 990u, &value) && value == 990u);
    assert(t64_sd_tail_percentile_upper(&stats, 999u, &value) && value == 999u);
    assert(stats.top_count == T64_SD_TAIL_TOP_N);
    assert(stats.top[0].index == 999u && stats.top[0].ticks == 1000u);
    assert(stats.top[31].index == 968u && stats.top[31].ticks == 969u);
    assert(stats.top[0].start_count == 2000u);
    assert(stats.top[0].end_count == 3000u);
    assert(stats.top[0].lba == 9192u && stats.top[0].lbas[0] == 9192u);

    t64_sd_tail_reset(&stats, 6u);
    uint32_t lbas[2] = {10000u, 20000u};
    t64_sd_tail_add(&stats, 4u, 2u, 1u, 130u, 17u, 147u, lbas, 2u);
    assert(stats.histogram[2] == 1u);
    assert(stats.top[0].lba == 20000u);
    assert(stats.top[0].lbas[1] == 20000u);
    assert(t64_sd_tail_percentile_upper(&stats, 999u, &value) && value == 130u);
    assert(!t64_sd_tail_percentile_upper(&stats, 0u, &value));

    t64_sd_tail_reset(&stats, 6u);
    uint32_t overflow_ticks = T64_SD_TAIL_HIST_BINS * 64u + 512u;
    t64_sd_tail_add(&stats, 0u, 0u, 0u, overflow_ticks,
                    100u, 100u + overflow_ticks, lbas, 1u);
    assert(stats.histogram[T64_SD_TAIL_HIST_BINS - 1u] == 1u);
    assert(t64_sd_tail_percentile_upper(&stats, 500u, &value));
    assert(value == overflow_ticks);

    puts("PASS sd_tail_stats: nearest-rank bins, overflow bound, failure accounting, top-32 provenance");
    return 0;
}
