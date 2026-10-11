#ifndef T64_SD_PROBE_STATS_H
#define T64_SD_PROBE_STATS_H

/* Pure C, freestanding-compatible stats for the SummerCart read-only probe.
 * Failed commands are represented by UINT32_MAX and MUST NOT enter quantiles.
 * Scratch is caller-owned, so there are no allocations or clock dependencies.
 */
#include <stdbool.h>
#include <stdint.h>
#include <limits.h>

typedef struct {
    uint32_t attempts;
    uint32_t successful;
    uint32_t failures;
    uint32_t min_ticks;
    uint32_t p50_ticks;
    uint32_t p90_ticks;
    uint32_t p95_ticks;
    uint32_t p99_ticks;
    uint32_t max_ticks;
    uint32_t mean_ticks;
} t64_sd_stats_t;

static inline uint32_t t64_sd_rank_index(uint32_t n, uint32_t pct)
{
    /* Exact nearest-rank percentile: ceil(n*pct/100) - 1. */
    return (uint32_t)(((uint64_t)n * pct + 99u) / 100u - 1u);
}

static inline bool t64_sd_stats(const uint32_t *samples, uint32_t attempts,
                                uint32_t *scratch, t64_sd_stats_t *out)
{
    if (!samples || !scratch || !out || !attempts) return false;
    uint64_t sum = 0;
    uint32_t n = 0;
    for (uint32_t i = 0; i < attempts; ++i) {
        if (samples[i] == UINT32_MAX) continue;
        scratch[n++] = samples[i];
        sum += samples[i];
    }
    *out = (t64_sd_stats_t){0};
    out->attempts = attempts;
    out->successful = n;
    out->failures = attempts - n;
    if (!n) return false;
    for (uint32_t i = 1; i < n; ++i) {
        uint32_t x = scratch[i];
        uint32_t j = i;
        while (j > 0 && scratch[j-1] > x) {
            scratch[j] = scratch[j-1];
            --j;
        }
        scratch[j] = x;
    }
    out->min_ticks = scratch[0];
    out->p50_ticks = scratch[t64_sd_rank_index(n, 50)];
    out->p90_ticks = scratch[t64_sd_rank_index(n, 90)];
    out->p95_ticks = scratch[t64_sd_rank_index(n, 95)];
    out->p99_ticks = scratch[t64_sd_rank_index(n, 99)];
    out->max_ticks = scratch[n-1];
    out->mean_ticks = (uint32_t)(sum / n);
    return true;
}

#endif /* T64_SD_PROBE_STATS_H */
