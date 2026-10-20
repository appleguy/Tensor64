#ifndef T64_SD_TAIL_STATS_H
#define T64_SD_TAIL_STATS_H

/* Fixed-memory streaming distribution and exact top-K for the SD tail probe.
 * Each successful observation increments one histogram bucket. Percentiles
 * use nearest rank and return a conservative bound; if the final histogram
 * bin saturated, its bound is the exact observed maximum.
 */
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "../sd_probe_stats.h"

#define T64_SD_TAIL_HIST_BINS 65536u
#define T64_SD_TAIL_TOP_N 32u
#define T64_SD_TAIL_MAX_LBAS 8u

typedef struct {
    uint32_t index;
    uint32_t token_index;
    uint32_t read_index;
    uint32_t ticks;
    uint32_t start_count;
    uint32_t end_count;
    uint32_t lba;
    uint32_t lba_count;
    uint32_t lbas[T64_SD_TAIL_MAX_LBAS];
} t64_sd_tail_sample_t;

typedef struct {
    uint32_t histogram[T64_SD_TAIL_HIST_BINS];
    t64_sd_tail_sample_t top[T64_SD_TAIL_TOP_N]; /* descending by ticks */
    uint32_t bin_shift;
    uint32_t attempts;
    uint32_t successful;
    uint32_t failures;
    uint32_t min_ticks;
    uint32_t max_ticks;
    uint32_t top_count;
} t64_sd_tail_stats_t;

static inline void t64_sd_tail_reset(t64_sd_tail_stats_t *stats,
                                     uint32_t bin_shift)
{
    memset(stats, 0, sizeof(*stats));
    stats->bin_shift = bin_shift;
}

static inline bool t64_sd_tail_sample_better(const t64_sd_tail_sample_t *a,
                                             const t64_sd_tail_sample_t *b)
{
    return a->ticks > b->ticks ||
           (a->ticks == b->ticks && a->index < b->index);
}

static inline void t64_sd_tail_add_failure(t64_sd_tail_stats_t *stats)
{
    ++stats->attempts;
    ++stats->failures;
}

static inline void t64_sd_tail_add(t64_sd_tail_stats_t *stats,
                                  uint32_t index,
                                  uint32_t token_index,
                                  uint32_t read_index,
                                  uint32_t ticks,
                                  uint32_t start_count,
                                  uint32_t end_count,
                                  const uint32_t *lbas,
                                  uint32_t lba_count)
{
    ++stats->attempts;
    ++stats->successful;
    uint32_t bin = ticks >> stats->bin_shift;
    if (bin >= T64_SD_TAIL_HIST_BINS)
        bin = T64_SD_TAIL_HIST_BINS - 1u;
    ++stats->histogram[bin];
    if (stats->successful == 1u || ticks < stats->min_ticks)
        stats->min_ticks = ticks;
    if (stats->successful == 1u || ticks > stats->max_ticks)
        stats->max_ticks = ticks;

    if (!T64_SD_TAIL_TOP_N)
        return;
    t64_sd_tail_sample_t sample = {0};
    sample.index = index;
    sample.token_index = token_index;
    sample.read_index = read_index;
    sample.ticks = ticks;
    sample.start_count = start_count;
    sample.end_count = end_count;
    sample.lba_count = lba_count < T64_SD_TAIL_MAX_LBAS
        ? lba_count : T64_SD_TAIL_MAX_LBAS;
    if (sample.lba_count && lbas) {
        memcpy(sample.lbas, lbas, sample.lba_count * sizeof(uint32_t));
        sample.lba = lbas[read_index < sample.lba_count ? read_index : 0u];
    }

    uint32_t limit = stats->top_count;
    if (limit > T64_SD_TAIL_TOP_N)
        limit = T64_SD_TAIL_TOP_N;
    uint32_t insert_at = limit;
    for (uint32_t i = 0; i < limit; ++i) {
        if (t64_sd_tail_sample_better(&sample, &stats->top[i])) {
            insert_at = i;
            break;
        }
    }
    if (insert_at >= T64_SD_TAIL_TOP_N)
        return;
    uint32_t end = limit < T64_SD_TAIL_TOP_N ? limit : T64_SD_TAIL_TOP_N - 1u;
    while (end > insert_at) {
        stats->top[end] = stats->top[end - 1u];
        --end;
    }
    stats->top[insert_at] = sample;
    if (stats->top_count < T64_SD_TAIL_TOP_N)
        ++stats->top_count;
}

/* pct_per_mille: 500=p50, 950=p95, 990=p99, 999=p99.9. */
static inline bool t64_sd_tail_percentile_upper(
    const t64_sd_tail_stats_t *stats, uint32_t pct_per_mille,
    uint32_t *out_ticks)
{
    if (!stats || !out_ticks || !stats->successful ||
        !pct_per_mille || pct_per_mille > 1000u)
        return false;
    uint64_t rank = (pct_per_mille % 10u == 0u)
        ? t64_sd_rank_index(stats->successful, pct_per_mille / 10u)
        : ((uint64_t)stats->successful * pct_per_mille + 999u) /
              1000u - 1u;
    uint64_t cumulative = 0;
    for (uint32_t bin = 0; bin < T64_SD_TAIL_HIST_BINS; ++bin) {
        cumulative += stats->histogram[bin];
        if (cumulative > rank) {
            uint64_t upper = ((uint64_t)bin + 1u) << stats->bin_shift;
            uint32_t bound;
            if (bin == T64_SD_TAIL_HIST_BINS - 1u &&
                stats->max_ticks >= upper) {
                bound = stats->max_ticks;
            } else {
                bound = upper ? (uint32_t)(upper - 1u) : UINT32_MAX;
            }
            *out_ticks = bound < stats->max_ticks ? bound : stats->max_ticks;
            return true;
        }
    }
    return false;
}

#endif /* T64_SD_TAIL_STATS_H */
