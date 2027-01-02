/*
 * Read-only SummerCart64 MicroSD tail probe.
 *
 * SD measurements use libcart cart_card_rd_dram() into a static RDRAM buffer.
 * The SC64 SD engram path is exercised once as a non-fatal diagnostic only.
 * No SD write, format, or erase command is issued. PI reads are cart SDRAM to
 * RDRAM from a range outside the ROM image, SD staging area, and save reserve.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <libdragon.h>
#include <libcart/cart.h>
#include <malloc.h>

#include "../crash_recovery.h"
#include "../sc64_sd_engram.h"
#include "../sd_probe_geometry.h"
#include "sd_tail_stats.h"
#include "../common/t64_status.h"
#include "../common/t64_pwd0.h"

#define SD_TAIL_TICKS_PER_SEC 46875000u
#define SD_LBA_MIN 8192u
#define SD_LBA_MAX 524288u
#define SD_LBA_SPAN (SD_LBA_MAX - SD_LBA_MIN + 1u)
#define SD_GEOMETRY_LAST_LBA (SD_LBA_MAX + 256u)
#define SD_READ_TIMEOUT_TICKS (2u * SD_TAIL_TICKS_PER_SEC)
#define RND_READ_COUNT 100000u
#define TOKEN_8RND_COUNT 12500u
#define PI_TOKEN_COUNT 100u
#define PI_BYTES_PER_TOKEN 7100000u /* 7.1 MB, decimal */
#define PI_CHUNK_BYTES 65536u
#define PI_NUM_CHUNKS ((PI_BYTES_PER_TOKEN + PI_CHUNK_BYTES - 1u) / PI_CHUNK_BYTES)
#define PI_SOURCE_OFFSET 0x03E00000u
#define PI_SOURCE_BASE (0x10000000u + PI_SOURCE_OFFSET)
#define PI_SOURCE_WINDOW 0x00100000u
#define SD_BATCH_READS 8u
#define HIST_SHIFT_SD 6u
#define HIST_SHIFT_PI 12u

#ifndef T64_SD_PROBE_VERIFIED_LAST_LBA
#define T64_SD_PROBE_VERIFIED_LAST_LBA 0u
#endif

#ifndef T64_ROM_BUILD_ID
#define T64_ROM_BUILD_ID "sd-tail-v2"
#endif

#define PI_REG_STATUS   (*(volatile uint32_t *)0xA4600010u)
#define PI_REG_DOM1_LAT (*(volatile uint32_t *)0xA4600014u)
#define PI_REG_DOM1_PWD (*(volatile uint32_t *)0xA4600018u)
#define PI_REG_DOM1_PGS (*(volatile uint32_t *)0xA460001Cu)
#define PI_REG_DOM1_RLS (*(volatile uint32_t *)0xA4600020u)

static uint32_t prng_state = 0x5436F001u;
static t64_sd_tail_stats_t g_stats[4];
static uint8_t g_sd_read_buffer[SC64_SD_SECTOR_SIZE]
    __attribute__((aligned(16)));

static uint32_t prng_next(void)
{
    prng_state = prng_state * 1664525u + 1013904223u;
    return prng_state;
}

static uint32_t random_lba(void)
{
    const uint64_t domain = UINT64_C(1) << 32;
    const uint64_t accepted = domain - (domain % SD_LBA_SPAN);
    uint32_t value;
    do {
        value = prng_next();
    } while ((uint64_t)value >= accepted);
    return SD_LBA_MIN + value % SD_LBA_SPAN;
}

static void log_error(const char *case_name, uint32_t sample_index,
                      uint32_t read_index, uint32_t lba, int code,
                      uint32_t start, uint32_t end)
{
    debugf("T64BENCH,SD_TAIL_ERROR,case=%s,idx=%lu"
           ",read_idx=%lu,lba=%lu,code=%d"
           ",start_count=%lu,end_count=%lu\n",
           case_name, sample_index, read_index, lba, code, start, end);
}

static void log_engram_diagnostic_failure(const char *step, int rc)
{
    debugf("DIAG,sd_engram_retrieval_check,step=%s,rc=%d\n", step, rc);
    debugf("STATUS,sd_engram_retrieval_check,failed,step=%s,rc=%d\n",
           step, rc);
}

static void run_engram_retrieval_diagnostic(const uint8_t *expected,
                                             uint8_t *actual)
{
    int rc = sc64_sd_engram_prefetch(SD_LBA_MIN,
                                     SC64_SD_ENGRAM_SDRAM_STAGING);
    if (rc != 0) {
        log_engram_diagnostic_failure("prefetch", rc);
        return;
    }

    rc = sc64_sd_engram_wait_ready(SD_READ_TIMEOUT_TICKS);
    if (rc != 0) {
        log_engram_diagnostic_failure("wait_ready", rc);
        return;
    }

    rc = sc64_sd_engram_dma_to_rdram(
        actual, SC64_SD_ENGRAM_SDRAM_STAGING, SC64_SD_SECTOR_SIZE);
    if (rc != 0) {
        log_engram_diagnostic_failure("dma_to_rdram", rc);
        return;
    }

    uint32_t offset = 0;
    while (offset < SC64_SD_SECTOR_SIZE && expected[offset] == actual[offset])
        ++offset;
    if (offset != SC64_SD_SECTOR_SIZE) {
        uint32_t window = offset > SC64_SD_SECTOR_SIZE - 8u
            ? SC64_SD_SECTOR_SIZE - 8u : offset;
        char expected_hex[17];
        char actual_hex[17];
        for (uint32_t i = 0; i < 8u; ++i) {
            (void)snprintf(expected_hex + i * 2u, 3u, "%02X",
                           expected[window + i]);
            (void)snprintf(actual_hex + i * 2u, 3u, "%02X",
                           actual[window + i]);
        }
        expected_hex[16] = '\0';
        actual_hex[16] = '\0';
        debugf("DIAG,sd_engram_retrieval_check,step=memcmp"
               ",offset=%lu,window_offset=%lu"
               ",expected_hex=%s,actual_hex=%s\n",
               (unsigned long)offset, (unsigned long)window,
               expected_hex, actual_hex);
        debugf("STATUS,sd_engram_retrieval_check,failed"
               ",step=memcmp,offset=%lu\n", (unsigned long)offset);
        return;
    }

    debugf("DIAG,sd_engram_retrieval_check,step=passed,rc=0\n");
    debugf("STATUS,sd_engram_retrieval_check,passed\n");
}

static int sd_read_one(const char *case_name, uint32_t sample_index,
                       uint32_t read_index,
                       uint32_t lba, uint32_t *out_ticks,
                       uint32_t *out_start, uint32_t *out_end)
{
    uint32_t start = TICKS_READ();
    /* Time the established libcart path into aligned RDRAM. */
    int rc = cart_card_rd_dram(g_sd_read_buffer, lba, 1u);
    uint32_t end = TICKS_READ();
    *out_ticks = end - start;
    *out_start = start;
    *out_end = end;
    if (rc != 0)
        log_error(case_name, sample_index, read_index, lba, rc, start, end);
    return rc;
}

/* Measure eight SD reads back to back; report their wall duration as the
 * per-token SD part and also retain each constituent read in a histogram. */
static bool measure_sd_batch(const char *case_name, uint32_t token_index,
                             t64_sd_tail_stats_t *read_stats,
                             uint32_t *lbas, uint32_t *out_ticks,
                             uint32_t *out_start, uint32_t *out_end,
                             uint32_t *out_slowest_read)
{
    bool ok = true;
    uint32_t slow_ticks = 0;
    uint32_t slow_read = 0;
    uint32_t read_ticks[SD_BATCH_READS];
    uint32_t read_starts[SD_BATCH_READS];
    uint32_t read_ends[SD_BATCH_READS];
    int read_results[SD_BATCH_READS];
    for (uint32_t read = 0; read < SD_BATCH_READS; ++read)
        lbas[read] = random_lba();
    uint32_t start = TICKS_READ();
    for (uint32_t read = 0; read < SD_BATCH_READS; ++read) {
        read_results[read] = sd_read_one(
            case_name, token_index * SD_BATCH_READS + read,
            read, lbas[read], &read_ticks[read],
            &read_starts[read], &read_ends[read]);
        if (read_results[read] != 0) {
            ok = false;
            if (read_stats)
                t64_sd_tail_add_failure(read_stats);
        } else if (read_stats) {
            t64_sd_tail_add(read_stats,
                            token_index * SD_BATCH_READS + read,
                            token_index, read, read_ticks[read],
                            read_starts[read], read_ends[read], lbas,
                            SD_BATCH_READS);
        }
        if (read == 0 || read_ticks[read] > slow_ticks) {
            slow_ticks = read_ticks[read];
            slow_read = read;
        }
    }
    uint32_t end = TICKS_READ();
    *out_ticks = end - start;
    *out_start = start;
    *out_end = end;
    *out_slowest_read = slow_read;
    return ok;
}

static uint32_t pi_chunk(uint8_t *pi_buffer, uint32_t offset)
{
    uint32_t bytes = PI_BYTES_PER_TOKEN - offset;
    if (bytes > PI_CHUNK_BYTES)
        bytes = PI_CHUNK_BYTES;
    uint32_t source = PI_SOURCE_BASE + (offset % PI_SOURCE_WINDOW);
    uint32_t start = TICKS_READ();
    dma_read_async(pi_buffer, source, bytes);
    dma_wait();
    return TICKS_READ() - start;
}

static uint32_t pi_stream(uint8_t *pi_buffer, uint32_t first_chunk,
                          uint32_t last_chunk)
{
    uint32_t ticks = 0;
    for (uint32_t chunk = first_chunk; chunk < last_chunk; ++chunk)
        ticks += pi_chunk(pi_buffer, chunk * PI_CHUNK_BYTES);
    return ticks;
}

static uint32_t pi_token_before(uint8_t *pi_buffer,
                                uint32_t *out_start, uint32_t *out_end)
{
    *out_start = TICKS_READ();
    uint32_t ticks = pi_stream(pi_buffer, 0u, PI_NUM_CHUNKS);
    *out_end = TICKS_READ();
    return ticks;
}

static uint32_t pi_token_mid(uint8_t *pi_buffer, const char *case_name,
                             uint32_t token_index,
                             t64_sd_tail_stats_t *read_stats,
                             uint32_t *lbas, uint32_t *sd_ticks,
                             uint32_t *sd_start, uint32_t *sd_end,
                             uint32_t *slow_read, uint32_t *pi_start,
                             uint32_t *pi_end, bool *sd_ok)
{
    uint32_t split = PI_NUM_CHUNKS / 2u;
    *pi_start = TICKS_READ();
    uint32_t ticks = pi_stream(pi_buffer, 0u, split);
    *sd_ok = measure_sd_batch(case_name, token_index,
                              read_stats, lbas, sd_ticks, sd_start, sd_end,
                              slow_read);
    ticks += pi_stream(pi_buffer, split, PI_NUM_CHUNKS);
    *pi_end = TICKS_READ();
    return ticks;
}

static uint32_t histogram_upper(uint32_t bin, uint32_t shift)
{
    uint64_t upper = ((uint64_t)bin + 1u) << shift;
    return upper > UINT32_MAX ? UINT32_MAX : (uint32_t)upper;
}

static uint32_t ticks_to_us(uint32_t ticks)
{
    return (uint32_t)(((uint64_t)ticks * 1000000u +
                       SD_TAIL_TICKS_PER_SEC / 2u) /
                      SD_TAIL_TICKS_PER_SEC);
}

static void log_distribution(const char *case_name, const char *metric,
                             const t64_sd_tail_stats_t *stats)
{
    uint32_t p50 = 0, p95 = 0, p99 = 0, p999 = 0;
    (void)t64_sd_tail_percentile_upper(stats, 500u, &p50);
    (void)t64_sd_tail_percentile_upper(stats, 950u, &p95);
    (void)t64_sd_tail_percentile_upper(stats, 990u, &p99);
    (void)t64_sd_tail_percentile_upper(stats, 999u, &p999);
    debugf("T64BENCH,SD_TAIL_SUMMARY,case=%s,metric=%s,attempts=%lu"
           ",successful=%lu,failures=%lu"
           ",min_ticks=%lu,p50_ticks=%lu"
           ",p95_ticks=%lu,p99_ticks=%lu"
           ",p999_ticks=%lu,max_ticks=%lu"
           ",p50_us=%lu,p95_us=%lu"
           ",p99_us=%lu,p999_us=%lu"
           ",max_us=%lu"
           ",bin_shift=%lu,hist_bins=%lu\n",
           case_name, metric, stats->attempts, stats->successful,
           stats->failures, stats->min_ticks, p50, p95, p99, p999,
           stats->max_ticks, ticks_to_us(p50), ticks_to_us(p95),
           ticks_to_us(p99), ticks_to_us(p999),
           ticks_to_us(stats->max_ticks), stats->bin_shift,
           (unsigned long)T64_SD_TAIL_HIST_BINS);

    for (uint32_t bin = 0; bin < T64_SD_TAIL_HIST_BINS; ++bin) {
        if (!stats->histogram[bin])
            continue;
        uint32_t lower = bin << stats->bin_shift;
        uint32_t upper = histogram_upper(bin, stats->bin_shift);
        debugf("T64BENCH,SD_TAIL_HIST,case=%s,metric=%s,bin=%lu"
               ",lower_ticks=%lu,upper_ticks=%lu"
               ",count=%lu\n",
               case_name, metric, bin, lower, upper, stats->histogram[bin]);
    }

    for (uint32_t i = 0; i < stats->top_count; ++i) {
        const t64_sd_tail_sample_t *sample = &stats->top[i];
        char lba_list[96];
        size_t used = 0;
        lba_list[0] = '\0';
        for (uint32_t j = 0; j < sample->lba_count; ++j) {
            int wrote = snprintf(lba_list + used, sizeof(lba_list) - used,
                                 "%s%lu", j ? "|" : "",
                                 sample->lbas[j]);
            if (wrote < 0 || (size_t)wrote >= sizeof(lba_list) - used)
                break;
            used += (size_t)wrote;
        }
        debugf("T64BENCH,SD_TAIL_TOP,case=%s,metric=%s,rank=%lu"
               ",idx=%lu,token_idx=%lu"
               ",read_idx=%lu,ticks=%lu"
               ",start_count=%lu,end_count=%lu"
               ",lba=%lu,lbas=%s\n",
               case_name, metric, i + 1u, sample->index,
               sample->token_index, sample->read_index, sample->ticks,
               sample->start_count, sample->end_count, sample->lba,
               lba_list);
    }
}

static void set_sd_timing(void)
{
    while (PI_REG_STATUS & 3u) {}
    if (!t64_pwd0_arm()) {
        debugf("STATUS,pi_timing_set,pwd0_arm_failed\n");
        return;
    }
    PI_REG_DOM1_LAT = 40u;
    PI_REG_DOM1_PWD = 0u;
    PI_REG_DOM1_PGS = 15u;
    PI_REG_DOM1_RLS = 0u;
}

static void restore_sd_timing(uint32_t lat, uint32_t pwd,
                              uint32_t pgs, uint32_t rls)
{
    while (PI_REG_STATUS & 3u) {}
    PI_REG_DOM1_LAT = lat;
    PI_REG_DOM1_PWD = pwd;
    PI_REG_DOM1_PGS = pgs;
    PI_REG_DOM1_RLS = rls;
}

static bool run_probe(void)
{
    debugf("META,schema=1,kind=sd_tail_probe,build_id=%s"
           ",ticks_per_second=%lu,ticks_class=CP0_COUNT"
           ",sd_lba_min=%lu,sd_lba_max=%lu"
           ",sd_path=cart_card_rd_dram"
           ",sd_sdram_target=0x13F00000,sd_diag_timeout_ticks=%lu"
           ",pi_source_base=0x%08lX,pi_source_window=0x%08lX"
           ",pi_source_offset_start=0x%08lX"
           ",pi_source_offset_end=0x%08lX"
           ",sd_bytes=512,rnd_reads=%lu"
           ",token_8rnd_tokens=%lu"
           ",pi_tokens_per_variant=%lu"
           ",pi_bytes_per_token=%lu,pi_chunk_bytes=%lu"
           ",pi_chunks_per_token=%lu"
           ",prng=lcg32_rejection,seed=0x5436F001,read_only=1\n",
           T64_ROM_BUILD_ID, (unsigned long)SD_TAIL_TICKS_PER_SEC,
           (unsigned long)SD_LBA_MIN, (unsigned long)SD_LBA_MAX,
           (unsigned long)SD_READ_TIMEOUT_TICKS,
           (unsigned long)PI_SOURCE_BASE, (unsigned long)PI_SOURCE_WINDOW,
           (unsigned long)PI_SOURCE_OFFSET,
           (unsigned long)(PI_SOURCE_OFFSET + PI_SOURCE_WINDOW),
           (unsigned long)RND_READ_COUNT, (unsigned long)TOKEN_8RND_COUNT,
           (unsigned long)PI_TOKEN_COUNT, (unsigned long)PI_BYTES_PER_TOKEN,
           (unsigned long)PI_CHUNK_BYTES, (unsigned long)PI_NUM_CHUNKS);
    debugf("T64BENCH,SD_TAIL_CASE,case=RND_512B_100K,samples=%lu"
           ",metric=read\n", (unsigned long)RND_READ_COUNT);
    debugf("T64BENCH,SD_TAIL_CASE,case=TOKEN_8RND,samples=%lu"
           ",reads_per_token=%lu,metrics=read|token\n",
           (unsigned long)TOKEN_8RND_COUNT, (unsigned long)SD_BATCH_READS);
    debugf("T64BENCH,SD_TAIL_CASE,case=TOKEN_8RND_PLUS_PI,samples=%lu"
           ",reads_per_token=%lu,pi_mode=before,metrics=sd_read|sd|pi|total\n",
           (unsigned long)PI_TOKEN_COUNT, (unsigned long)SD_BATCH_READS);
    debugf("T64BENCH,SD_TAIL_CASE,case=TOKEN_8RND_PLUS_PI_MID,samples=%lu"
           ",reads_per_token=%lu,pi_mode=mid_chunk_boundary"
           ",metrics=sd_read|sd|pi|total\n",
           (unsigned long)PI_TOKEN_COUNT, (unsigned long)SD_BATCH_READS);
    debugf("STATUS,sd_read_only,enabled\n");

    int cart_result = cart_init();
    if (cart_result != 0 || cart_type != CART_SC) {
        debugf("STATUS,cart_init,failed,code=%d,cart_type=%d\n",
               cart_result, cart_type);
        return false;
    }
    debugf("STATUS,cart_init,ok,cart_size=%lu\n", cart_size);
    if (PI_SOURCE_OFFSET + PI_SOURCE_WINDOW > cart_size ||
        PI_SOURCE_BASE + PI_SOURCE_WINDOW > SC64_SD_ENGRAM_SDRAM_STAGING) {
        debugf("STATUS,pi_source_range,failed,offset_start=0x%08lX"
               ",offset_end=0x%08lX,cart_size=%lu\n",
               (unsigned long)PI_SOURCE_OFFSET,
               (unsigned long)(PI_SOURCE_OFFSET + PI_SOURCE_WINDOW),
               (unsigned long)cart_size);
        return false;
    }
    debugf("STATUS,pi_source_range,ok,base=0x%08lX"
           ",window=0x%08lX,offset_start=0x%08lX"
           ",offset_end=0x%08lX,cart_size=%lu\n",
           (unsigned long)PI_SOURCE_BASE, (unsigned long)PI_SOURCE_WINDOW,
           (unsigned long)PI_SOURCE_OFFSET,
           (unsigned long)(PI_SOURCE_OFFSET + PI_SOURCE_WINDOW),
           (unsigned long)cart_size);
    int sd_result = cart_card_init();
    if (sd_result != 0) {
        debugf("STATUS,sd_card_init,failed,code=%d\n", sd_result);
        return false;
    }
    debugf("STATUS,sd_card_init,ok\n");

    uint8_t *verify_a = malloc_uncached(4096u);
    uint8_t *verify_b = malloc_uncached(4096u);
    uint8_t *pi_buffer = malloc_uncached(65536u);
    if (!verify_a || !verify_b || !pi_buffer) {
        debugf("STATUS,buffer_alloc,failed\n");
        if (verify_a) free_uncached(verify_a);
        if (verify_b) free_uncached(verify_b);
        if (pi_buffer) free_uncached(pi_buffer);
        return false;
    }

    if (cart_card_rd_dram(verify_a, 0u, 1u) != 0) {
        debugf("STATUS,sd_geometry,failed,lba0_read=1\n");
        goto fail_buffers;
    }
    t64_sd_geometry_t geometry;
    if (!t64_sd_geometry_from_sector0(verify_a, SD_LBA_MIN,
                                       SD_GEOMETRY_LAST_LBA, &geometry)) {
        debugf("STATUS,sd_geometry,failed,range_not_covered=1\n");
        goto fail_buffers;
    }
    if (T64_SD_PROBE_VERIFIED_LAST_LBA &&
        T64_SD_PROBE_VERIFIED_LAST_LBA < SD_GEOMETRY_LAST_LBA) {
        debugf("STATUS,sd_geometry,failed,compiled_capacity_bound_too_small=1\n");
        goto fail_buffers;
    }
    if (cart_card_rd_dram(verify_a, SD_LBA_MIN, 8u) != 0 ||
        cart_card_rd_dram(verify_b, SD_LBA_MIN, 8u) != 0 ||
        memcmp(verify_a, verify_b, 4096u) != 0) {
        debugf("STATUS,sd_repeat_read,failed\n");
        goto fail_buffers;
    }
    debugf("T64BENCH,SD_TAIL_GEOMETRY,layout=%lu,first_lba=%lu"
           ",last_lba=%lu,declared_sectors=%lu\n",
           (unsigned long)geometry.layout, geometry.partition_first_lba,
           geometry.partition_last_lba, geometry.declared_sectors);
    debugf("STATUS,sd_geometry,validated\n");
    debugf("STATUS,sd_repeat_read,passed\n");

    t64_sd_engram_config_t sd_config = {
        .start_lba = SD_LBA_MIN,
        .total_sectors = SD_LBA_SPAN,
        .entry_size = SC64_SD_ENTRY_SIZE_512,
        .d_engram = 0u,
        .sdram_staging_addr = SC64_SD_ENGRAM_SDRAM_STAGING,
        .use_direct_mmio = true,
    };
    int engram_result = sc64_sd_engram_init(&sd_config);
    if (engram_result != 0) {
        debugf("STATUS,sd_engram_init,failed,code=%d\n", engram_result);
        log_engram_diagnostic_failure("init", engram_result);
    } else {
        debugf("STATUS,sd_engram_init,ok,read_only=1\n");
        run_engram_retrieval_diagnostic(verify_a, verify_b);
        sc64_sd_engram_deinit();
    }

    uint32_t old_lat = PI_REG_DOM1_LAT;
    uint32_t old_pwd = PI_REG_DOM1_PWD;
    uint32_t old_pgs = PI_REG_DOM1_PGS;
    uint32_t old_rls = PI_REG_DOM1_RLS;
    set_sd_timing();
    debugf("STATUS,pi_timing_set,lat=40,pwd=0,pgs=15,rls=0\n");
    bool all_ok = true;

    /* Case 1: every 512 B read contributes to the histogram; top-32 retains
     * exact duration, raw Count endpoints, sample index, and LBA. */
    t64_sd_tail_reset(&g_stats[0], HIST_SHIFT_SD);
    for (uint32_t i = 0; i < RND_READ_COUNT; ++i) {
        uint32_t lba = random_lba();
        uint32_t ticks, start, end;
        if (sd_read_one("RND_512B_100K", i, 0u, lba,
                        &ticks, &start, &end) != 0) {
            t64_sd_tail_add_failure(&g_stats[0]);
            all_ok = false;
        } else {
            uint32_t one_lba[1] = {lba};
            t64_sd_tail_add(&g_stats[0], i, UINT32_MAX, 0u, ticks,
                            start, end, one_lba, 1u);
        }
    }
    log_distribution("RND_512B_100K", "read", &g_stats[0]);

    /* Case 2: 12,500 tokens x 8 random 512 B reads. Retain both read-level
     * tail samples and the back-to-back per-token wall-time distribution. */
    t64_sd_tail_reset(&g_stats[0], HIST_SHIFT_SD);
    t64_sd_tail_reset(&g_stats[1], HIST_SHIFT_SD);
    for (uint32_t token = 0; token < TOKEN_8RND_COUNT; ++token) {
        uint32_t lbas[SD_BATCH_READS];
        uint32_t sd_ticks, start, end, slow_read;
        bool ok = measure_sd_batch("TOKEN_8RND", token,
                                   &g_stats[0], lbas, &sd_ticks,
                                   &start, &end, &slow_read);
        if (ok)
            t64_sd_tail_add(&g_stats[1], token, token, slow_read, sd_ticks,
                            start, end, lbas, SD_BATCH_READS);
        else {
            t64_sd_tail_add_failure(&g_stats[1]);
            all_ok = false;
        }
    }
    log_distribution("TOKEN_8RND", "read", &g_stats[0]);
    log_distribution("TOKEN_8RND", "token", &g_stats[1]);

    /* C3 shape: 100 tokens per variant gives 710 MB each. At the previously
     * measured 14 MB/s 64 KiB rate, both PI variants take about 101 s total. */
    for (uint32_t variant = 0; variant < 2u; ++variant) {
        const char *case_name = variant == 0u
            ? "TOKEN_8RND_PLUS_PI" : "TOKEN_8RND_PLUS_PI_MID";
        for (uint32_t metric = 0; metric < 4u; ++metric)
            t64_sd_tail_reset(&g_stats[metric],
                              (metric >= 2u) ? HIST_SHIFT_PI : HIST_SHIFT_SD);

        for (uint32_t token = 0; token < PI_TOKEN_COUNT; ++token) {
            uint32_t lbas[SD_BATCH_READS];
            uint32_t sd_ticks, sd_start, sd_end, slow_read;
            uint32_t token_start = TICKS_READ();
            uint32_t pi_start = 0, pi_end = 0;
            uint32_t pi_ticks;
            bool sd_ok;
            if (variant == 0u) {
                sd_ok = measure_sd_batch(case_name, token,
                                         &g_stats[0], lbas, &sd_ticks,
                                         &sd_start, &sd_end, &slow_read);
                pi_ticks = pi_token_before(pi_buffer, &pi_start, &pi_end);
            } else {
                pi_ticks = pi_token_mid(pi_buffer, case_name,
                                        token, &g_stats[0], lbas, &sd_ticks,
                                        &sd_start, &sd_end, &slow_read,
                                        &pi_start, &pi_end,
                                        &sd_ok);
            }
            uint32_t token_end = TICKS_READ();
            uint32_t total_ticks = token_end - token_start;
            if (sd_ok) {
                t64_sd_tail_add(&g_stats[1], token, token, slow_read,
                                sd_ticks, sd_start, sd_end, lbas,
                                SD_BATCH_READS);
                t64_sd_tail_add(&g_stats[2], token, token, slow_read,
                                pi_ticks, pi_start, pi_end, lbas,
                                SD_BATCH_READS);
                t64_sd_tail_add(&g_stats[3], token, token, slow_read,
                                total_ticks, token_start, token_end, lbas,
                                SD_BATCH_READS);
            } else {
                t64_sd_tail_add_failure(&g_stats[1]);
                t64_sd_tail_add(&g_stats[2], token, token, slow_read,
                                pi_ticks, pi_start, pi_end, lbas,
                                SD_BATCH_READS);
                t64_sd_tail_add_failure(&g_stats[3]);
                all_ok = false;
            }
        }
        log_distribution(case_name, "sd_read", &g_stats[0]);
        log_distribution(case_name, "sd", &g_stats[1]);
        log_distribution(case_name, "pi", &g_stats[2]);
        log_distribution(case_name, "total", &g_stats[3]);
    }

    restore_sd_timing(old_lat, old_pwd, old_pgs, old_rls);
    t64_pwd0_disarm();
    debugf("STATUS,sd_tail_probe,%s\n", all_ok ? "passed" : "failed");
    free_uncached(verify_a);
    free_uncached(verify_b);
    free_uncached(pi_buffer);
    return all_ok;

fail_buffers:
    free_uncached(verify_a);
    free_uncached(verify_b);
    free_uncached(pi_buffer);
    return false;
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("sd_tail_probe", T64_BUILD_SHA);
    if (!debug_init_usblog())
        return 1;
    debugf("T64BENCH,SD_TAIL_BEGIN,1\n");
    bool passed = run_probe();
    debugf("T64BENCH,SD_TAIL_DONE,%lu\n",
           (unsigned long)(passed ? 1u : 0u));
    return passed ? 0 : 1;
}
