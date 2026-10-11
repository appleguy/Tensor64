#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <libdragon.h>
#include <libcart/cart.h>
#include <malloc.h>

#include "hardware_telemetry.h"
#include "sd_engram_probe.h"
#include "sd_probe_stats.h"
#include "sd_probe_geometry.h"

#define SD_TICKS_PER_SEC 46875000ULL

/* Safe LBA range: 8192 (~4 MB offset) to 524288 (~256 MB) */
#define SD_LBA_MIN 8192u
#define SD_LBA_MAX 524288u
#define SD_LBA_SPAN (SD_LBA_MAX - SD_LBA_MIN + 1u)

/* Safe Cartridge SDRAM staging address (32 MB offset) */
#define SD_CART_STAGING_ADDR 0x02000000u

/* 1000 successful observations per profile provide a useful p99 rank. */
#define NUM_TRIALS_STD 1000u
#define NUM_TRIALS_TOP2 1000u

/* libcart does not expose SD capacity. Unverified media is never probed. */
#ifndef T64_SD_PROBE_VERIFIED_LAST_LBA
#define T64_SD_PROBE_VERIFIED_LAST_LBA 0u
#endif
/* Cart-SDRAM staging may overwrite a model image. Separate scratch ROM only. */
#ifndef T64_SD_PROBE_ENABLE_CART_STAGING
#define T64_SD_PROBE_ENABLE_CART_STAGING 0
#endif
#ifndef T64_SD_PROBE_ENABLE_PI_STRESS
#define T64_SD_PROBE_ENABLE_PI_STRESS 0
#endif
#if T64_SD_PROBE_ENABLE_PI_STRESS && !T64_SD_PROBE_ENABLE_CART_STAGING
#error "PI stress requires explicitly authorized cart-SDRAM staging"
#endif

/* Simple LCG pseudo-random generator */
static uint32_t prng_state = 0x5436F001u;

static uint32_t prng_next(void)
{
    prng_state = (prng_state * 1664525u + 1013904223u);
    return prng_state;
}

static uint32_t get_random_lba(void)
{
    return SD_LBA_MIN + (prng_next() % SD_LBA_SPAN);
}

static uint32_t ticks_to_us(uint32_t ticks)
{
    return (uint32_t)(((uint64_t)ticks * 1000000ULL) / SD_TICKS_PER_SEC);
}

/* UINT32_MAX represents a failed command, not an extreme latency.
 * Bounded sample logs avoid silently overflowing the small SRAM journal. */
static bool analyze_and_log(const char *name, uint32_t sectors,
                            const uint32_t *samples, uint32_t count)
{
    uint32_t scratch[NUM_TRIALS_STD];
    t64_sd_stats_t st;
    if (!t64_sd_stats(samples, count, scratch, &st)) {
        t64_hwtelemetry_logf("ERROR,sd_no_successes,test=%s,attempts=%u\n",
                            name, count);
        return false;
    }
    t64_hwtelemetry_logf(
        "T64BENCH,SD_ENGRAM_STAT,test=%s,sectors=%" PRIu32
        ",bytes=%" PRIu32 ",trials=%" PRIu32
        ",successes=%" PRIu32 ",failures=%" PRIu32
        ",min_ticks=%" PRIu32 ",avg_ticks=%" PRIu32
        ",med_ticks=%" PRIu32 ",p90_ticks=%" PRIu32
        ",p95_ticks=%" PRIu32 ",p99_ticks=%" PRIu32
        ",max_ticks=%" PRIu32
        ",p50_us=%" PRIu32 ",p95_us=%" PRIu32
        ",p99_us=%" PRIu32 "\n",
        name, sectors, sectors * 512u, st.attempts,
        st.successful, st.failures, st.min_ticks, st.mean_ticks,
        st.p50_ticks, st.p90_ticks, st.p95_ticks, st.p99_ticks,
        st.max_ticks, ticks_to_us(st.p50_ticks),
        ticks_to_us(st.p95_ticks), ticks_to_us(st.p99_ticks));
    uint32_t stride = count / 10u;
    if (!stride) stride = 1u;
    for (uint32_t i = 0; i < count; i += stride) {
        t64_hwtelemetry_logf(
            "T64BENCH,SD_SAMPLE,test=%s,idx=%" PRIu32
            ",ticks=%" PRIu32 ",valid=%u\n",
            name, i, samples[i], samples[i] != UINT32_MAX);
    }
    return st.failures == 0;
}

#if T64_SD_PROBE_ENABLE_PI_STRESS
#define PI_REG_STATUS   (*(volatile uint32_t *)0xA4600010u)
#define PI_REG_DOM1_LAT (*(volatile uint32_t *)0xA4600014u)
#define PI_REG_DOM1_PWD (*(volatile uint32_t *)0xA4600018u)
#define PI_REG_DOM1_PGS (*(volatile uint32_t *)0xA460001Cu)
#define PI_REG_DOM1_RLS (*(volatile uint32_t *)0xA4600020u)

static void pi_set_timing(uint32_t lat, uint32_t pwd, uint32_t pgs, uint32_t rls)
{
    while (PI_REG_STATUS & 3u) {}
    PI_REG_DOM1_LAT = lat;
    PI_REG_DOM1_PWD = pwd;
    PI_REG_DOM1_PGS = pgs;
    PI_REG_DOM1_RLS = rls;
}

static void benchmark_pi_profile_sweep(const char *name, uint32_t lat, uint32_t pwd, uint32_t pgs, uint32_t rls, uint8_t *buf)
{
    pi_set_timing(lat, pwd, pgs, rls);
    static const uint32_t SIZES[] = {256u, 1024u, 4096u, 16384u, 65536u};
    for (uint32_t s = 0; s < 5u; ++s) {
        uint32_t chunk = SIZES[s];
        uint32_t iters = 65536u / chunk;
        if (iters < 4u) iters = 4u;
        uint32_t total_bytes = chunk * iters;
        uint32_t t0 = TICKS_READ();
        for (uint32_t i = 0; i < iters; ++i) {
            dma_read_async(buf, 0x10000000u + (i * chunk), chunk);
            dma_wait();
        }
        uint32_t dt = TICKS_READ() - t0;
        uint32_t dt_us = ticks_to_us(dt);
        uint32_t mb_s_milli = (uint32_t)(((uint64_t)total_bytes * 1000000ULL * 1000ULL) / ((uint64_t)dt_us * 1024ULL * 1024ULL));
        t64_hwtelemetry_logf(
            "T64BENCH,PI_OPTIMIZATION_SPRINT,profile=%s,lat=%u,pwd=%u,chunk=%u,bytes=%u,ticks=%u,us=%u,mb_s_milli=%u\n",
            name, lat, pwd, chunk, total_bytes, dt, dt_us, mb_s_milli);
    }
}
#endif /* T64_SD_PROBE_ENABLE_PI_STRESS */

bool t64_sd_engram_probe_run(bool expansion_pak)
{
    t64_hwtelemetry_logf(
        "META,schema=23,kind=sd_engram_probe,ticks_per_second=%" PRIu32
        ",expansion_pak=%d,trials_std=%u,trials_top2=%u\n",
        UINT32_C(46875000), expansion_pak ? 1 : 0, NUM_TRIALS_STD, NUM_TRIALS_TOP2);

    /* Only read from an on-media declared FAT/exFAT partition after
     * validating LBA0. No arbitrary compiled-in capacity assumption. */
    bool all_tests_ok = true;

    /* 1. Detect cartridge hardware */
    int c_res = cart_init();
    if (c_res != 0) {
        t64_hwtelemetry_logf("ERROR,cart_init_failed,code=%d\n", c_res);
        return false;
    }
    t64_hwtelemetry_logf("T64BENCH,CART_INIT,cart_type=%d,cart_size=%" PRIu32 "\n", cart_type, cart_size);
    if (cart_type != CART_SC) {
        t64_hwtelemetry_logf("ERROR,sd_probe_requires_summercart,got=%d\n", cart_type);
        return false;
    }

    /* 2. Initialize SD Card controller */
    int sd_res = cart_card_init();
    if (sd_res != 0) {
        t64_hwtelemetry_logf("ERROR,cart_card_init_failed,code=%d\n", sd_res);
        return false;
    }
    t64_hwtelemetry_logf("T64BENCH,SD_CARD_INIT,status=ok\n");

    /* Allocate uncached 4 KiB RDRAM transfer buffer (aligned) */
    uint8_t *rdram_buf = malloc_uncached(4096u);
    if (!rdram_buf) {
        t64_hwtelemetry_logf("ERROR,malloc_uncached_failed\n");
        return false;
    }

    uint32_t samples[NUM_TRIALS_STD];

    /* Read metadata first, before touching arbitrary test-data sectors.
     * Partition table claims are not a physical CSD capacity proof; the
     * bounded reads themselves must all succeed or the test fails. */
    if (cart_card_rd_dram(rdram_buf, 0u, 1u) != 0) {
        t64_hwtelemetry_logf("ERROR,sd_lba0_read_failed\n");
        free_uncached(rdram_buf);
        return false;
    }
    t64_sd_geometry_t geometry;
    if (!t64_sd_geometry_from_sector0(
            rdram_buf, SD_LBA_MIN, SD_LBA_MAX + 256u, &geometry)) {
        t64_hwtelemetry_logf(
            "ERROR,sd_layout_not_verified,required_first=%u,required_last=%u\n",
            SD_LBA_MIN, SD_LBA_MAX + 256u);
        free_uncached(rdram_buf);
        return false;
    }
    if (T64_SD_PROBE_VERIFIED_LAST_LBA &&
        T64_SD_PROBE_VERIFIED_LAST_LBA < SD_LBA_MAX + 256u) {
        t64_hwtelemetry_logf("ERROR,sd_compiled_capacity_bound_too_small\n");
        free_uncached(rdram_buf);
        return false;
    }
    t64_hwtelemetry_logf(
        "T64BENCH,SD_GEOMETRY,layout=%u,start_lba=%u,last_lba=%u,declared_sectors=%u\n",
        geometry.layout, geometry.partition_first_lba,
        geometry.partition_last_lba, geometry.declared_sectors);
    t64_hwtelemetry_logf("STATUS,sd_geometry,validated\n");

    /* Independent byte-for-byte re-read. A matching pair verifies stable
     * transfer only, not ground-truth filesystem correctness. */
    uint8_t *verify = malloc_uncached(4096u);
    if (!verify) {
        t64_hwtelemetry_logf("ERROR,sd_integrity_buffer_unavailable\n");
        free_uncached(rdram_buf);
        return false;
    }
    int verify_first = cart_card_rd_dram(rdram_buf, SD_LBA_MIN, 8);
    int verify_second = cart_card_rd_dram(verify, SD_LBA_MIN, 8);
    bool verify_ok = verify_first == 0 && verify_second == 0 &&
                     memcmp(rdram_buf, verify, 4096u) == 0;
    free_uncached(verify);
    if (!verify_ok) {
        t64_hwtelemetry_logf(
            "ERROR,sd_repeat_read_mismatch,first=%d,second=%d\n",
            verify_first, verify_second);
        free_uncached(rdram_buf);
        return false;
    }
    t64_hwtelemetry_logf("STATUS,sd_repeat_read,passed\n");

    /* An error during warmup invalidates the entire measurement run. */
    if (cart_card_rd_dram(rdram_buf, SD_LBA_MIN, 1) != 0) {
        t64_hwtelemetry_logf("ERROR,sd_warmup_failed\n");
        free_uncached(rdram_buf);
        return false;
    }

    /* -------------------------------------------------------------
     * TEST 1: Random 1-sector (512 B) reads to RDRAM
     * ------------------------------------------------------------- */
    prng_state = 0x12345678u;
    for (uint32_t i = 0; i < NUM_TRIALS_STD; ++i) {
        uint32_t lba = get_random_lba();
        uint32_t t0 = TICKS_READ();
        int err = cart_card_rd_dram(rdram_buf, lba, 1);
        uint32_t t1 = TICKS_READ();
        if (err != 0 && i < 4u) {
            t64_hwtelemetry_logf("STATUS,error_rdram_rnd_512b_fail,idx=%u,lba=%u,err=%d\n", i, lba, err);
        }
        samples[i] = err ? UINT32_MAX : (t1 - t0);
    }
    all_tests_ok = analyze_and_log("RDRAM_RND_512B", 1, samples, NUM_TRIALS_STD) && all_tests_ok;

    /* -------------------------------------------------------------
     * TEST 2: Random 2-sector (1024 B = 1 KiB) reads to RDRAM
     * ------------------------------------------------------------- */
    prng_state = 0x23456789u;
    for (uint32_t i = 0; i < NUM_TRIALS_STD; ++i) {
        uint32_t lba = get_random_lba();
        uint32_t t0 = TICKS_READ();
        int err = cart_card_rd_dram(rdram_buf, lba, 2);
        uint32_t t1 = TICKS_READ();
        if (err != 0 && i < 4u) {
            t64_hwtelemetry_logf("STATUS,error_rdram_rnd_1kb_fail,idx=%u,lba=%u,err=%d\n", i, lba, err);
        }
        samples[i] = err ? UINT32_MAX : (t1 - t0);
    }
    all_tests_ok = analyze_and_log("RDRAM_RND_1KB", 2, samples, NUM_TRIALS_STD) && all_tests_ok;

    /* -------------------------------------------------------------
     * TEST 3: Random 4-sector (2048 B = 2 KiB) reads to RDRAM
     * ------------------------------------------------------------- */
    prng_state = 0x3456789Au;
    for (uint32_t i = 0; i < NUM_TRIALS_STD; ++i) {
        uint32_t lba = get_random_lba();
        uint32_t t0 = TICKS_READ();
        int err = cart_card_rd_dram(rdram_buf, lba, 4);
        uint32_t t1 = TICKS_READ();
        if (err != 0 && i < 4u) {
            t64_hwtelemetry_logf("STATUS,error_rdram_rnd_2kb_fail,idx=%u,lba=%u,err=%d\n", i, lba, err);
        }
        samples[i] = err ? UINT32_MAX : (t1 - t0);
    }
    all_tests_ok = analyze_and_log("RDRAM_RND_2KB", 4, samples, NUM_TRIALS_STD) && all_tests_ok;

    /* -------------------------------------------------------------
     * TEST 4: Random 8-sector (4096 B = 4 KiB) reads to RDRAM
     * ------------------------------------------------------------- */
    prng_state = 0x456789ABu;
    for (uint32_t i = 0; i < NUM_TRIALS_STD; ++i) {
        uint32_t lba = get_random_lba();
        uint32_t t0 = TICKS_READ();
        int err = cart_card_rd_dram(rdram_buf, lba, 8);
        uint32_t t1 = TICKS_READ();
        if (err != 0 && i < 4u) {
            t64_hwtelemetry_logf("STATUS,error_rdram_rnd_4kb_fail,idx=%u,lba=%u,err=%d\n", i, lba, err);
        }
        samples[i] = err ? UINT32_MAX : (t1 - t0);
    }
    all_tests_ok = analyze_and_log("RDRAM_RND_4KB", 8, samples, NUM_TRIALS_STD) && all_tests_ok;

#if T64_SD_PROBE_ENABLE_CART_STAGING
    /* No model may occupy cart offset 32 MiB or this probe is destructive. */
    if (cart_size < SD_CART_STAGING_ADDR + 65536u) {
        t64_hwtelemetry_logf("ERROR,cart_staging_out_of_bounds\n");
        free_uncached(rdram_buf);
        return false;
    }
    /* -------------------------------------------------------------
     * TEST 5: Random 1-sector (512 B) reads to Cartridge SDRAM
     * ------------------------------------------------------------- */
    prng_state = 0x56789ABCu;
    int cart_fail_count = 0;
    for (uint32_t i = 0; i < NUM_TRIALS_STD; ++i) {
        uint32_t lba = get_random_lba();
        uint32_t t0 = TICKS_READ();
        int err = cart_card_rd_cart(SD_CART_STAGING_ADDR, lba, 1);
        uint32_t t1 = TICKS_READ();
        if (err != 0) {
            cart_fail_count++;
        }
        samples[i] = err ? UINT32_MAX : (t1 - t0);
    }
    if (cart_fail_count > 0) {
        t64_hwtelemetry_logf("STATUS,cart_sdram_write_protected,fails=%d\n", cart_fail_count);
    }
    all_tests_ok = analyze_and_log("CART_RND_512B", 1, samples, NUM_TRIALS_STD) && all_tests_ok;

    /* -------------------------------------------------------------
     * TEST 6: Random 2-sector (1024 B = 1 KiB) reads to Cartridge SDRAM
     * ------------------------------------------------------------- */
    prng_state = 0x6789ABCDu;
    for (uint32_t i = 0; i < NUM_TRIALS_STD; ++i) {
        uint32_t lba = get_random_lba();
        uint32_t t0 = TICKS_READ();
        int err = cart_card_rd_cart(SD_CART_STAGING_ADDR, lba, 2);
        uint32_t t1 = TICKS_READ();
        samples[i] = err ? UINT32_MAX : (t1 - t0);
    }
    all_tests_ok = analyze_and_log("CART_RND_1KB", 2, samples, NUM_TRIALS_STD) && all_tests_ok;

#endif /* T64_SD_PROBE_ENABLE_CART_STAGING */
    /* -------------------------------------------------------------
     * TEST 7: Sequential 1-sector (512 B) reads to RDRAM
     * ------------------------------------------------------------- */
    uint32_t seq_base_lba = SD_LBA_MIN + 1000u;
    for (uint32_t i = 0; i < NUM_TRIALS_STD; ++i) {
        uint32_t lba = seq_base_lba + i;
        uint32_t t0 = TICKS_READ();
        int err = cart_card_rd_dram(rdram_buf, lba, 1);
        uint32_t t1 = TICKS_READ();
        if (err != 0 && i < 4u) {
            t64_hwtelemetry_logf("STATUS,error_rdram_seq_512b_fail,idx=%u,lba=%u,err=%d\n", i, lba, err);
        }
        samples[i] = err ? UINT32_MAX : (t1 - t0);
    }
    all_tests_ok = analyze_and_log("RDRAM_SEQ_512B", 1, samples, NUM_TRIALS_STD) && all_tests_ok;

    /* -------------------------------------------------------------
     * TEST 8: Simulated Top-2 Engram Dual Retrieval (Back-to-back)
     * ------------------------------------------------------------- */
    prng_state = 0x789ABCDEu;
    for (uint32_t i = 0; i < NUM_TRIALS_TOP2; ++i) {
        uint32_t lba1 = get_random_lba();
        uint32_t lba2 = get_random_lba();
        uint32_t t0 = TICKS_READ();
        int err1 = cart_card_rd_dram(rdram_buf, lba1, 1);
        int err2 = cart_card_rd_dram(rdram_buf + 512, lba2, 1);
        int err = err1 || err2;
        uint32_t t1 = TICKS_READ();
        samples[i] = err ? UINT32_MAX : (t1 - t0);
    }
    all_tests_ok = analyze_and_log("TOP2_ENGRAM_SIM_512B", 2, samples, NUM_TRIALS_TOP2) && all_tests_ok;

#if T64_SD_PROBE_ENABLE_PI_STRESS
    /* Restore original PI timings even after the optional diagnostic sweep. */
    uint32_t old_pi_lat = PI_REG_DOM1_LAT;
    uint32_t old_pi_pwd = PI_REG_DOM1_PWD;
    uint32_t old_pi_pgs = PI_REG_DOM1_PGS;
    uint32_t old_pi_rls = PI_REG_DOM1_RLS;
    /* Explicit scratch-ROM only: modifies PI timing and cart staging. */
    /* -------------------------------------------------------------
     * CONTENTION TEST 9: Comprehensive PI Bus Optimization Sprint Sweep
     * ------------------------------------------------------------- */
    uint8_t *pi_dma_buf = malloc_uncached(65536u);
    if (pi_dma_buf) {
        /* Sweep 1: Boot defaults (lat=64, pwd=18, pgs=7, rls=3) */
        benchmark_pi_profile_sweep("boot_default_pwd18", 64, 18, 7, 3, pi_dma_buf);

        /* Sweep 2: Conservative fast profile (lat=5, pwd=7, pgs=15, rls=1) */
        benchmark_pi_profile_sweep("conservative_pwd7", 5, 7, 15, 1, pi_dma_buf);

        /* Sweep 3: Aggressive maximum wire rate (lat=5, pwd=5, pgs=15, rls=1) */
        benchmark_pi_profile_sweep("aggressive_pwd5", 5, 5, 15, 1, pi_dma_buf);

        /* -------------------------------------------------------------
         * CONTENTION TEST 10: Random 512B Read to Cart SDRAM during Active PI DMA
         * ------------------------------------------------------------- */
        pi_set_timing(5, 5, 15, 1);
        prng_state = 0x89ABCDEFu;
        for (uint32_t i = 0; i < NUM_TRIALS_TOP2; ++i) {
            uint32_t lba = get_random_lba();
            /* Start saturated 64 KiB PI DMA transfer */
            dma_read_async(pi_dma_buf, 0x10000000u, 65536u);
            uint32_t t0 = TICKS_READ();
            /* Concurrently issue SD card read to Cartridge SDRAM */
            int err = cart_card_rd_cart(SD_CART_STAGING_ADDR, lba, 1);
            uint32_t t1 = TICKS_READ();
            dma_wait();
            if (err != 0 && i < 4u) {
                t64_hwtelemetry_logf("STATUS,cart_rnd_contention_fail,idx=%u,lba=%u,err=%d\n", i, lba, err);
            }
            samples[i] = err ? UINT32_MAX : (t1 - t0);
        }
        all_tests_ok = analyze_and_log("CART_RND_512B_PI_CONTENTION", 1, samples, NUM_TRIALS_TOP2) && all_tests_ok;

        /* -------------------------------------------------------------
         * CONTENTION TEST 11: Random 512B Read to RDRAM during Active PI DMA
         * ------------------------------------------------------------- */
        prng_state = 0x9ABCDEF0u;
        for (uint32_t i = 0; i < NUM_TRIALS_TOP2; ++i) {
            uint32_t lba = get_random_lba();
            /* Start saturated 64 KiB PI DMA transfer */
            dma_read_async(pi_dma_buf, 0x10000000u, 65536u);
            uint32_t t0 = TICKS_READ();
            /* Concurrently issue SD card read to RDRAM */
            int err = cart_card_rd_dram(rdram_buf, lba, 1);
            uint32_t t1 = TICKS_READ();
            dma_wait();
            if (err != 0 && i < 4u) {
                t64_hwtelemetry_logf("STATUS,rdram_rnd_contention_fail,idx=%u,lba=%u,err=%d\n", i, lba, err);
            }
            samples[i] = err ? UINT32_MAX : (t1 - t0);
        }
        all_tests_ok = analyze_and_log("RDRAM_RND_512B_PI_CONTENTION", 1, samples, NUM_TRIALS_TOP2) && all_tests_ok;

        free_uncached(pi_dma_buf);
    } else {
        t64_hwtelemetry_logf("ERROR,pi_dma_buf_unavailable\n");
        all_tests_ok = false;
    }
    pi_set_timing(old_pi_lat, old_pi_pwd, old_pi_pgs, old_pi_rls);
#endif /* T64_SD_PROBE_ENABLE_PI_STRESS */

    free_uncached(rdram_buf);
    if (!all_tests_ok) {
        t64_hwtelemetry_logf("STATUS,sd_engram_probe,failed\n");
        return false;
    }
    t64_hwtelemetry_logf("STATUS,sd_engram_probe,passed\n");
    return true;
}
