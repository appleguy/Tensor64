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

#define SD_TICKS_PER_SEC 46875000ULL

/* Safe LBA range: 8192 (~4 MB offset) to 524288 (~256 MB) */
#define SD_LBA_MIN 8192u
#define SD_LBA_MAX 524288u
#define SD_LBA_SPAN (SD_LBA_MAX - SD_LBA_MIN + 1u)

/* Safe Cartridge SDRAM staging address (32 MB offset) */
#define SD_CART_STAGING_ADDR 0x02000000u

#define NUM_TRIALS_STD 100u
#define NUM_TRIALS_TOP2 50u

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

/* Simple in-place insertion sort for quantile calculation */
static void sort_u32(uint32_t *arr, uint32_t n)
{
    for (uint32_t i = 1; i < n; ++i) {
        uint32_t key = arr[i];
        int32_t j = (int32_t)i - 1;
        while (j >= 0 && arr[j] > key) {
            arr[j + 1] = arr[j];
            j--;
        }
        arr[j + 1] = key;
    }
}

typedef struct {
    const char *test_name;
    uint32_t sectors;
    uint32_t bytes;
    uint32_t trials;
    uint32_t min_ticks;
    uint32_t avg_ticks;
    uint32_t med_ticks;
    uint32_t p90_ticks;
    uint32_t p99_ticks;
    uint32_t max_ticks;
    uint32_t min_us;
    uint32_t avg_us;
    uint32_t med_us;
    uint32_t p90_us;
    uint32_t p99_us;
    uint32_t max_us;
} sd_test_result_t;

static void analyze_and_log(const char *name, uint32_t sectors, uint32_t *samples, uint32_t count)
{
    uint64_t sum_ticks = 0;
    for (uint32_t i = 0; i < count; ++i) {
        sum_ticks += samples[i];
    }
    uint32_t avg_ticks = (uint32_t)(sum_ticks / count);

    /* Sort copy for percentiles */
    uint32_t sorted[NUM_TRIALS_STD];
    memcpy(sorted, samples, count * sizeof(uint32_t));
    sort_u32(sorted, count);

    sd_test_result_t res;
    res.test_name = name;
    res.sectors = sectors;
    res.bytes = sectors * 512u;
    res.trials = count;
    res.min_ticks = sorted[0];
    res.avg_ticks = avg_ticks;
    res.med_ticks = sorted[count / 2u];
    res.p90_ticks = sorted[(count * 90u) / 100u];
    res.p99_ticks = sorted[(count * 99u) / 100u];
    res.max_ticks = sorted[count - 1u];

    res.min_us = ticks_to_us(res.min_ticks);
    res.avg_us = ticks_to_us(res.avg_ticks);
    res.med_us = ticks_to_us(res.med_ticks);
    res.p90_us = ticks_to_us(res.p90_ticks);
    res.p99_us = ticks_to_us(res.p99_ticks);
    res.max_us = ticks_to_us(res.max_ticks);

    t64_hwtelemetry_logf(
        "T64BENCH,SD_ENGRAM_STAT,test=%s,sectors=%" PRIu32 ",bytes=%" PRIu32
        ",trials=%" PRIu32 ",min_ticks=%" PRIu32 ",avg_ticks=%" PRIu32
        ",med_ticks=%" PRIu32 ",p90_ticks=%" PRIu32 ",p99_ticks=%" PRIu32
        ",max_ticks=%" PRIu32 ",min_us=%" PRIu32 ",avg_us=%" PRIu32
        ",med_us=%" PRIu32 ",p90_us=%" PRIu32 ",p99_us=%" PRIu32
        ",max_us=%" PRIu32 "\n",
        res.test_name, res.sectors, res.bytes, res.trials,
        res.min_ticks, res.avg_ticks, res.med_ticks, res.p90_ticks,
        res.p99_ticks, res.max_ticks, res.min_us, res.avg_us,
        res.med_us, res.p90_us, res.p99_us, res.max_us);

    /* Also log a sample trace (every 10th sample) for variance inspection */
    for (uint32_t s = 0; s < count; s += 10u) {
        t64_hwtelemetry_logf(
            "T64BENCH,SD_SAMPLE,test=%s,idx=%" PRIu32 ",ticks=%" PRIu32 ",us=%" PRIu32 "\n",
            name, s, samples[s], ticks_to_us(samples[s]));
    }
}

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

bool t64_sd_engram_probe_run(bool expansion_pak)
{
    t64_hwtelemetry_logf(
        "META,schema=21,kind=sd_engram_probe,ticks_per_second=%" PRIu32
        ",expansion_pak=%d,trials_std=%u,trials_top2=%u\n",
        UINT32_C(46875000), expansion_pak ? 1 : 0, NUM_TRIALS_STD, NUM_TRIALS_TOP2);

    /* 1. Detect cartridge hardware */
    int c_res = cart_init();
    if (c_res != 0) {
        t64_hwtelemetry_logf("ERROR,cart_init_failed,code=%d\n", c_res);
        return false;
    }
    t64_hwtelemetry_logf("T64BENCH,CART_INIT,cart_type=%d,cart_size=%" PRIu32 "\n", cart_type, cart_size);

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

    /* Warmup read */
    cart_card_rd_dram(rdram_buf, SD_LBA_MIN, 1);

    /* -------------------------------------------------------------
     * TEST 1: Random 1-sector (512 B) reads to RDRAM
     * ------------------------------------------------------------- */
    prng_state = 0x12345678u;
    for (uint32_t i = 0; i < NUM_TRIALS_STD; ++i) {
        uint32_t lba = get_random_lba();
        uint32_t t0 = TICKS_READ();
        int err = cart_card_rd_dram(rdram_buf, lba, 1);
        uint32_t t1 = TICKS_READ();
        if (err != 0) {
            t64_hwtelemetry_logf("STATUS,error_rdram_rnd_512b_fail,idx=%u,lba=%u,err=%d\n", i, lba, err);
        }
        samples[i] = t1 - t0;
    }
    analyze_and_log("RDRAM_RND_512B", 1, samples, NUM_TRIALS_STD);

    /* -------------------------------------------------------------
     * TEST 2: Random 2-sector (1024 B = 1 KiB) reads to RDRAM
     * ------------------------------------------------------------- */
    prng_state = 0x23456789u;
    for (uint32_t i = 0; i < NUM_TRIALS_STD; ++i) {
        uint32_t lba = get_random_lba();
        uint32_t t0 = TICKS_READ();
        int err = cart_card_rd_dram(rdram_buf, lba, 2);
        uint32_t t1 = TICKS_READ();
        if (err != 0) {
            t64_hwtelemetry_logf("STATUS,error_rdram_rnd_1kb_fail,idx=%u,lba=%u,err=%d\n", i, lba, err);
        }
        samples[i] = t1 - t0;
    }
    analyze_and_log("RDRAM_RND_1KB", 2, samples, NUM_TRIALS_STD);

    /* -------------------------------------------------------------
     * TEST 3: Random 4-sector (2048 B = 2 KiB) reads to RDRAM
     * ------------------------------------------------------------- */
    prng_state = 0x3456789Au;
    for (uint32_t i = 0; i < NUM_TRIALS_STD; ++i) {
        uint32_t lba = get_random_lba();
        uint32_t t0 = TICKS_READ();
        int err = cart_card_rd_dram(rdram_buf, lba, 4);
        uint32_t t1 = TICKS_READ();
        if (err != 0) {
            t64_hwtelemetry_logf("STATUS,error_rdram_rnd_2kb_fail,idx=%u,lba=%u,err=%d\n", i, lba, err);
        }
        samples[i] = t1 - t0;
    }
    analyze_and_log("RDRAM_RND_2KB", 4, samples, NUM_TRIALS_STD);

    /* -------------------------------------------------------------
     * TEST 4: Random 8-sector (4096 B = 4 KiB) reads to RDRAM
     * ------------------------------------------------------------- */
    prng_state = 0x456789ABu;
    for (uint32_t i = 0; i < NUM_TRIALS_STD; ++i) {
        uint32_t lba = get_random_lba();
        uint32_t t0 = TICKS_READ();
        int err = cart_card_rd_dram(rdram_buf, lba, 8);
        uint32_t t1 = TICKS_READ();
        if (err != 0) {
            t64_hwtelemetry_logf("STATUS,error_rdram_rnd_4kb_fail,idx=%u,lba=%u,err=%d\n", i, lba, err);
        }
        samples[i] = t1 - t0;
    }
    analyze_and_log("RDRAM_RND_4KB", 8, samples, NUM_TRIALS_STD);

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
        samples[i] = t1 - t0;
    }
    if (cart_fail_count > 0) {
        t64_hwtelemetry_logf("STATUS,cart_sdram_write_protected,fails=%d\n", cart_fail_count);
    }
    analyze_and_log("CART_RND_512B", 1, samples, NUM_TRIALS_STD);

    /* -------------------------------------------------------------
     * TEST 6: Random 2-sector (1024 B = 1 KiB) reads to Cartridge SDRAM
     * ------------------------------------------------------------- */
    prng_state = 0x6789ABCDu;
    for (uint32_t i = 0; i < NUM_TRIALS_STD; ++i) {
        uint32_t lba = get_random_lba();
        uint32_t t0 = TICKS_READ();
        cart_card_rd_cart(SD_CART_STAGING_ADDR, lba, 2);
        uint32_t t1 = TICKS_READ();
        samples[i] = t1 - t0;
    }
    analyze_and_log("CART_RND_1KB", 2, samples, NUM_TRIALS_STD);

    /* -------------------------------------------------------------
     * TEST 7: Sequential 1-sector (512 B) reads to RDRAM
     * ------------------------------------------------------------- */
    uint32_t seq_base_lba = SD_LBA_MIN + 1000u;
    for (uint32_t i = 0; i < NUM_TRIALS_STD; ++i) {
        uint32_t lba = seq_base_lba + i;
        uint32_t t0 = TICKS_READ();
        int err = cart_card_rd_dram(rdram_buf, lba, 1);
        uint32_t t1 = TICKS_READ();
        if (err != 0) {
            t64_hwtelemetry_logf("STATUS,error_rdram_seq_512b_fail,idx=%u,lba=%u,err=%d\n", i, lba, err);
        }
        samples[i] = t1 - t0;
    }
    analyze_and_log("RDRAM_SEQ_512B", 1, samples, NUM_TRIALS_STD);

    /* -------------------------------------------------------------
     * TEST 8: Simulated Top-2 Engram Dual Retrieval (Back-to-back)
     * ------------------------------------------------------------- */
    prng_state = 0x789ABCDEu;
    for (uint32_t i = 0; i < NUM_TRIALS_TOP2; ++i) {
        uint32_t lba1 = get_random_lba();
        uint32_t lba2 = get_random_lba();
        uint32_t t0 = TICKS_READ();
        cart_card_rd_dram(rdram_buf, lba1, 1);
        cart_card_rd_dram(rdram_buf + 512, lba2, 1);
        uint32_t t1 = TICKS_READ();
        samples[i] = t1 - t0;
    }
    analyze_and_log("TOP2_ENGRAM_SIM_512B", 2, samples, NUM_TRIALS_TOP2);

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
            if (err != 0) {
                t64_hwtelemetry_logf("STATUS,cart_rnd_contention_fail,idx=%u,lba=%u,err=%d\n", i, lba, err);
            }
            samples[i] = t1 - t0;
        }
        analyze_and_log("CART_RND_512B_PI_CONTENTION", 1, samples, NUM_TRIALS_TOP2);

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
            if (err != 0) {
                t64_hwtelemetry_logf("STATUS,rdram_rnd_contention_fail,idx=%u,lba=%u,err=%d\n", i, lba, err);
            }
            samples[i] = t1 - t0;
        }
        analyze_and_log("RDRAM_RND_512B_PI_CONTENTION", 1, samples, NUM_TRIALS_TOP2);

        free_uncached(pi_dma_buf);
    }

    free_uncached(rdram_buf);
    t64_hwtelemetry_logf("STATUS,sd_engram_probe,passed\n");
    return true;
}
