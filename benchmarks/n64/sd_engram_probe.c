#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <libdragon.h>
#include "common/t64_pwd0.h"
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

/* Engram table: 35.65 MB = 37,381,632 B = 73,011 sectors of 512B */
#define ENGRAM_TABLE_SECTORS 73011u

/* Standard profile trial counts */
#define NUM_TRIALS_STD 1000u
#define NUM_TRIALS_TOP2 1000u
#define NUM_TRIALS_CONTENTION 1000u
#define NUM_TRIALS_TOKEN_STEP 15u

#define STREAM_FFN_SMALL_BYTES 1585152u /* 1.51 MiB, one 512->2048->512 SwiGLU bank */
#define STREAM_FFN_LARGE_BYTES 3170304u /* 3.02 MiB, one 512->4096->512 SwiGLU bank */
#define PI_CHUNK_SIZE 65536u            /* 64 KiB streaming slab */

/* PI hardware registers */
#define PI_REG_STATUS   (*(volatile uint32_t *)0xA4600010u)
#define PI_REG_DOM1_LAT (*(volatile uint32_t *)0xA4600014u)
#define PI_REG_DOM1_PWD (*(volatile uint32_t *)0xA4600018u)
#define PI_REG_DOM1_PGS (*(volatile uint32_t *)0xA460001Cu)
#define PI_REG_DOM1_RLS (*(volatile uint32_t *)0xA4600020u)

#ifndef T64_SD_PROBE_VERIFIED_LAST_LBA
#define T64_SD_PROBE_VERIFIED_LAST_LBA 0u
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

static uint32_t get_random_engram_lba(void)
{
    return SD_LBA_MIN + (prng_next() % ENGRAM_TABLE_SECTORS);
}

static uint32_t ticks_to_us(uint32_t ticks)
{
    return (uint32_t)(((uint64_t)ticks * 1000000ULL) / SD_TICKS_PER_SEC);
}

static bool pi_set_timing(uint32_t lat, uint32_t pwd, uint32_t pgs, uint32_t rls)
{
    while (PI_REG_STATUS & 3u) {}
    if (pwd == 0u && !t64_pwd0_enable_or_boot()) { t64_hwtelemetry_logf("ERROR,pi_pwd0_arm_failed\n"); return false; }
    if (pwd == 0u) { /* helper already set PWD0 window */ return true; }
    PI_REG_DOM1_LAT = lat;
    PI_REG_DOM1_PWD = pwd;
    PI_REG_DOM1_PGS = pgs;
    PI_REG_DOM1_RLS = rls;
    return true;
}

static bool analyze_and_log(const char *name, uint32_t sectors,
                            const uint32_t *samples, uint32_t count)
{
    uint32_t scratch[NUM_TRIALS_STD];
    t64_sd_stats_t st;
    if (!t64_sd_stats(samples, count, scratch, &st)) {
        t64_hwtelemetry_logf("ERROR,sd_no_successes,test=%s,attempts=%" PRIu32 "\n",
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
    debugf(
        "SD_ENGRAM_STAT: %s (%" PRIu32 " sect, %" PRIu32 " B): p50=%" PRIu32 " us, p95=%" PRIu32 " us, p99=%" PRIu32 " us, avg=%" PRIu32 " us\n",
        name, sectors, sectors * 512u, ticks_to_us(st.p50_ticks),
        ticks_to_us(st.p95_ticks), ticks_to_us(st.p99_ticks), ticks_to_us(st.mean_ticks));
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

/* Measure pure FFN PI DMA streaming from Cartridge SDRAM (0x10000000u) to pi_buf */
static uint32_t measure_streamed_ffn_alone(uint8_t *pi_buf, uint32_t total_bytes)
{
    uint32_t t0 = TICKS_READ();
    uint32_t transferred = 0;
    while (transferred < total_bytes) {
        uint32_t chunk = total_bytes - transferred;
        if (chunk > PI_CHUNK_SIZE) chunk = PI_CHUNK_SIZE;
        dma_read_async(pi_buf, 0x10000000u + (transferred % 0x00100000u), chunk);
        dma_wait();
        transferred += chunk;
    }
    return TICKS_READ() - t0;
}

/* Measure H random independent 512 B sector reads across the 35.65 MB Engram table */
static uint32_t measure_sd_rnd_engram_alone(uint8_t *rdram_buf, uint32_t H)
{
    uint32_t t0 = TICKS_READ();
    for (uint32_t h = 0; h < H; ++h) {
        uint32_t lba = get_random_engram_lba();
        uint32_t buf_off = (h % 120u) * 512u;
        cart_card_rd_dram(rdram_buf + buf_off, lba, 1);
    }
    return TICKS_READ() - t0;
}

/* Measure contiguous cluster read of 'sectors' count across 35.65 MB Engram table */
static uint32_t measure_sd_cluster_alone(uint8_t *rdram_buf, uint32_t sectors)
{
    uint32_t lba = get_random_engram_lba();
    if (lba + sectors > SD_LBA_MIN + ENGRAM_TABLE_SECTORS) {
        lba = SD_LBA_MIN + ENGRAM_TABLE_SECTORS - sectors;
    }
    uint32_t t0 = TICKS_READ();
    cart_card_rd_dram(rdram_buf, lba, sectors);
    return TICKS_READ() - t0;
}

/* Measure multi-cluster / binned layout: num_bins reads of sec_per_bin across 35.65 MB table */
static uint32_t measure_sd_binned_alone(uint8_t *rdram_buf, uint32_t num_bins, uint32_t sec_per_bin)
{
    uint32_t t0 = TICKS_READ();
    for (uint32_t b = 0; b < num_bins; ++b) {
        uint32_t lba = get_random_engram_lba();
        if (lba + sec_per_bin > SD_LBA_MIN + ENGRAM_TABLE_SECTORS) {
            lba = SD_LBA_MIN + ENGRAM_TABLE_SECTORS - sec_per_bin;
        }
        uint32_t buf_off = (b % 60u) * 1024u;
        cart_card_rd_dram(rdram_buf + buf_off, lba, sec_per_bin);
    }
    return TICKS_READ() - t0;
}

/* Sequential Interleaved FFN PI DMA with H random SD sector reads */
static uint32_t measure_ffn_sd_seq_rnd(uint8_t *pi_buf, uint32_t total_bytes,
                                       uint8_t *rdram_buf, uint32_t H)
{
    uint32_t num_chunks = (total_bytes + PI_CHUNK_SIZE - 1u) / PI_CHUNK_SIZE;
    uint32_t t0 = TICKS_READ();
    uint32_t transferred = 0;
    uint32_t h_done = 0;

    for (uint32_t c = 0; c < num_chunks; ++c) {
        uint32_t chunk = total_bytes - transferred;
        if (chunk > PI_CHUNK_SIZE) chunk = PI_CHUNK_SIZE;
        dma_read_async(pi_buf, 0x10000000u + (transferred % 0x00100000u), chunk);
        dma_wait();
        transferred += chunk;

        /* Issue proportionate SD reads for this chunk sequentially */
        uint32_t h_target = ((c + 1u) * H) / num_chunks;
        while (h_done < h_target) {
            uint32_t lba = get_random_engram_lba();
            uint32_t buf_off = (h_done % 120u) * 512u;
            cart_card_rd_dram(rdram_buf + buf_off, lba, 1);
            h_done++;
        }
    }
    while (h_done < H) {
        uint32_t lba = get_random_engram_lba();
        uint32_t buf_off = (h_done % 120u) * 512u;
        cart_card_rd_dram(rdram_buf + buf_off, lba, 1);
        h_done++;
    }
    return TICKS_READ() - t0;
}

/* Truly Concurrent Interleaved FFN PI DMA with H random SD sector reads */
static uint32_t measure_ffn_sd_conc_rnd(uint8_t *pi_buf, uint32_t total_bytes,
                                        uint8_t *rdram_buf, uint32_t H)
{
    uint32_t num_chunks = (total_bytes + PI_CHUNK_SIZE - 1u) / PI_CHUNK_SIZE;
    uint32_t t0 = TICKS_READ();
    uint32_t transferred = 0;
    uint32_t h_done = 0;

    for (uint32_t c = 0; c < num_chunks; ++c) {
        uint32_t chunk = total_bytes - transferred;
        if (chunk > PI_CHUNK_SIZE) chunk = PI_CHUNK_SIZE;
        /* Start PI DMA chunk asynchronously */
        dma_read_async(pi_buf, 0x10000000u + (transferred % 0x00100000u), chunk);

        /* Immediately issue SD reads concurrently without waiting */
        uint32_t h_target = ((c + 1u) * H) / num_chunks;
        while (h_done < h_target) {
            uint32_t lba = get_random_engram_lba();
            uint32_t buf_off = (h_done % 120u) * 512u;
            cart_card_rd_dram(rdram_buf + buf_off, lba, 1);
            h_done++;
        }

        /* Wait for PI DMA chunk completion */
        dma_wait();
        transferred += chunk;
    }
    while (h_done < H) {
        uint32_t lba = get_random_engram_lba();
        uint32_t buf_off = (h_done % 120u) * 512u;
        cart_card_rd_dram(rdram_buf + buf_off, lba, 1);
        h_done++;
    }
    return TICKS_READ() - t0;
}

/* Sequential Interleaved FFN PI DMA with clustered sector read */
static uint32_t measure_ffn_sd_seq_cluster(uint8_t *pi_buf, uint32_t total_bytes,
                                           uint8_t *rdram_buf, uint32_t sectors)
{
    uint32_t num_chunks = (total_bytes + PI_CHUNK_SIZE - 1u) / PI_CHUNK_SIZE;
    uint32_t t0 = TICKS_READ();
    uint32_t transferred = 0;
    bool sd_done = false;

    for (uint32_t c = 0; c < num_chunks; ++c) {
        uint32_t chunk = total_bytes - transferred;
        if (chunk > PI_CHUNK_SIZE) chunk = PI_CHUNK_SIZE;
        dma_read_async(pi_buf, 0x10000000u + (transferred % 0x00100000u), chunk);
        dma_wait();
        transferred += chunk;

        if (!sd_done && c == (num_chunks / 2u)) {
            uint32_t lba = get_random_engram_lba();
            if (lba + sectors > SD_LBA_MIN + ENGRAM_TABLE_SECTORS) {
                lba = SD_LBA_MIN + ENGRAM_TABLE_SECTORS - sectors;
            }
            cart_card_rd_dram(rdram_buf, lba, sectors);
            sd_done = true;
        }
    }
    if (!sd_done) {
        uint32_t lba = get_random_engram_lba();
        if (lba + sectors > SD_LBA_MIN + ENGRAM_TABLE_SECTORS) {
            lba = SD_LBA_MIN + ENGRAM_TABLE_SECTORS - sectors;
        }
        cart_card_rd_dram(rdram_buf, lba, sectors);
    }
    return TICKS_READ() - t0;
}

/* Truly Concurrent Interleaved FFN PI DMA with clustered sector read */
static uint32_t measure_ffn_sd_conc_cluster(uint8_t *pi_buf, uint32_t total_bytes,
                                            uint8_t *rdram_buf, uint32_t sectors)
{
    uint32_t num_chunks = (total_bytes + PI_CHUNK_SIZE - 1u) / PI_CHUNK_SIZE;
    uint32_t t0 = TICKS_READ();
    uint32_t transferred = 0;
    bool sd_done = false;

    for (uint32_t c = 0; c < num_chunks; ++c) {
        uint32_t chunk = total_bytes - transferred;
        if (chunk > PI_CHUNK_SIZE) chunk = PI_CHUNK_SIZE;
        /* Start PI DMA chunk asynchronously */
        dma_read_async(pi_buf, 0x10000000u + (transferred % 0x00100000u), chunk);

        /* Concurrently issue clustered SD read at midway chunk */
        if (!sd_done && c == (num_chunks / 2u)) {
            uint32_t lba = get_random_engram_lba();
            if (lba + sectors > SD_LBA_MIN + ENGRAM_TABLE_SECTORS) {
                lba = SD_LBA_MIN + ENGRAM_TABLE_SECTORS - sectors;
            }
            cart_card_rd_dram(rdram_buf, lba, sectors);
            sd_done = true;
        }

        dma_wait();
        transferred += chunk;
    }
    if (!sd_done) {
        uint32_t lba = get_random_engram_lba();
        if (lba + sectors > SD_LBA_MIN + ENGRAM_TABLE_SECTORS) {
            lba = SD_LBA_MIN + ENGRAM_TABLE_SECTORS - sectors;
        }
        cart_card_rd_dram(rdram_buf, lba, sectors);
    }
    return TICKS_READ() - t0;
}

bool t64_sd_engram_probe_run(bool expansion_pak)
{
    t64_hwtelemetry_logf(
        "META,schema=23,kind=sd_engram_probe,ticks_per_second=%" PRIu32
        ",expansion_pak=%d,trials_std=%u,trials_top2=%u\n",
        UINT32_C(46875000), expansion_pak ? 1 : 0, NUM_TRIALS_STD, NUM_TRIALS_TOP2);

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

    /* Save boot PI timing and set PWD0 timing for ALL benchmark sections */
    uint32_t old_pi_lat = PI_REG_DOM1_LAT;
    uint32_t old_pi_pwd = PI_REG_DOM1_PWD;
    uint32_t old_pi_pgs = PI_REG_DOM1_PGS;
    uint32_t old_pi_rls = PI_REG_DOM1_RLS;
    if (!pi_set_timing(40, 0, 15, 0)) { t64_hwtelemetry_logf("STATUS,pi_timing_set,failed,pwd0_arm\n"); return false; }
    t64_hwtelemetry_logf("STATUS,pi_timing_set,lat=%u,pwd=%u,pgs=%u,rls=%u\n", PI_REG_DOM1_LAT & 0xFFu, PI_REG_DOM1_PWD & 0xFFu, PI_REG_DOM1_PGS & 0xFu, PI_REG_DOM1_RLS & 0x3u);
    debugf("PI timing configured: lat=40, pwd=0, pgs=15, rls=0 (PWD0) for all sections\n");

    /* Allocate uncached 64 KiB RDRAM transfer buffer & 64 KiB PI DMA buffer */
    uint8_t *rdram_buf = malloc_uncached(65536u);
    uint8_t *pi_dma_buf = malloc_uncached(65536u);
    uint32_t *samples = malloc(NUM_TRIALS_STD * sizeof(uint32_t));

    if (!rdram_buf || !pi_dma_buf || !samples) {
        t64_hwtelemetry_logf("ERROR,malloc_buffers_failed\n");
        if (rdram_buf) free_uncached(rdram_buf);
        if (pi_dma_buf) free_uncached(pi_dma_buf);
        if (samples) free(samples);
        pi_set_timing(old_pi_lat, old_pi_pwd, old_pi_pgs, old_pi_rls);
        return false;
    }

    /* 3. Validate MBR and partition geometry */
    if (cart_card_rd_dram(rdram_buf, 0u, 1u) != 0) {
        t64_hwtelemetry_logf("ERROR,sd_lba0_read_failed\n");
        free_uncached(rdram_buf);
        free_uncached(pi_dma_buf);
        free(samples);
        pi_set_timing(old_pi_lat, old_pi_pwd, old_pi_pgs, old_pi_rls);
        return false;
    }
    t64_sd_geometry_t geometry;
    if (!t64_sd_geometry_from_sector0(
            rdram_buf, SD_LBA_MIN, SD_LBA_MAX + 256u, &geometry)) {
        t64_hwtelemetry_logf(
            "ERROR,sd_layout_not_verified,required_first=%u,required_last=%u\n",
            SD_LBA_MIN, SD_LBA_MAX + 256u);
        free_uncached(rdram_buf);
        free_uncached(pi_dma_buf);
        free(samples);
        pi_set_timing(old_pi_lat, old_pi_pwd, old_pi_pgs, old_pi_rls);
        return false;
    }
    if (T64_SD_PROBE_VERIFIED_LAST_LBA &&
        T64_SD_PROBE_VERIFIED_LAST_LBA < SD_LBA_MAX + 256u) {
        t64_hwtelemetry_logf("ERROR,sd_compiled_capacity_bound_too_small\n");
        free_uncached(rdram_buf);
        free_uncached(pi_dma_buf);
        free(samples);
        pi_set_timing(old_pi_lat, old_pi_pwd, old_pi_pgs, old_pi_rls);
        return false;
    }
    t64_hwtelemetry_logf(
        "T64BENCH,SD_GEOMETRY,layout=%u,start_lba=%u,last_lba=%u,declared_sectors=%u\n",
        geometry.layout, geometry.partition_first_lba,
        geometry.partition_last_lba, geometry.declared_sectors);
    t64_hwtelemetry_logf("STATUS,sd_geometry,validated\n");

    /* 4. Independent byte-for-byte re-read verification */
    uint8_t *verify = malloc_uncached(4096u);
    if (!verify) {
        t64_hwtelemetry_logf("ERROR,sd_integrity_buffer_unavailable\n");
        free_uncached(rdram_buf);
        free_uncached(pi_dma_buf);
        free(samples);
        pi_set_timing(old_pi_lat, old_pi_pwd, old_pi_pgs, old_pi_rls);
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
        free_uncached(pi_dma_buf);
        free(samples);
        pi_set_timing(old_pi_lat, old_pi_pwd, old_pi_pgs, old_pi_rls);
        return false;
    }
    t64_hwtelemetry_logf("STATUS,sd_repeat_read,passed\n");

    /* Warmup read */
    if (cart_card_rd_dram(rdram_buf, SD_LBA_MIN, 1) != 0) {
        t64_hwtelemetry_logf("ERROR,sd_warmup_failed\n");
        free_uncached(rdram_buf);
        free_uncached(pi_dma_buf);
        free(samples);
        pi_set_timing(old_pi_lat, old_pi_pwd, old_pi_pgs, old_pi_rls);
        return false;
    }

    /* -------------------------------------------------------------
     * SECTION 1: Standard Schema-23 Uncontended Profiles at PWD=5 (1000 trials each)
     * ------------------------------------------------------------- */
    debugf("\n--- SECTION 1: UNCONTENDED SD BENCHMARK AT PWD=5 (1000 trials each) ---\n");

    /* TEST 1: Random 1-sector (512 B) reads */
    prng_state = 0x12345678u;
    for (uint32_t i = 0; i < NUM_TRIALS_STD; ++i) {
        uint32_t lba = get_random_lba();
        uint32_t t0 = TICKS_READ();
        int err = cart_card_rd_dram(rdram_buf, lba, 1);
        uint32_t t1 = TICKS_READ();
        samples[i] = err ? UINT32_MAX : (t1 - t0);
    }
    all_tests_ok = analyze_and_log("RDRAM_RND_512B", 1, samples, NUM_TRIALS_STD) && all_tests_ok;

    /* TEST 2: Random 2-sector (1024 B = 1 KiB) reads */
    prng_state = 0x23456789u;
    for (uint32_t i = 0; i < NUM_TRIALS_STD; ++i) {
        uint32_t lba = get_random_lba();
        uint32_t t0 = TICKS_READ();
        int err = cart_card_rd_dram(rdram_buf, lba, 2);
        uint32_t t1 = TICKS_READ();
        samples[i] = err ? UINT32_MAX : (t1 - t0);
    }
    all_tests_ok = analyze_and_log("RDRAM_RND_1KB", 2, samples, NUM_TRIALS_STD) && all_tests_ok;

    /* TEST 3: Random 4-sector (2048 B = 2 KiB) reads */
    prng_state = 0x3456789Au;
    for (uint32_t i = 0; i < NUM_TRIALS_STD; ++i) {
        uint32_t lba = get_random_lba();
        uint32_t t0 = TICKS_READ();
        int err = cart_card_rd_dram(rdram_buf, lba, 4);
        uint32_t t1 = TICKS_READ();
        samples[i] = err ? UINT32_MAX : (t1 - t0);
    }
    all_tests_ok = analyze_and_log("RDRAM_RND_2KB", 4, samples, NUM_TRIALS_STD) && all_tests_ok;

    /* TEST 4: Random 8-sector (4096 B = 4 KiB) reads */
    prng_state = 0x456789ABu;
    for (uint32_t i = 0; i < NUM_TRIALS_STD; ++i) {
        uint32_t lba = get_random_lba();
        uint32_t t0 = TICKS_READ();
        int err = cart_card_rd_dram(rdram_buf, lba, 8);
        uint32_t t1 = TICKS_READ();
        samples[i] = err ? UINT32_MAX : (t1 - t0);
    }
    all_tests_ok = analyze_and_log("RDRAM_RND_4KB", 8, samples, NUM_TRIALS_STD) && all_tests_ok;

    /* TEST 5: Sequential 1-sector (512 B) reads */
    uint32_t seq_base_lba = SD_LBA_MIN + 1000u;
    for (uint32_t i = 0; i < NUM_TRIALS_STD; ++i) {
        uint32_t lba = seq_base_lba + i;
        uint32_t t0 = TICKS_READ();
        int err = cart_card_rd_dram(rdram_buf, lba, 1);
        uint32_t t1 = TICKS_READ();
        samples[i] = err ? UINT32_MAX : (t1 - t0);
    }
    all_tests_ok = analyze_and_log("RDRAM_SEQ_512B", 1, samples, NUM_TRIALS_STD) && all_tests_ok;

    /* TEST 6: Simulated Top-2 Engram Dual Retrieval */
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

    /* -------------------------------------------------------------
     * SECTION 2: Sector-Aligned Batches Covering 34 B INT4 Rows at PWD=5 (1000 trials each)
     * ------------------------------------------------------------- */
    debugf("\n--- SECTION 2: SECTOR-ALIGNED BATCHES AT PWD=5 (34B INT4 ROWS) ---\n");

    /* TEST 7: Random 3-sector (1536 B, holds 45 rows, covering H=32 & H=37) */
    prng_state = 0x56789ABCu;
    for (uint32_t i = 0; i < NUM_TRIALS_STD; ++i) {
        uint32_t lba = get_random_lba();
        uint32_t t0 = TICKS_READ();
        int err = cart_card_rd_dram(rdram_buf, lba, 3);
        uint32_t t1 = TICKS_READ();
        samples[i] = err ? UINT32_MAX : (t1 - t0);
    }
    all_tests_ok = analyze_and_log("RDRAM_RND_3SECT", 3, samples, NUM_TRIALS_STD) && all_tests_ok;

    /* TEST 8: Random 7-sector (3584 B, holds 105 rows, covering H=101) */
    prng_state = 0x6789ABCDu;
    for (uint32_t i = 0; i < NUM_TRIALS_STD; ++i) {
        uint32_t lba = get_random_lba();
        uint32_t t0 = TICKS_READ();
        int err = cart_card_rd_dram(rdram_buf, lba, 7);
        uint32_t t1 = TICKS_READ();
        samples[i] = err ? UINT32_MAX : (t1 - t0);
    }
    all_tests_ok = analyze_and_log("RDRAM_RND_7SECT", 7, samples, NUM_TRIALS_STD) && all_tests_ok;

    /* TEST 9: Random 32-sector (16384 B = 16 KiB, holds 481 rows) */
    prng_state = 0x89ABCDEFu;
    for (uint32_t i = 0; i < NUM_TRIALS_STD; ++i) {
        uint32_t lba = get_random_lba();
        uint32_t t0 = TICKS_READ();
        int err = cart_card_rd_dram(rdram_buf, lba, 32);
        uint32_t t1 = TICKS_READ();
        samples[i] = err ? UINT32_MAX : (t1 - t0);
    }
    all_tests_ok = analyze_and_log("RDRAM_RND_16KB", 32, samples, NUM_TRIALS_STD) && all_tests_ok;

    /* -------------------------------------------------------------
     * SECTION 3: Microsecond-Resolution Contention & Concurrency Tests at PWD=5
     * ------------------------------------------------------------- */
    debugf("\n--- SECTION 3: PI DMA CONTENTION & CONCURRENCY TESTS (PWD0) ---\n");

    /* TEST 10: 64 KiB PI DMA from Cartridge SDRAM alone */
    for (uint32_t i = 0; i < NUM_TRIALS_CONTENTION; ++i) {
        uint32_t t0 = TICKS_READ();
        dma_read_async(pi_dma_buf, 0x10000000u, 65536u);
        dma_wait();
        uint32_t t1 = TICKS_READ();
        samples[i] = t1 - t0;
    }
    all_tests_ok = analyze_and_log("PI_DMA_64KB_ALONE", 128, samples, NUM_TRIALS_CONTENTION) && all_tests_ok;

    /* TEST 11: Sequential 64 KiB PI DMA then 512B SD read */
    prng_state = 0x9ABCDEF0u;
    for (uint32_t i = 0; i < NUM_TRIALS_CONTENTION; ++i) {
        uint32_t lba = get_random_engram_lba();
        uint32_t t0 = TICKS_READ();
        dma_read_async(pi_dma_buf, 0x10000000u, 65536u);
        dma_wait();
        int err = cart_card_rd_dram(rdram_buf, lba, 1);
        uint32_t t1 = TICKS_READ();
        samples[i] = err ? UINT32_MAX : (t1 - t0);
    }
    all_tests_ok = analyze_and_log("RDRAM_SEQ_DMA_SD_512B", 1, samples, NUM_TRIALS_CONTENTION) && all_tests_ok;

    /* TEST 12: Truly Concurrent Issue: 64 KiB PI DMA + 512B SD read (Total Duration) */
    prng_state = 0x9ABCDEF1u;
    for (uint32_t i = 0; i < NUM_TRIALS_CONTENTION; ++i) {
        uint32_t lba = get_random_engram_lba();
        uint32_t t0 = TICKS_READ();
        dma_read_async(pi_dma_buf, 0x10000000u, 65536u);
        int err = cart_card_rd_dram(rdram_buf, lba, 1);
        dma_wait();
        uint32_t t1 = TICKS_READ();
        samples[i] = err ? UINT32_MAX : (t1 - t0);
    }
    all_tests_ok = analyze_and_log("RDRAM_CONC_DMA_SD_512B", 1, samples, NUM_TRIALS_CONTENTION) && all_tests_ok;

    /* TEST 13: SD read latency measured while 64 KiB PI DMA was launched in-flight */
    prng_state = 0x9ABCDEF2u;
    for (uint32_t i = 0; i < NUM_TRIALS_CONTENTION; ++i) {
        uint32_t lba = get_random_engram_lba();
        dma_read_async(pi_dma_buf, 0x10000000u, 65536u);
        uint32_t tsd0 = TICKS_READ();
        int err = cart_card_rd_dram(rdram_buf, lba, 1);
        uint32_t tsd1 = TICKS_READ();
        dma_wait();
        samples[i] = err ? UINT32_MAX : (tsd1 - tsd0);
    }
    all_tests_ok = analyze_and_log("RDRAM_SD_DURING_DMA_512B", 1, samples, NUM_TRIALS_CONTENTION) && all_tests_ok;

    /* TEST 14: Sequential 64 KiB PI DMA then 1024B (2 sectors) SD read */
    prng_state = 0xABCDEF01u;
    for (uint32_t i = 0; i < NUM_TRIALS_CONTENTION; ++i) {
        uint32_t lba = get_random_engram_lba();
        uint32_t t0 = TICKS_READ();
        dma_read_async(pi_dma_buf, 0x10000000u, 65536u);
        dma_wait();
        int err = cart_card_rd_dram(rdram_buf, lba, 2);
        uint32_t t1 = TICKS_READ();
        samples[i] = err ? UINT32_MAX : (t1 - t0);
    }
    all_tests_ok = analyze_and_log("RDRAM_SEQ_DMA_SD_1KB", 2, samples, NUM_TRIALS_CONTENTION) && all_tests_ok;

    /* TEST 15: Truly Concurrent Issue: 64 KiB PI DMA + 1024B SD read (Total Duration) */
    prng_state = 0xABCDEF02u;
    for (uint32_t i = 0; i < NUM_TRIALS_CONTENTION; ++i) {
        uint32_t lba = get_random_engram_lba();
        uint32_t t0 = TICKS_READ();
        dma_read_async(pi_dma_buf, 0x10000000u, 65536u);
        int err = cart_card_rd_dram(rdram_buf, lba, 2);
        dma_wait();
        uint32_t t1 = TICKS_READ();
        samples[i] = err ? UINT32_MAX : (t1 - t0);
    }
    all_tests_ok = analyze_and_log("RDRAM_CONC_DMA_SD_1KB", 2, samples, NUM_TRIALS_CONTENTION) && all_tests_ok;

    /* TEST 16: Sequential 64 KiB PI DMA then 4096B (8 sectors) SD read */
    prng_state = 0xBCDEF012u;
    for (uint32_t i = 0; i < NUM_TRIALS_CONTENTION; ++i) {
        uint32_t lba = get_random_engram_lba();
        uint32_t t0 = TICKS_READ();
        dma_read_async(pi_dma_buf, 0x10000000u, 65536u);
        dma_wait();
        int err = cart_card_rd_dram(rdram_buf, lba, 8);
        uint32_t t1 = TICKS_READ();
        samples[i] = err ? UINT32_MAX : (t1 - t0);
    }
    all_tests_ok = analyze_and_log("RDRAM_SEQ_DMA_SD_4KB", 8, samples, NUM_TRIALS_CONTENTION) && all_tests_ok;

    /* TEST 17: Truly Concurrent Issue: 64 KiB PI DMA + 4096B SD read (Total Duration) */
    prng_state = 0xBCDEF013u;
    for (uint32_t i = 0; i < NUM_TRIALS_CONTENTION; ++i) {
        uint32_t lba = get_random_engram_lba();
        uint32_t t0 = TICKS_READ();
        dma_read_async(pi_dma_buf, 0x10000000u, 65536u);
        int err = cart_card_rd_dram(rdram_buf, lba, 8);
        dma_wait();
        uint32_t t1 = TICKS_READ();
        samples[i] = err ? UINT32_MAX : (t1 - t0);
    }
    all_tests_ok = analyze_and_log("RDRAM_CONC_DMA_SD_4KB", 8, samples, NUM_TRIALS_CONTENTION) && all_tests_ok;

    /* -------------------------------------------------------------
     * SECTION 4: Token-Step Streamed-FFN PI DMA Overlap Benchmark across >=35.65 MB Table
     * ------------------------------------------------------------- */
    debugf("\n--- SECTION 4: TOKEN-STEP STREAMED-FFN OVERLAP BENCHMARK (>=35.65 MB TABLE) ---\n");

    const uint32_t FFN_SIZES[2] = {STREAM_FFN_SMALL_BYTES, STREAM_FFN_LARGE_BYTES};
    const uint32_t LOOKUP_COUNTS[4] = {8u, 32u, 37u, 101u};
    const uint32_t CLUSTER_SECTORS[4] = {1u, 3u, 3u, 7u}; /* 1 cluster covering H rows */
    const uint32_t BINNED_COUNTS[4] = {2u, 4u, 4u, 4u};    /* Bins for multi-cluster layout */
    const uint32_t BINNED_SECTORS[4] = {1u, 1u, 1u, 2u};   /* Sectors per bin */

    for (int f_idx = 0; f_idx < 2; ++f_idx) {
        uint32_t ffn_bytes = FFN_SIZES[f_idx];

        /* Measure pure FFN PI DMA alone baseline */
        uint64_t ffn_alone_sum = 0;
        uint32_t ffn_alone_min = UINT32_MAX;
        uint32_t ffn_alone_max = 0;
        for (uint32_t tr = 0; tr < NUM_TRIALS_TOKEN_STEP; ++tr) {
            uint32_t dt = measure_streamed_ffn_alone(pi_dma_buf, ffn_bytes);
            ffn_alone_sum += dt;
            if (dt < ffn_alone_min) ffn_alone_min = dt;
            if (dt > ffn_alone_max) ffn_alone_max = dt;
        }
        uint32_t ffn_alone_avg = (uint32_t)(ffn_alone_sum / NUM_TRIALS_TOKEN_STEP);
        t64_hwtelemetry_logf(
            "T64BENCH,SD_FFN_BASELINE,bytes=%" PRIu32 ",trials=%u,min_ticks=%" PRIu32
            ",avg_ticks=%" PRIu32 ",max_ticks=%" PRIu32 ",avg_us=%" PRIu32 "\n",
            ffn_bytes, NUM_TRIALS_TOKEN_STEP, ffn_alone_min, ffn_alone_avg,
            ffn_alone_max, ticks_to_us(ffn_alone_avg)
        );
        debugf("FFN BASELINE: %" PRIu32 " B: avg=%" PRIu32 " us (%.2f ms, %.2f MB/s)\n",
               ffn_bytes, ticks_to_us(ffn_alone_avg),
               ticks_to_us(ffn_alone_avg) / 1000.0f,
               ((float)ffn_bytes / (ticks_to_us(ffn_alone_avg) / 1000000.0f)) / (1024.0f * 1024.0f));

        for (int h_idx = 0; h_idx < 4; ++h_idx) {
            uint32_t H = LOOKUP_COUNTS[h_idx];
            uint32_t cluster_sec = CLUSTER_SECTORS[h_idx];
            uint32_t binned_bins = BINNED_COUNTS[h_idx];
            uint32_t binned_sec = BINNED_SECTORS[h_idx];

            uint64_t sd_rnd_sum = 0, sd_cluster_sum = 0, sd_binned_sum = 0;
            uint64_t step_seq_rnd_sum = 0, step_conc_rnd_sum = 0;
            uint64_t step_seq_cluster_sum = 0, step_conc_cluster_sum = 0;

            for (uint32_t tr = 0; tr < NUM_TRIALS_TOKEN_STEP; ++tr) {
                uint32_t t_sd_rnd = measure_sd_rnd_engram_alone(rdram_buf, H);
                uint32_t t_sd_cluster = measure_sd_cluster_alone(rdram_buf, cluster_sec);
                uint32_t t_sd_binned = measure_sd_binned_alone(rdram_buf, binned_bins, binned_sec);

                uint32_t t_seq_rnd = measure_ffn_sd_seq_rnd(pi_dma_buf, ffn_bytes, rdram_buf, H);
                uint32_t t_conc_rnd = measure_ffn_sd_conc_rnd(pi_dma_buf, ffn_bytes, rdram_buf, H);
                uint32_t t_seq_cluster = measure_ffn_sd_seq_cluster(pi_dma_buf, ffn_bytes, rdram_buf, cluster_sec);
                uint32_t t_conc_cluster = measure_ffn_sd_conc_cluster(pi_dma_buf, ffn_bytes, rdram_buf, cluster_sec);

                sd_rnd_sum += t_sd_rnd;
                sd_cluster_sum += t_sd_cluster;
                sd_binned_sum += t_sd_binned;
                step_seq_rnd_sum += t_seq_rnd;
                step_conc_rnd_sum += t_conc_rnd;
                step_seq_cluster_sum += t_seq_cluster;
                step_conc_cluster_sum += t_conc_cluster;
            }

            uint32_t sd_rnd_avg = (uint32_t)(sd_rnd_sum / NUM_TRIALS_TOKEN_STEP);
            uint32_t sd_cluster_avg = (uint32_t)(sd_cluster_sum / NUM_TRIALS_TOKEN_STEP);
            uint32_t sd_binned_avg = (uint32_t)(sd_binned_sum / NUM_TRIALS_TOKEN_STEP);
            uint32_t step_seq_rnd_avg = (uint32_t)(step_seq_rnd_sum / NUM_TRIALS_TOKEN_STEP);
            uint32_t step_conc_rnd_avg = (uint32_t)(step_conc_rnd_sum / NUM_TRIALS_TOKEN_STEP);
            uint32_t step_seq_cluster_avg = (uint32_t)(step_seq_cluster_sum / NUM_TRIALS_TOKEN_STEP);
            uint32_t step_conc_cluster_avg = (uint32_t)(step_conc_cluster_sum / NUM_TRIALS_TOKEN_STEP);

            uint32_t added_seq_rnd_ticks = (step_seq_rnd_avg > ffn_alone_avg) ? (step_seq_rnd_avg - ffn_alone_avg) : 0;
            uint32_t added_conc_rnd_ticks = (step_conc_rnd_avg > ffn_alone_avg) ? (step_conc_rnd_avg - ffn_alone_avg) : 0;
            uint32_t added_seq_cluster_ticks = (step_seq_cluster_avg > ffn_alone_avg) ? (step_seq_cluster_avg - ffn_alone_avg) : 0;
            uint32_t added_conc_cluster_ticks = (step_conc_cluster_avg > ffn_alone_avg) ? (step_conc_cluster_avg - ffn_alone_avg) : 0;

            uint32_t ffn_us = ticks_to_us(ffn_alone_avg);
            uint32_t sd_rnd_us = ticks_to_us(sd_rnd_avg);
            uint32_t sd_cluster_us = ticks_to_us(sd_cluster_avg);
            uint32_t sd_binned_us = ticks_to_us(sd_binned_avg);

            uint32_t step_seq_rnd_us = ticks_to_us(step_seq_rnd_avg);
            uint32_t step_conc_rnd_us = ticks_to_us(step_conc_rnd_avg);
            uint32_t step_seq_cluster_us = ticks_to_us(step_seq_cluster_avg);
            uint32_t step_conc_cluster_us = ticks_to_us(step_conc_cluster_avg);

            uint32_t added_seq_rnd_us = ticks_to_us(added_seq_rnd_ticks);
            uint32_t added_conc_rnd_us = ticks_to_us(added_conc_rnd_ticks);
            uint32_t added_seq_cluster_us = ticks_to_us(added_seq_cluster_ticks);
            uint32_t added_conc_cluster_us = ticks_to_us(added_conc_cluster_ticks);

            /* Realized overlap % = ((T_ffn + T_sd) - T_step) / T_sd * 100 */
            int32_t overlap_seq_rnd_pct = 0, overlap_conc_rnd_pct = 0;
            if (sd_rnd_avg > 0) {
                int64_t saved_seq = (int64_t)ffn_alone_avg + (int64_t)sd_rnd_avg - (int64_t)step_seq_rnd_avg;
                overlap_seq_rnd_pct = (int32_t)((saved_seq * 100LL) / (int64_t)sd_rnd_avg);
                int64_t saved_conc = (int64_t)ffn_alone_avg + (int64_t)sd_rnd_avg - (int64_t)step_conc_rnd_avg;
                overlap_conc_rnd_pct = (int32_t)((saved_conc * 100LL) / (int64_t)sd_rnd_avg);
            }
            int32_t overlap_seq_cluster_pct = 0, overlap_conc_cluster_pct = 0;
            if (sd_cluster_avg > 0) {
                int64_t saved_seq = (int64_t)ffn_alone_avg + (int64_t)sd_cluster_avg - (int64_t)step_seq_cluster_avg;
                overlap_seq_cluster_pct = (int32_t)((saved_seq * 100LL) / (int64_t)sd_cluster_avg);
                int64_t saved_conc = (int64_t)ffn_alone_avg + (int64_t)sd_cluster_avg - (int64_t)step_conc_cluster_avg;
                overlap_conc_cluster_pct = (int32_t)((saved_conc * 100LL) / (int64_t)sd_cluster_avg);
            }

            t64_hwtelemetry_logf(
                "T64BENCH,SD_OVERLAP_TOKEN_STEP,H=%" PRIu32 ",cluster_sec=%" PRIu32
                ",ffn_bytes=%" PRIu32 ",trials=%u,ffn_alone_us=%" PRIu32
                ",sd_rnd_us=%" PRIu32 ",sd_cluster_us=%" PRIu32 ",sd_binned_us=%" PRIu32
                ",step_seq_rnd_us=%" PRIu32 ",step_conc_rnd_us=%" PRIu32
                ",step_seq_cluster_us=%" PRIu32 ",step_conc_cluster_us=%" PRIu32
                ",added_seq_rnd_ms=%.3f,added_conc_rnd_ms=%.3f"
                ",added_seq_cluster_ms=%.3f,added_conc_cluster_ms=%.3f"
                ",overlap_seq_rnd_pct=%" PRId32 ",overlap_conc_rnd_pct=%" PRId32
                ",overlap_seq_cluster_pct=%" PRId32 ",overlap_conc_cluster_pct=%" PRId32 "\n",
                H, cluster_sec, ffn_bytes, NUM_TRIALS_TOKEN_STEP, ffn_us,
                sd_rnd_us, sd_cluster_us, sd_binned_us,
                step_seq_rnd_us, step_conc_rnd_us,
                step_seq_cluster_us, step_conc_cluster_us,
                added_seq_rnd_us / 1000.0f, added_conc_rnd_us / 1000.0f,
                added_seq_cluster_us / 1000.0f, added_conc_cluster_us / 1000.0f,
                overlap_seq_rnd_pct, overlap_conc_rnd_pct,
                overlap_seq_cluster_pct, overlap_conc_cluster_pct
            );

            debugf("OVERLAP H=%" PRIu32 " (FFN %" PRIu32 " B):\n"
                   "  Unbatched Rnd: SD=%.2f ms | Seq Step=%.2f ms (+%.2f ms, %" PRId32 "%%) | Conc Step=%.2f ms (+%.2f ms, %" PRId32 "%%)\n"
                   "  Clustered (%" PRIu32 " sect): SD=%.2f ms | Seq Step=%.2f ms (+%.2f ms, %" PRId32 "%%) | Conc Step=%.2f ms (+%.2f ms, %" PRId32 "%%)\n"
                   "  Binned (%" PRIu32 " x %" PRIu32 " sect): SD=%.2f ms\n",
                   H, ffn_bytes,
                   sd_rnd_us / 1000.0f, step_seq_rnd_us / 1000.0f, added_seq_rnd_us / 1000.0f, overlap_seq_rnd_pct,
                   step_conc_rnd_us / 1000.0f, added_conc_rnd_us / 1000.0f, overlap_conc_rnd_pct,
                   cluster_sec, sd_cluster_us / 1000.0f, step_seq_cluster_us / 1000.0f, added_seq_cluster_us / 1000.0f, overlap_seq_cluster_pct,
                   step_conc_cluster_us / 1000.0f, added_conc_cluster_us / 1000.0f, overlap_conc_cluster_pct,
                   binned_bins, binned_sec, sd_binned_us / 1000.0f);
        }
    }

    pi_set_timing(old_pi_lat, old_pi_pwd, old_pi_pgs, old_pi_rls);

    free_uncached(rdram_buf);
    free_uncached(pi_dma_buf);
    free(samples);

    if (!all_tests_ok) {
        t64_hwtelemetry_logf("STATUS,sd_engram_probe,failed\n");
        return false;
    }
    t64_hwtelemetry_logf("STATUS,sd_engram_probe,passed\n");
    return true;
}
