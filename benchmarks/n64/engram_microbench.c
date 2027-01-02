/**
 * engram_microbench.c - N64 Physical On-Device Microbenchmark for Engram v2.
 *
 * Measures per token on real N64 hardware:
 *   1. R4300 CPU hash computation (4 heads order 2 + 4 heads order 3 = 8 hashes/token).
 *   2. Cartridge SDRAM row fetch across PI bus (8 rows x 66 B = 528 B/token):
 *      - Uncoalesced (8 individual 66-byte DMAs).
 *      - Coalesced (1 contiguous 528-byte DMA).
 *   3. RSP compute solo baseline (~50 us GEMV block).
 *   4. PI fetch overlapped with concurrent RSP compute.
 *   5. Full end-to-end token pipeline (hash + overlapped fetch/RSP + dequant/gate).
 *
 * Configured with PWD0 (40/0/15/0, SC64 fast mode; see t64_apply_bench_pi_profile).
 * Results logged to SRAM via hardware_telemetry for strict host verification.
 */

#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <libdragon.h>
#include <malloc.h>

#include "engram_microbench.h"
#include "engram_reference.h"
#include "hardware_telemetry.h"
#include "crash_recovery.h"
#include "common/t64_status.h"
#include "sd_probe_stats.h"
#include "rsp/gemv_i4.h"

#define ENGRAM_TICKS_PER_SEC 46875000ULL
#define ENGRAM_NUM_TRIALS 50u
#define ENGRAM_ROW_BYTES 66u
#define ENGRAM_ROW_STRIDE 72u /* 8-byte aligned for PI DMA controller */
#define ENGRAM_TOTAL_ROWS 8u
#define ENGRAM_TOTAL_BYTES (ENGRAM_ROW_BYTES * ENGRAM_TOTAL_ROWS) /* 528 B */
#define ENGRAM_CART_STAGING_BASE 0x10200000u /* Staged at 2 MiB offset in cartridge SDRAM */

static inline uint32_t ticks_to_us(uint32_t ticks)
{
    return (uint32_t)(((uint64_t)ticks * 1000000ULL) / ENGRAM_TICKS_PER_SEC);
}

/* Pseudo-random token stream generator */
static uint32_t engram_rng_state = 0x5436F001u;
static inline uint32_t engram_rand_token(void)
{
    engram_rng_state = (engram_rng_state * 1664525u + 1013904223u);
    return engram_rng_state % 8192u;
}

static void log_stats(const char *name, uint32_t bytes, const t64_sd_stats_t *st)
{
    t64_hwtelemetry_logf(
        "T64BENCH,ENGRAM_STAT,test=%s,bytes=%" PRIu32 ",trials=%" PRIu32
        ",successes=%" PRIu32 ",failures=%" PRIu32
        ",min_ticks=%" PRIu32 ",avg_ticks=%" PRIu32
        ",med_ticks=%" PRIu32 ",p90_ticks=%" PRIu32
        ",p95_ticks=%" PRIu32 ",p99_ticks=%" PRIu32
        ",max_ticks=%" PRIu32
        ",min_us=%" PRIu32 ",avg_us=%" PRIu32
        ",p50_us=%" PRIu32 ",p95_us=%" PRIu32
        ",p99_us=%" PRIu32 ",max_us=%" PRIu32 "\n",
        name, bytes, st->attempts, st->successful, st->failures,
        st->min_ticks, st->mean_ticks, st->p50_ticks,
        st->p90_ticks, st->p95_ticks, st->p99_ticks, st->max_ticks,
        ticks_to_us(st->min_ticks), ticks_to_us(st->mean_ticks),
        ticks_to_us(st->p50_ticks), ticks_to_us(st->p95_ticks),
        ticks_to_us(st->p99_ticks), ticks_to_us(st->max_ticks)
    );
}

bool t64_engram_microbench_run(bool expansion_pak)
{
    t64_crash_recovery_install();
    t64_status_init("engram_microbench", "");
    t64_hwtelemetry_logf(
        "META,schema=24,kind=engram_microbench,ticks_per_second=%" PRIu32
        ",expansion_pak=%d,trials=%u,row_bytes=%u,total_rows=%u,useful_bytes=%u\n",
        UINT32_C(46875000), expansion_pak ? 1 : 0, ENGRAM_NUM_TRIALS,
        ENGRAM_ROW_BYTES, ENGRAM_TOTAL_ROWS, ENGRAM_TOTAL_BYTES
    );

    /* Allocate uncached RDRAM buffers */
    uint8_t *pi_buf = malloc_uncached(4096u);
    uint32_t *samples = malloc(ENGRAM_NUM_TRIALS * sizeof(uint32_t));
    uint32_t *scratch = malloc(ENGRAM_NUM_TRIALS * sizeof(uint32_t));

    if (!pi_buf || !samples || !scratch) {
        t64_hwtelemetry_logf("ERROR,allocation_failed\n");
        if (pi_buf) free_uncached(pi_buf);
        if (samples) free(samples);
        if (scratch) free(scratch);
        return false;
    }

    /* PI timings are already applied by t64_apply_bench_pi_profile (PWD0 default);
     * log the values read back from the DOM1 registers. */
    t64_hwtelemetry_logf("STATUS,pi_timing_set,lat=%u,pwd=%u,pgs=%u,rls=%u\n",
        (unsigned)*(volatile uint32_t *)0xA4600014u & 0xFFu,
        (unsigned)*(volatile uint32_t *)0xA4600018u & 0xFFu,
        (unsigned)*(volatile uint32_t *)0xA460001Cu & 0xFu,
        (unsigned)*(volatile uint32_t *)0xA4600020u & 0x3u);

    /* Create dummy RSP workload: 32 iterations of GEMV_I4V (~48-50 us) */
    uint8_t *rsp_w = malloc_uncached(32 * 64 / 2);
    int16_t *rsp_act = malloc_uncached(64 * sizeof(int16_t));
    uint16_t *rsp_out = malloc_uncached(32 * 4);
    if (!rsp_w || !rsp_act || !rsp_out) {
        t64_hwtelemetry_logf("ERROR,rsp_fixture_failed\n");
        return false;
    }
    for (int i = 0; i < 32 * 32; ++i) rsp_w[i] = (uint8_t)(i * 7 + 13);
    for (int i = 0; i < 64; ++i) rsp_act[i] = (int16_t)(i * 3 - 32);

    rspq_block_begin();
    for (int j = 0; j < 16; ++j) {
        gemv_i4v_submit(rsp_w, rsp_act, rsp_out, 32);
    }
    rspq_block_t *rsp_work = rspq_block_end();
    if (!rsp_work) {
        t64_hwtelemetry_logf("ERROR,rsp_block_failed\n");
        return false;
    }
    t64_hwtelemetry_logf("STATUS,rsp_workload_ready,gemv_i4v_iters=16\n");
    fprintf(stderr, "T64LIVE,STAGE,init_done\n"); fflush(stderr);

    /* Simulated token context */
    uint32_t tokens[16];
    for (int i = 0; i < 16; ++i) tokens[i] = engram_rand_token();

    t64_sd_stats_t st_hash, st_pi_uncoal, st_pi_coal, st_rsp_solo, st_overlap, st_e2e;

    /* -------------------------------------------------------------
     * TEST 1: R4300 CPU Hash Computation (8 heads per token)
     * ------------------------------------------------------------- */
    fprintf(stderr, "T64LIVE,STAGE,test1_hash\n"); fflush(stderr);
    uint32_t indices[T64_ENGRAM_TOTAL_TABLES];
    for (uint32_t t = 0; t < ENGRAM_NUM_TRIALS; ++t) {
        tokens[2] = tokens[1];
        tokens[1] = tokens[0];
        tokens[0] = engram_rand_token();

        uint32_t t0 = TICKS_READ();
        engram_compute_all_indices(tokens, 3, 2, 8192u, indices);
        uint32_t t1 = TICKS_READ();
        samples[t] = t1 - t0;
    }
    t64_sd_stats(samples, ENGRAM_NUM_TRIALS, scratch, &st_hash);
    log_stats("R4300_HASH_8HEADS", 0, &st_hash);

    /* -------------------------------------------------------------
     * TEST 2: Uncoalesced Cartridge SDRAM Row Fetch (8 x 66B DMAs)
     * ------------------------------------------------------------- */
    fprintf(stderr, "T64LIVE,STAGE,test2_pi_uncoal\n"); fflush(stderr);
    for (uint32_t t = 0; t < ENGRAM_NUM_TRIALS; ++t) {
        uint32_t t0 = TICKS_READ();
        for (uint32_t h = 0; h < ENGRAM_TOTAL_ROWS; ++h) {
            uint32_t cart_addr = ENGRAM_CART_STAGING_BASE + (indices[h] % 1024u) * 66u;
            cart_addr &= ~1u; /* 2-byte align */
            dma_read_async(pi_buf + h * ENGRAM_ROW_STRIDE, cart_addr, 66u);
            dma_wait();
        }
        uint32_t t1 = TICKS_READ();
        samples[t] = t1 - t0;
    }
    t64_sd_stats(samples, ENGRAM_NUM_TRIALS, scratch, &st_pi_uncoal);
    log_stats("PI_FETCH_UNCOALESCED_8X66B", ENGRAM_TOTAL_BYTES, &st_pi_uncoal);

    /* -------------------------------------------------------------
     * TEST 3: Coalesced Cartridge SDRAM Row Fetch (1 x 528B DMA)
     * ------------------------------------------------------------- */
    fprintf(stderr, "T64LIVE,STAGE,test3_pi_coal\n"); fflush(stderr);
    for (uint32_t t = 0; t < ENGRAM_NUM_TRIALS; ++t) {
        uint32_t cart_addr = ENGRAM_CART_STAGING_BASE + ((t * 528u) % 65536u);
        cart_addr &= ~1u;

        uint32_t t0 = TICKS_READ();
        dma_read_async(pi_buf, cart_addr, ENGRAM_TOTAL_BYTES);
        dma_wait();
        uint32_t t1 = TICKS_READ();
        samples[t] = t1 - t0;
    }
    t64_sd_stats(samples, ENGRAM_NUM_TRIALS, scratch, &st_pi_coal);
    log_stats("PI_FETCH_COALESCED_528B", ENGRAM_TOTAL_BYTES, &st_pi_coal);

    /* -------------------------------------------------------------
     * TEST 4: Solo RSP Workload (~50 us GEMV)
     * ------------------------------------------------------------- */
    fprintf(stderr, "T64LIVE,STAGE,test4_rsp_solo\n"); fflush(stderr);
    for (uint32_t t = 0; t < ENGRAM_NUM_TRIALS; ++t) {
        uint32_t t0 = TICKS_READ();
        rspq_block_run(rsp_work);
        rspq_wait();
        uint32_t t1 = TICKS_READ();
        samples[t] = t1 - t0;
    }
    t64_sd_stats(samples, ENGRAM_NUM_TRIALS, scratch, &st_rsp_solo);
    log_stats("RSP_WORKLOAD_SOLO", 0, &st_rsp_solo);

    /* -------------------------------------------------------------
     * TEST 5: Overlapped PI Row Fetch (528B) + RSP Workload
     * ------------------------------------------------------------- */
    fprintf(stderr, "T64LIVE,STAGE,test5_overlap\n"); fflush(stderr);
    for (uint32_t t = 0; t < ENGRAM_NUM_TRIALS; ++t) {
        uint32_t cart_addr = ENGRAM_CART_STAGING_BASE + ((t * 528u) % 65536u);
        cart_addr &= ~1u;

        uint32_t t0 = TICKS_READ();
        dma_read_async(pi_buf, cart_addr, ENGRAM_TOTAL_BYTES);
        rspq_block_run(rsp_work);
        dma_wait();
        rspq_wait();
        uint32_t t1 = TICKS_READ();
        samples[t] = t1 - t0;
    }
    t64_sd_stats(samples, ENGRAM_NUM_TRIALS, scratch, &st_overlap);
    log_stats("OVERLAPPED_PI_RSP", ENGRAM_TOTAL_BYTES, &st_overlap);

    /* Calculate overlap efficiency metrics */
    uint32_t pi_p50 = st_pi_coal.p50_ticks;
    uint32_t rsp_p50 = st_rsp_solo.p50_ticks;
    uint32_t over_p50 = st_overlap.p50_ticks;
    uint32_t sum_p50 = pi_p50 + rsp_p50;
    uint32_t max_p50 = pi_p50 > rsp_p50 ? pi_p50 : rsp_p50;
    uint32_t min_p50 = pi_p50 < rsp_p50 ? pi_p50 : rsp_p50;
    uint32_t savings_p50 = (sum_p50 > over_p50) ? (sum_p50 - over_p50) : 0;
    uint32_t penalty_p50 = (over_p50 > max_p50) ? (over_p50 - max_p50) : 0;
    uint32_t eff_pct = (min_p50 > 0) ? (uint32_t)(((uint64_t)savings_p50 * 100ULL) / min_p50) : 0;

    t64_hwtelemetry_logf(
        "T64BENCH,ENGRAM_OVERLAP_ANALYSIS,pi_p50_us=%" PRIu32 ",rsp_p50_us=%" PRIu32
        ",overlap_p50_us=%" PRIu32 ",savings_us=%" PRIu32 ",penalty_us=%" PRIu32
        ",efficiency_pct=%" PRIu32 "\n",
        ticks_to_us(pi_p50), ticks_to_us(rsp_p50), ticks_to_us(over_p50),
        ticks_to_us(savings_p50), ticks_to_us(penalty_p50), eff_pct
    );

    /* -------------------------------------------------------------
     * TEST 6: Full End-to-End Token Step Pipeline
     * (Hash -> Overlapped PI/RSP -> Dequantize 1 row + Gate dot product)
     * ------------------------------------------------------------- */
    fprintf(stderr, "T64LIVE,STAGE,test6_e2e\n"); fflush(stderr);
    float dequant_buf[64];
    float dummy_act[64];
    for (int i = 0; i < 64; ++i) dummy_act[i] = 0.05f;

    for (uint32_t t = 0; t < ENGRAM_NUM_TRIALS; ++t) {
        if (t % 10 == 0) {
            fprintf(stderr, "T64LIVE,T6_ITER,%lu\n", (unsigned long)t);
            fflush(stderr);
        }
        tokens[2] = tokens[1];
        tokens[1] = tokens[0];
        tokens[0] = engram_rand_token();

        uint32_t t0 = TICKS_READ();

        /* Step 1: Hash 8 heads on R4300 */
        engram_compute_all_indices(tokens, 3, 2, 8192u, indices);

        /* Step 2: Overlapped PI Fetch (528 B) + Preceding Layer RSP Workload */
        uint32_t cart_addr = ENGRAM_CART_STAGING_BASE + ((t * 528u) % 65536u);
        cart_addr &= ~1u;
        dma_read_async(pi_buf, cart_addr, ENGRAM_TOTAL_BYTES);
        rspq_block_run(rsp_work);
        dma_wait();
        rspq_wait();

        /* Step 3: Dequantize head 0 row and dot product for gate */
        engram_dequantize_row(pi_buf, dequant_buf, 64);
        float dot = 0.0f;
        for (int i = 0; i < 64; ++i) dot += dequant_buf[i] * dummy_act[i];
        (void)dot;

        uint32_t t1 = TICKS_READ();
        samples[t] = t1 - t0;
    }
    t64_sd_stats(samples, ENGRAM_NUM_TRIALS, scratch, &st_e2e);
    log_stats("ENGRAM_E2E_STEP", ENGRAM_TOTAL_BYTES, &st_e2e);
    fprintf(stderr, "T64LIVE,STAGE,all_tests_completed\n"); fflush(stderr);

    /* Cleanup */
    rspq_block_free(rsp_work);
    free_uncached(rsp_w);
    free_uncached(rsp_act);
    free_uncached(rsp_out);
    free_uncached(pi_buf);
    free(samples);
    free(scratch);

    t64_hwtelemetry_logf("STATUS,engram_microbench,completed_successfully\n");
    return true;
}
