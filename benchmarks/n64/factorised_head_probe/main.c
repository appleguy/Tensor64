/* Factorised vs dense output head probe (rank-128 head_a 128x512 -> CPU requantize -> head_b Vx128). See README.md. */
#include <libdragon.h>
#include <inttypes.h>
#include <malloc.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "t64_kernels.h"
#include "../sc64aux.h"
#include "../crash_recovery.h"
#include "../common/t64_status.h"

DEFINE_RSP_UCODE(rsp_scaled_i4);
static uint32_t scaled_overlay;
enum { DOT_BYTES = 65536, GUARD_BYTES = 64, COLS = 512, RANK = 128, REPS = 9 };
static uint8_t *guard_mem;
static uint16_t *raw;          /* uncached RSP output alias, 64 KiB = 16,384 rows x 4 B (reused by both stages) */
static uint16_t *craw;         /* cached view of the same buffer: the e2e decoder's read path (main.c rsp_gemv) */

static uint32_t phys24(const void *p) { return PhysicalAddr(p) & 0xffffffu; }
static int32_t unpack_dot(const uint16_t *r, unsigned row) {
    const uint16_t *d = r + (row / 8) * 16;
    uint32_t u = ((uint32_t)d[8 + row % 8] << 16) | d[row % 8];
    int32_t v; memcpy(&v, &u, 4); return v;
}
/* Verbatim copy of benchmarks/n64/e2e_decoder_v1/main.c unpack_dots (cached reads after hit-invalidate). */
static inline void unpack_dots(const uint16_t *r, unsigned rows, int32_t *out) {
    for (unsigned i = 0; i < rows; i += 8) {
        const uint16_t *d = r + (i / 8) * 16;
        out[i + 0] = (int32_t)(((uint32_t)d[8] << 16) | d[0]);
        out[i + 1] = (int32_t)(((uint32_t)d[9] << 16) | d[1]);
        out[i + 2] = (int32_t)(((uint32_t)d[10] << 16) | d[2]);
        out[i + 3] = (int32_t)(((uint32_t)d[11] << 16) | d[3]);
        out[i + 4] = (int32_t)(((uint32_t)d[12] << 16) | d[4]);
        out[i + 5] = (int32_t)(((uint32_t)d[13] << 16) | d[5]);
        out[i + 6] = (int32_t)(((uint32_t)d[14] << 16) | d[6]);
        out[i + 7] = (int32_t)(((uint32_t)d[15] << 16) | d[7]);
    }
}
static uint32_t lcg_state = 0x12345678;
static uint32_t lcg_next(void) { lcg_state = lcg_state * 1664525u + 1013904223u; return lcg_state >> 8; }

static void idle_forever(void) { for (;;) { sc64aux_poll(); wait_ms(10); } }

/* One scaled-INT4 GEMV of rows x (ngroups*64) through the RSP kernel; same dispatch as ../vocab_head_probe. */
static void gemv(const uint8_t *codes, const int16_t *act, const uint8_t *scales, const int32_t *sums, unsigned rows, unsigned ngroups) {
    for (unsigned g = 0; g < ngroups; g++) {
        rspq_write(scaled_overlay, 0, phys24(codes + (size_t)g * rows * 32), phys24(act + g * 64),
                   phys24(raw), rows, phys24(scales + (size_t)g * (rows / 8) * 2),
                   (uint32_t)sums[g], g != 0, 0);
    }
    rspq_flush();
    rspq_wait();
}

static void fill_weights(uint8_t *codes, size_t code_bytes, uint8_t *scales, size_t scale_bytes) {
    for (size_t i = 0; i < code_bytes; i++) codes[i] = (uint8_t)lcg_next();
    for (size_t i = 0; i < scale_bytes; i += 2) {
        uint16_t sc = (uint16_t)(1000 + (lcg_next() % 30000));
        scales[i] = (uint8_t)(sc >> 8); scales[i + 1] = (uint8_t)sc;
    }
    data_cache_hit_writeback(codes, code_bytes);
    data_cache_hit_writeback(scales, scale_bytes);
}

/* mode 0 = dense head rows x 512; mode 1 = factorised: head_a RANK x 512, CPU requantize, head_b rows x RANK. */
static void run_block(unsigned rows, unsigned mode, unsigned block) {
    size_t a_code = (size_t)RANK * COLS / 2, a_scale = (size_t)(RANK / 8) * (COLS / 64) * 2;
    size_t b_cols = mode ? RANK : COLS;
    size_t b_code = (size_t)rows * b_cols / 2, b_scale = (size_t)(rows / 8) * (b_cols / 64) * 2;
    uint8_t *codes_a = mode ? memalign(64, a_code) : NULL;
    uint8_t *scales_a = mode ? memalign(64, a_scale) : NULL;
    uint8_t *codes_b = memalign(64, b_code);
    uint8_t *scales_b = memalign(64, b_scale);
    int16_t *act = memalign(16, COLS * sizeof(int16_t));      /* stage-1 activations (dense: the only stage) */
    int16_t *act_b = memalign(16, RANK * sizeof(int16_t));    /* requantized rank vector */
    int32_t *q6 = memalign(16, (size_t)rows * sizeof(int32_t));
    int32_t *q6c = memalign(16, (size_t)rows * sizeof(int32_t));
    float *logits = memalign(16, (size_t)rows * sizeof(float));
    if (!codes_b || !scales_b || !act || !act_b || !q6 || !q6c || !logits || (mode && (!codes_a || !scales_a))) {
        debugf("T64BENCH,FACT_PROBE_ALLOC_FAIL,rows=%u,mode=%u,block=%u\n", rows, mode, block);
        free(codes_a); free(scales_a); free(codes_b); free(scales_b); free(act); free(act_b); free(q6); free(q6c); free(logits);
        return;
    }
    int32_t sums[COLS / 64], sums_b[RANK / 64];
    for (int i = 0; i < COLS; i++) act[i] = (int16_t)((int)(lcg_next() % 16383u) - 8191);
    for (int g = 0; g < COLS / 64; g++) { sums[g] = 0; for (int j = 0; j < 64; j++) sums[g] += act[g * 64 + j]; }
    data_cache_hit_writeback(act, COLS * sizeof(int16_t));
    if (mode) fill_weights(codes_a, a_code, scales_a, a_scale);
    fill_weights(codes_b, b_code, scales_b, b_scale);

    for (unsigned rep = 0; rep < REPS; rep++) {
        uint32_t t0 = TICKS_READ(), ta, trq;
        if (mode) {
            gemv(codes_a, act, scales_a, sums, RANK, COLS / 64);                 /* head_a: 128 rows x 512 cols */
            ta = TICKS_READ();
            for (unsigned g = 0; g < RANK / 64; g++) sums_b[g] = 0;
            for (unsigned r = 0; r < RANK; r++) {                                /* CPU requantize (unpack, shift, clamp, group sums) */
                int32_t v = unpack_dot(raw, r) >> 12;
                if (v > 8191) v = 8191; else if (v < -8191) v = -8191;
                act_b[r] = (int16_t)v; sums_b[r / 64] += v;
            }
            data_cache_hit_writeback(act_b, RANK * sizeof(int16_t));
            trq = TICKS_READ();
            gemv(codes_b, act_b, scales_b, sums_b, rows, RANK / 64);             /* head_b: V rows x 128 cols */
        } else {
            gemv(codes_b, act, scales_b, sums, rows, COLS / 64);                 /* dense: V rows x 512 cols */
            ta = trq = t0;
        }
        uint32_t t1 = TICKS_READ();
        for (unsigned r = 0; r < rows; r++) q6[r] = unpack_dot(raw, r);          /* uncached reads */
        uint32_t t2 = TICKS_READ();
        data_cache_hit_writeback(q6, (size_t)rows * sizeof(int32_t));            /* untimed: keep q6 valid in RDRAM */
        uint32_t t2b = TICKS_READ();
        data_cache_hit_invalidate(q6, (size_t)rows * sizeof(int32_t));
        uint32_t t3 = TICKS_READ();
        float f = 0.0123f;
        int best = 0, best_q = q6[0];
        for (unsigned r = 0; r < rows; r += 4) {
            int q0 = q6[r], q1 = q6[r + 1], q2 = q6[r + 2], q3 = q6[r + 3];
            logits[r] = (float)q0 * f; logits[r + 1] = (float)q1 * f;
            logits[r + 2] = (float)q2 * f; logits[r + 3] = (float)q3 * f;
            if (q0 > best_q) { best_q = q0; best = (int)r; }
            if (q1 > best_q) { best_q = q1; best = (int)(r + 1); }
            if (q2 > best_q) { best_q = q2; best = (int)(r + 2); }
            if (q3 > best_q) { best_q = q3; best = (int)(r + 3); }
        }
        uint32_t t4 = TICKS_READ();
        data_cache_hit_invalidate(craw, (size_t)rows * 4u);                      /* e2e path: invalidate the cached view ... */
        uint32_t t5 = TICKS_READ();
        unpack_dots(craw, rows, q6c);                                            /* ... then cached unpack_dots */
        uint32_t t6 = TICKS_READ();
        debugf("T64BENCH,FACT_PROBE,block=%u,mode=%u,rows=%u,rank=%u,a_ticks=%" PRIu32 ",requant_ticks=%" PRIu32
               ",b_ticks=%" PRIu32 ",unpack_ticks=%" PRIu32 ",invalidate_ticks=%" PRIu32 ",epilogue_ticks=%" PRIu32
               ",best=%d,crc32=%08" PRIx32 ",cinv_ticks=%" PRIu32 ",cunpack_ticks=%" PRIu32 ",ccrc32=%08" PRIx32 "\n",
               block, mode, rows, (unsigned)(mode ? RANK : 0), (uint32_t)(mode ? ta - t0 : 0), (uint32_t)(mode ? trq - ta : 0),
               (uint32_t)(t1 - (mode ? trq : t0)), (uint32_t)(t2 - t1), (uint32_t)(t3 - t2b), (uint32_t)(t4 - t3), best,
               t64_crc32(0, q6, (size_t)rows * 4),
               (uint32_t)(t5 - t4), (uint32_t)(t6 - t5), t64_crc32(0, q6c, (size_t)rows * 4));
        sc64aux_poll();
    }
    free(codes_a); free(scales_a); free(codes_b); free(scales_b); free(act); free(act_b); free(q6); free(q6c); free(logits);
}

int main(void) {
    t64_crash_recovery_install();
    t64_status_init("factorised_head_probe", T64_BUILD_SHA);
    debug_init_usblog();
    sc64aux_init(NULL);
    debugf("T64BENCH,FACT_PROBE_START,rdram_bytes=%u,ticks_per_sec=%u,build=%s\n",
           (unsigned)get_memory_size(), (unsigned)TICKS_PER_SECOND, T64_ROM_BUILD_ID);
    guard_mem = memalign(64, DOT_BYTES + 2 * GUARD_BYTES);
    memset(guard_mem, 0xa5, DOT_BYTES + 2 * GUARD_BYTES);
    data_cache_hit_writeback_invalidate(guard_mem, DOT_BYTES + 2 * GUARD_BYTES);
    raw = (uint16_t *)UncachedAddr(guard_mem + GUARD_BYTES);
    craw = (uint16_t *)(guard_mem + GUARD_BYTES);
    rspq_init();
    scaled_overlay = rspq_overlay_register(&rsp_scaled_i4);
    static const struct { unsigned rows, mode; } ladder[] = {
        {8192, 0}, {8192, 1}, {12288, 1}, {16384, 1}, {16384, 0}, {16384, 1}, {12288, 1}, {8192, 1}, {8192, 0}};
    for (unsigned b = 0; b < sizeof(ladder) / sizeof(ladder[0]); b++) run_block(ladder[b].rows, ladder[b].mode, b);
    debugf("T64BENCH,FACT_PROBE_DONE,1\n");
    idle_forever();
    return 0;
}
