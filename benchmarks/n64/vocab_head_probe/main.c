/* Vocabulary head probe: head GEMV + unpack + invalidate + logits loop vs rows. See README.md. */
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
enum { DOT_BYTES = 65536, GUARD_BYTES = 64, COLS = 512, REPS = 9 };
static uint8_t *guard_mem;
static uint16_t *raw;          /* uncached RSP output alias, 64 KiB = 16,384 rows x 4 B */

static uint32_t phys24(const void *p) { return PhysicalAddr(p) & 0xffffffu; }
static int32_t unpack_dot(const uint16_t *r, unsigned row) {
    const uint16_t *d = r + (row / 8) * 16;
    uint32_t u = ((uint32_t)d[8 + row % 8] << 16) | d[row % 8];
    int32_t v; memcpy(&v, &u, 4); return v;
}
static uint32_t lcg_state = 0x12345678;
static uint32_t lcg_next(void) { lcg_state = lcg_state * 1664525u + 1013904223u; return lcg_state >> 8; }

static void idle_forever(void) { for (;;) { sc64aux_poll(); wait_ms(10); } }

static void run_block(unsigned rows, unsigned block) {
    size_t code_bytes = (size_t)rows * COLS / 2;
    size_t scale_bytes = (size_t)(rows / 8) * (COLS / 64) * 2;
    uint8_t *codes = memalign(64, code_bytes);
    uint8_t *scales = memalign(64, scale_bytes);
    int16_t *act = memalign(16, COLS * sizeof(int16_t));
    int32_t *q6 = memalign(16, (size_t)rows * sizeof(int32_t));
    float *logits = memalign(16, (size_t)rows * sizeof(float));
    if (!codes || !scales || !act || !q6 || !logits) {
        debugf("T64BENCH,VOCAB_PROBE_ALLOC_FAIL,rows=%u,block=%u\n", rows, block);
        free(codes); free(scales); free(act); free(q6); free(logits);
        return;
    }
    int32_t sums[COLS / 64];
    for (int i = 0; i < COLS; i++) act[i] = (int16_t)((int)(lcg_next() % 16383u) - 8191);
    for (int g = 0; g < COLS / 64; g++) { sums[g] = 0; for (int j = 0; j < 64; j++) sums[g] += act[g * 64 + j]; }
    for (size_t i = 0; i < code_bytes; i++) codes[i] = (uint8_t)lcg_next();
    for (size_t i = 0; i < scale_bytes; i += 2) {
        uint16_t sc = (uint16_t)(1000 + (lcg_next() % 30000));
        scales[i] = (uint8_t)(sc >> 8); scales[i + 1] = (uint8_t)sc;
    }
    data_cache_hit_writeback(act, COLS * sizeof(int16_t));
    data_cache_hit_writeback(codes, code_bytes);
    data_cache_hit_writeback(scales, scale_bytes);

    for (unsigned rep = 0; rep < REPS; rep++) {
        uint32_t t0 = TICKS_READ();
        for (unsigned g = 0; g < COLS / 64; g++) {
            rspq_write(scaled_overlay, 0, phys24(codes + (size_t)g * rows * 32), phys24(act + g * 64),
                       phys24(raw), rows, phys24(scales + (size_t)g * (rows / 8) * 2),
                       (uint32_t)sums[g], g != 0, 0);
        }
        rspq_flush();
        rspq_wait();
        uint32_t t1 = TICKS_READ();
        for (unsigned r = 0; r < rows; r++) q6[r] = unpack_dot(raw, r);          /* uncached reads */
        uint32_t t2 = TICKS_READ();
        data_cache_hit_writeback(q6, (size_t)rows * sizeof(int32_t));    /* untimed: keep q6 valid in RDRAM */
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
        debugf("T64BENCH,VOCAB_PROBE,block=%u,rows=%u,cols=%u,rep=%u,gemv_ticks=%" PRIu32 ",unpack_ticks=%" PRIu32
               ",invalidate_ticks=%" PRIu32 ",epilogue_ticks=%" PRIu32 ",best=%d,crc32=%08" PRIx32 "\n",
               block, rows, (unsigned)COLS, rep, (uint32_t)(t1 - t0), (uint32_t)(t2 - t1), (uint32_t)(t3 - t2b),
               (uint32_t)(t4 - t3), best, t64_crc32(0, q6, (size_t)rows * 4));
        sc64aux_poll();
    }
    free(codes); free(scales); free(act); free(q6); free(logits);
}

int main(void) {
    t64_crash_recovery_install();
    t64_status_init("vocab_head_probe", T64_BUILD_SHA);
    debug_init_usblog();
    sc64aux_init(NULL);
    debugf("T64BENCH,VOCAB_PROBE_START,rdram_bytes=%u,ticks_per_sec=%u,build=%s\n",
           (unsigned)get_memory_size(), (unsigned)TICKS_PER_SECOND, T64_ROM_BUILD_ID);
    guard_mem = memalign(64, DOT_BYTES + 2 * GUARD_BYTES);
    memset(guard_mem, 0xa5, DOT_BYTES + 2 * GUARD_BYTES);
    data_cache_hit_writeback_invalidate(guard_mem, DOT_BYTES + 2 * GUARD_BYTES);
    raw = (uint16_t *)UncachedAddr(guard_mem + GUARD_BYTES);
    rspq_init();
    scaled_overlay = rspq_overlay_register(&rsp_scaled_i4);
    static const unsigned ladder[] = {2048, 4096, 8192, 12288, 16384, 16384, 12288, 8192};
    for (unsigned b = 0; b < sizeof(ladder) / sizeof(ladder[0]); b++) run_block(ladder[b], b);
    debugf("T64BENCH,VOCAB_PROBE_DONE,1\n");
    idle_forever();
    return 0;
}
