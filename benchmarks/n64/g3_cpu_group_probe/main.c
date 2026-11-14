/* Isolated G3 CPU groups with no physical capture: cache writeback-invalidate
 * (expert_raw_prepare), q6->float scale loop (q6_to_float), unpack_and_scale
 * (ffn_overlap.h g3_ffn_expert_cached) and 40/1280-byte writeback. Warm, no RSP/PI
 * contention; cache primitives are timed bare (no telemetry wrapper), so callers
 * add the wrapper term from g3_cache_wb_probe. Staged, not run (b-7bk.8.3.5/.6).
 */
#include <libdragon.h>
#include <inttypes.h>
#include <stdint.h>
#include "../sc64aux.h"
#include "../crash_recovery.h"
#include "unpack_dots.h"
#include "../common/t64_status.h"
enum { REPS = 9, ROWS_MAX = 704 };
static uint16_t raw[2 * ROWS_MAX * 2] __attribute__((aligned(64)));
static int32_t q6[ROWS_MAX] __attribute__((aligned(16)));
static float dst[ROWS_MAX] __attribute__((aligned(16)));
static int32_t expected(unsigned row, unsigned pattern) {
    int32_t value = (int32_t)(row * 101u + pattern * 37u + 1u);
    return row & 1u ? -value : value;
}
static void fill_raw(unsigned rows, unsigned pattern) {
    for (unsigned i = 0; i < rows; ++i) {
        uint32_t u = (uint32_t)expected(i, pattern);
        unsigned base = (i / 8u) * 16u, lane = i % 8u;
        raw[base + lane] = (uint16_t)u;
        raw[base + 8u + lane] = (uint16_t)(u >> 16);
    }
}
static void emit(const char *op, unsigned n, unsigned pattern, unsigned rep, uint32_t ticks) {
    debugf("T64CPUG,SAMPLE,op=%s,n=%u,pattern=%u,rep=%u,ticks=%" PRIu32 "\n", op, n, pattern, rep, ticks);
}
int main(void) {
    t64_crash_recovery_install(); debug_init_usblog(); sc64aux_init(NULL);
    t64_status_init("g3_cpu_group_probe", T64_BUILD_SHA);
    wait_ms(3000);
    int ok = 1;
    for (unsigned pattern = 0; pattern < 2; ++pattern) for (unsigned rep = 0; rep < REPS; ++rep) {
        /* wbi over G3 expert raw pair (2 x 2560 B) and one 2560 B half; dirty lines present */
        static const unsigned wbi_bytes[] = {2560, 5120};
        for (unsigned b = 0; b < 2; ++b) {
            for (unsigned i = 0; i < wbi_bytes[b] / 2; ++i) raw[i] = (uint16_t)(i * 7u + rep);
            __asm__ volatile ("sync" ::: "memory");
            uint32_t t0 = TICKS_READ();
            data_cache_hit_writeback_invalidate(raw, wbi_bytes[b]);
            emit("cache_wbi", wbi_bytes[b], pattern, rep, TICKS_READ() - t0);
        }
        /* wb of activation (1280 B) and sums (40 B), dirty */
        static const unsigned wb_bytes[] = {40, 1280};
        for (unsigned b = 0; b < 2; ++b) {
            for (unsigned i = 0; i < wb_bytes[b] / 2; ++i) raw[i] = (uint16_t)(i * 5u + rep);
            __asm__ volatile ("sync" ::: "memory");
            uint32_t t0 = TICKS_READ();
            data_cache_hit_writeback(raw, wb_bytes[b]);
            emit("cache_wb", wb_bytes[b], pattern, rep, TICKS_READ() - t0);
        }
        /* q6 -> float scale loop (gemv_with_quant / ffn_overlap) */
        static const unsigned q6_rows[] = {128, 640, 704};
        for (unsigned b = 0; b < 3; ++b) {
            unsigned n = q6_rows[b];
            for (unsigned i = 0; i < n; ++i) q6[i] = expected(i, pattern);
            float f = 0.015625f * (float)(rep + 1);
            uint32_t t0 = TICKS_READ();
            for (unsigned i = 0; i < n; ++i) dst[i] = (float)q6[i] * f;
            emit("q6_to_float", n, pattern, rep, TICKS_READ() - t0);
            for (unsigned i = 0; i < n; ++i) if (dst[i] != (float)expected(i, pattern) * f) ok = 0;
        }
        /* unpack_and_scale: unpack_dots of 640 expert rows then scale loop */
        fill_raw(640, pattern);
        data_cache_hit_writeback_invalidate(raw, 640 * 4u);
        float f = 0.015625f;
        uint32_t t0 = TICKS_READ();
        unpack_dots(raw, 640, q6);
        for (unsigned i = 0; i < 640; ++i) dst[i] = (float)q6[i] * f;
        emit("unpack_and_scale", 640, pattern, rep, TICKS_READ() - t0);
        for (unsigned i = 0; i < 640; ++i) if (q6[i] != expected(i, pattern)) ok = 0;
        sc64aux_poll();
    }
    debugf("T64CPUG,DONE,ok=%d\n", ok);
    for (;;) { sc64aux_poll(); wait_ms(10); }
}
