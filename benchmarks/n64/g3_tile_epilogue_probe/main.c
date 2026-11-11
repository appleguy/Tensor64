/* Isolated G3 tile unpack + scale, cold cached input; excludes DMA/wait/cache wrapper. */
#include <libdragon.h>
#include <inttypes.h>
#include <stdint.h>
#include "../sc64aux.h"
#include "../crash_recovery.h"
#include "unpack_dots.h"
#include "../common/t64_status.h"
static uint16_t raw[128] __attribute__((aligned(64)));
static float out[64] __attribute__((aligned(64)));
static int32_t expected(unsigned row, unsigned pattern) {
    int32_t value = (int32_t)(row * 101u + pattern * 37u + 1u);
    return row & 1u ? -value : value;
}
static int run(unsigned rows, unsigned pattern, unsigned block) {
    for (unsigned rep = 0; rep < 9; ++rep) {
        for (unsigned i = 0; i < rows; ++i) {
            uint32_t u = (uint32_t)expected(i, pattern);
            unsigned base = (i / 8u) * 16u, lane = i % 8u;
            raw[base + lane] = (uint16_t)u;
            raw[base + 8u + lane] = (uint16_t)(u >> 16);
            out[i] = -99999.0f;
        }
        data_cache_hit_writeback_invalidate(raw, rows * 4u);
        const float f = pattern ? 0.5f : 1.0f;
        int32_t dots[64];
        uint32_t start = TICKS_READ();
        unpack_dots(raw, rows, dots);
        for (unsigned j = 0; j < rows; ++j) out[j] = (float)dots[j] * f;
        uint32_t ticks = TICKS_READ() - start;
        for (unsigned i = 0; i < rows; ++i) if (dots[i] != expected(i, pattern) || out[i] != (float)expected(i, pattern) * f) {
            debugf("T64BENCH,G3_EPI_FAIL,block=%u,pattern=%u,rep=%u,index=%u\n",block,pattern,rep,i);
            return 0;
        }
        debugf("T64BENCH,G3_EPI,block=%u,n=%u,pattern=%u,rep=%u,ticks=%" PRIu32 "\n",block,rows,pattern,rep,ticks);
        sc64aux_poll();
    }
    return 1;
}
int main(void) {
    t64_crash_recovery_install(); debug_init_usblog(); sc64aux_init(NULL);
    t64_status_init("g3_tile_epilogue_probe", T64_BUILD_SHA);
    debugf("T64BENCH,G3_EPI_START,ticks_per_sec=%u\n", (unsigned)TICKS_PER_SECOND);
    static const unsigned sizes[] = {8,16,32,64,64,32,16,8};
    int ok = 1;
    for (unsigned b = 0; b < sizeof(sizes)/sizeof(sizes[0]); ++b)
        for (unsigned p = 0; p < 2; ++p) ok &= run(sizes[b],p,b);
    debugf("T64BENCH,G3_EPI_DONE,%d\n",ok);
    for (;;) { sc64aux_poll(); wait_ms(10); }
}
