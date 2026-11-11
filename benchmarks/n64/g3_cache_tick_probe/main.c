/* Isolated cached-buffer invalidation, matching the primitive in G3 tile epilogue.
 * This does not time the guest's telemetry wrapper or concurrent RSP traffic. */
#include <libdragon.h>
#include <inttypes.h>
#include <stdint.h>
#include "../sc64aux.h"
#include "../crash_recovery.h"
#include "../common/t64_status.h"

static uint32_t buffer[128] __attribute__((aligned(64)));
static volatile uint32_t sink;

static int run(unsigned bytes, unsigned pattern, unsigned block) {
    volatile uint32_t *cached = buffer;
    volatile uint32_t *uncached = UncachedAddr(buffer);
    for (unsigned rep = 0; rep < 9; ++rep) {
        const uint32_t seed = 0x12340000u ^ (pattern * 0x50505u) ^ rep;
        for (unsigned i = 0; i < bytes / 4; ++i) cached[i] = seed ^ i;
        data_cache_hit_writeback((void *)buffer, bytes);
        for (unsigned i = 0; i < bytes / 4; ++i) sink = cached[i];
        for (unsigned i = 0; i < bytes / 4; ++i) uncached[i] = ~(seed ^ i);
        __asm__ volatile ("sync" ::: "memory");
        uint32_t start = TICKS_READ();
        data_cache_hit_invalidate((void *)buffer, bytes);
        uint32_t ticks = TICKS_READ() - start;
        for (unsigned i = 0; i < bytes / 4; ++i) {
            if (cached[i] != ~(seed ^ i)) {
                debugf("T64BENCH,G3_CACHE_FAIL,block=%u,pattern=%u,rep=%u,index=%u\n", block, pattern, rep, i);
                return 0;
            }
        }
        debugf("T64BENCH,G3_CACHE,block=%u,n=%u,pattern=%u,rep=%u,ticks=%" PRIu32 "\n", block, bytes, pattern, rep, ticks);
        sc64aux_poll();
    }
    return 1;
}
int main(void) {
    t64_crash_recovery_install();
    t64_status_init("g3_cache_tick_probe", T64_BUILD_SHA);
    debug_init_usblog();
    sc64aux_init(NULL);
    debugf("T64BENCH,G3_CACHE_START,ticks_per_sec=%u\n", (unsigned)TICKS_PER_SECOND);
    static const unsigned sizes[] = {64, 128, 256, 512, 512, 256, 128, 64};
    int ok = 1;
    for (unsigned b = 0; b < sizeof(sizes) / sizeof(sizes[0]); ++b)
        for (unsigned p = 0; p < 2; ++p) ok &= run(sizes[b], p, b);
    debugf("T64BENCH,G3_CACHE_DONE,%d\n", ok);
    for (;;) { sc64aux_poll(); wait_ms(10); }
}
