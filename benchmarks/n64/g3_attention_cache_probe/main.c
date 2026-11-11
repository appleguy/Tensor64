/* Executes the unchanged production cache wrapper, extracted at build time. */
#include <libdragon.h>
#include <inttypes.h>
#include <stdint.h>
#include "../sc64aux.h"
#include "../crash_recovery.h"
#include "../heldout_x5_v6/x5v6_trace.h"
static struct { uint64_t kernel_cache_ticks; } stream;
#include "kernel_cache_inv.h"
#include "../common/t64_status.h"
static uint32_t buffer[1024] __attribute__((aligned(64)));
static x5_ev trace_events[4];
static volatile uint32_t sink;

static int run(unsigned bytes, unsigned pattern, unsigned mode, unsigned block) {
    volatile uint32_t *cached = buffer;
    volatile uint32_t *uncached = UncachedAddr(buffer);
    for (unsigned rep = 0; rep < 9; ++rep) {
        const uint32_t seed = 0x12340000u ^ (pattern * 0x50505u) ^ rep;
        for (unsigned i = 0; i < bytes / 4; ++i) cached[i] = seed ^ i;
        data_cache_hit_writeback_invalidate((void *)buffer, bytes);
        if (pattern) for (unsigned i = 0; i < bytes / 4; ++i) sink = cached[i];
        for (unsigned i = 0; i < bytes / 4; ++i) uncached[i] = ~(seed ^ i);
        __asm__ volatile ("sync" ::: "memory");
        x5t_main.buf = trace_events; x5t_main.cap = 4;
        x5t_in_isr = 0; x5t_reset(); x5t_on = mode; stream.kernel_cache_ticks = 0;
        uint32_t start = TICKS_READ();
        kernel_cache_inv((void *)buffer, bytes);
        uint32_t ticks = TICKS_READ() - start;
        x5t_on = 0;
        if (!stream.kernel_cache_ticks || x5t_main.dropped || x5t_main.n != 2 * mode ||
            (mode && (trace_events[0].type != EV_CACHE_BEG || trace_events[1].type != EV_CACHE_END ||
                      trace_events[0].arg != 2 || trace_events[1].arg != 2))) {
            debugf("T64BENCH,G3_ATTNCACHE_FAIL,block=%u,pattern=%u,mode=%u,rep=%u,reason=trace\n",block,pattern,mode,rep);
            return 0;
        }
        for (unsigned i = 0; i < bytes / 4; ++i) if (cached[i] != ~(seed ^ i)) {
            debugf("T64BENCH,G3_ATTNCACHE_FAIL,block=%u,pattern=%u,mode=%u,rep=%u,reason=data\n",block,pattern,mode,rep);
            return 0;
        }
        debugf("T64BENCH,G3_ATTNCACHE,block=%u,n=%u,pattern=%u,mode=%u,rep=%u,ticks=%" PRIu32 "\n",block,bytes,pattern,mode,rep,ticks);
        sc64aux_poll();
    }
    return 1;
}
int main(void) {
    t64_crash_recovery_install(); debug_init_usblog(); sc64aux_init(NULL);
    t64_status_init("g3_attention_cache_probe", T64_BUILD_SHA);
    debugf("T64BENCH,G3_ATTNCACHE_START,ticks_per_sec=%u\n", (unsigned)TICKS_PER_SECOND);
    static const unsigned sizes[] = {512,1024,2048,4096,4096,2048,1024,512};
    int ok = 1;
    for (unsigned b = 0; b < sizeof(sizes)/sizeof(sizes[0]); ++b)
        for (unsigned mode = 0; mode < 2; ++mode)
            for (unsigned pattern = 0; pattern < 2; ++pattern) ok &= run(sizes[b],pattern,mode,b);
    debugf("T64BENCH,G3_ATTNCACHE_DONE,%d\n",ok);
    for (;;) { sc64aux_poll(); wait_ms(10); }
}
