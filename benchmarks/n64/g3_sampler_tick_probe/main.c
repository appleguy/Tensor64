/* Isolated G3 T-75 selection: synthetic, deterministic inputs; CP0 ticks. */
#include <libdragon.h>
#include <stdint.h>
#include <inttypes.h>
#include "../sc64aux.h"
#include "../crash_recovery.h"
#include "../g3_champ16k_runtime_v1/t75_sampler.h"
#include "../common/t64_status.h"

static t64_t75 state;
static int32_t logits[T64_T75_MAX_VOCAB];

static int run(unsigned n, unsigned pattern, unsigned block) {
    const unsigned expected = n / 2;
    if (!t64_t75_init(&state, n)) return 0;
    for (unsigned i = 0; i < n; ++i) {
        logits[i] = -(int32_t)((i * 17u + pattern * 29u) % 32767u);
        if ((i + pattern) % 3u == 0 && i != expected && !t64_t75_observe(&state, i)) return 0;
    }
    logits[expected] = 100000;
    for (unsigned rep = 0; rep < 9; ++rep) {
        unsigned winner = n;
        uint32_t start = TICKS_READ();
        bool ok = t64_t75_select(&state, logits, n, &winner);
        uint32_t ticks = TICKS_READ() - start;
        if (!ok || winner != expected) {
            debugf("T64BENCH,G3_SAMPLER_FAIL,n=%u,pattern=%u,rep=%u,winner=%u\n", n, pattern, rep, winner);
            return 0;
        }
        debugf("T64BENCH,G3_SAMPLER,block=%u,n=%u,pattern=%u,rep=%u,ticks=%" PRIu32 ",winner=%u\n", block, n, pattern, rep, ticks, winner);
        sc64aux_poll();
    }
    return 1;
}
int main(void) {
    t64_crash_recovery_install();
    t64_status_init("g3_sampler_tick_probe", T64_BUILD_SHA);
    debug_init_usblog();
    sc64aux_init(NULL);
    debugf("T64BENCH,G3_SAMPLER_START,ticks_per_sec=%u\n", (unsigned)TICKS_PER_SECOND);
    /* Pattern 0 calibrates, pattern 1 and the intermediate sizes are held out. */
    static const unsigned sizes[] = {2048, 4096, 8192, 12288, 16384, 16384, 12288, 8192, 4096, 2048};
    int ok = 1;
    for (unsigned b = 0; b < sizeof(sizes)/sizeof(sizes[0]); ++b)
        for (unsigned p = 0; p < 2; ++p) ok &= run(sizes[b], p, b);
    debugf("T64BENCH,G3_SAMPLER_DONE,%d\n", ok);
    for (;;) { sc64aux_poll(); wait_ms(10); }
}
