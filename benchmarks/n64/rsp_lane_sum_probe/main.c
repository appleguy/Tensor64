/* RSP lane-sum signature stopwatch. All numbers here are emulator or console CPU Count wall measurements;
 * no direct RSP active-cycle counter exists. CPU preloads all DMEM, reads the output and the signature only after RSP halt.
 * Variants: 0 baseline (production macro), 1 merged constants, 2 merged + lane-sum signature, 3 empty harness control. */
#include <libdragon.h>
#include <inttypes.h>
#include <stdint.h>
#include <string.h>
#include "../crash_recovery.h"
#include "../sc64aux.h"
#include "fixture.h"
#include "sigref.h"
#include "../common/t64_status.h"

DEFINE_RSP_UCODE(rsp_lsum_baseline);
DEFINE_RSP_UCODE(rsp_lsum_merged);
DEFINE_RSP_UCODE(rsp_lsum_sig);
DEFINE_RSP_UCODE(rsp_lsum_empty);

static uint8_t output[128] __attribute__((aligned(16)));
static uint8_t sigbuf[48] __attribute__((aligned(16)));

static uint32_t hash32(const void *buf, unsigned count)
{
    const uint8_t *p = buf;
    uint32_t h = 2166136261u;
    for (unsigned i = 0; i < count; ++i) { h ^= p[i]; h *= 16777619u; }
    return h;
}

static unsigned compare_output(void)
{
    unsigned errors = 0;
    for (unsigned r = 0; r < NROWS; ++r) {
        unsigned tile = r / 8, lane = r % 8;
        uint16_t low = read16(&output[tile * 32 + lane * 2]);
        int16_t high = (int16_t)read16(&output[tile * 32 + 16 + lane * 2]);
        uint32_t raw = ((uint32_t)(uint16_t)high << 16) | low;
        int32_t actual;
        memcpy(&actual, &raw, sizeof(actual));
        if (actual != expected[r]) {
            if (errors < 3) debugf("T64LSUM,DIFF,row=%u,got=%" PRId32 ",want=%" PRId32 "\n", r, actual, expected[r]);
            ++errors;
        }
    }
    return errors;
}

static rsp_ucode_t *select_ucode(unsigned which)
{
    if (which == 0) return &rsp_lsum_baseline;
    if (which == 1) return &rsp_lsum_merged;
    return which == 2 ? &rsp_lsum_sig : &rsp_lsum_empty;
}

static bool sample(unsigned which, unsigned tiles, unsigned phase, unsigned trial)
{
    rsp_ucode_t *ucode = select_ucode(which);
    be32(0x180, tiles);
    /* DMA and IMEM load are expressly OUTSIDE the timed interval. */
    rsp_load(ucode);
    data_cache_hit_writeback(dmem, sizeof(dmem));   /* SP DMA reads RDRAM, not dirty CPU cache lines. */
    rsp_load_data(dmem, DMEM_SIZE, 0);
    uint32_t t0 = TICKS_READ();
    rsp_run_async();
    rsp_wait();                                      /* Count measures launch + polling + RSP + halt. */
    uint32_t t1 = TICKS_READ();
    data_cache_hit_invalidate(output, sizeof(output));
    rsp_read_data(output, sizeof(output), OUT);
    data_cache_hit_invalidate(output, sizeof(output));
    data_cache_hit_invalidate(sigbuf, sizeof(sigbuf));
    rsp_read_data(sigbuf, sizeof(sigbuf), SIGOUT);
    data_cache_hit_invalidate(sigbuf, sizeof(sigbuf));
    unsigned err = which == 3 ? 0 : compare_output();
    if (which == 3) {
        for (unsigned i = 0; i < sizeof(output); ++i) if (output[i]) ++err;
    }
    if (which == 2) {
        uint8_t want[48];
        t64_lanesum_ref(dmem + WEIGHT, want);
        if (memcmp(want, sigbuf, sizeof(want))) ++err;
    } else {
        for (unsigned i = 0; i < sizeof(sigbuf); ++i) if (sigbuf[i]) { ++err; break; }
    }
    char sighex[2 * sizeof(sigbuf) + 1];
    for (unsigned i = 0; i < sizeof(sigbuf); ++i) {
        static const char hex[] = "0123456789abcdef";
        sighex[2 * i] = hex[sigbuf[i] >> 4];
        sighex[2 * i + 1] = hex[sigbuf[i] & 15];
    }
    sighex[2 * sizeof(sigbuf)] = 0;
    uint32_t checksum = hash32(output, sizeof(output));
    debugf("T64LSUM,SAMPLE,scope=cpu-count-wall,emulator_or_console=runtime,"
           "fixture=%u,phase=%u,trial=%u,variant=%u,tiles=%u,ticks=%" PRIu32
           ",hash=%08" PRIx32 ",sig=%s,errors=%u\n",
           fixture_id, phase, trial, which, tiles, (uint32_t)(t1 - t0), checksum, sighex, err);
    return err == 0;
}

int main(void)
{
    t64_crash_recovery_install(); /* First executable line, mandatory. */
    t64_status_init("rsp_lane_sum_probe", T64_BUILD_SHA);
    debug_init_usblog();
    debug_init_emulog(); /* Ares channel, not physical timing evidence. */
    sc64aux_init(NULL);
    rsp_init();
    debugf("T64LSUM,START,version=1,clock_count_hz_nominal=46875000,"
           "rsp_hz_nominal=62500000,mac_per_tile=2048,"
           "fixture_count=4,mode=NO_DMA_IN_BODY\n");
    wait_ms(3000);   /* Allow the host USB debug listener to attach before the first sample. */
    bool ok = true;
    const unsigned lens[] = {64, 256, 1024};
    /* ABBA for each A versus B, same body, fixed fixture, stable word layout. */
    for (unsigned fixture = 0; fixture < 4; ++fixture) {
        init_fixture(fixture);
        for (unsigned length = 0; length < 3; ++length)
            ok &= sample(3, lens[length], 0, length);
        for (unsigned arm = 1; arm < 3; ++arm) {
            for (unsigned length = 0; length < 3; ++length) {
                const unsigned abba[] = {0, arm, arm, 0};
                for (unsigned i = 0; i < 4; ++i)
                    ok &= sample(abba[i], lens[length], arm, i);
            }
        }
    }
    debugf("T64LSUM,DONE,ok=%u\n", (unsigned)ok);
    for (;;) { sc64aux_poll(); wait_ms(10); }
}
