/* RSP-only GEMV ABBA probe. All numbers here are emulator or future console
 * CPU Count wall measurements; no direct RSP active-cycle counter exists.
 * CPU preloads all DMEM, and reads the final output only after RSP halt.
 */
#include <libdragon.h>
#include <inttypes.h>
#include <stdint.h>
#include <string.h>
#include "../crash_recovery.h"
#include "../sc64aux.h"
#include "../probe_rom1a/oracle_contract.h"
#include "../common/t64_status.h"

DEFINE_RSP_UCODE(rsp_stopwatch_baseline);
DEFINE_RSP_UCODE(rsp_stopwatch_early);
DEFINE_RSP_UCODE(rsp_stopwatch_hoist);
DEFINE_RSP_UCODE(rsp_stopwatch_empty);

enum { DMEM_SIZE = 4096, WEIGHT = 0x400, OUT = 0x0c0, NROWS = 32, NCOLS = 64 };
static uint8_t dmem[DMEM_SIZE] __attribute__((aligned(16)));
static uint8_t output[128] __attribute__((aligned(16)));
static int16_t act[NCOLS];
static uint8_t codes[NROWS][NCOLS];
static int32_t expected[NROWS];
static unsigned fixture_id;

static void be16(unsigned off, uint16_t v)
{
    dmem[off] = (uint8_t)(v >> 8);
    dmem[off + 1] = (uint8_t)v;
}

static void be32(unsigned off, uint32_t v)
{
    dmem[off] = (uint8_t)(v >> 24);
    dmem[off + 1] = (uint8_t)(v >> 16);
    dmem[off + 2] = (uint8_t)(v >> 8);
    dmem[off + 3] = (uint8_t)v;
}

static uint16_t read16(const uint8_t *p)
{
    return ((uint16_t)p[0] << 8) | p[1];
}

static uint32_t hash32(const void *buf, unsigned count)
{
    const uint8_t *p = buf;
    uint32_t h = 0xffffffffu;
    for (unsigned i = 0; i < count; ++i) {
        h ^= p[i];
        for (unsigned b = 0; b < 8; ++b)
            h = (h >> 1) ^ (0xedb88320u & -(h & 1u));
    }
    return ~h;
}

static void init_fixture(unsigned mode)
{
    fixture_id = mode;
    const uint16_t scale = mode == 0 ? 512u : mode == 1 ? 1u :
                           mode == 2 ? 32767u : 65535u;
    memset(dmem, 0, sizeof(dmem));
    int32_t sum = 0;
    for (unsigned c = 0; c < NCOLS; ++c) {
        int16_t x = mode == 3 ? (int16_t)((c & 1u) ? 8191 : -8191) :
                    (int16_t)((int)((c * 173u + 41u) % 4093u) - 2046);
        act[c] = x;
        sum += x;
        be16(2 * c, (uint16_t)x);
    }
    be32(0x90, (uint32_t)sum);
    for (unsigned r = 0; r < NROWS; ++r) {
        int32_t centered[NCOLS];
        for (unsigned c = 0; c < NCOLS; ++c) {
            unsigned n = ((r * 7u + c * 11u + (r ^ c) * 3u + 5u) >> 1) & 15u;
            codes[r][c] = (uint8_t)n;
            centered[c] = (int32_t)n - 8;
            unsigned off = WEIGHT + (r / 8u) * 256u +
                           (c / 4u) * 16u + (r % 8u) * 2u;
            uint16_t w = read16(&dmem[off]);
            unsigned shift = (c % 4u) * 4u;
            w = (uint16_t)((w & ~(15u << shift)) | (n << shift));
            be16(off, w);
        }
        expected[r] = t64_probe_grouped_contribution(
            t64_probe_dot_i32_i16(centered, act, NCOLS), scale);
    }
    /* Scales are one signed-safe unsigned Q0.15 16-bit scalar per row tile. */
    for (unsigned i = 0; i < 4; ++i)
        be16(0x80 + 2 * i, scale);
    const uint16_t constants[4] = { 15, 4096, 256, 16 };
    for (unsigned i = 0; i < 4; ++i)
        for (unsigned lane = 0; lane < 8; ++lane)
            be16(0x300 + i * 16 + lane * 2, constants[i]);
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
            if (errors < 3) debugf("T64RSP,DIFF,row=%u,got=%" PRId32 ",want=%" PRId32 "\n",
                                   r, actual, expected[r]);
            ++errors;
        }
    }
    return errors;
}

static rsp_ucode_t *select_ucode(unsigned which)
{
    if (which == 0) return &rsp_stopwatch_baseline;
    if (which == 1) return &rsp_stopwatch_early;
    return which == 2 ? &rsp_stopwatch_hoist : &rsp_stopwatch_empty;
}

static bool sample(unsigned which, unsigned tiles, unsigned phase,
                   unsigned trial)
{
    rsp_ucode_t *ucode = select_ucode(which);
    be32(0x180, tiles);
    /* DMA and IMEM load are expressly OUTSIDE the timed interval. */
    rsp_load(ucode);
    /* SP DMA reads RDRAM, not dirty CPU cache lines. */
    data_cache_hit_writeback(dmem, sizeof(dmem));
    rsp_load_data(dmem, DMEM_SIZE, 0);
    uint32_t t0 = TICKS_READ();
    rsp_run_async();
    /* libdragon waits on HALT; Count measures launch + polling + RSP + halt. */
    rsp_wait();
    uint32_t t1 = TICKS_READ();
    data_cache_hit_invalidate(output, sizeof(output));
    rsp_read_data(output, sizeof(output), OUT);
    data_cache_hit_invalidate(output, sizeof(output));
    unsigned err = which == 3 ? 0 : compare_output();
    if (which == 3) {
        for (unsigned i = 0; i < sizeof(output); ++i)
            if (output[i]) ++err;
    }
    uint32_t checksum = hash32(output, sizeof(output));
    debugf("T64RSP,SAMPLE,scope=cpu-count-wall,emulator_or_console=runtime,"
           "fixture=%u,phase=%u,trial=%u,variant=%u,tiles=%u,ticks=%" PRIu32
           ",hash=%08" PRIx32 ",errors=%u\n",
           fixture_id, phase, trial, which, tiles, (uint32_t)(t1 - t0), checksum, err);
    return err == 0;
}

int main(void)
{
    t64_crash_recovery_install(); /* First executable line, mandatory. */
    t64_status_init("rsp_scaled_group_probe", T64_BUILD_SHA);
    debug_init_usblog();
    debug_init_emulog(); /* Ares channel, not physical timing evidence. */
    sc64aux_init(NULL);
    rsp_init();
    debugf("T64RSP,START,version=1,clock_count_hz_nominal=46875000,"
           "rsp_hz_nominal=62500000,mac_per_tile=2048,"
           "fixture_count=4,mode=NO_DMA_IN_BODY\n");
    /* Allow the host USB debug listener to attach before the first sample. */
    wait_ms(3000);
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
    debugf("T64RSP,DONE,ok=%u\n", (unsigned)ok);
    for (;;) { sc64aux_poll(); wait_ms(10); }
}
