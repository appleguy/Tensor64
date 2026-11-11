/*
 * Physical RSP INT4 multi-position probe. CPU Count measures launch + RSP
 * wall time through HALT; no direct RSP active-cycle counter is available.
 * Inputs are CPU-preloaded and all data reads/writes are outside the interval.
 */
#include <libdragon.h>
#include <inttypes.h>
#include <stdint.h>
#include <string.h>
#include "../crash_recovery.h"
#include "../sc64aux.h"
#include "../probe_rom1a/oracle_contract.h"
#include "../common/t64_status.h"

DEFINE_RSP_UCODE(rsp_multipos);

enum {
    DMEM_SIZE = 4096,
    ACT = 0x000,
    WEIGHT = 0x400,
    OUT = 0x800,
    SUMS = 0xc00,
    SCALES = 0xc40,
    CONST = 0xd00,
    PARAM_M = 0xf00,
    PARAM_REPEATS = 0xf04,
    PARAM_REUSE = 0xf08,
    MAX_POSITIONS = 8,
    NROWS = 32,
    NCOLS = 64,
    OUTPUT_PER_POSITION = 128,
};

static uint8_t dmem[DMEM_SIZE] __attribute__((aligned(16)));
static uint8_t output[MAX_POSITIONS * OUTPUT_PER_POSITION] __attribute__((aligned(16)));
static int16_t act[MAX_POSITIONS][NCOLS];
static uint8_t codes[NROWS][NCOLS];
static int32_t expected[MAX_POSITIONS][NROWS];
static unsigned fixture_id;
static unsigned current_m;

static void be16(unsigned off, uint16_t value)
{
    dmem[off] = (uint8_t)(value >> 8);
    dmem[off + 1] = (uint8_t)value;
}

static void be32(unsigned off, uint32_t value)
{
    dmem[off] = (uint8_t)(value >> 24);
    dmem[off + 1] = (uint8_t)(value >> 16);
    dmem[off + 2] = (uint8_t)(value >> 8);
    dmem[off + 3] = (uint8_t)value;
}

static uint16_t read16(const uint8_t *p)
{
    return ((uint16_t)p[0] << 8) | p[1];
}

static uint32_t hash32(const void *buf, unsigned count)
{
    const uint8_t *p = buf;
    uint32_t hash = 2166136261u;
    for (unsigned i = 0; i < count; ++i) {
        hash ^= p[i];
        hash *= 16777619u;
    }
    return hash;
}

static void init_fixture(unsigned mode)
{
    fixture_id = mode;
    const uint16_t scale = mode == 0 ? 512u : mode == 1 ? 1u :
                           mode == 2 ? 32767u : 65535u;
    memset(dmem, 0, sizeof(dmem));

    for (unsigned p = 0; p < MAX_POSITIONS; ++p) {
        int32_t sum = 0;
        for (unsigned c = 0; c < NCOLS; ++c) {
            int16_t value = mode == 3 ?
                (int16_t)(((c + p) & 1u) ? 8191 : -8191) :
                (int16_t)((int)((c * 173u + p * 97u + 41u) % 4093u) - 2046);
            act[p][c] = value;
            sum += value;
            be16(ACT + p * 128u + c * 2u, (uint16_t)value);
        }
        be32(SUMS + p * 4u, (uint32_t)sum);
    }

    for (unsigned r = 0; r < NROWS; ++r) {
        int32_t centered[NCOLS];
        for (unsigned c = 0; c < NCOLS; ++c) {
            unsigned nibble = ((r * 7u + c * 11u + (r ^ c) * 3u + 5u) >> 1) & 15u;
            codes[r][c] = (uint8_t)nibble;
            centered[c] = (int32_t)nibble - 8;
            unsigned off = WEIGHT + (r / 8u) * 256u +
                           (c / 4u) * 16u + (r % 8u) * 2u;
            uint16_t packed = read16(&dmem[off]);
            unsigned shift = (c % 4u) * 4u;
            packed = (uint16_t)((packed & ~(15u << shift)) | (nibble << shift));
            be16(off, packed);
        }
        for (unsigned p = 0; p < MAX_POSITIONS; ++p) {
            expected[p][r] = t64_probe_grouped_contribution(
                t64_probe_dot_i32_i16(centered, act[p], NCOLS), scale);
        }
    }

    /* One scale scalar per eight-row group, matching the production layout. */
    for (unsigned group = 0; group < 4; ++group)
        be16(SCALES + group * 2u, scale);
    const uint16_t constants[4] = { 15, 4096, 256, 16 };
    for (unsigned i = 0; i < 4; ++i)
        for (unsigned lane = 0; lane < 8; ++lane)
            be16(CONST + i * 16u + lane * 2u, constants[i]);
}

static unsigned compare_output(void)
{
    unsigned errors = 0;
    for (unsigned p = 0; p < current_m; ++p) {
        for (unsigned r = 0; r < NROWS; ++r) {
            unsigned tile = r / 8u;
            unsigned lane = r % 8u;
            const uint8_t *at = &output[p * OUTPUT_PER_POSITION + tile * 32u + lane * 2u];
            uint16_t low = read16(at);
            int16_t high = (int16_t)read16(at + 16u);
            uint32_t raw = ((uint32_t)(uint16_t)high << 16) | low;
            int32_t actual;
            memcpy(&actual, &raw, sizeof(actual));
            if (actual != expected[p][r]) {
                if (errors < 3)
                    debugf("T64MP,DIFF,pos=%u,row=%u,got=%" PRId32 ",want=%" PRId32 "\n",
                           p, r, actual, expected[p][r]);
                ++errors;
            }
        }
    }
    return errors;
}

static bool sample(unsigned m, unsigned repeats, unsigned reuse,
                   unsigned phase, unsigned trial)
{
    current_m = m;
    const bool trace_first = fixture_id == 0 && m == 1 && repeats == 64 &&
                             reuse == 0 && trial == 0;
    be32(PARAM_M, m);
    be32(PARAM_REPEATS, repeats);
    be32(PARAM_REUSE, reuse);

    /* Ucode, input DMA, and output reads are outside the Count interval. */
    if (trace_first) debugf("T64MP,STAGE,stage=before_rsp_load\n");
    rsp_load(&rsp_multipos);
    if (trace_first) debugf("T64MP,STAGE,stage=after_rsp_load\n");
    data_cache_hit_writeback(dmem, sizeof(dmem));
    rsp_load_data(dmem, DMEM_SIZE, 0);
    if (trace_first) debugf("T64MP,STAGE,stage=after_dmem_load\n");
    uint32_t t0 = TICKS_READ();
    rsp_run_async();
    rsp_wait();
    uint32_t t1 = TICKS_READ();
    if (trace_first) debugf("T64MP,STAGE,stage=after_rsp_wait\n");
    data_cache_hit_invalidate(output, sizeof(output));
    rsp_read_data(output, m * OUTPUT_PER_POSITION, OUT);
    data_cache_hit_invalidate(output, sizeof(output));

    unsigned errors = compare_output();
    uint32_t hash = hash32(output, m * OUTPUT_PER_POSITION);
    debugf("T64MP,SAMPLE,scope=cpu-count-wall,fixture=%u,phase=%u,trial=%u,"
           "m=%u,reuse=%u,repeats=%u,ticks=%" PRIu32 ",hash=%08" PRIx32
           ",errors=%u\n", fixture_id, phase, trial, m, reuse, repeats,
           (uint32_t)(t1 - t0), hash, errors);
    return errors == 0;
}

int main(void)
{
    t64_crash_recovery_install(); /* First executable line, mandatory. */
    t64_status_init("rsp_multipos_i4_probe", T64_BUILD_SHA);
    debug_init_usblog();
    debug_init_emulog(); /* Ares channel; never physical timing evidence. */
    debugf("T64MP,BOOT,stage=debug_initialized\n");
    sc64aux_init(NULL);
    debugf("T64MP,BOOT,stage=aux_initialized\n");
    rsp_init();
    debugf("T64MP,BOOT,stage=rsp_initialized\n");
    debugf("T64MP,START,version=1,clock_count_hz_nominal=46875000,"
           "rsp_hz_nominal=62500000,rows=32,columns=64,"
           "mac_per_position=2048,fixture_count=4,"
           "m_values=1:2:4:8,repeats=64:256:1024,mode=NO_DMA_IN_BODY\n");
    wait_ms(3000); /* Give the USB debug listener time to attach. */

    bool ok = true;
    const unsigned ms[] = { 1, 2, 4, 8 };
    const unsigned repeats[] = { 64, 256, 1024 };
    for (unsigned fixture = 0; fixture < 4; ++fixture) {
        init_fixture(fixture);
        for (unsigned mi = 0; mi < sizeof(ms) / sizeof(ms[0]); ++mi) {
            for (unsigned length = 0; length < sizeof(repeats) / sizeof(repeats[0]); ++length) {
                const unsigned abba[] = { 0, 1, 1, 0 };
                for (unsigned trial = 0; trial < 4; ++trial) {
                    ok &= sample(ms[mi], repeats[length], abba[trial],
                                 abba[trial], trial);
                }
            }
        }
    }
    debugf("T64MP,DONE,ok=%u\n", (unsigned)ok);
    for (;;) { sc64aux_poll(); wait_ms(10); }
}
