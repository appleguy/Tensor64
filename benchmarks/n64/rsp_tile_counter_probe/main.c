/* RSP-only GEMV + SP-DMA ABBA probe. The compute body is the promoted Batch
 * loop; variants add production-style SP DMA (issue, drain, blocking input,
 * output) to each timed tile. All numbers are CPU Count wall measurements
 * (emulator or console); no RSP active-cycle counter exists. The CPU touches
 * nothing between launch and RSP halt. DMA is verified after the run.
 */
#include <libdragon.h>
#include <inttypes.h>
#include <stdint.h>
#include <string.h>
#include "../crash_recovery.h"
#include "../sc64aux.h"
#include "../probe_rom1a/oracle_contract.h"
#include "../common/t64_status.h"

DEFINE_RSP_UCODE(rsp_strided_control);
DEFINE_RSP_UCODE(rsp_strided_overlap);
DEFINE_RSP_UCODE(rsp_strided_blocking);
DEFINE_RSP_UCODE(rsp_strided_counter);
enum { DMEM_SIZE = 4096, WEIGHT = 0x400, OUT = 0x0c0, NROWS = 32, NCOLS = 64, NVAR = 4 };
static uint8_t source[16384] __attribute__((aligned(64)));
static unsigned shape;
static const unsigned widths[] = {8,8,8,512,1024,8};
static const unsigned heights[] = {8,16,8,1,1,12};
static const unsigned pitches[] = {256,256,512,0,0,256};
static uint8_t dmem[DMEM_SIZE] __attribute__((aligned(16)));
static uint8_t output[128] __attribute__((aligned(16)));
static uint8_t dma_out[128] __attribute__((aligned(16)));
static uint8_t prefetched[1024] __attribute__((aligned(16)));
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
    uint32_t h = 2166136261u;
    for (unsigned i = 0; i < count; ++i) {
        h ^= p[i];
        h *= 16777619u;
    }
    return h;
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

static uint32_t crc32(const uint8_t *p, unsigned n)
{
    uint32_t c = 0xffffffffu;
    while (n--) { c ^= *p++; for (unsigned b=0;b<8;b++) c=(c>>1)^(0xedb88320u & -(c&1u)); }
    return ~c;
}
static rsp_ucode_t *select_ucode(unsigned which)
{
    static rsp_ucode_t *const table[NVAR] = { &rsp_strided_control, &rsp_strided_overlap, &rsp_strided_blocking, &rsp_strided_counter };
    return table[which];
}
static unsigned dma_check(unsigned which, uint32_t *crc)
{
    if (!which) { *crc=0; return 0; }
    unsigned width=widths[shape], height=heights[shape], pitch=pitches[shape];
    unsigned size=width*height, bad=0;
    rsp_read_data(prefetched, size, 0xc00);
    data_cache_hit_invalidate(prefetched, size);
    for (unsigned row=0;row<height;row++)
        for (unsigned col=0;col<width;col++)
            bad += prefetched[row*width+col] != source[row*(pitch ? pitch : width)+col];
    *crc=crc32(prefetched,size);
    return bad;
}

static bool sample(unsigned which, unsigned tiles, unsigned phase,
                   unsigned trial)
{
    rsp_ucode_t *ucode = select_ucode(which);
    be32(0x180, tiles);
    be32(0x184, PhysicalAddr(source));
    be32(0x190, ((heights[shape]-1) << 12) | (widths[shape]-1));
    be32(0x194, pitches[shape]);
    data_cache_hit_writeback(source, sizeof(source));
    be32(0x188, PhysicalAddr(dmem));
    be32(0x18c, PhysicalAddr(dma_out));
    memset(dma_out, 0, sizeof(dma_out));
    data_cache_hit_writeback_invalidate(dma_out, sizeof(dma_out));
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
    unsigned err = compare_output();
    uint32_t dma_crc;
    unsigned dma_bad = dma_check(which, &dma_crc);
    if (which == 3) {
        uint8_t counter[16] __attribute__((aligned(16)));
        rsp_read_data(counter, sizeof(counter), 0xf20);
        data_cache_hit_invalidate(counter, sizeof(counter));
        if (counter[4] || counter[5] || counter[6] || counter[7] != 1) ++dma_bad;
    }
    err += dma_bad;
    uint32_t checksum = hash32(output, sizeof(output));
    debugf("T64RSP,SAMPLE,scope=cpu-count-wall,emulator_or_console=runtime,"
           "fixture=%u,shape=%u,phase=%u,trial=%u,variant=%u,tiles=%u,ticks=%" PRIu32
           ",hash=%08" PRIx32 ",crc=%08" PRIx32 ",errors=%u,dmabad=%u\n",
           fixture_id, shape, phase, trial, which, tiles, (uint32_t)(t1 - t0), checksum, dma_crc, err, dma_bad);
    return err == 0;
}

int main(void)
{
    t64_crash_recovery_install(); /* First executable line, mandatory. */
    t64_status_init("rsp_tile_counter_probe", T64_BUILD_SHA);
    debug_init_usblog();
    debug_init_emulog(); /* Ares channel, not physical timing evidence. */
    sc64aux_init(NULL);
    rsp_init();
    debugf("T64RSP,START,version=1,clock_count_hz_nominal=46875000,"
           "rsp_hz_nominal=62500000,mac_per_tile=2048,"
           "fixture_count=4,mode=SP_DMA_IN_TIMED_TILE\n");
    /* Allow the host USB debug listener to attach before the first sample. */
    wait_ms(3000);
    bool ok = true;
    const unsigned lens[] = {64, 256, 1024};
    /* ABBA: nodma (A) against each DMA variant (B), same body and fixture. */
    for (unsigned i=0;i<sizeof(source);i++) source[i]=(uint8_t)(i*17u+(i>>8)*31u+7u);
    for (shape=0;shape<1;shape++) for (unsigned fixture = 0; fixture < 2; ++fixture) {
        init_fixture(fixture);
        for (unsigned arm = 1; arm < NVAR; ++arm) {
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
