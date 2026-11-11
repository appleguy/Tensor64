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
DEFINE_RSP_UCODE(rsp_stopwatch_empty);

enum { DMEM_SIZE = 4096, WEIGHT = 0x400, OUT = 0x0c0, NROWS = 32, NCOLS = 64 };
static uint8_t dmem[DMEM_SIZE] __attribute__((aligned(16)));
static uint8_t output[128] __attribute__((aligned(16)));
static uint32_t group_count[4] __attribute__((aligned(16)));
static int16_t act[NCOLS];
static uint8_t codes[NROWS][NCOLS];
static int32_t expected[NROWS];
static unsigned fixture_id;
#define PI_DRAM (*(volatile uint32_t *)0xA4600000u)
#define PI_CART (*(volatile uint32_t *)0xA4600004u)
#define PI_WRITE (*(volatile uint32_t *)0xA460000Cu)
#define T64_PI_STATUS (*(volatile uint32_t *)0xA4600010u)
#define T64_SP_STATUS (*(volatile uint32_t *)0xA4040010u)
#define PI_BYTES (64u*1024u)
static uint8_t pi_buf[PI_BYTES] __attribute__((aligned(64)));
static uint32_t pi_reference;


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
            /* Paired production layout: low row 0..7, high row 8..15;
             * high nibble is centered by flipping its sign bit. */
            unsigned off = WEIGHT + (r / 16u) * 512u + c * 8u + (r % 8u);
            if ((r % 16u) < 8u) dmem[off] |= (uint8_t)n;
            else dmem[off] |= (uint8_t)((n ^ 8u) << 4);
        }
        expected[r] = t64_probe_grouped_contribution(
            t64_probe_dot_i32_i16(centered, act, NCOLS), scale);
    }
    /* Scales are one signed-safe unsigned Q0.15 16-bit scalar per row tile. */
    for (unsigned i = 0; i < 4; ++i)
        be16(0x80 + 2 * i, scale);
    const uint16_t paired_constants[8] = { 0, 0x0f00, 256, (uint16_t)-512, 8, 0, 0, 0 };
    for (unsigned lane = 0; lane < 8; ++lane)
        be16(0x350 + lane * 2, paired_constants[lane]);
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

static bool sample(unsigned mode, unsigned tiles, unsigned trial)
{
    be32(0x180, tiles);
    rsp_load(&rsp_stopwatch_baseline);
    data_cache_hit_writeback(dmem, sizeof(dmem));
    rsp_load_data(dmem, DMEM_SIZE, 0);
    data_cache_hit_writeback_invalidate(pi_buf, sizeof(pi_buf));
    unsigned transfers=0, timed_out=0;
    disable_interrupts();
    uint32_t t0=TICKS_READ();
    rsp_run_async();
    while (!(T64_SP_STATUS & 1u)) {
        if (mode && !(T64_PI_STATUS & 3u)) {
            PI_DRAM=PhysicalAddr(pi_buf);
            PI_CART=0x10000000u;
            PI_WRITE=PI_BYTES-1u;
            ++transfers;
        }
        if ((uint32_t)(TICKS_READ()-t0)>TICKS_FROM_MS(1000)) { timed_out=1; break; }
    }
    uint32_t t1=TICKS_READ();
    while (T64_PI_STATUS & 3u) {
        if ((uint32_t)(TICKS_READ()-t1)>TICKS_FROM_MS(1000)) { timed_out=1; break; }
    }
    T64_PI_STATUS=2u;
    enable_interrupts();
    rsp_wait();
    data_cache_hit_invalidate(output,sizeof(output));
    rsp_read_data(output,sizeof(output),OUT);
    data_cache_hit_invalidate(output,sizeof(output));
    rsp_read_data(group_count, sizeof(group_count), 0x188);
    data_cache_hit_invalidate(&group_count, sizeof(group_count));
    unsigned errors=compare_output();
    if (group_count[0] != tiles) ++errors;
    uint32_t pi_crc=0;
    if (mode) {
        data_cache_hit_invalidate(pi_buf,sizeof(pi_buf));
        pi_crc=hash32(pi_buf,sizeof(pi_buf));
        if (!transfers || pi_crc!=pi_reference) ++errors;
    }
    errors+=timed_out;
    debugf("T64PI,SAMPLE,fixture=%u,mode=%u,trial=%u,tiles=%u,start=%" PRIu32 ",end=%" PRIu32 ",ticks=%" PRIu32 ",transfers=%u,groups=%u,crc=%08" PRIx32 ",pi_crc=%08" PRIx32 ",errors=%u\n",fixture_id,mode,trial,tiles,t0,t1,t1-t0,transfers,(unsigned)group_count[0],hash32(output,sizeof(output)),pi_crc,errors);
    return errors==0;
}

int main(void)
{
    t64_crash_recovery_install(); /* First executable line, mandatory. */
    t64_status_init("rsp_paired_group_counter_probe", T64_BUILD_SHA);
    debug_init_usblog();
    debug_init_emulog(); /* Ares channel, not physical timing evidence. */
    sc64aux_init(NULL);
    rsp_init();
    wait_ms(3000);
    data_cache_hit_writeback_invalidate(pi_buf,sizeof(pi_buf));
    dma_read(pi_buf,0x10000000u,sizeof(pi_buf));
    data_cache_hit_invalidate(pi_buf,sizeof(pi_buf));
    pi_reference=hash32(pi_buf,sizeof(pi_buf));
    debugf("T64PI,START,pi_reference=%08" PRIx32 ",bytes=%u\n",pi_reference,PI_BYTES);
    bool ok=true; const unsigned lens[]={64,256,1024};
    for (unsigned fixture=0;fixture<4;fixture++) {
        init_fixture(fixture);
        for (unsigned length=0;length<3;length++) {
            const unsigned abba[]={0,1,1,0};
            for (unsigned trial=0;trial<4;trial++) { ok &= sample(abba[trial],lens[length],trial); sc64aux_poll(); }
        }
    }
    debugf("T64PI,DONE,ok=%u\n",(unsigned)ok);
    for(;;) { sc64aux_poll(); wait_ms(10); }
}
