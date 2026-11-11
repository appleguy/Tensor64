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

DEFINE_RSP_UCODE(rsp_scaled_i4);
static uint32_t overlay;

enum { DMEM_SIZE = 4096, WEIGHT = 0x400, OUT = 0x0c0, NROWS = 32, NCOLS = 64 };
static uint8_t dmem[DMEM_SIZE] __attribute__((aligned(16)));
static uint8_t output_prev[128] __attribute__((aligned(64)));
static uint8_t output[128] __attribute__((aligned(64)));
static uint8_t weights[16*1024] __attribute__((aligned(64)));
static int16_t inputs[16*64] __attribute__((aligned(64)));
static uint16_t scales[16*4] __attribute__((aligned(64)));
static int32_t sums[16] __attribute__((aligned(64)));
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
                           mode == 2 ? 32767u : 512u;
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

static bool sample(unsigned groups)
{
    int32_t sum=0;
    for (unsigned c=0;c<64;c++) sum+=act[c];
    for (unsigned g=0;g<(groups == 1 ? 2 : groups);g++) {
        memcpy(weights+g*1024, dmem+WEIGHT, 1024);
        memcpy(inputs+g*64, act, 128);
        for (unsigned i=0;i<4;i++) scales[g*4+i]=read16(&dmem[0x80+i*2]);
        sums[g]=sum;
    }
    unsigned previous_groups = groups == 1 ? 2 : 1;
    memset(output_prev,0,sizeof output_prev);
    memset(output,0,sizeof output);
    data_cache_hit_writeback(weights,(groups == 1 ? 2 : groups)*1024);
    data_cache_hit_writeback(inputs,(groups == 1 ? 2 : groups)*128);
    data_cache_hit_writeback(scales,sizeof scales);
    data_cache_hit_writeback(sums,sizeof sums);
    data_cache_hit_writeback_invalidate(output_prev,sizeof output_prev);
    data_cache_hit_writeback_invalidate(output,sizeof output);
    rspq_write(overlay,1,PhysicalAddr(weights),PhysicalAddr(inputs),PhysicalAddr(output_prev),
               NROWS,PhysicalAddr(scales),PhysicalAddr(sums),previous_groups,0);
    rspq_write(overlay,1,PhysicalAddr(weights),PhysicalAddr(inputs),PhysicalAddr(output),
               NROWS,PhysicalAddr(scales),PhysicalAddr(sums),groups,0);
    rspq_flush(); rspq_wait();
    uint32_t previous=*(volatile uint32_t *)0xA4000F2Cu;
    uint32_t observed=*(volatile uint32_t *)0xA4000F28u;
    data_cache_hit_invalidate(output_prev,sizeof output_prev);
    data_cache_hit_invalidate(output,sizeof output);
    unsigned errors=0;
    for (unsigned r=0;r<NROWS;r++) {
        unsigned tile=r/8,lane=r%8;
        uint32_t raw=((uint32_t)read16(output+tile*32+16+lane*2)<<16)|read16(output+tile*32+lane*2);
        int32_t actual; memcpy(&actual,&raw,sizeof actual);
        if ((int64_t)actual!=(int64_t)expected[r]*groups) errors++;
        raw=((uint32_t)read16(output_prev+tile*32+16+lane*2)<<16)|read16(output_prev+tile*32+lane*2);
        memcpy(&actual,&raw,sizeof actual);
        if ((int64_t)actual!=(int64_t)expected[r]*previous_groups) errors++;
    }
    if (observed!=groups || previous!=previous_groups) errors++;
    debugf("T64COUNT,SAMPLE,fixture=%u,groups=%u,observed=%lu,crc=%08lx,errors=%u,previous_groups=%u,previous=%lu,previous_crc=%08lx\n",fixture_id,groups,(unsigned long)observed,(unsigned long)hash32(output,sizeof output),errors,previous_groups,(unsigned long)previous,(unsigned long)hash32(output_prev,sizeof output_prev));
    return errors==0;
}
int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("g3_group_counter_probe", T64_BUILD_SHA);
    debug_init_usblog(); debug_init_emulog(); sc64aux_init(NULL);
    rspq_init(); overlay=rspq_overlay_register(&rsp_scaled_i4);
    wait_ms(3000); bool ok=true;
    const unsigned sizes[]={1,2,8,9,16};
    for (unsigned fixture=0;fixture<4;fixture++) {
        init_fixture(fixture);
        for (unsigned i=0;i<5;i++) { ok &= sample(sizes[i]); sc64aux_poll(); }
    }
    debugf("T64COUNT,DONE,ok=%u\n",(unsigned)ok);
    for (;;) { sc64aux_poll(); wait_ms(10); }
}
