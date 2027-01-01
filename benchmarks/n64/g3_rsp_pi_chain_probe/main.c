/* Paired queued GEMV with alternating PI idle and G3-sized synthetic reads.
 * CPU Count measures enqueue-to-sync wall time, not RSP active cycles.
 */
#include <libdragon.h>
#include "../common/t64_pwd0.h"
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
static uint8_t output[1024][128] __attribute__((aligned(64)));
static uint8_t weights[16*1024] __attribute__((aligned(64)));
static int16_t inputs[16*64] __attribute__((aligned(64)));
static uint16_t scales[16*4] __attribute__((aligned(64)));
static int32_t sums[16] __attribute__((aligned(64)));
static int16_t act[NCOLS];
static uint8_t codes[NROWS][NCOLS];
static int32_t expected[NROWS];
static unsigned fixture_id;
#define PI_DRAM (*(volatile uint32_t *)0xA4600000u)
#define PI_CART (*(volatile uint32_t *)0xA4600004u)
#define PI_WRITE (*(volatile uint32_t *)0xA460000Cu)
#define T64_PI_STATUS (*(volatile uint32_t *)0xA4600010u)
#define PI_LAT (*(volatile uint32_t *)0xA4600014u)
#define PI_PWD (*(volatile uint32_t *)0xA4600018u)
#define PI_PGS (*(volatile uint32_t *)0xA460001Cu)
#define PI_RLS (*(volatile uint32_t *)0xA4600020u)
enum { PI_SHARED=883328, PI_EXPERT=495360, PI_ROM=0x10200000u, GROUPS=8 };
static uint8_t pi_buf[PI_SHARED] __attribute__((aligned(64)));
static uint32_t references[2];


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

/* Poll and reissue alternating PI transfers during queued G3 commands. */
typedef struct { uint32_t start, end, bytes; } pi_event;
static pi_event events[64];
static unsigned event_count;
static void pi_start_next(void) {
    unsigned bytes=(event_count & 1u) ? PI_EXPERT : PI_SHARED;
    pi_event *e=&events[event_count++];
    e->start=TICKS_READ(); e->end=0; e->bytes=bytes;
    PI_DRAM=PhysicalAddr(pi_buf); PI_CART=PI_ROM; PI_WRITE=bytes-1;
}
static void pi_poll_next(void) {
    if (!(T64_PI_STATUS & 3u) && event_count<64) {
        events[event_count-1].end=TICKS_READ(); T64_PI_STATUS=2u;
        pi_start_next();
    }
}
static bool sample(unsigned mode, unsigned commands, unsigned trial) {
    int32_t sum=0;
    for (unsigned c=0;c<64;c++) sum+=act[c];
    for (unsigned g=0;g<GROUPS;g++) {
        memcpy(weights+g*1024,dmem+WEIGHT,1024);
        memcpy(inputs+g*64,act,128);
        for (unsigned i=0;i<4;i++) scales[g*4+i]=read16(&dmem[0x80+i*2]);
        sums[g]=sum;
    }
    memset(output,0,commands*128);
    data_cache_hit_writeback(weights,GROUPS*1024);
    data_cache_hit_writeback(inputs,GROUPS*128);
    data_cache_hit_writeback(scales,sizeof scales);
    data_cache_hit_writeback(sums,sizeof sums);
    data_cache_hit_writeback_invalidate(output,commands*128);
    if (mode) data_cache_hit_writeback_invalidate(pi_buf,PI_SHARED);
    event_count=0;
    uint32_t start=TICKS_READ();
    if (mode) pi_start_next();
    for (unsigned base=0;base<commands;base+=8) {
        unsigned limit=base+8<commands ? base+8 : commands;
        for (unsigned i=base;i<limit;i++)
            rspq_write(overlay,1,PhysicalAddr(weights),PhysicalAddr(inputs),PhysicalAddr(output[i]),
                       NROWS,PhysicalAddr(scales),PhysicalAddr(sums),GROUPS,0);
        rspq_syncpoint_t done=rspq_syncpoint_new(); rspq_flush();
        while (!rspq_syncpoint_check(done)) { if (mode) pi_poll_next(); }
    }
    uint32_t end=TICKS_READ();
    if (mode) {
        while (T64_PI_STATUS & 3u) {}
        events[event_count-1].end=TICKS_READ(); T64_PI_STATUS=2u;
        data_cache_hit_invalidate(pi_buf,events[event_count-1].bytes);
    }
    uint32_t observed=*(volatile uint32_t *)0xA4000F28u;
    data_cache_hit_invalidate(output,commands*128);
    unsigned errors=0;
    for (unsigned i=0;i<commands;i++) for (unsigned r=0;r<NROWS;r++) {
        unsigned tile=r/8,lane=r%8;
        uint32_t raw=((uint32_t)read16(output[i]+tile*32+16+lane*2)<<16)|read16(output[i]+tile*32+lane*2);
        int32_t actual; memcpy(&actual,&raw,sizeof actual);
        if ((int64_t)actual!=(int64_t)expected[r]*GROUPS) errors++;
    }
    uint32_t pi_crc=mode ? hash32(pi_buf,events[event_count-1].bytes) : 0;
    if (observed!=GROUPS || (mode && pi_crc!=references[(event_count-1)&1u])) errors++;
    debugf("T64CHAIN,SAMPLE,fixture=%u,mode=%u,trial=%u,commands=%u,groups=%u,start=%lu,end=%lu,ticks=%lu,events=%u,crc=%08lx,pi_crc=%08lx,errors=%u\n",fixture_id,mode,trial,commands,commands*GROUPS,(unsigned long)start,(unsigned long)end,(unsigned long)(end-start),event_count,(unsigned long)hash32(output,commands*128),(unsigned long)pi_crc,errors);
    for (unsigned i=0;i<event_count;i++)
        debugf("T64CHAIN,PI,index=%u,bytes=%lu,start=%lu,end=%lu\n",i,(unsigned long)events[i].bytes,(unsigned long)events[i].start,(unsigned long)events[i].end);
    return errors==0;
}
int main(void) {
    t64_crash_recovery_install();
    t64_status_init("g3_rsp_pi_chain_probe", T64_BUILD_SHA);
    debug_init_usblog(); debug_init_emulog(); sc64aux_init(NULL);
    rspq_init(); overlay=rspq_overlay_register(&rsp_scaled_i4);
    wait_ms(3000);
    for (unsigned i=0;i<2;i++) {
        unsigned bytes=i ? PI_EXPERT : PI_SHARED;
        data_cache_hit_writeback_invalidate(pi_buf,bytes);
        dma_read(pi_buf,PI_ROM,bytes); data_cache_hit_invalidate(pi_buf,bytes);
        references[i]=hash32(pi_buf,bytes);
    }
    bool pwd0_arm_ok = t64_pwd0_enable_or_boot();
    if (!pwd0_arm_ok) debugf("T64PI,pwd0_arm_failed,boot_timing\n");
    bool ok=PI_LAT==40 && PI_PWD==0 && PI_PGS==15 && PI_RLS==0;
    if (!pwd0_arm_ok) ok = false;
    debugf("T64CHAIN,START,shared_crc=%08lx,expert_crc=%08lx,lat=%lu,pwd=%lu,pgs=%lu,rls=%lu\n",(unsigned long)references[0],(unsigned long)references[1],(unsigned long)PI_LAT,(unsigned long)PI_PWD,(unsigned long)PI_PGS,(unsigned long)PI_RLS);
    const unsigned sizes[]={64,256,512,1024};
    for (unsigned fixture=0;fixture<2;fixture++) {
        init_fixture(fixture ? 3 : 0);
        for (unsigned trial=0;trial<2;trial++) for (unsigned i=0;i<4;i++) {
            unsigned first=(fixture+trial+i)&1u;
            ok &= sample(first,sizes[i],trial);
            ok &= sample(1-first,sizes[i],trial);
            sc64aux_poll();
        }
    }
    debugf("T64CHAIN,DONE,ok=%u\n",(unsigned)ok);
    for (;;) { sc64aux_poll(); wait_ms(10); }
}
