/* Paired GEMV ABBA probe with interrupt-chained PI transfers. CPU Count
 * measures wall time; the group inputs remain resident in DMEM.
 */
#include <libdragon.h>
#include "../common/t64_pwd0.h"
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "../crash_recovery.h"
#include "../kernels/t64_kernels.h"
#include "../sc64aux.h"
#include "../probe_rom1a/oracle_contract.h"
#include "../common/t64_status.h"

DEFINE_RSP_UCODE(rsp_stopwatch_baseline);
DEFINE_RSP_UCODE(rsp_stopwatch_empty);

enum { DMEM_SIZE = 4096, WEIGHT = 0x400, OUT = 0x0c0, NROWS = 32, NCOLS = 64 };
static uint8_t dmem[DMEM_SIZE] __attribute__((aligned(16)));
static uint8_t output[128] __attribute__((aligned(16)));
static int16_t act[NCOLS];
static uint8_t codes[NROWS][NCOLS];
static int32_t expected[NROWS];
static unsigned fixture_id;
#define PI_DRAM (*(volatile uint32_t *)0xA4600000u)
#define PI_CART (*(volatile uint32_t *)0xA4600004u)
#define PI_WRITE (*(volatile uint32_t *)0xA460000Cu)
#define T64_PI_STATUS (*(volatile uint32_t *)0xA4600010u)
#define T64_SP_STATUS (*(volatile uint32_t *)0xA4040010u)
#define PI_BYTES 883328u
#define PI_EXPERT 495360u
#define PI_LAT (*(volatile uint32_t *)0xA4600014u)
#define PI_PWD (*(volatile uint32_t *)0xA4600018u)
#define PI_PGS (*(volatile uint32_t *)0xA460001Cu)
#define PI_RLS (*(volatile uint32_t *)0xA4600020u)
static uint8_t pi_buf[PI_BYTES] __attribute__((aligned(64)));
static uint32_t pi_reference[2];
typedef struct { uint32_t start, end, bytes; } pi_event;
static volatile pi_event pi_events[64];
static volatile unsigned pi_count, pi_active;
static void pi_issue(void) {
    unsigned i=pi_count++, bytes=(i&1) ? PI_EXPERT : PI_BYTES;
    pi_events[i].start=TICKS_READ(); pi_events[i].end=0; pi_events[i].bytes=bytes;
    PI_DRAM=PhysicalAddr(pi_buf); PI_CART=0x10200000u; PI_WRITE=bytes-1;
}
static void pi_isr(void) {
    if (!pi_active || (T64_PI_STATUS & 3u)) return;
    pi_events[pi_count-1].end=TICKS_READ();
    if (pi_count<64) pi_issue();
}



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

#define SP_MEM (*(volatile uint32_t *)0xA4040000u)
#define SP_DRAM (*(volatile uint32_t *)0xA4040004u)
#define SP_READ (*(volatile uint32_t *)0xA4040008u)
#define SP_WRITE (*(volatile uint32_t *)0xA404000Cu)
#define SP_BUSY (*(volatile uint32_t *)0xA4040018u)
#define SP_FULL (*(volatile uint32_t *)0xA4040014u)
#define EVENTS 32
#if defined(G3_DMA_GEOMETRY) && G3_DMA_GEOMETRY==2
/* Shapes with no in-situ row (b-7bk.8.3.5): pitch-256 scales_2d at 2/10/11 rows
 * (16/80/88 B) and contiguous sums at 32/40/48 B. */
static const unsigned widths[]={8,8,8,32,40,48};
static const unsigned heights[]={2,10,11,1,1,1};
static const unsigned pitches[]={256,256,256,32,40,48};
#elif defined(G3_DMA_GEOMETRY)
/* Contiguous transfers and row-pitch/group-count combinations used by G3. */
static const unsigned widths[]={8,128,256,8,8,8,8,8,8,8};
static const unsigned heights[]={1,1,1,8,8,8,8,10,11,16};
static const unsigned pitches[]={8,128,256,32,128,160,176,128,128,128};
#else
static const unsigned widths[]={8,8,8,512,1024,8};
static const unsigned heights[]={8,16,8,1,1,12};
static const unsigned pitches[]={256,256,512,512,1024,256};
#endif
static uint8_t source[16384] __attribute__((aligned(64)));
static uint8_t destination[16384] __attribute__((aligned(64)));
static uint8_t prefetched[1024] __attribute__((aligned(64)));
typedef struct { uint32_t issue0, issue1, first, last, done, seen, pi0, pi1, pin0, pin1; } sp_event;
static sp_event sp_events[EVENTS];
static bool sample(unsigned shape, unsigned direction, unsigned mode, unsigned trial) {
    unsigned width=widths[shape], height=heights[shape], pitch=pitches[shape];
    unsigned encoded=(width-1)|((height-1)<<12)|((pitch-width)<<20);
    be32(0x180,16384);
    for (unsigned i=0;i<1024;i++) dmem[0xc00+i]=(uint8_t)(i*17u+7u);
    memset(destination,0xa5,sizeof destination);
    data_cache_hit_writeback(source,sizeof source);
    data_cache_hit_writeback_invalidate(destination,sizeof destination);
    if (mode) data_cache_hit_writeback_invalidate(pi_buf,sizeof pi_buf);
    rsp_load(&rsp_stopwatch_baseline);
    data_cache_hit_writeback(dmem,sizeof dmem); rsp_load_data(dmem,DMEM_SIZE,0);
    pi_count=0; pi_active=0;
    disable_interrupts();
    if (mode) { T64_PI_STATUS=2u; pi_active=1; set_PI_interrupt(1); pi_issue(); }
    rsp_run_async();
    enable_interrupts();
    uint32_t schedule=TICKS_READ(); unsigned errors=0, rsp_halted=0;
    for (unsigned i=0;i<EVENTS;i++) {
        while ((uint32_t)(TICKS_READ()-schedule)<i*110000u) {}
        if (T64_SP_STATUS & 1u) rsp_halted++;
        while (SP_BUSY || SP_FULL) {}
        SP_MEM=0xc00; SP_DRAM=PhysicalAddr(direction ? destination : source);
        sp_event *e=&sp_events[i];
        disable_interrupts(); e->pi0=mode && !!(T64_PI_STATUS&3u); e->pin0=pi_count; enable_interrupts();
        e->issue0=TICKS_READ();
        if (direction) SP_WRITE=encoded; else SP_READ=encoded;
        e->issue1=TICKS_READ(); e->first=e->last=e->seen=0;
        for (;;) {
            uint32_t before=TICKS_READ();
            unsigned busy=SP_BUSY;
            uint32_t after=TICKS_READ();
            if (!busy) { e->done=after; break; }
            if (!e->seen) e->first=after;
            e->last=before; e->seen++;
            if ((uint32_t)(after-e->issue0)>TICKS_FROM_MS(1000)) { errors++; e->done=after; break; }
        }
        disable_interrupts(); e->pi1=mode && !!(T64_PI_STATUS&3u); e->pin1=pi_count; enable_interrupts();
    }
    uint32_t rsp_busy_at_end=!(T64_SP_STATUS & 1u);
    rsp_wait();
    disable_interrupts(); pi_active=0; set_PI_interrupt(0);
    if (mode) {
        while (T64_PI_STATUS & 3u) {}
        if (!pi_events[pi_count-1].end) pi_events[pi_count-1].end=TICKS_READ();
        T64_PI_STATUS=2u;
    }
    enable_interrupts();
    data_cache_hit_invalidate(output,sizeof output); rsp_read_data(output,sizeof output,OUT);
    data_cache_hit_invalidate(output,sizeof output); errors+=compare_output();
    unsigned bad=0;
    if (direction) {
        data_cache_hit_invalidate(destination,sizeof destination);
        for (unsigned row=0;row<height;row++) for (unsigned col=0;col<pitch;col++) {
            unsigned at=row*pitch+col;
            uint8_t want=col<width?(uint8_t)((row*width+col)*17u+7u):0xa5;
            bad+=destination[at]!=want;
        }
    } else {
        rsp_read_data(prefetched,width*height,0xc00);
        data_cache_hit_invalidate(prefetched,(width*height+15u)&~15u);
        for (unsigned row=0;row<height;row++) for (unsigned col=0;col<width;col++)
            bad+=prefetched[row*width+col]!=source[row*pitch+col];
    }
    uint32_t pi_crc=0;
    if (mode) {
        unsigned n=pi_events[pi_count-1].bytes;
        data_cache_hit_invalidate(pi_buf,n); pi_crc=hash32(pi_buf,n);
        if (!pi_count || pi_crc!=pi_reference[(pi_count-1)&1]) errors++;
    }
    errors+=bad+(rsp_halted!=0)+(!rsp_busy_at_end);
    debugf("T64OCC,SAMPLE,shape=%u,direction=%u,mode=%u,trial=%u,width=%u,height=%u,pitch=%u,transfers=%u,rsp_halted=%u,rsp_busy_end=%u,crc=%08" PRIx32 ",pi_crc=%08" PRIx32 ",dmabad=%u,errors=%u\n",shape,direction,mode,trial,width,height,pitch,(unsigned)pi_count,rsp_halted,(unsigned)rsp_busy_at_end,hash32(output,sizeof output),pi_crc,bad,errors);
    for (unsigned i=0;i<EVENTS;i++) {
        const sp_event *e=&sp_events[i];
        debugf("T64OCC,SP,index=%u,issue0=%" PRIu32 ",issue1=%" PRIu32 ",first=%" PRIu32 ",last=%" PRIu32 ",done=%" PRIu32 ",seen=%" PRIu32 ",pi0=%" PRIu32 ",pi1=%" PRIu32 ",pin0=%" PRIu32 ",pin1=%" PRIu32 "\n",i,e->issue0,e->issue1,e->first,e->last,e->done,e->seen,e->pi0,e->pi1,e->pin0,e->pin1);
    }
    for (unsigned i=0;i<pi_count;i++) debugf("T64OCC,PI,index=%u,bytes=%lu,start=%lu,end=%lu\n",i,(unsigned long)pi_events[i].bytes,(unsigned long)pi_events[i].start,(unsigned long)pi_events[i].end);
    return errors==0;
}

static float nx[1024], ng[1024], ny[1024], nu[1024];
static int16_t na[1024]; static int32_t ns[16];
static bool numeric_sample(unsigned op,unsigned n,unsigned mode,unsigned trial) {
    t64_quant q={na,ns,0,0};
    for (unsigned i=0;i<n;i++) { nx[i]=((int)(i%31)-15)/16.0f; ng[i]=1.0f+(i%5)/16.0f; nu[i]=((int)(i%17)-8)/8.0f; ny[i]=nx[i]; }
    memset(na,0,sizeof na); memset(ns,0,sizeof ns);
    be32(0x180,4096);
    rsp_load(&rsp_stopwatch_baseline); data_cache_hit_writeback(dmem,sizeof dmem); rsp_load_data(dmem,DMEM_SIZE,0);
    if (mode) data_cache_hit_writeback_invalidate(pi_buf,sizeof pi_buf);
    pi_count=0; pi_active=0;
    disable_interrupts(); if (mode) { T64_PI_STATUS=2u; pi_active=1; set_PI_interrupt(1); pi_issue(); }
    rsp_run_async(); enable_interrupts();
    uint32_t pi_before=mode && (T64_PI_STATUS&3u), start=TICKS_READ(); bool ok=true;
    switch(op) {
        case 0: ok=t64_quantize_act(nx,n,&q); break;
        case 1: ok=t64_norm_quant(nx,ng,n,&q,ny); break;
        case 2: t64_swiglu(nx,nu,n,ny); break;
        case 3: t64_vec_add(ny,nu,n); break;
        default: return false;
    }
    uint32_t end=TICKS_READ(), pi_after=mode && (T64_PI_STATUS&3u), rsp_after=!(T64_SP_STATUS&1u);
    rsp_wait(); disable_interrupts(); pi_active=0; set_PI_interrupt(0);
    if (mode) { while (T64_PI_STATUS&3u) {} if (!pi_events[pi_count-1].end) pi_events[pi_count-1].end=TICKS_READ(); T64_PI_STATUS=2u; }
    enable_interrupts();
    data_cache_hit_invalidate(output,sizeof output); rsp_read_data(output,sizeof output,OUT); data_cache_hit_invalidate(output,sizeof output);
    unsigned errors=compare_output();
    if (op<2) {
        ok=ok && q.cols==n && isfinite(q.scale) && q.scale>0;
        for(unsigned g=0;g<n/64;g++) { int32_t sum=0; for(unsigned i=0;i<64;i++) sum+=na[g*64+i]; if(sum!=ns[g]) ok=false; }
    }
    for(unsigned i=0;i<n;i++) if(!isfinite(ny[i])) ok=false;
    uint32_t crc=op<2 ? hash32(na,n*sizeof na[0]) : hash32(ny,n*sizeof ny[0]);
    errors+=!ok+!rsp_after+(mode && (!pi_before || !pi_after));
    if (mode) { unsigned bytes=pi_events[pi_count-1].bytes; data_cache_hit_invalidate(pi_buf,bytes); if(hash32(pi_buf,bytes)!=pi_reference[(pi_count-1)&1]) errors++; }
    debugf("T64OCC,NUM,op=%u,n=%u,mode=%u,trial=%u,start=%" PRIu32 ",end=%" PRIu32 ",ticks=%" PRIu32 ",pi_start=%u,pi_end=%u,rsp_end=%u,crc=%08" PRIx32 ",errors=%u\n",op,n,mode,trial,start,end,end-start,(unsigned)!!pi_before,(unsigned)!!pi_after,(unsigned)rsp_after,crc,errors);
    return errors==0;
}

int main(void)
{
    t64_crash_recovery_install(); /* First executable line, mandatory. */
    t64_status_init("g3_sp_dma_occupancy_probe", T64_BUILD_SHA);
    debug_init_usblog();
    debug_init_emulog(); /* Ares channel, not physical timing evidence. */
    sc64aux_init(NULL);
    rsp_init();
    wait_ms(3000);
    for (unsigned i=0;i<2;i++) {
        unsigned bytes=i ? PI_EXPERT : PI_BYTES;
        data_cache_hit_writeback_invalidate(pi_buf,bytes);
        dma_read(pi_buf,0x10200000u,bytes);
        data_cache_hit_invalidate(pi_buf,bytes);
        pi_reference[i]=hash32(pi_buf,bytes);
    }
    bool pwd0_arm_ok = t64_pwd0_enable_or_boot();
    if (!pwd0_arm_ok) debugf("T64PI,pwd0_arm_failed,boot_timing\n");
    register_PI_handler(pi_isr);
    debugf("T64OCC,START,shared_crc=%08" PRIx32 ",expert_crc=%08" PRIx32 ",lat=%lu,pwd=%lu,pgs=%lu,rls=%lu\n",pi_reference[0],pi_reference[1],(unsigned long)PI_LAT,(unsigned long)PI_PWD,(unsigned long)PI_PGS,(unsigned long)PI_RLS);
    for (unsigned i=0;i<sizeof source;i++) source[i]=(uint8_t)(i*13u+(i>>8)*31u+7u);
    init_fixture(0);
    bool ok=true; if (!pwd0_arm_ok) ok = false;
    for (unsigned shape=0;shape<sizeof widths/sizeof widths[0];shape++) for (unsigned dir=0;dir<2;dir++) {
        const unsigned abba[]={0,1,1,0};
        for (unsigned trial=0;trial<4;trial++) { ok &= sample(shape,dir,abba[trial],trial); sc64aux_poll(); }
    }
#ifndef G3_DMA_GEOMETRY
    for (unsigned op=0;op<4;op++) for (unsigned n=512;n<=1024;n+=512) {
        const unsigned abba[]={0,1,1,0};
        for (unsigned trial=0;trial<4;trial++) { ok &= numeric_sample(op,n,abba[trial],trial); sc64aux_poll(); }
    }
#endif
    debugf("T64OCC,DONE,ok=%u\n",(unsigned)ok);
    for(;;) { sc64aux_poll(); wait_ms(10); }
}
