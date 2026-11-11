/* Paired GEMV ABBA probe with interrupt-chained PI transfers. CPU Count
 * measures wall time, including command and observation overhead.
 */
#include <libdragon.h>
#include <inttypes.h>
#include <stdint.h>
#include <string.h>
#include "../crash_recovery.h"
#include "fixtures.h"
#include "pi_manifest.h"
#include "trained_oracle.h"
#ifndef CODEC_FORMAT
#define CODEC_FORMAT 0
#endif
#include "../sc64aux.h"
#include "../probe_rom1a/oracle_contract.h"

DEFINE_RSP_UCODE(rsp_scaled_i4);
static uint32_t overlay;
static uint8_t command_weights[8*1040] __attribute__((aligned(64)));
static int16_t command_act[8*64] __attribute__((aligned(64)));
static uint16_t command_scales[8*4] __attribute__((aligned(64)));
static int32_t command_sum[8] __attribute__((aligned(64)));

enum { DMEM_SIZE = 4096, WEIGHT = 0x400, OUT = 0x0c0, NROWS = 32, NCOLS = 64 };
static uint8_t dmem[DMEM_SIZE] __attribute__((aligned(16)));
static uint8_t output[128] __attribute__((aligned(16)));
static uint8_t trained_output[512] __attribute__((aligned(64)));
static int16_t act[NCOLS];
static uint8_t codes[NROWS][NCOLS];
static int32_t expected[NROWS];
static int32_t expected_sum[NROWS];
static unsigned fixture_id;
#define PI_DRAM (*(volatile uint32_t *)0xA4600000u)
#define PI_CART (*(volatile uint32_t *)0xA4600004u)
#define PI_WRITE (*(volatile uint32_t *)0xA460000Cu)
#define T64_PI_STATUS (*(volatile uint32_t *)0xA4600010u)
#define T64_SP_STATUS (*(volatile uint32_t *)0xA4040010u)
#define PI_LAT (*(volatile uint32_t *)0xA4600014u)
#define PI_PWD (*(volatile uint32_t *)0xA4600018u)
#define PI_PGS (*(volatile uint32_t *)0xA460001Cu)
#define PI_RLS (*(volatile uint32_t *)0xA4600020u)
static uint8_t pi_buf[PI_BUFFER_BYTES] __attribute__((aligned(64)));
static uint32_t pi_reference[2];
typedef struct { uint32_t start, end, bytes; } pi_event;
static volatile pi_event pi_events[64];
static volatile unsigned pi_count, pi_active;
static void pi_issue(void) {
    unsigned i=pi_count++, bytes=(i&1) ? PI_EXPERT : PI_BYTES;
    pi_events[i].start=TICKS_READ(); pi_events[i].end=0; pi_events[i].bytes=bytes;
    PI_DRAM=PhysicalAddr(pi_buf); PI_CART=0x10200000u + ((i&1) ? PI_EXPERT_OFFSET : 0); PI_WRITE=bytes-1;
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

static uint32_t read32(const uint8_t *p)
{
    return ((uint32_t)p[0]<<24)|((uint32_t)p[1]<<16)|((uint32_t)p[2]<<8)|p[3];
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
            unsigned n = (mode != 1u && (r+c)%10u<8u) ? (mode == 2u ? 3u : 8u) : (((r * 7u + c * 11u + (r ^ c) * 3u + 5u) >> 1) & 15u);
#if CODEC_FORMAT == 2
            n &= 14u; /* floor to the even Q4 code represented by Q3 */
#endif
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
#if CODEC_FORMAT == 1
    if (mode == 1) {
        memcpy(dmem+0x800, lossless_raw, sizeof(lossless_raw));
        memcpy(dmem+0xc00, book_raw, sizeof(book_raw));
        dmem[0xc10]=1;
    } else if (mode == 2) {
        memcpy(dmem+0x800, lossless_encoded2, sizeof(lossless_encoded2));
        memcpy(dmem+0xc00, book_encoded2, sizeof(book_encoded2));
    } else {
        memcpy(dmem+0x800, lossless_encoded, sizeof(lossless_encoded));
        memcpy(dmem+0xc00, book_encoded, sizeof(book_encoded));
    }
#elif CODEC_FORMAT == 2
    if (mode == 1) memcpy(dmem+0x800, q3_raw, sizeof(q3_raw));
    else if (mode == 2) memcpy(dmem+0x800, q3_encoded2, sizeof(q3_encoded2));
    else memcpy(dmem+0x800, q3_encoded, sizeof(q3_encoded));
#endif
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
        if (actual != expected_sum[r]) {
            if (errors < 3) debugf("T64RSP,DIFF,row=%u,got=%" PRId32 ",want=%" PRId32 "\n",
                                   r, actual, expected_sum[r]);
            ++errors;
        }
    }
    return errors;
}

static bool sample(unsigned mode, unsigned commands, unsigned trial, unsigned groups)
{
    const unsigned base_fixture=fixture_id;
    memset(command_weights,0,sizeof(command_weights));
    memset(expected_sum,0,sizeof(expected_sum));
    for (unsigned g=0; g<groups; ++g) {
        init_fixture((base_fixture+g)%3);
        for (unsigned r=0; r<NROWS; ++r) expected_sum[r]+=expected[r];
#if CODEC_FORMAT == 0
        memcpy(command_weights+g*1024,dmem+0x400,1024);
#else
        uint8_t *slot=command_weights+g*1040;
#if CODEC_FORMAT == 1
        unsigned length=fixture_id==1 ? sizeof(lossless_raw) : fixture_id==2 ? sizeof(lossless_encoded2) : sizeof(lossless_encoded);
        slot[2]=fixture_id==1;
        memcpy(slot+3,dmem+0xc00,7);
#else
        unsigned length=sizeof(q3_encoded);
#endif
        slot[0]=(uint8_t)(length>>8); slot[1]=(uint8_t)length;
        memcpy(slot+16,dmem+0x800,length);
#endif
        memcpy(command_act+g*64,act,sizeof(act));
        for (unsigned i=0;i<4;i++) command_scales[g*4+i]=read16(dmem+0x80+2*i);
        command_sum[g]=0; for (unsigned c=0;c<64;c++) command_sum[g]+=act[c];
    }
    fixture_id=base_fixture;
    data_cache_hit_writeback(command_weights,sizeof(command_weights));
    data_cache_hit_writeback(command_act,sizeof(command_act));
    data_cache_hit_writeback(command_scales,sizeof(command_scales));
    data_cache_hit_writeback_invalidate(output,sizeof(output));
    if (mode) data_cache_hit_writeback_invalidate(pi_buf,sizeof(pi_buf));
    pi_count=0; pi_active=0;
    disable_interrupts();
    if (mode) { T64_PI_STATUS=2u; pi_active=1; set_PI_interrupt(1); pi_issue(); }
    uint32_t t0=TICKS_READ();
    enable_interrupts();
    data_cache_hit_writeback(command_sum,sizeof(command_sum));
    for (unsigned i=0;i<commands;i++)
        rspq_write(overlay,0,PhysicalAddr(command_weights),PhysicalAddr(command_act),
                   PhysicalAddr(output),NROWS,PhysicalAddr(command_scales),PhysicalAddr(command_sum),groups,
                   fixture_id==1);
    rspq_syncpoint_t done=rspq_syncpoint_new(); rspq_flush();
    while (!rspq_syncpoint_check(done)) { }
    disable_interrupts();
    uint32_t t1=TICKS_READ();
    pi_active=0; set_PI_interrupt(0);
    if (mode) {
        while (T64_PI_STATUS & 3u) { }
        if (!pi_events[pi_count-1].end) pi_events[pi_count-1].end=TICKS_READ();
        T64_PI_STATUS=2u;
    }
    enable_interrupts();
    data_cache_hit_invalidate(output,sizeof(output));
    unsigned errors=compare_output();
    uint32_t pi_crc=0;
    if (mode) {
        unsigned bytes=pi_events[pi_count-1].bytes;
        data_cache_hit_invalidate(pi_buf,bytes); pi_crc=hash32(pi_buf,bytes);
        if (!pi_count || pi_crc!=pi_reference[(pi_count-1)&1]) ++errors;
    }
    debugf("T64IRQ,SAMPLE,fixture=%u,mode=%u,trial=%u,tiles=%u,groups=%u,start=%" PRIu32 ",end=%" PRIu32 ",ticks=%" PRIu32 ",transfers=%u,crc=%08" PRIx32 ",pi_crc=%08" PRIx32 ",errors=%u\n",fixture_id,mode,trial,commands,groups,t0,t1,t1-t0,pi_count,hash32(output,sizeof(output)),pi_crc,errors);
    for (unsigned i=0;i<pi_count;i++) debugf("T64IRQ,PI,index=%u,bytes=%lu,start=%lu,end=%lu\n",i,(unsigned long)pi_events[i].bytes,(unsigned long)pi_events[i].start,(unsigned long)pi_events[i].end);
    return errors==0;
}

/* Exercise the actual shared-to-expert interrupt transition even when the
 * short timed command windows finish before the first PI transfer does. */
static bool check_pi_chain(void)
{
    data_cache_hit_writeback_invalidate(pi_buf,sizeof(pi_buf));
    pi_count=0; pi_active=0;
    disable_interrupts();
    T64_PI_STATUS=2u; pi_active=1; set_PI_interrupt(1); pi_issue();
    enable_interrupts();
    while (pi_count < 2) { }
    disable_interrupts();
    pi_active=0; set_PI_interrupt(0);
    while (T64_PI_STATUS & 3u) { }
    if (!pi_events[pi_count-1].end) pi_events[pi_count-1].end=TICKS_READ();
    T64_PI_STATUS=2u;
    enable_interrupts();
    data_cache_hit_invalidate(pi_buf,PI_EXPERT);
    uint32_t crc=hash32(pi_buf,PI_EXPERT);
    bool ok=pi_count==2 && pi_events[0].end && pi_events[1].end && crc==pi_reference[1];
    debugf("T64IRQ,CHAIN,transfers=%u,crc=%08" PRIx32 ",ok=%u\n",pi_count,crc,(unsigned)ok);
    return ok;
}

/* Fetch a complete record through PI, then marshal each 32-row stripe from
 * its matrix directory into the command's bounded group slots. No PI write
 * can reuse pi_buf while the CPU is marshalling or the RSP owns the slots. */
static bool check_trained_record(unsigned record)
{
    const unsigned bytes=record ? PI_EXPERT : PI_BYTES;
    const unsigned rows=record ? 640 : 512;
    data_cache_hit_writeback_invalidate(pi_buf,bytes);
    dma_read(pi_buf,0x10200000u+(record ? PI_EXPERT_OFFSET : 0),bytes);
    data_cache_hit_invalidate(pi_buf,bytes);
    if (hash32(pi_buf,bytes)!=pi_reference[record] || memcmp(pi_buf,"T64REC01",8)) return false;
    /* Entry 1 is the first matrix; entry 2 starts at its scale span. */
    const uint8_t *matrix_entry=pi_buf+16+20;
    const uint8_t *scale_entry=pi_buf+16+40;
    unsigned matrix_offset=read32(matrix_entry+12), matrix_bytes=read32(matrix_entry+16);
    unsigned scale_offset=read32(scale_entry+12), scale_bytes=read32(scale_entry+16);
    if (read32(matrix_entry)!=1 || read32(scale_entry)!=0 ||
        matrix_offset>bytes || matrix_bytes>bytes-matrix_offset ||
        scale_offset>bytes || scale_bytes>bytes-scale_offset || scale_bytes<8*(rows/8)*2) return false;
    const uint8_t *matrix=pi_buf+matrix_offset, *scales=pi_buf+scale_offset;
#if CODEC_FORMAT == 1
    const unsigned tiles=rows*512/2/1024;
#endif
    for (unsigned g=0;g<8;g++) {
        command_sum[g]=0;
        for (unsigned c=0;c<64;c++) {
            command_act[g*64+c]=(int16_t)((int)((c*173u+41u)%4093u)-2046);
            command_sum[g]+=command_act[g*64+c];
        }
    }
    data_cache_hit_writeback(command_act,sizeof(command_act));
    data_cache_hit_writeback(command_sum,sizeof(command_sum));
    data_cache_hit_writeback_invalidate(trained_output,sizeof(trained_output));
    for (unsigned chunk=0;chunk<4;chunk++) {
        memset(command_weights,0,sizeof(command_weights));
        for (unsigned g=0;g<8;g++) {
            unsigned tile=g*(rows/32)+chunk;
#if CODEC_FORMAT == 0
            unsigned off=tile*1024, len=1024;
            if (off>matrix_bytes || len>matrix_bytes-off) return false;
            memcpy(command_weights+g*1024,matrix+off,len);
#elif CODEC_FORMAT == 1
            unsigned index_bytes=((tiles+1)*4+63)&~63u;
            if (matrix_bytes<64+index_bytes || tile>=tiles) return false;
            uint32_t entry=read32(matrix+64+tile*4), next=read32(matrix+64+(tile+1)*4);
            unsigned off=entry&0x7fffffffu, end=next&0x7fffffffu;
            if (end<off || end>matrix_bytes-64-index_bytes || end-off>1024 || !((end-off)&~15u) || ((end-off)&15)) return false;
            uint8_t *slot=command_weights+g*1040;
            unsigned len=end-off;
            slot[0]=len>>8; slot[1]=len; slot[2]=entry>>31;
            if (slot[2] && len!=1024) return false;
            memcpy(slot+3,matrix,7);
            memcpy(slot+16,matrix+64+index_bytes+off,len);
#else
            unsigned off=tile*768, len=768;
            if (off>matrix_bytes || len>matrix_bytes-off) return false;
            uint8_t *slot=command_weights+g*1040;
            slot[0]=len>>8; slot[1]=len;
            memcpy(slot+16,matrix+off,len);
#endif
            for (unsigned i=0;i<4;i++)
                command_scales[g*4+i]=read16(scales+2*(g*(rows/8)+chunk*4+i));
        }
        data_cache_hit_writeback(command_weights,sizeof(command_weights));
        data_cache_hit_writeback(command_scales,sizeof(command_scales));
        rspq_write(overlay,0,PhysicalAddr(command_weights),PhysicalAddr(command_act),
                   PhysicalAddr(trained_output+chunk*128),NROWS,PhysicalAddr(command_scales),PhysicalAddr(command_sum),8,0);
        rspq_wait(); /* Last reader must retire before the CPU rewrites the slots. */
    }
    data_cache_hit_invalidate(trained_output,sizeof(trained_output));
    unsigned errors=0;
    for (unsigned r=0;r<128;r++) {
        unsigned chunk=r/32, tile=(r%32)/8, lane=r%8;
        const uint8_t *p=trained_output+chunk*128+tile*32;
        uint32_t value=((uint32_t)read16(p+16+lane*2)<<16)|read16(p+lane*2);
        if ((int32_t)value!=trained_expected[record][r]) {
            if (errors<3) debugf("T64IRQ,TRAINED_DIFF,record=%u,row=%u,got=%" PRId32 ",want=%" PRId32 "\n",record,r,(int32_t)value,trained_expected[record][r]);
            errors++;
        }
    }
    debugf("T64IRQ,TRAINED,record=%u,rows=128,groups=8,crc=%08" PRIx32 ",errors=%u\n",record,hash32(trained_output,sizeof(trained_output)),errors);
    return errors==0;
}

int main(void)
{
    t64_crash_recovery_install(); /* First executable line, mandatory. */
    debug_init_usblog();
    debug_init_emulog(); /* Ares channel, not physical timing evidence. */
    sc64aux_init(NULL);
    rspq_init();
    overlay=rspq_overlay_register(&rsp_scaled_i4);
    wait_ms(3000);
    for (unsigned i=0;i<2;i++) {
        unsigned bytes=i ? PI_EXPERT : PI_BYTES;
        data_cache_hit_writeback_invalidate(pi_buf,bytes);
        dma_read(pi_buf,0x10200000u + (i ? PI_EXPERT_OFFSET : 0),bytes);
        data_cache_hit_invalidate(pi_buf,bytes);
        pi_reference[i]=hash32(pi_buf,bytes);
    }
    PI_LAT=5; PI_PWD=4; PI_PGS=15; PI_RLS=0;
    register_PI_handler(pi_isr);
    debugf("T64IRQ,FORMAT,format=%u\n", (unsigned)CODEC_FORMAT);
    debugf("T64IRQ,START,shared_bytes=%u,expert_bytes=%u,shared_crc=%08" PRIx32 ",expert_crc=%08" PRIx32 ",lat=%lu,pwd=%lu,pgs=%lu,rls=%lu\n",(unsigned)PI_BYTES,(unsigned)PI_EXPERT,pi_reference[0],pi_reference[1],(unsigned long)PI_LAT,(unsigned long)PI_PWD,(unsigned long)PI_PGS,(unsigned long)PI_RLS);
    bool ok=check_pi_chain();
    ok &= check_trained_record(0);
    ok &= check_trained_record(1);
    const unsigned lens[]={2,4,8,16};
    const unsigned group_counts[]={1,2,8};
    for (unsigned fixture=0;fixture<3;fixture++) {
        init_fixture(fixture);
        for (unsigned group=0;group<3;group++) for (unsigned length=0;length<4;length++) {
            const unsigned abba[]={0,1,1,0};
            for (unsigned trial=0;trial<4;trial++) { ok &= sample(abba[trial],lens[length],trial,group_counts[group]); sc64aux_poll(); }
        }
    }
    debugf("T64IRQ,DONE,ok=%u\n",(unsigned)ok);
    for(;;) { sc64aux_poll(); wait_ms(10); }
}
