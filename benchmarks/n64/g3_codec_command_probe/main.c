/* Paired GEMV ABBA probe with interrupt-chained PI transfers. CPU Count
 * measures wall time, including command and observation overhead.
 */
#include <libdragon.h>
#include "../common/t64_pwd0.h"
#include <inttypes.h>
#include <stdint.h>
#include <string.h>
#include "../crash_recovery.h"
#include "../common/t64_status.h"
#include "pi_manifest.h"
#include "trained_oracle.h"
#ifndef CODEC_FORMAT
#define CODEC_FORMAT 0
#endif
#include "../sc64aux.h"

DEFINE_RSP_UCODE(rsp_scaled_i4);
static uint32_t overlay;
typedef struct {
    uint8_t weights[11*1040] __attribute__((aligned(64)));
    int16_t act[11*64] __attribute__((aligned(64)));
    uint16_t scales[11*4] __attribute__((aligned(64)));
    int32_t sum[11] __attribute__((aligned(64)));
} command_slot;
static command_slot scratch;
static command_slot command_ring[3];
#define command_weights (scratch.weights)
#define command_act (scratch.act)
#define command_scales (scratch.scales)
#define command_sum (scratch.sum)

enum { NROWS = 32, NCOLS = 64 };
static uint8_t output[128] __attribute__((aligned(16)));
static uint8_t trained_output[512] __attribute__((aligned(64)));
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
static uint8_t shared_record[PI_BYTES] __attribute__((aligned(64)));
static uint8_t expert_record[PI_EXPERT] __attribute__((aligned(64)));
static uint8_t ring_record1[PI_BUFFER_BYTES] __attribute__((aligned(64)));
static uint8_t ring_record2[PI_BUFFER_BYTES] __attribute__((aligned(64)));
static uint8_t *const record_ring[3]={pi_buf,ring_record1,ring_record2};
static const uint8_t *record_source[2]={shared_record,expert_record};
static unsigned record_source_bytes[2]={PI_BYTES,PI_EXPERT};
static const int32_t *ring_oracle;
static uint32_t matrix_output_crc;
static uint32_t pi_reference[2];
typedef struct { uint32_t start, end, bytes; } pi_event;
static volatile pi_event pi_events[64];
static volatile unsigned pi_count, pi_active;
static volatile unsigned ring_mode, ring_inflight, ring_state[3];
static void pi_issue(void) {
    unsigned i=pi_count++, bytes=ring_mode ? ring_bytes[i] : (i&1) ? PI_EXPERT : PI_BYTES;
    pi_events[i].start=TICKS_READ(); pi_events[i].end=0; pi_events[i].bytes=bytes;
    if (ring_mode) { ring_state[i%3]=1; ring_inflight=1; }
    PI_DRAM=PhysicalAddr(ring_mode ? record_ring[i%3] : pi_buf); PI_CART=0x10200000u + (ring_mode ? ring_offsets[i] : ((i&1) ? PI_EXPERT_OFFSET : 0)); PI_WRITE=bytes-1;
}
static void pi_isr(void) {
    if (!pi_active || (T64_PI_STATUS & 3u)) return;
    pi_events[pi_count-1].end=TICKS_READ();
    if (ring_mode) {
        ring_state[(pi_count-1)%3]=2; ring_inflight=0;
        if (pi_count<20 && !ring_state[pi_count%3]) pi_issue();
    } else if (pi_count<64) pi_issue();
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

/* Exercise the production single-group command, including its accumulation
 * flag, in the same overlay as the experimental paired command. */
static bool check_legacy_run(void)
{
    memset(command_weights, 0x99, 1024); /* 32 x 64 signed weights of +1 */
    for (unsigned i=0;i<64;i++) command_act[i]=1;
    for (unsigned i=0;i<4;i++) command_scales[i]=512;
    data_cache_hit_writeback(command_weights,1024);
    data_cache_hit_writeback(command_act,128);
    data_cache_hit_writeback(command_scales,8);
    data_cache_hit_writeback_invalidate(output,sizeof(output));
    unsigned errors=0;
    for (unsigned pass=0;pass<2;pass++) {
        rspq_write(overlay,0,PhysicalAddr(command_weights),PhysicalAddr(command_act),
                   PhysicalAddr(output),NROWS,PhysicalAddr(command_scales),64,pass,0);
        rspq_wait();
        data_cache_hit_invalidate(output,sizeof(output));
        for (unsigned r=0;r<NROWS;r++) expected_sum[r]=64*(pass+1);
        errors+=compare_output();
        /* The next RSP accumulation reads the same physical output before
         * writing it back; discard the CPU's read-only comparison lines. */
        data_cache_hit_invalidate(output,sizeof(output));
    }
    debugf("T64IRQ,LEGACY,passes=2,rows=32,errors=%u\n",errors);
    return errors==0;
}

#if CODEC_FORMAT == 1
/* Alternate raw and compressed slots to exercise header prefetch across both
 * decoder paths, including the final-group no-prefetch boundary. */
static bool check_mixed_slots(void)
{
    memset(command_weights,0,4*1040);
    for (unsigned g=0;g<4;g++) {
        uint8_t *slot=command_weights+g*1040;
        bool raw=(g==0 || g==3);
        unsigned len=raw ? 1024 : 768;
        slot[0]=len>>8; slot[1]=len; slot[2]=raw; slot[3]=9;
        if (raw) memset(slot+16,0x19,1024); /* paired +1 weights */
        for (unsigned i=0;i<64;i++) command_act[g*64+i]=1;
        for (unsigned i=0;i<4;i++) command_scales[g*4+i]=512;
        command_sum[g]=64;
    }
    data_cache_hit_writeback(command_weights,4*1040);
    data_cache_hit_writeback(command_act,4*128);
    data_cache_hit_writeback(command_scales,4*8);
    data_cache_hit_writeback(command_sum,4*4);
    data_cache_hit_writeback_invalidate(output,sizeof(output));
    rspq_write(overlay,1,PhysicalAddr(command_weights),PhysicalAddr(command_act),
               PhysicalAddr(output),NROWS,PhysicalAddr(command_scales),PhysicalAddr(command_sum),4,0);
    rspq_wait();
    data_cache_hit_invalidate(output,sizeof(output));
    for (unsigned r=0;r<NROWS;r++) expected_sum[r]=256;
    unsigned errors=compare_output();
    debugf("T64IRQ,MIXED,groups=4,errors=%u\n",errors);
    return errors==0;
}
#endif

static const unsigned matrix_counts[2]={7,3};
static const unsigned matrix_rows[2][7]={{512,128,128,512,704,704,512},{640,640,512,0,0,0,0}};
static const unsigned matrix_cols[2][7]={{512,512,512,512,512,512,704},{512,512,640,0,0,0,0}};
static bool prepare_trained_chunk(unsigned record, unsigned matrix, unsigned chunk, unsigned groups, command_slot *slot);

static bool sample(unsigned mode, unsigned commands, unsigned trial, unsigned groups)
{
    const unsigned record=fixture_id==1, matrix=fixture_id==2 ? 6 : 0, chunk=fixture_id;
    const unsigned group_index=groups==1 ? 0 : groups==2 ? 1 : 2;
    if (!prepare_trained_chunk(record,matrix,chunk,groups,&scratch)) return false;
    for (unsigned r=0;r<NROWS;r++) expected_sum[r]=trained_expected[record][matrix][group_index][chunk*32+r];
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
        rspq_write(overlay,1,PhysicalAddr(command_weights),PhysicalAddr(command_act),
                   PhysicalAddr(output),NROWS,PhysicalAddr(command_scales),PhysicalAddr(command_sum),groups,
                   0);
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
    debugf("T64IRQ,SAMPLE,fixture=%u,record=%u,matrix=%u,chunk=%u,mode=%u,trial=%u,tiles=%u,groups=%u,start=%" PRIu32 ",end=%" PRIu32 ",ticks=%" PRIu32 ",transfers=%u,crc=%08" PRIx32 ",pi_crc=%08" PRIx32 ",errors=%u\n",fixture_id,record,matrix,chunk,mode,trial,commands,groups,t0,t1,t1-t0,pi_count,hash32(output,sizeof(output)),pi_crc,errors);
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

/* PI fills immutable record buffers before the timed chain starts. Each
 * marshalled slot stays leased until the RSP command's completion fence. */
static bool prepare_trained_chunk(unsigned record, unsigned matrix_id, unsigned chunk, unsigned groups, command_slot *slot)
{
    if (record>1 || matrix_id>=matrix_counts[record] || chunk>=matrix_rows[record][matrix_id]/32) return false;
    const unsigned rows=matrix_rows[record][matrix_id], cols=matrix_cols[record][matrix_id];
    if (groups!=1 && groups!=2 && groups!=cols/64) return false;
    const unsigned bytes=record_source_bytes[record];
    const uint8_t *source=record_source[record];
    if (memcmp(source,"T64REC01",8)) return false;
    /* Each matrix is followed by its scale and padding section. */
    const uint8_t *matrix_entry=source+16+20*(1+2*matrix_id);
    const uint8_t *scale_entry=matrix_entry+20;
    unsigned matrix_offset=read32(matrix_entry+12), matrix_bytes=read32(matrix_entry+16);
    unsigned scale_offset=read32(scale_entry+12), scale_bytes=read32(scale_entry+16);
    if (read32(matrix_entry)!=1 || read32(scale_entry)!=0 ||
        matrix_offset>bytes || matrix_bytes>bytes-matrix_offset ||
        scale_offset>bytes || scale_bytes>bytes-scale_offset || scale_bytes<(cols/64)*(rows/8)*2) return false;
    const uint8_t *matrix=source+matrix_offset, *scales=source+scale_offset;
#if CODEC_FORMAT == 1
    const unsigned tiles=rows*cols/2/1024;
#endif
    for (unsigned g=0;g<groups;g++) {
        slot->sum[g]=0;
        for (unsigned c=0;c<64;c++) {
            slot->act[g*64+c]=(int16_t)((int)((c*173u+41u)%4093u)-2046);
            slot->sum[g]+=slot->act[g*64+c];
        }
    }
    data_cache_hit_writeback(slot->act,sizeof(slot->act));
    data_cache_hit_writeback(slot->sum,sizeof(slot->sum));
    memset(slot->weights,0,sizeof(slot->weights));
    for (unsigned g=0;g<groups;g++) {
        unsigned tile=g*(rows/32)+chunk;
#if CODEC_FORMAT == 0
        unsigned off=tile*1024, len=1024;
        if (off>matrix_bytes || len>matrix_bytes-off) return false;
        memcpy(slot->weights+g*1024,matrix+off,len);
#elif CODEC_FORMAT == 1
        unsigned index_bytes=((tiles+1)*4+63)&~63u;
        if (matrix_bytes<64+index_bytes || tile>=tiles) return false;
        uint32_t entry=read32(matrix+64+tile*4), next=read32(matrix+64+(tile+1)*4);
        unsigned off=entry&0x7fffffffu, end=next&0x7fffffffu;
        if (end<off || end>matrix_bytes-64-index_bytes || end-off>1024 || !((end-off)&~15u) || ((end-off)&15)) return false;
        uint8_t *encoded_slot=slot->weights+g*1040;
        unsigned len=end-off;
        encoded_slot[0]=len>>8; encoded_slot[1]=len; encoded_slot[2]=entry>>31;
        if (encoded_slot[2] && len!=1024) return false;
        memcpy(encoded_slot+3,matrix,7);
        memcpy(encoded_slot+16,matrix+64+index_bytes+off,len);
#else
        unsigned off=tile*768, len=768;
        if (off>matrix_bytes || len>matrix_bytes-off) return false;
        uint8_t *encoded_slot=slot->weights+g*1040;
        encoded_slot[0]=len>>8; encoded_slot[1]=len;
        memcpy(encoded_slot+16,matrix+off,len);
#endif
        for (unsigned i=0;i<4;i++)
            slot->scales[g*4+i]=read16(scales+2*(g*(rows/8)+chunk*4+i));
    }
    data_cache_hit_writeback(slot->weights,sizeof(slot->weights));
    data_cache_hit_writeback(slot->scales,sizeof(slot->scales));
    return true;
}

static bool check_trained_record(unsigned record, unsigned matrix)
{
    const unsigned groups=matrix_cols[record][matrix]/64;
    const unsigned rows=ring_oracle ? matrix_rows[record][matrix] : 128;
    unsigned errors=0;
    matrix_output_crc=0;
    for (unsigned base=0;base<rows;base+=128) {
        const unsigned count=rows-base<128 ? rows-base : 128;
        data_cache_hit_writeback_invalidate(trained_output,sizeof(trained_output));
        rspq_syncpoint_t fences[3] = {0};
        for (unsigned chunk=0;chunk<count/32;chunk++) {
            unsigned index=chunk%3;
            command_slot *slot=&command_ring[index];
            /* Only the syncpoint after the last RSP read releases this slot. */
            if (chunk>=3) rspq_syncpoint_wait(fences[index]);
            if (!prepare_trained_chunk(record,matrix,base/32+chunk,groups,slot)) {
                rspq_wait();
                return false;
            }
            rspq_write(overlay,1,PhysicalAddr(slot->weights),PhysicalAddr(slot->act),
                       PhysicalAddr(trained_output+chunk*128),NROWS,PhysicalAddr(slot->scales),PhysicalAddr(slot->sum),groups,0);
            fences[index]=rspq_syncpoint_new();
            rspq_flush();
        }
        /* trained_output and all three slots remain leased until the last fence. */
        rspq_syncpoint_wait(fences[(count/32-1)%3]);
        data_cache_hit_invalidate(trained_output,sizeof(trained_output));
        for (unsigned r=0;r<count;r++) {
            unsigned chunk=r/32, tile=(r%32)/8, lane=r%8;
            const uint8_t *p=trained_output+chunk*128+tile*32;
            uint32_t value=((uint32_t)read16(p+16+lane*2)<<16)|read16(p+lane*2);
            int32_t expected=ring_oracle ? ring_oracle[base+r] : trained_expected[record][matrix][2][r];
            if ((int32_t)value!=expected) {
                if (errors<3) debugf("T64IRQ,TRAINED_DIFF,record=%u,matrix=%u,row=%u,got=%" PRId32 ",want=%" PRId32 "\n",record,matrix,base+r,(int32_t)value,expected);
                errors++;
            }
        }
        uint32_t block_crc=hash32(trained_output,count*4);
        matrix_output_crc=(matrix_output_crc<<1 | matrix_output_crc>>31) ^ block_crc;
    }
    if (!ring_oracle) debugf("T64IRQ,TRAINED,record=%u,matrix=%u,rows=128,groups=%u,slots=3,reuses=1,crc=%08" PRIx32 ",errors=%u\n",record,matrix,groups,hash32(trained_output,sizeof(trained_output)),errors);
    return errors==0;
}

/* A PI slot is held through the consumer's final RSP syncpoint.  The ISR
 * pauses on a full ring; the foreground restarts it after releasing a slot. */
static bool check_record_ring(void)
{
    for (unsigned i=0;i<3;i++) {
        data_cache_hit_writeback_invalidate(record_ring[i],PI_BUFFER_BYTES);
        ring_state[i]=0;
    }
    disable_interrupts();
    pi_count=0; ring_mode=1; ring_inflight=0; pi_active=1;
    T64_PI_STATUS=2u; set_PI_interrupt(1); pi_issue();
    enable_interrupts();
    bool ok=true;
    for (unsigned i=0;i<20;i++) {
        unsigned slot=i%3, record=i%2, bytes=ring_bytes[i];
        while (ring_state[slot]!=2) { }
        data_cache_hit_invalidate(record_ring[slot],bytes);
        record_source[record]=record_ring[slot];
        record_source_bytes[record]=bytes;
        uint32_t consumer_start=TICKS_READ();
        bool valid=true;
        uint32_t output_crc[2]={0,0};
        unsigned row_offset=0;
        for (unsigned visit=0;visit<2;visit++) {
            row_offset=0;
            for (unsigned matrix=0;matrix<matrix_counts[record];matrix++) {
                ring_oracle=ring_expected[i]+row_offset;
                valid &= check_trained_record(record,matrix);
                output_crc[visit]=(output_crc[visit]<<1 | output_crc[visit]>>31) ^ matrix_output_crc;
                row_offset+=matrix_rows[record][matrix];
            }
        }
        uint32_t consumer_end=TICKS_READ();
        ring_oracle=NULL;
        uint32_t crc=hash32(record_ring[slot],bytes);
        record_source[record]=record ? expert_record : shared_record;
        record_source_bytes[record]=record ? PI_EXPERT : PI_BYTES;
        ok &= valid && crc==ring_crc[i];
        debugf("T64IRQ,RING,index=%u,slot=%u,record=%u,visits=2,matrices=%u,rows=%u,bytes=%u,crc=%08" PRIx32 ",output_crc=%08" PRIx32 ",output_crc_visit1=%08" PRIx32 ",ok=%u,pi_start=%" PRIu32 ",pi_end=%" PRIu32 ",consumer_start=%" PRIu32 ",consumer_end=%" PRIu32 "\n",i,slot,record,matrix_counts[record],row_offset,bytes,crc,output_crc[0],output_crc[1],(unsigned)(valid && crc==ring_crc[i]),pi_events[i].start,pi_events[i].end,consumer_start,consumer_end);
        /* The slot is read-only and the final RSP consumer has completed.
         * Retire its cached lines before publishing it free to the PI ISR. */
        data_cache_hit_invalidate(record_ring[slot], PI_BUFFER_BYTES);
        disable_interrupts();
        ring_state[slot]=0;
        if (!ring_inflight && pi_count<20 && !ring_state[pi_count%3]) pi_issue();
        enable_interrupts();
    }
    disable_interrupts();
    pi_active=0; set_PI_interrupt(0); ring_mode=0; T64_PI_STATUS=2u;
    enable_interrupts();
    return ok;
}

int main(void)
{
    t64_crash_recovery_install(); /* First executable line, mandatory. */
    t64_status_init("codec cmd", T64_BUILD_SHA);
    t64_status_data status = {.phase="LOAD"};
    t64_status_update(&status);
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
        memcpy(i ? expert_record : shared_record,pi_buf,bytes);
    }
    bool pwd0_arm_ok = t64_pwd0_enable_or_boot();
    if (!pwd0_arm_ok) debugf("T64PI,pwd0_arm_failed,boot_timing\n");
    register_PI_handler(pi_isr);
    debugf("T64IRQ,FORMAT,format=%u\n", (unsigned)CODEC_FORMAT);
    debugf("T64IRQ,START,shared_bytes=%u,expert_bytes=%u,shared_crc=%08" PRIx32 ",expert_crc=%08" PRIx32 ",lat=%lu,pwd=%lu,pgs=%lu,rls=%lu\n",(unsigned)PI_BYTES,(unsigned)PI_EXPERT,pi_reference[0],pi_reference[1],(unsigned long)PI_LAT,(unsigned long)PI_PWD,(unsigned long)PI_PGS,(unsigned long)PI_RLS);
    status.phase="VERIFY"; t64_status_update(&status);
    bool ok=check_legacy_run();
    if (!pwd0_arm_ok) ok = false;
#if CODEC_FORMAT == 1
    ok &= check_mixed_slots();
#endif
    ok &= check_pi_chain();
    for (unsigned record=0;record<2;record++)
        for (unsigned matrix=0;matrix<matrix_counts[record];matrix++)
            ok &= check_trained_record(record,matrix);
    ok &= check_record_ring();
    const unsigned lens[]={2,4,8,16};
    const unsigned group_counts[3][3]={{1,2,8},{1,2,8},{1,2,11}};
    for (unsigned fixture=0;fixture<3;fixture++) {
        fixture_id=fixture;
        for (unsigned group=0;group<3;group++) for (unsigned length=0;length<4;length++) {
            const unsigned abba[]={0,1,1,0};
            for (unsigned trial=0;trial<4;trial++) { ok &= sample(abba[trial],lens[length],trial,group_counts[fixture][group]); sc64aux_poll(); }
        }
    }
    debugf("T64IRQ,DONE,ok=%u\n",(unsigned)ok);
    status.phase=ok ? "DONE" : "FAILED";
    status.reason=ok ? "" : "MISMATCH";
    status.verification=ok ? "MATCH" : "MISMATCH";
    t64_status_update(&status);
    unsigned heartbeat=0;
    for(;;) { sc64aux_poll(); wait_ms(10); if (++heartbeat == 100) { t64_status_update(&status); heartbeat=0; } }
}
