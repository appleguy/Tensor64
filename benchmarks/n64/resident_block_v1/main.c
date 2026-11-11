#include <libdragon.h>
#include <malloc.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "rb_math.h"
#include "../hardware_telemetry.h"
#include "../crash_recovery.h"
#include "../common/t64_status.h"

DEFINE_RSP_UCODE(rsp_gemv_i4v);
static uint32_t overlay;
static unsigned heap_peak,heap_total,rdram_peak,heap_samples;
static void *aligned_alloc64(size_t bytes) { return memalign(64,bytes); }
static uint32_t clock_read(void) { return TICKS_READ(); }
static void sample_heap(void) {
    heap_stats_t s;sys_get_heap_stats(&s);heap_samples++;
    unsigned accounted=(unsigned)get_memory_size()-(unsigned)s.total+(unsigned)s.used;
    if((unsigned)s.used>heap_peak)heap_peak=(unsigned)s.used;
    if(accounted>rdram_peak)rdram_peak=accounted;
    heap_total=(unsigned)s.total;
}
typedef struct {
    rb_quant *q; uint16_t *dots; uint8_t *guarded_dots;
    uint32_t quant_ticks,rsp_ticks,scale_ticks,cache_ticks,calls,macs;
} rsp_context;
enum { DOT_BYTES=65536, GUARD_BYTES=64 };

static bool linear_rsp(const rb_matrix *m,const float *x,float *out,void *opaque) {
    rsp_context *c=opaque;rb_quant *q=c->q;
    if(m->rows%32 || m->cols%64 || (size_t)m->rows*(m->cols/64)*4>DOT_BYTES)return false;
    uint32_t t=TICKS_READ();if(!rb_prepare(x,m->cols,q))return false;c->quant_ticks+=TICKS_READ()-t;
    t=TICKS_READ();data_cache_hit_writeback(q->act,m->cols*sizeof(int16_t));c->cache_ticks+=TICKS_READ()-t;
    t=TICKS_READ();
    for(unsigned g=0;g<m->cols/64;g++) {
        rspq_write(overlay,0,
            PhysicalAddr(m->codes+g*m->rows*32)&0xffffffu,
            PhysicalAddr(q->act+g*64)&0xffffffu,
            PhysicalAddr(c->dots+g*m->rows*2)&0xffffffu,m->rows);
    }
    rspq_flush();rspq_wait();c->rsp_ticks+=TICKS_READ()-t;
    t=TICKS_READ();
    for(unsigned r=0;r<m->rows;r++) {
        float acc=0;
        for(unsigned g=0;g<m->cols/64;g++) {
            const uint16_t *d=c->dots+g*m->rows*2+(r/8)*16;
            int32_t dot=(int32_t)(((uint32_t)d[8+r%8]<<16)|d[r%8]);
            dot-=8*q->sums[g];float sc=rb_scale(m,r,g);
            if(!isfinite(sc)||sc<=0)return false;
            acc+=(float)dot*sc;
        }
        out[r]=acc*q->act_scale;if(!isfinite(out[r]))return false;
    }
    c->scale_ticks+=TICKS_READ()-t;c->calls++;c->macs+=m->rows*m->cols;
    return true;
}
static bool guards_ok(const rsp_context *c) {
    const uint8_t *p=UncachedAddr(c->guarded_dots);
    for(unsigned i=0;i<GUARD_BYTES;i++)if(p[i]!=0xa5||p[GUARD_BYTES+DOT_BYTES+i]!=0xa5)return false;
    return true;
}
static void write_records(const rb_profile *p) {
    for(unsigned i=0;i<p->count;i++) {
        const rb_record *r=&p->records[i];
        t64_hwtelemetry_logf("T64BENCH,RB_STAGE,loop=%u,stage=%s,start=%u,end=%u,ticks=%u\n",
            r->loop,r->stage,r->start,r->end,(uint32_t)(r->end-r->start));
    }
}
static void write_atoms(const char *scope,const rsp_context *c) {
    t64_hwtelemetry_logf("T64BENCH,RB_LINEAR,scope=%s,calls=%u,macs=%u,quant_ticks=%u,cache_ticks=%u,rsp_ticks=%u,scale_ticks=%u\n",
        scope,c->calls,c->macs,c->quant_ticks,c->cache_ticks,c->rsp_ticks,c->scale_ticks);
}
int main(void) {
    t64_crash_recovery_install();
    t64_status_init("resident_block_v1", T64_BUILD_SHA);
    /* No VI/RDP, USB, AUX polling, PI weight traffic or save write in timed windows. */
    t64_hwtelemetry_init();
    t64_hwtelemetry_logf("META,schema=resident_recurrent_block_v1\n");
    t64_hwtelemetry_logf("T64BENCH,START,rdram_bytes=%u,expansion_pak=%u,ticks_per_sec=%u\n",
        (unsigned)get_memory_size(),get_memory_size()==8388608,(unsigned)TICKS_PER_SECOND);
    t64_hwtelemetry_logf("T64BENCH,RB_SETUP,d=512,q_heads=8,kv_heads=2,head_dim=64,ffn=1024,ctx=128,physical_layers=1,loops=4,kv_histories=4,kv_bits=8,kv_share_loops=0,tile_rows=8,tile_cols=64,head_rank=128,vocab=8192,seed=0x64b10c01,attention_backend=cpu,pi_weight_bytes=0\n");
    bool ok=get_memory_size()==8388608;
    rb_model *m=aligned_alloc64(sizeof(*m));rb_state *ref=aligned_alloc64(sizeof(*ref)),*run=aligned_alloc64(sizeof(*run));
    rb_quant *rq=aligned_alloc64(sizeof(*rq)),*cq=aligned_alloc64(sizeof(*cq));
    uint8_t *guard=aligned_alloc64(DOT_BYTES+2*GUARD_BYTES);
    ok=ok&&m&&ref&&run&&rq&&cq&&guard;
    if(!ok)goto failed;
    ok=rb_model_init(m,aligned_alloc64);if(!ok)goto failed;
    for(unsigned i=0;i<RB_MATRICES;i++)data_cache_hit_writeback(m->m[i].codes,rb_code_bytes(m->m[i].rows,m->m[i].cols));
    memset(guard,0xa5,DOT_BYTES+2*GUARD_BYTES);
    data_cache_hit_writeback_invalidate(guard,DOT_BYTES+2*GUARD_BYTES);
    rspq_init();overlay=rspq_overlay_register(&rsp_gemv_i4v);
    rsp_context c={.q=rq,.guarded_dots=guard,.dots=(uint16_t *)UncachedAddr(guard+GUARD_BYTES)};
    rb_profile profile={.clock=clock_read,.sample_heap=sample_heap};
    sample_heap();
    /* Warm exactly this execution graph, then reset every activation and KV. */
    rb_state_reset(run);ok=rb_block(m,run,linear_rsp,&c,NULL)&&rb_head(m,run,linear_rsp,&c,NULL)&&guards_ok(&c);
    if(!ok)goto failed;
    sample_heap();rb_state_reset(ref);rb_state_reset(run);
    ok=rb_block(m,ref,rb_linear_cpu,cq,NULL)&&rb_head(m,ref,rb_linear_cpu,cq,NULL);
    if(!ok)goto failed;
    sample_heap();memset(&c,0,sizeof(c));c.q=rq;c.guarded_dots=guard;c.dots=(uint16_t *)UncachedAddr(guard+GUARD_BYTES);
    uint32_t start=TICKS_READ();ok=rb_block(m,run,linear_rsp,&c,&profile);uint32_t end=TICKS_READ();
    t64_hwtelemetry_logf("T64BENCH,RB_TOTAL,scope=block,start=%u,end=%u,ticks=%u\n",start,end,end-start);
    write_atoms("block",&c);write_records(&profile);profile.count=0;
    memset(&c,0,sizeof(c));c.q=rq;c.guarded_dots=guard;c.dots=(uint16_t *)UncachedAddr(guard+GUARD_BYTES);
    start=TICKS_READ();ok=ok&&rb_head(m,run,linear_rsp,&c,&profile);end=TICKS_READ();
    t64_hwtelemetry_logf("T64BENCH,RB_TOTAL,scope=head,start=%u,end=%u,ticks=%u\n",start,end,end-start);
    write_atoms("head",&c);write_records(&profile);
    unsigned first_bad=0;bool block_same=rb_equal_bits(run->x,ref->x,RB_D,&first_bad);
    t64_hwtelemetry_logf("T64BENCH,RB_COMPARE,scope=block,elements=512,bit_exact=%u,first_bad=%u,actual_crc=%08x,reference_crc=%08x\n",
        block_same,first_bad,rb_vector_crc(run->x,RB_D),rb_vector_crc(ref->x,RB_D));
    first_bad=0;bool head_same=rb_equal_bits(run->logits,ref->logits,RB_VOCAB,&first_bad);
    t64_hwtelemetry_logf("T64BENCH,RB_COMPARE,scope=head,elements=8192,bit_exact=%u,first_bad=%u,actual_crc=%08x,reference_crc=%08x\n",
        head_same,first_bad,rb_vector_crc(run->logits,RB_VOCAB),rb_vector_crc(ref->logits,RB_VOCAB));
    sample_heap();ok=ok&&block_same&&head_same&&guards_ok(&c);
    t64_hwtelemetry_logf("T64BENCH,RB_HEAP,heap_total_bytes=%u,heap_peak_used_bytes=%u,heap_min_remaining_bytes=%u,nonheap_reserved_bytes=%u,rdram_accounted_highwater_bytes=%u,samples=%u,instrumentation=post_stage\n",
        heap_total,heap_peak,heap_total-heap_peak,(unsigned)get_memory_size()-heap_total,rdram_peak,heap_samples);
    t64_hwtelemetry_logf("T64BENCH,RB_GUARDS,passed=%u\n",guards_ok(&c));
    t64_hwtelemetry_logf("STATUS,resident_recurrent_block,%s\n",ok?"passed":"failed");
    t64_hwtelemetry_logf("T64BENCH,RESIDENT_BLOCK_DONE,%u\n",ok);
    t64_hwtelemetry_flush(ok);for(;;)wait_ms(1000);
failed:
    t64_hwtelemetry_logf("ERROR,resident_recurrent_block,allocation_or_numeric_failure\n");
    t64_hwtelemetry_flush(false);for(;;)wait_ms(1000);
}
