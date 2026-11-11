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

DEFINE_RSP_UCODE(rsp_scaled_i4);
DEFINE_RSP_UCODE(rsp_attention_kv);
static uint32_t scaled_overlay,kv_overlay;
static unsigned heap_peak,heap_total,rdram_peak,heap_samples;
enum { DOT_BYTES=65536, GUARD_BYTES=64 };
static void *aligned_alloc64(size_t bytes){return memalign(64,bytes);}
static uint32_t clock_read(void){return TICKS_READ();}
static void sample_heap(void){
    heap_stats_t s;sys_get_heap_stats(&s);heap_samples++;
    unsigned accounted=(unsigned)get_memory_size()-(unsigned)s.total+(unsigned)s.used;
    if((unsigned)s.used>heap_peak)heap_peak=(unsigned)s.used;
    if(accounted>rdram_peak)rdram_peak=accounted;
    heap_total=(unsigned)s.total;
}
typedef struct {
    rb_quant *q;ra_workspace *aw;uint16_t *raw;uint8_t *guard;
    uint32_t quant_ticks,cache_ticks,rsp_ticks,finish_ticks,calls,macs;
    uint32_t aq_ticks,ak_ticks,as_ticks,av_ticks,af_ticks,ac_ticks,acalls;
} rsp_context;
static int32_t unpack_dot(const uint16_t *raw,unsigned row){
    const uint16_t *d=raw+(row/8)*16;
    uint32_t u=((uint32_t)d[8+row%8]<<16)|d[row%8];
    int32_t result;memcpy(&result,&u,4);return result;
}
static bool guards_ok(const rsp_context *c){
    const uint8_t *p=UncachedAddr(c->guard);
    for(unsigned i=0;i<GUARD_BYTES;i++)
        if(p[i]!=0xa5||p[GUARD_BYTES+DOT_BYTES+i]!=0xa5)return false;
    return true;
}
static void clear_counters(rsp_context *c){
    rb_quant *q=c->q;ra_workspace *a=c->aw;uint16_t *r=c->raw;uint8_t *g=c->guard;
    memset(c,0,sizeof(*c));c->q=q;c->aw=a;c->raw=r;c->guard=g;
}
static bool linear_rsp(const rb_matrix *m,const float *x,float *out,void *opaque){
    rsp_context *c=opaque;rb_quant *q=c->q;
    if(m->rows%32||m->cols%64||m->rows*4u>DOT_BYTES)return false;
    uint32_t t=TICKS_READ();if(!rb_prepare(x,m->cols,q))return false;
    c->quant_ticks+=TICKS_READ()-t;
    t=TICKS_READ();data_cache_hit_writeback(q->act,m->cols*sizeof(int16_t));
    c->cache_ticks+=TICKS_READ()-t;
    t=TICKS_READ();
    for(unsigned g=0;g<m->cols/64;g++){
        rspq_write(scaled_overlay,0,
            PhysicalAddr(m->codes+g*m->rows*32)&0xffffffu,
            PhysicalAddr(q->act+g*64)&0xffffffu,
            PhysicalAddr(c->raw)&0xffffffu,m->rows,
            PhysicalAddr(m->scales+g*(m->rows/8)*2)&0xffffffu,
            (uint32_t)q->sums[g],g!=0,0);
    }
    rspq_flush();rspq_wait();c->rsp_ticks+=TICKS_READ()-t;
    t=TICKS_READ();float factor=q->act_scale/64.0f;
    for(unsigned r=0;r<m->rows;r++){
        out[r]=(float)unpack_dot(c->raw,r)*factor;
        if(!isfinite(out[r]))return false;
    }
    c->finish_ticks+=TICKS_READ()-t;c->calls++;c->macs+=m->rows*m->cols;
    return true;
}
static bool attention_rsp(rb_state *s,unsigned l,void *opaque){
    rsp_context *c=opaque;ra_workspace *w=c->aw;
    uint32_t t=TICKS_READ();if(!ra_prepare_queries(s->q,w))return false;
    c->aq_ticks+=TICKS_READ()-t;
    t=TICKS_READ();
    data_cache_hit_writeback(w->q_codes,sizeof(w->q_codes));
    data_cache_hit_writeback(s->kc[l],sizeof(s->kc[l]));
    data_cache_hit_writeback(s->vc[l],sizeof(s->vc[l]));
    c->ac_ticks+=TICKS_READ()-t;
    t=TICKS_READ();
    for(unsigned h=0;h<RB_Q;h++)rspq_write(kv_overlay,0,
        PhysicalAddr(s->kc[l][h/4])&0xffffffu,
        PhysicalAddr(w->q_codes+h*RB_HD)&0xffffffu,
        PhysicalAddr(c->raw+h*RB_CTX*2)&0xffffffu,RB_CTX);
    rspq_flush();rspq_wait();c->ak_ticks+=TICKS_READ()-t;
    t=TICKS_READ();
    for(unsigned h=0;h<RB_Q;h++)for(unsigned p=0;p<RB_CTX;p++)
        w->score_dots[h*RB_CTX+p]=unpack_dot(c->raw+h*RB_CTX*2,p);
    if(!ra_softmax_weights(&s->ks[l][0][0],&s->vs[l][0][0],w))return false;
    c->as_ticks+=TICKS_READ()-t;
    t=TICKS_READ();data_cache_hit_writeback(w->weight_codes,sizeof(w->weight_codes));
    c->ac_ticks+=TICKS_READ()-t;
    t=TICKS_READ();
    for(unsigned h=0;h<RB_Q;h++)rspq_write(kv_overlay,1,
        PhysicalAddr(s->vc[l][h/4])&0xffffffu,
        PhysicalAddr(w->weight_codes+h*RB_CTX)&0xffffffu,
        PhysicalAddr(c->raw+h*RB_HD*2)&0xffffffu,RB_CTX);
    rspq_flush();rspq_wait();c->av_ticks+=TICKS_READ()-t;
    t=TICKS_READ();
    for(unsigned h=0;h<RB_Q;h++)for(unsigned d=0;d<RB_HD;d++)
        w->value_dots[h*RB_HD+d]=unpack_dot(c->raw+h*RB_HD*2,d);
    if(!ra_finish(w,s->a))return false;
    c->af_ticks+=TICKS_READ()-t;c->acalls++;return true;
}
static void records(const char *variant,const rb_profile *p){
    for(unsigned i=0;i<p->count;i++){
        const rb_record *r=&p->records[i];
        t64_hwtelemetry_logf("T64BENCH,RB2_STAGE,variant=%s,loop=%u,stage=%s,start=%u,end=%u,ticks=%u\n",
            variant,r->loop,r->stage,r->start,r->end,(uint32_t)(r->end-r->start));
    }
}
static void atoms(const char *variant,const char *scope,const rsp_context *c){
    t64_hwtelemetry_logf("T64BENCH,RB2_LINEAR,variant=%s,scope=%s,calls=%u,macs=%u,quant_ticks=%u,cache_ticks=%u,rsp_ticks=%u,finish_ticks=%u\n",
        variant,scope,c->calls,c->macs,c->quant_ticks,c->cache_ticks,c->rsp_ticks,c->finish_ticks);
}
static bool compare(const char *variant,const char *scope,const float *actual,const float *ref,unsigned n){
    unsigned bad=0;bool same=rb_equal_bits(actual,ref,n,&bad);
    t64_hwtelemetry_logf("T64BENCH,RB2_COMPARE,variant=%s,scope=%s,elements=%u,bit_exact=%u,first_bad=%u,actual_crc=%08x,reference_crc=%08x\n",
        variant,scope,n,same,bad,rb_vector_crc(actual,n),rb_vector_crc(ref,n));
    return same;
}
int main(void){
    t64_crash_recovery_install();
    t64_status_init("resident_block_rsp_v2", T64_BUILD_SHA);
    /* USB logging is initialized before any measurement. The guest only emits
     * its durable-save completion signal after all timed intervals finish. */
    debug_init_usblog();
    t64_hwtelemetry_init();
    t64_hwtelemetry_logf("META,schema=resident_rsp_block_v2\n");
    t64_hwtelemetry_logf("T64BENCH,START,rdram_bytes=%u,expansion_pak=%u,ticks_per_sec=%u\n",
        (unsigned)get_memory_size(),get_memory_size()==8388608,(unsigned)TICKS_PER_SECOND);
    t64_hwtelemetry_logf("T64BENCH,RB2_SETUP,d=512,q_heads=8,kv_heads=2,head_dim=64,ffn=1024,ctx=128,physical_layers=1,loops=4,variants=2,kv_bits=8,tile_rows=8,tile_cols=64,head_rank=128,vocab=8192,seed=0x64b10c01,pi_weight_bytes=0,scale_q=15,linear_output_q=6,act_qmax=8191,query_qmax=8191,prob_qmax=32767,attention_backend=rsp_kv_cpu_softmax\n");
    bool ok=get_memory_size()==8388608;
    rb_model *m=aligned_alloc64(sizeof(*m));
    rb_state *ref=aligned_alloc64(sizeof(*ref)),*run=aligned_alloc64(sizeof(*run));
    rb_quant *rq=aligned_alloc64(sizeof(*rq)),*cq=aligned_alloc64(sizeof(*cq));
    ra_workspace *rw=aligned_alloc64(sizeof(*rw)),*cw=aligned_alloc64(sizeof(*cw));
    uint8_t *guard=aligned_alloc64(DOT_BYTES+2*GUARD_BYTES);
    ok=ok&&m&&ref&&run&&rq&&cq&&rw&&cw&&guard;
    if(!ok)goto failed;
    if(!rb_model_init(m,aligned_alloc64))goto failed;
    for(unsigned i=0;i<RB_MATRICES;i++){
        if(!rb_scale_bound(&m->m[i]))goto failed;
        data_cache_hit_writeback(m->m[i].codes,rb_code_bytes(m->m[i].rows,m->m[i].cols));
        data_cache_hit_writeback(m->m[i].scales,rb_scale_bytes(m->m[i].rows,m->m[i].cols));
    }
    memset(guard,0xa5,DOT_BYTES+2*GUARD_BYTES);
    data_cache_hit_writeback_invalidate(guard,DOT_BYTES+2*GUARD_BYTES);
    rspq_init();scaled_overlay=rspq_overlay_register(&rsp_scaled_i4);
    kv_overlay=rspq_overlay_register(&rsp_attention_kv);
    rsp_context c={.q=rq,.aw=rw,.guard=guard,.raw=(uint16_t *)UncachedAddr(guard+GUARD_BYTES)};
    /* Give the passive host logger time to attach after upload. This delay is
     * before canaries, warmup and every recorded timing interval. */
    wait_ms(5000);
    /* Untimed primitive canaries localize an ISA/DMA error before recurrence.
     * CPU reference uses signed code scalar products, independent of ucode. */
    rb_state_reset(ref);rb_state_reset(run);
    if(!rb_linear_cpu(&m->m[RB_WQ],ref->x,ref->q,cq)||
       !linear_rsp(&m->m[RB_WQ],run->x,run->q,&c))goto failed;
    unsigned bad=0;
    if(!rb_equal_bits(run->q,ref->q,RB_D,&bad)){
        uint32_t a,b;memcpy(&a,run->q+bad,4);memcpy(&b,ref->q+bad,4);
        t64_hwtelemetry_logf("ERROR,linear_preflight,first_bad=%u,actual_bits=%08x,reference_bits=%08x\n",bad,a,b);goto failed;
    }
    if(!rb_attention_cpu(ref,0,cw)||!attention_rsp(run,0,&c))goto failed;
    for(unsigned i=0;i<RB_Q*RB_CTX;i++)if(rw->score_dots[i]!=cw->score_dots[i]){
        t64_hwtelemetry_logf("ERROR,key_preflight,index=%u,actual=%d,reference=%d\n",i,rw->score_dots[i],cw->score_dots[i]);goto failed;
    }
    for(unsigned i=0;i<RB_D;i++)if(rw->value_dots[i]!=cw->value_dots[i]){
        t64_hwtelemetry_logf("ERROR,value_preflight,index=%u,actual=%d,reference=%d\n",i,rw->value_dots[i],cw->value_dots[i]);goto failed;
    }
    if(!rb_equal_bits(run->a,ref->a,RB_D,&bad)||!guards_ok(&c))goto failed;
    for(unsigned variant=0;variant<2;variant++){
        const char *name=variant?"shared":"independent";
        t64_hwtelemetry_logf("T64BENCH,RB2_VARIANT,variant=%s,kv_histories=%u,kv_share_loops=%u\n",name,variant?1:4,variant);
        heap_peak=rdram_peak=heap_samples=0;sample_heap();
        rb_state_reset(run);clear_counters(&c);
        if(!rb_block(m,run,linear_rsp,&c,attention_rsp,&c,variant,NULL)||
           !rb_head(m,run,linear_rsp,&c,NULL)||!guards_ok(&c))goto failed;
        sample_heap();rb_state_reset(ref);rb_state_reset(run);
        if(!rb_block(m,ref,rb_linear_cpu,cq,rb_attention_cpu,cw,variant,NULL)||
           !rb_head(m,ref,rb_linear_cpu,cq,NULL))goto failed;
        sample_heap();clear_counters(&c);
        rb_profile profile={.clock=clock_read,.sample_heap=sample_heap};
        uint32_t start=TICKS_READ();
        ok=rb_block(m,run,linear_rsp,&c,attention_rsp,&c,variant,&profile);
        uint32_t end=TICKS_READ();
        t64_hwtelemetry_logf("T64BENCH,RB2_TOTAL,variant=%s,scope=block,start=%u,end=%u,ticks=%u\n",name,start,end,end-start);
        atoms(name,"block",&c);records(name,&profile);profile.count=0;
        t64_hwtelemetry_logf("T64BENCH,RB2_ATTENTION,variant=%s,calls=%u,q_quant_ticks=%u,k_rsp_ticks=%u,softmax_ticks=%u,v_rsp_ticks=%u,finish_ticks=%u,cache_ticks=%u\n",
            name,c.acalls,c.aq_ticks,c.ak_ticks,c.as_ticks,c.av_ticks,c.af_ticks,c.ac_ticks);
        clear_counters(&c);start=TICKS_READ();
        ok=ok&&rb_head(m,run,linear_rsp,&c,&profile);end=TICKS_READ();
        t64_hwtelemetry_logf("T64BENCH,RB2_TOTAL,variant=%s,scope=head,start=%u,end=%u,ticks=%u\n",name,start,end,end-start);
        atoms(name,"head",&c);records(name,&profile);
        bool same_block=compare(name,"block",run->x,ref->x,RB_D);
        bool same_head=compare(name,"head",run->logits,ref->logits,RB_VOCAB);
        sample_heap();bool guarded=guards_ok(&c);ok=ok&&same_block&&same_head&&guarded;
        t64_hwtelemetry_logf("T64BENCH,RB2_HEAP,variant=%s,heap_total_bytes=%u,heap_peak_used_bytes=%u,heap_min_remaining_bytes=%u,nonheap_reserved_bytes=%u,rdram_accounted_highwater_bytes=%u,samples=%u,instrumentation=post_stage\n",
            name,heap_total,heap_peak,heap_total-heap_peak,(unsigned)get_memory_size()-heap_total,rdram_peak,heap_samples);
        t64_hwtelemetry_logf("T64BENCH,RB2_GUARDS,variant=%s,passed=%u\n",name,guarded);
        if(!ok)goto failed;
    }
    t64_hwtelemetry_logf("STATUS,resident_rsp_block,passed\n");
    t64_hwtelemetry_logf("T64BENCH,RESIDENT_RSP_BLOCK_DONE,1\n");
    t64_hwtelemetry_flush(true);for(;;)wait_ms(1000);
failed:
    t64_hwtelemetry_logf("ERROR,resident_rsp_block,allocation_numeric_or_reference_failure\n");
    t64_hwtelemetry_flush(false);for(;;)wait_ms(1000);
}
