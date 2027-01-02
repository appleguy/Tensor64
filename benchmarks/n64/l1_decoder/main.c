/* Incremental token check at physical RDRAM addresses. SD fixture rows
 * are resident. Internal correctness telemetry and warm CRCs are untimed. */
#include <libdragon.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include "../common/t64_status.h"
#include "../common/t64_pi_profile.h"
#include "../crash_recovery.h"
#include "../sc64aux.h"
#include "identity.h"
#if (T64_PI_PWD != 0 && T64_PI_PWD != 3) || (T64_PI_PWD == 0 && T64_PI_WINDOW != 0x000f0028u) || (T64_PI_PWD == 3 && T64_PI_WINDOW != 0x000f0305u)
#error L1 requires E3fix Domain 1 5/3/15/0
#endif
_Static_assert(DECODE_COUNT>0 && DECODE_COUNT<=128,"decode positions");
#define PI_STATE (*(volatile uint32_t *)(uintptr_t)0xa4600010u)
#define U(v) ((unsigned long)(v))
#define L1_RSP_ONLY 1
static uint32_t crc_table[256],pi_ticks,pi_before,pi_err;
static unsigned token_i,mark,site_id;
static inline uint8_t *l1_ram(unsigned off) {
    return (uint8_t *)(uintptr_t)(0x80000000u|off);
}
__attribute__((noreturn)) static void l1_fail(unsigned line) {
    dma_wait();
    uint32_t restored=t64_pi_set(pi_before);
    debugf("LDEC,FAULT,%u,%u,%u,%u,%lx,%lx\n",token_i,mark,site_id,line,U(PI_STATE),U(restored));
    debugf("LDEC,DONE,1,0,%u\n",token_i);
    for (;;) { sc64aux_poll(); wait_ms(10); }
}
#define L1_MARK(kind,site) do {mark=kind; site_id=site;} while (0)
static void l1_pi_start(unsigned bus,unsigned dst,unsigned n);
static void l1_pi_finish(void);
static void l1_dma(unsigned bus,unsigned dst,unsigned n);
#if defined(L1_TRACE_POS)
#include "fingerprint.h"
#include "refhash.h"
static unsigned trace_count;
static void observe(unsigned id,unsigned plane,const float *x,unsigned cols,const float *y,unsigned rows) {
    if (L1_TRACE_POS!=128 && token_i!=L1_TRACE_POS) return;
    unsigned i=trace_count++;
    if (i>=305) l1_fail(__LINE__);
    const uint32_t *ref=refhash[L1_TRACE_POS==128?token_i:0][i];
    uint32_t a=l1_hash_vector(x,cols),b=l1_hash_vector(y,rows);
    if (a!=ref[0] || b!=ref[1]) {
        debugf("LDEC,MISMATCH,%u,%u,%u,%u,%08lx,%08lx,%08lx,%08lx\n",token_i,i,id,plane,
               U(a),U(ref[0]),U(b),U(ref[1]));
        l1_fail(__LINE__);
    }
}
#define L1_OBSERVE observe
#endif
#if defined(L1_TRACE_PI)
#include "fingerprint.h"
#include "refslice.h"
static void l1_probe_slice(unsigned,unsigned,const uint8_t *,unsigned,unsigned,unsigned,
                           const int16_t *,float,float *,int,const float *,unsigned);
#endif
#include "decode.h"
/* Arena bounds come from the generated layout (model.h via decode.h) and are
 * bound to this cartridge through the manifest digest in identity.h. */
#define LOW L1_ARENA_LOW
#define HIGH L1_ARENA_HIGH
#include "story.h"
#if L1_TV
#include "story_tv.h"
#endif
#ifdef L1_STORY
static story_state story;
#endif
#if L1_EDGE
#include "page_guard.h"
#endif
static void l1_pi_start(unsigned bus,unsigned dst,unsigned n) {
    REQUIRE(dst>=LOW && dst+n<=HIGH && !((dst|n)&7));
    /* Scratch is CPU only. Cold destinations are immutable. The streaming
     * banks are DMA-only for the entire run (PI producer, SP consumer). */
    uint32_t t=TICKS_READ();
#if L1_EDGE
    guard.bus=bus;
    guard.dst=dst;
    guard.size=n;
#endif
    dma_read_raw_async(l1_ram(dst),bus,n);
    pi_ticks+=TICKS_READ()-t;
}
static void l1_pi_finish(void) {
    uint32_t t=TICKS_READ();
    dma_wait();
    pi_err|=PI_STATE&7;
    REQUIRE(!pi_err);
#if L1_EDGE
    l1_guard_finish();
#endif
    pi_ticks+=TICKS_READ()-t;
}
static void l1_dma(unsigned bus,unsigned dst,unsigned n) {
    l1_pi_start(bus,dst,n);
    l1_pi_finish();
}
#if L1_PAGE_TEST
#include "page_test.h"
#endif
#if L1_PULSE
#if !L1_EDGE || L1_PAGE_TEST || defined(L1_STORY)
#error Pulse experiment requires a guard and a dedicated diagnostic
#endif
#include "pulse.h"
#endif
#if L1_SWEEP
#if !L1_EDGE || !L1_WIRE || L1_PAGE_TEST || L1_PULSE || DECODE_COUNT != 1
#error Sweep requires wire mode and a single decode
#endif
#include "sweep.h"
#endif
#if L1_DISTANCE
#if !L1_EDGE || !L1_WIRE || L1_PULSE || L1_PAGE_TEST || L1_SWEEP || DECODE_COUNT != 1
#error Distance study requires a single guarded decode with wire control
#endif
#include "distance.h"
#endif
static uint32_t crc(const void *src,unsigned n) {
    const uint8_t *p=src;
    uint32_t c=~0u;
    for (unsigned i=0;i<n;i++) c=(c>>8)^crc_table[(uint8_t)(c^p[i])];
    return ~c;
}
#if defined(L1_TRACE_PI)
/* Only after the normal computation diverges, sample the retained PI bank
 * and repeat that slice under an idle PI. Neither test can repair a token.
 * Every diagnostic ends in the failed session path. */
__attribute__((noinline)) static void l1_probe_slice(unsigned i,unsigned src,const uint8_t *p,
                           unsigned groups,unsigned count,unsigned start,const int16_t *act,
                           float factor,float *out,int patch,const float *x,unsigned cols) {
    REQUIRE(i<219 && token_i<128);
    const uint32_t *gold=refslice[token_i][i];
#if L1_TRACE_PI==2
    /* Leave the next PI request less time to finish while probing.
     * The input remains intact until this function returns. */
    uint32_t b=l1_hash_vector(out+start*32,count*32);
    if (b==gold[1]) return;
    uint32_t a=l1_hash_vector(x,cols);
#else
    uint32_t a=l1_hash_vector(x,cols);
    uint32_t b=l1_hash_vector(out+start*32,count*32);
    if (a==gold[0] && b==gold[1]) return;
#endif
    dma_wait();
    unsigned n=groups*count*1032;
    uint32_t crc0=crc(p,n);
    l1_stripes(p,groups,count,start,act,factor,out,patch,0);
    uint32_t repeat=l1_hash_vector(out+start*32,count*32);
    unsigned alt=(i&1)?L1_BANK0:L1_BANK1;
    uint8_t *q=l1_ram(alt);
    REQUIRE(n<=L1_BANK0_BYTES && p!=q);
    l1_dma(l1_bus(src,n),alt,n);
    uint32_t crc1=crc(q,n);
    unsigned diffs=0,first=n;
    for (unsigned j=0;j<n;j++) if (p[j]!=q[j]) {
        if (!diffs) first=j;
        diffs++;
    }
    l1_stripes(q,groups,count,start,act,factor,out,patch,0);
    uint32_t fresh=l1_hash_vector(out+start*32,count*32);
    t64_pi_set(pi_before);
    debugf("LDEC,SLICE,%u,%u,%u,%u,%08lx,%08lx,%08lx,%08lx,%08lx,%08lx\n",token_i,i,src,n,
           U(a),U(gold[0]),U(b),U(gold[1]),U(repeat),U(fresh));
    debugf("LDEC,BANK,%08lx,%08lx,%08lx,%u,%u,%x,%x\n",U(crc0),U(crc1),U(gold[2]),diffs,
           first,first<n?p[first]:0,first<n?q[first]:0);
    l1_fail(__LINE__);
}
#endif
static bool arena(void) {
    unsigned len=HIGH-0x50000u;
    uint8_t *a=get_memory_size()==0x800000?malloc(len):NULL;
    uint32_t base=a?PhysicalAddr(a):0;
    bool ok=a && base<=LOW && base+len>=HIGH && base+len<=get_memory_size();
    debugf("LDEC,ARENA,%lx,%lx,%lx,%lx,%u,%u\n",U(base),U(len),U(LOW),U(HIGH),
            (unsigned)sizeof(l1_work)
#if L1_GQA_RSP
            +(unsigned)sizeof(l1_pair_arena)
#endif
            ,ok);
    if (!ok) return false;
    for (uint32_t i=0;i<256;i++) {
        uint32_t c=i;
        for (unsigned b=0;b<8;b++) c=(c>>1)^(0xedb88320u & (0u-(c&1)));
        crc_table[i]=c;
    }
    memset(l1_ram(LOW),0xa5,HIGH-LOW);
    data_cache_hit_writeback_invalidate(l1_ram(LOW),HIGH-LOW);
    data_cache_hit_writeback_invalidate(result,sizeof(result));
    return true;
}
static bool execute(l1_work *w,unsigned i) {
    pi_ticks=sp_ticks=sp_bytes=sp_calls=groups18_ticks=0;
#if L1_SPLIT_TIME
    memset(l1_prof,0,sizeof(l1_prof));
#endif
#if L1_GQA_RSP
    att_ticks=att_bytes=att_calls=imem_ticks=0;
#endif
    dma_wait();
    pi_before=t64_pi_read();
    const uint32_t fast=t64_pi_set(T64_PI_WINDOW);
    REQUIRE(fast==T64_PI_WINDOW);
    uint32_t t=TICKS_READ();
#if defined(L1_TRACE_POS)
    trace_count=0;
#endif
#ifdef L1_STORY
    REQUIRE(i==story.pos);
    unsigned input=story.id;
    l1_decode(w,input);
    L1_BEGIN(STORY);
    unsigned next=story_step(&story,w->logits);
    L1_END(STORY);
#else
#ifdef L1_NO_FIXTURE
    l1_decode(w,0); /* Deploy build: the real prompt source is a later step. */
#else
    l1_decode(w,tokens[i]);
#endif
#endif
    uint32_t dt=TICKS_READ()-t;
#if defined(L1_TRACE_POS)
    if (L1_TRACE_POS==128 || i==L1_TRACE_POS) REQUIRE(trace_count==305);
#endif
    uint32_t end=t64_pi_read(),restore=t64_pi_set(pi_before);
    uint32_t lh=crc(w->logits,sizeof(w->logits));
    uint32_t rh=crc(w->routed,30);
    unsigned at=0;
    for (unsigned j=1;j<2048;j++) if (w->logits[j]>w->logits[at]) at=j;
#ifndef L1_NO_FIXTURE
    int diff=memcmp(w->routed,expected_routes+i*30,30);
    bool ok=w->pos==i+1 && !diff && lh==expect_crc[i] && at==expect_top[i] &&
            end==fast && restore==pi_before && !pi_err;
#else
    bool ok=w->pos==i+1 && end==fast && restore==pi_before && !pi_err;
#endif
    debugf("LDEC,T,%u,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%08lx,%08lx,%u,%u\n",
           i,U(dt),U(pi_ticks),U(sp_ticks),U(groups18_ticks),U(sp_calls),U(sp_bytes),U(w->commands),
           U(w->pi_bytes),U(w->patches),U(w->rows_read),U(lh),U(rh),at,ok);
    debugf("LDEC,P,%u,%lx,%lx,%lx,%lx,%lx\n",i,U(pi_before),U(fast),U(end),U(restore),U(pi_err));
#ifdef L1_STORY
    debugf("LDEC,S,%u,%u,%u\n",i,input,next);
#endif
#if L1_GQA_RSP
    debugf("LDEC,A,%u,%lu,%lu,%lu,%lu\n",i,U(att_ticks),U(att_bytes),U(att_calls),U(imem_ticks));
#endif
#if L1_SPLIT_TIME
#if !L1_GQA_RSP || !defined(L1_STORY) || !L1_CHECK_STARTS || defined(L1_TRACE_PI)
#error Split timing requires a guarded GQA story
#endif
    debugf("LDEC,C1,%u,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu\n",i,
           U(l1_prof[NORM]),U(l1_prof[RESIDUAL]),U(l1_prof[ROUTER]),U(l1_prof[ACTIVATE]),
           U(l1_prof[QUANTIZE]),U(l1_prof[STRIPES]),U(l1_prof[PREPARE]),
           U(l1_prof[ROPE]),U(l1_prof[KV_APPEND]),U(l1_prof[STORY]));
#endif
#if L1_EDGE
    l1_guard_report(i);
#endif
#ifndef L1_NO_FIXTURE
    if (!ok) for (unsigned j=0;j<15;j++)
        debugf("LDEC,R,%u,%u,%u,%u,%u\n",j,w->routed[j][0],w->routed[j][1],
               expected_routes[i*30+j*2],expected_routes[i*30+j*2+1]);
#endif
#if L1_TV
    if (ok) {
        if (i+1 >= L1_PREFIX) tv_append(next);
        tv_ticks += dt;
    }
    tv_show(i+ok,ok);
#endif
    return ok;
}
int main(void) {
    t64_crash_recovery_install();
    t64_status_init("L1 Decode","R1 V3");
#ifndef L1_NO_FIXTURE
    debug_init_usblog(); /* Deploy builds reclaim the USB logger window. */
#endif
    debug_init_emulog();
    sc64aux_init(NULL);
    rsp_init();
    wait_ms(3000);
    dma_wait();
    uint32_t incoming=PI_STATE;
    if ((incoming&7)==4) {PI_STATE=1; __asm__ volatile("sync" ::: "memory");}
    uint32_t idle=PI_STATE;
#if L1_PAGE_TEST
#if !L1_EDGE
#error Page experiment requires normal guard on decode
#endif
#define L1_START_SUFFIX ",1,1,1"
#elif L1_PULSE
#define L1_START_SUFFIX ",1,1,1,1"
#elif L1_SWEEP
#define L1_START_SUFFIX ",1,1,1,1,1"
#elif L1_DISTANCE
#define L1_START_SUFFIX ",1,1,1,1,1,1"
#elif L1_EDGE
#define L1_START_SUFFIX ",1"
#else
#define L1_START_SUFFIX ""
#endif
    debugf("LDEC,START,1," T64_PI_REQUIRED ",%s,%s,%lx,%lx,%u,%u,%u" L1_START_SUFFIX "\n",MANIFEST_SHA,CAPSULE_SHA,
           U(incoming),U(idle),DECODE_COUNT,L1_PIPELINE,L1_GQA_RSP);
    bool ok=!(idle&7) && arena();
    if (ok) {
        rsp_load(&rsp_l1w4);
        dma_wait();
        pi_before=t64_pi_read();
        uint32_t fast=t64_pi_set(T64_PI_WINDOW);
        REQUIRE(fast==T64_PI_WINDOW);
        l1_boot_cold();
        uint32_t end=t64_pi_read(),restore=t64_pi_set(pi_before);
        ok=fast==end && restore==pi_before && !pi_err;
        debugf("LDEC,COLD,%lu,%lx,%lx,%lx,%lx,%lx,%u\n",U(pi_ticks),U(pi_before),U(fast),
               U(end),U(restore),U(pi_err),ok);
#if L1_EDGE
        l1_guard_report(128);
#endif
#if L1_PAGE_TEST
        if (ok) l1_exercise_pages();
#endif
#if L1_PULSE
        if (ok) l1_pulse();
#endif
#if L1_SWEEP
        if (ok) l1_sweep();
#endif
#if L1_DISTANCE
        if (ok) l1_distance();
#endif
        l1_work *w=l1_reset();
#ifdef L1_STORY
        story=story_begin();
#if L1_TV
        tv_begin();
#endif
#endif
#if L1_DELAY_MS
        /* A control for faults locked to elapsed time. No warm timing includes
         * this gap. PI is restored and no PI/SP commands are outstanding. */
        wait_ms(L1_DELAY_MS);
#endif
        while (ok && token_i<DECODE_COUNT) {
            ok=execute(w,token_i);
            token_i+=ok;
            sc64aux_poll();
        }
    }
    debugf("LDEC,DONE,1,%u,%u\n",ok,token_i);
    for (;;) {sc64aux_poll();wait_ms(10);}
}
