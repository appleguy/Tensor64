#define GAPT 0u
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
#if !(T64_PI_PWD == 3 && T64_PI_WINDOW == 0x000f0305u) && !(T64_PI_PWD == 0)
#error L1 requires E3fix Domain 1 5/3/15/0
#endif
_Static_assert(DECODE_COUNT>0 && DECODE_COUNT<=128,"decode positions");
#define PI_STATE (*(volatile uint32_t *)(uintptr_t)0xa4600010u)
#define U(v) ((unsigned long)(v))
#define LOW 0xb0000u
#define HIGH 0x73e1c0u
#define L1_RSP_ONLY 1
static uint32_t crc_table[256],pi_ticks,pi_issue,pi_wait,pi_before,pi_err;
static unsigned token_i,mark,site_id;
static inline uint8_t *l1_ram(unsigned off) {
    return (uint8_t *)(uintptr_t)(0x80000000u|off);
}
#if T64_PI_PWD == 0
static void pwd0_arm(unsigned mode);
static void pwd0_safe(void);
#endif
__attribute__((noreturn)) static void l1_fail(unsigned line) {
    dma_wait();
#if T64_PI_PWD == 0
    pwd0_safe();
#endif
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
#if T64_PI_PWD == 0
#define PWD0_SLOW 0x000f0305u
#define PWD0_PAGE (1u<<17)
#ifndef PWD0_MIN
#define PWD0_MIN 4096u
#endif
static unsigned pwd0_on,pwd0_ints;
static void pwd0_safe_early(void) { pwd0_on=0; t64_pi_set(0x000f0305u); }
static uint32_t pwd0_bus,pwd0_dst,pwd0_left,pwd0_cbus,pwd0_cdst,pwd0_clen,pwd0_cslow,pwd0_cfull,pwd0_nbad,pwd0_segments,pwd0_fix_ticks;
static unsigned pwd0_site; static uint32_t pwd0_postn,pwd0_postbad;
static void pwd0_hang(unsigned site) {
    uint32_t st=PI_STATE;
    *(volatile uint32_t *)(uintptr_t)0xa4600010u=1; /* reset PI controller */
    for (volatile unsigned k=0;k<2000;k++) {}
    pwd0_safe_early();
    debugf("LDEC,HANG,%u,%08lx,%08lx,%lx,%lu,%lu,%u\n",site,U(st),U(pwd0_cbus),U(pwd0_cdst),U(pwd0_left),U(pwd0_segments),token_i);
    l1_fail(50000+site);
}
static void pwd0_wait(unsigned site) {
    uint32_t t0=TICKS_READ();
    while (PI_STATE&3) if (TICKS_READ()-t0>1500000u) pwd0_hang(site);
}
static void pwd0_fpu_quiet(void) { uint32_t f; __asm__ volatile("cfc1 %0,$31":"=r"(f)); f=(f|(1u<<24))&~0xf80u&~0x3f000u; __asm__ volatile("ctc1 %0,$31"::"r"(f)); }
static void pwd0_idle(void) { pwd0_wait(3); }
static void pwd0_dump(void);
static void pwd0_precrash(void) { *(volatile uint32_t *)(uintptr_t)0xa4600010u=1; for (volatile unsigned k=0;k<2000;k++) {} pwd0_on=0; t64_pi_set(0x000f0305u); pwd0_arm(0); pwd0_dump(); }
static void pwd0_io_w(uint32_t a,uint32_t v) {
    pwd0_idle(); *(volatile uint32_t *)(uintptr_t)(0xa0000000u+a)=v; pwd0_idle();
}
static uint32_t pwd0_arm_t; static unsigned pwd0_arm_mode;
static void pwd0_arm(unsigned mode) {
    pwd0_arm_t=TICKS_READ(); pwd0_arm_mode=mode;
    pwd0_io_w(0x1fff0010u,0); pwd0_io_w(0x1fff0010u,0x5f554e4cu); pwd0_io_w(0x1fff0010u,0x4f434b5fu);
    pwd0_io_w(0x1fff0040u,0x53430000u|mode);
}
static void pwd0_safe(void) { pwd0_on=0; t64_pi_set(PWD0_SLOW); pwd0_arm(0); enable_interrupts(); }
static void pwd0_issue(void) {
    if (pwd0_arm_mode && TICKS_READ()-pwd0_arm_t>93750000u) pwd0_arm(pwd0_arm_mode); /* re-arm every ~1 s (hw timeout 10 s) */
    uint32_t room=PWD0_PAGE-(pwd0_bus&(PWD0_PAGE-1));
    uint32_t n=pwd0_left<room?pwd0_left:room;
    pwd0_cfull=n; pwd0_cslow=n<PWD0_MIN; if (pwd0_cslow) { pwd0_idle(); t64_pi_set(PWD0_SLOW); }
    pwd0_cbus=pwd0_bus; pwd0_cdst=pwd0_dst; pwd0_clen=n<8?n:8;
    {uint32_t g0=TICKS_READ(); while (TICKS_READ()-g0<GAPT) {}} dma_read_raw_async(l1_ram(pwd0_dst),pwd0_bus,n);
    pwd0_bus+=n; pwd0_dst+=n; pwd0_left-=n; pwd0_segments++;
}

static uint32_t pwd0_scr[1024] __attribute__((aligned(16)));
static uint32_t pwd0_scr2[1024] __attribute__((aligned(16)));
static uint32_t pwd0_rec[8][7];
static uint32_t pwd0_xa,pwd0_xb,pwd0_xw,pwd0_xn;
static uint32_t pwd0_ctl, pwd0_nseg, pwd0_segbad;
static void pwd0_verify(void) {
    /* diagnostic: re-read segment at PWD3 twice (b,c) and compare with PWD0 delivery (a). ctl counts b!=c (control). */
    pwd0_nseg++; uint32_t sb=0;
    for (uint32_t off=0; off<pwd0_cfull; off+=4096) {
        uint32_t c=pwd0_cfull-off<4096?pwd0_cfull-off:4096;
        data_cache_hit_writeback_invalidate(pwd0_scr,4096);
        dma_read_raw_async(pwd0_scr,pwd0_cbus+off,c); pwd0_wait(2);
        data_cache_hit_writeback_invalidate(pwd0_scr2,4096);
        dma_read_raw_async(pwd0_scr2,pwd0_cbus+off,c); pwd0_wait(2);
        const volatile uint32_t *a=(const volatile uint32_t *)(uintptr_t)(0xa0000000u|(pwd0_cdst+off));
        const volatile uint32_t *b=(const volatile uint32_t *)(uintptr_t)(0xa0000000u|((uint32_t)(uintptr_t)pwd0_scr&0x1fffffffu));
        const volatile uint32_t *d=(const volatile uint32_t *)(uintptr_t)(0xa0000000u|((uint32_t)(uintptr_t)pwd0_scr2&0x1fffffffu));
        for (uint32_t k=0;k<c/4;k++) {
            if (b[k]!=d[k]) pwd0_ctl++;
            if (a[k]!=b[k]) {
                if (pwd0_nbad<8) { uint32_t *r=pwd0_rec[pwd0_nbad]; r[0]=pwd0_cbus; r[1]=off+4*k; r[2]=pwd0_cfull; r[3]=pwd0_cdst+off+4*k; r[4]=a[k]; r[5]=b[k]; r[6]=d[k]; }
                pwd0_nbad++; sb++;
            }
        }
    }
    if (sb) pwd0_segbad++;
    { /* PWD0 re-read of first 4 KiB into scr2: compare with PWD3 truth (b) and with first PWD0 delivery (a) */
      uint32_t c=pwd0_cfull<4096?pwd0_cfull:4096;
      data_cache_hit_writeback_invalidate(pwd0_scr,4096); dma_read_raw_async(pwd0_scr,pwd0_cbus,c); pwd0_wait(2);
      pwd0_idle(); pwd0_arm(2); t64_pi_set(T64_PI_WINDOW);
      data_cache_hit_writeback_invalidate(pwd0_scr2,4096); dma_read_raw_async(pwd0_scr2,pwd0_cbus,c); pwd0_wait(2);
      pwd0_idle(); t64_pi_set(PWD0_SLOW);
      const volatile uint32_t *a=(const volatile uint32_t *)(uintptr_t)(0xa0000000u|pwd0_cdst);
      const volatile uint32_t *b=(const volatile uint32_t *)(uintptr_t)(0xa0000000u|((uint32_t)(uintptr_t)pwd0_scr&0x1fffffffu));
      const volatile uint32_t *d=(const volatile uint32_t *)(uintptr_t)(0xa0000000u|((uint32_t)(uintptr_t)pwd0_scr2&0x1fffffffu));
      for (uint32_t k=0;k<c/4;k++) { pwd0_xb+=(d[k]!=b[k]); pwd0_xa+=(d[k]!=a[k]); pwd0_xw+=(a[k]!=b[k]); pwd0_xn++; }
    }
}
static uint32_t pwd0_mx[16]; static uint32_t pwd0_mxn;
static void pwd0_dump(void) {
    debugf("LDEC,BN,badwords=%lu,segs=%lu,segs_bad=%lu,ctl_b!=c=%lu,w4k=%lu,pwd0reread_vs_pwd3=%lu,vs_first=%lu,first_vs_pwd3=%lu\\n",U(pwd0_nbad),U(pwd0_nseg),U(pwd0_segbad),U(pwd0_ctl),U(pwd0_xn),U(pwd0_xb),U(pwd0_xa),U(pwd0_xw));
    debugf("LDEC,MX,base_unal[4096,512,64]=%lu,%lu,%lu,aligned=%lu,%lu,%lu,unarmed_slowcmp=%lu,%lu,%lu,page_aligned=%lu,%lu,%lu,st40=%08lx,st10=%08lx,vi=%08lx,pi=%08lx\\n",U(pwd0_mx[0]),U(pwd0_mx[1]),U(pwd0_mx[2]),U(pwd0_mx[3]),U(pwd0_mx[4]),U(pwd0_mx[5]),U(pwd0_mx[6]),U(pwd0_mx[7]),U(pwd0_mx[8]),U(pwd0_mx[9]),U(pwd0_mx[10]),U(pwd0_mx[11]),U(pwd0_mx[12]),U(pwd0_mx[13]),U(pwd0_mx[14]),U(pwd0_mx[15]));
    for (unsigned q=0;q<8&&q<pwd0_nbad;q++) debugf("LDEC,B,%lu,%lx,%lu,%lx,%08lx,%08lx,%08lx\\n",U(pwd0_rec[q][2]),U(pwd0_rec[q][0]),U(pwd0_rec[q][1]),U(pwd0_rec[q][3]),U(pwd0_rec[q][4]),U(pwd0_rec[q][5]),U(pwd0_rec[q][6]));
}

static void pwd0_rawdma(void *dst,uint32_t cart,uint32_t bytes) {
    pwd0_idle();
    *(volatile uint32_t *)0xa4600000u=(uint32_t)(uintptr_t)dst&0x1fffffffu; *(volatile uint32_t *)0xa4600004u=cart;
    __asm__ volatile("sync" ::: "memory");
    *(volatile uint32_t *)0xa460000cu=bytes-1; pwd0_idle(); *(volatile uint32_t *)0xa4600010u=2;
}
static uint32_t pwd0_probe(uint32_t bus,uint32_t len,unsigned fast) {
    uint32_t bad=0;
    pwd0_idle(); t64_pi_set(PWD0_SLOW);
    data_cache_hit_writeback_invalidate(pwd0_scr,4096); dma_read_raw_async(pwd0_scr,bus,len); pwd0_wait(2);
    if (fast) { pwd0_idle(); pwd0_arm(2); t64_pi_set(T64_PI_WINDOW); }
    data_cache_hit_writeback_invalidate(pwd0_scr2,4096); if (fast==2) pwd0_rawdma(pwd0_scr2,bus,len); else dma_read_raw_async(pwd0_scr2,bus,len); pwd0_wait(2);
    pwd0_idle(); t64_pi_set(PWD0_SLOW);
    const volatile uint32_t *b=(const volatile uint32_t *)(uintptr_t)(0xa0000000u|((uint32_t)(uintptr_t)pwd0_scr&0x1fffffffu));
    const volatile uint32_t *d=(const volatile uint32_t *)(uintptr_t)(0xa0000000u|((uint32_t)(uintptr_t)pwd0_scr2&0x1fffffffu));
    for (uint32_t k=0;k<len/4;k++) bad+=(b[k]!=d[k]);
    return bad;
}
static void pwd0_matrix(void) {
    /* bus,len pairs: aligned/unaligned start x len 4096/512/64; fast(PWD0,armed) vs control slow */
    static const uint32_t L[3]={4096,512,64};
    uint32_t base=pwd0_cbus, al=base&~0xfffu;
    uint32_t vi=*(volatile uint32_t *)0xa4400000u; *(volatile uint32_t *)0xa4400000u=0; pwd0_mx[14]=vi;
    for (unsigned i=0;i<3;i++) { pwd0_mx[i]=pwd0_probe(base,L[i],1); pwd0_mx[3+i]=pwd0_probe(al,L[i],1); pwd0_mx[6+i]=pwd0_probe(base,L[i],2); pwd0_mx[9+i]=pwd0_probe(0x13A00000u+0x20000u*i,L[i],1); }
    pwd0_idle(); t64_pi_set(PWD0_SLOW); pwd0_arm(2); pwd0_idle();
    pwd0_mx[12]=*(volatile uint32_t *)(uintptr_t)(0xa0000000u+0x1fff0040u); pwd0_idle();
    pwd0_mx[13]=*(volatile uint32_t *)(uintptr_t)(0xa0000000u+0x1fff0010u); pwd0_idle();
    *(volatile uint32_t *)0xa4400000u=pwd0_mx[14]; pwd0_mx[15]=*(volatile uint32_t *)0xa4600014u | (*(volatile uint32_t *)0xa4600018u<<8);
    pwd0_arm(0); pwd0_idle();
    pwd0_mx[12+0]=pwd0_mx[12];
    pwd0_mxn++;
}
static void pwd0_headfix(void) {
    if (pwd0_cslow) { pwd0_idle(); for (unsigned k=0;k<3;k++) { { uint32_t g0=TICKS_READ(); while (TICKS_READ()-g0<GAPT) {} } dma_read_raw_async(l1_ram(pwd0_cdst),pwd0_cbus,pwd0_clen); pwd0_wait(2); } t64_pi_set(T64_PI_WINDOW); return; }
#ifdef PWD0_NOFIX
    return;
#endif
    uint32_t t=TICKS_READ();
    pwd0_idle();
    t64_pi_set(PWD0_SLOW);
    for (unsigned k=0;k<3;k++) { {uint32_t g0=TICKS_READ(); while (TICKS_READ()-g0<GAPT) {}} dma_read_raw_async(l1_ram(pwd0_cdst),pwd0_cbus,pwd0_clen); pwd0_wait(2); }
    { static uint32_t hs[8] __attribute__((aligned(16)));
      data_cache_hit_writeback_invalidate(hs,32); { uint32_t g0=TICKS_READ(); while (TICKS_READ()-g0<GAPT) {} } dma_read_raw_async(hs,pwd0_cbus,8); pwd0_wait(2);
      const volatile uint32_t *pa=(const volatile uint32_t *)(uintptr_t)(0xa0000000u|pwd0_cdst);
      const volatile uint32_t *pb=(const volatile uint32_t *)(uintptr_t)(0xa0000000u|((uint32_t)(uintptr_t)hs&0x1fffffffu));
      pwd0_postn++; if (pa[0]!=pb[0]||pa[1]!=pb[1]) pwd0_postbad++; }
    pwd0_idle();
    t64_pi_set(T64_PI_WINDOW);
    pwd0_fix_ticks+=TICKS_READ()-t;
}
#endif
static void l1_pi_start(unsigned bus,unsigned dst,unsigned n) {
    REQUIRE(dst>=LOW && dst+n<=HIGH && !((dst|n)&7));
    uint32_t t=TICKS_READ();
#if L1_EDGE
    guard.bus=bus;
    guard.dst=dst;
    guard.size=n;
#endif
#if T64_PI_PWD == 0
    if (pwd0_on) { pwd0_bus=bus; pwd0_dst=dst; pwd0_left=n; pwd0_issue(); }
    else
#endif
    dma_read_raw_async(l1_ram(dst),bus,n);
    uint32_t d=TICKS_READ()-t;
    pi_ticks+=d;
    pi_issue+=d;
}
static void l1_pi_finish(void) {
    uint32_t t=TICKS_READ();
#if T64_PI_PWD == 0
    if (pwd0_on) for (;;) {
        pwd0_wait(1);
        pi_err|=PI_STATE&7;
        pwd0_headfix();
        if (!pwd0_left) break;
        pwd0_issue();
    }
    else
#endif
    dma_wait();
    pi_wait+=TICKS_READ()-t;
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
    pi_issue=pi_wait=0;
    memset(prof,0,sizeof prof);
#if L1_GQA_RSP
    att_ticks=att_bytes=att_calls=imem_ticks=0;
#endif
    dma_wait();
    pi_before=t64_pi_read();
#if T64_PI_PWD == 0
    pwd0_arm(2); pwd0_on=1; pwd0_ints=get_interrupts_state()==INTERRUPTS_ENABLED; disable_interrupts();
    pwd0_fix_ticks=0; pwd0_segments=0; pwd0_fpu_quiet();
#endif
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
    unsigned next=story_step(&story,w->logits);
#else
    l1_decode(w,tokens[i]);
#endif
    uint32_t dt=TICKS_READ()-t;
#if defined(L1_TRACE_POS)
    if (L1_TRACE_POS==128 || i==L1_TRACE_POS) REQUIRE(trace_count==305);
#endif
    uint32_t end=t64_pi_read(),restore=t64_pi_set(pi_before);
#if T64_PI_PWD == 0
    pwd0_on=0; pwd0_arm(0); if (pwd0_ints) enable_interrupts();
    debugf("LDEC,F,%u,%lu,%lu,%u\n",i,U(pwd0_segments),U(pwd0_fix_ticks),hf_bad);
    debugf("LDEC,PB,%lu,%lu\n",U(pwd0_postn),U(pwd0_postbad));
    if (hf_bad) debugf("LDEC,HF,%08lx,%lx,%lu,%lu,%08lx,%08lx\n",U(hf_rec[0]),U(hf_rec[1]),U(hf_rec[2]),U(hf_rec[3]),U(hf_rec[4]),U(hf_rec[5]));
    if (hf_bad) debugf("LDEC,HY,now=%08lx %08lx %08lx %08lx,slow1=%08lx %08lx %08lx %08lx,slow2=%08lx %08lx %08lx %08lx\n",U(hf_dbg[0]),U(hf_dbg[1]),U(hf_dbg[2]),U(hf_dbg[3]),U(hf_dbg[4]),U(hf_dbg[5]),U(hf_dbg[6]),U(hf_dbg[7]),U(hf_dbg[8]),U(hf_dbg[9]),U(hf_dbg[10]),U(hf_dbg[11]));
#endif
    uint32_t lh=crc(w->logits,sizeof(w->logits));
    uint32_t rh=crc(w->routed,30);
    unsigned at=0;
    for (unsigned j=1;j<2048;j++) if (w->logits[j]>w->logits[at]) at=j;
    int diff=memcmp(w->routed,expected_routes+i*30,30);
    bool ok=w->pos==i+1 && !diff && lh==expect_crc[i] && at==expect_top[i] &&
            end==fast && restore==pi_before && !pi_err;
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
    debugf("LDEC,C,%u,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu\n",i,U(prof[0]),U(prof[1]),U(prof[2]),U(prof[3]),U(prof[4]),U(prof[5]),U(prof[6]),U(prof[7]),U(prof[8]),U(prof[9]),U(prof[10]),U(prof[11]),U(prof[12]),U(prof[13]));
    debugf("LDEC,W,%u,%lu,%lu\n",i,U(pi_issue),U(pi_wait));
#if L1_EDGE
    l1_guard_report(i);
#endif
    if (!ok) for (unsigned j=0;j<15;j++)
        debugf("LDEC,R,%u,%u,%u,%u,%u\n",j,w->routed[j][0],w->routed[j][1],
               expected_routes[i*30+j*2],expected_routes[i*30+j*2+1]);
#if L1_TV
    if (ok) {
        if (i+1 >= L1_PREFIX) tv_append(next);
        tv_ticks += dt;
    }
    tv_show(i+ok,ok);
#endif
    return ok;
}
#if T64_PI_PWD == 0
static void pwd0_early(unsigned tag) {
    uint32_t ints=get_interrupts_state()==INTERRUPTS_ENABLED; disable_interrupts();
    uint32_t a=pwd0_probe(0x13A00000u,4096,1), b=pwd0_probe(0x13A00000u,512,2); pwd0_arm(0); if (ints) enable_interrupts();
    debugf("LDEC,EARLY,%u,%lu,%lu\n",tag,U(a),U(b));
}
#endif
#if T64_PI_PWD == 0

#define SK_REG(o) (*(volatile uint32_t *)(0xA4600000u + (o)))
#define SK_PI32(a) (*(volatile uint32_t *)(0xA0000000u + (a)))
static uint32_t sk_boot[4];
static void sk_idle(void) { while (SK_REG(0x10) & 3) {} }
static void sk_profile(uint32_t lat, uint32_t pwd) { sk_idle(); SK_REG(0x14)=lat; SK_REG(0x18)=pwd; SK_REG(0x1C)=15; SK_REG(0x20)=0; }
static void sk_slow(void) { sk_idle(); SK_REG(0x14)=sk_boot[0]; SK_REG(0x18)=sk_boot[1]; SK_REG(0x1C)=sk_boot[2]; SK_REG(0x20)=sk_boot[3]; }
static void sk_iow(uint32_t a,uint32_t v) { sk_idle(); SK_PI32(a)=v; sk_idle(); }
static void sk_dma(void *dst,uint32_t cart,uint32_t bytes) { sk_idle(); SK_REG(0x00)=(uint32_t)dst&0x1FFFFFFF; SK_REG(0x04)=cart; __asm__ volatile("sync":::"memory"); SK_REG(0x0C)=bytes-1; sk_idle(); SK_REG(0x10)=2; }
uint32_t sm_bad[8], sm_ad[8];
void pwd0_soakmini(unsigned tag) {
    static const uint8_t LP[10][2]={{40,0},{48,0},{64,0},{96,0},{128,0},{40,1},{64,1},{40,2},{64,2},{40,3}};
    uint32_t ints=get_interrupts_state()==INTERRUPTS_ENABLED; disable_interrupts();
    uint8_t *ref=malloc_uncached(262144), *buf=malloc_uncached(4096);
    sk_boot[0]=SK_REG(0x14); sk_boot[1]=SK_REG(0x18); sk_boot[2]=SK_REG(0x1C); sk_boot[3]=SK_REG(0x20);
    sk_iow(0x1FFF0010u,0); sk_iow(0x1FFF0010u,0x5F554E4Cu); sk_iow(0x1FFF0010u,0x4F434B5Fu);
    sk_profile(5,4);
    for (uint32_t o=0;o<262144;o+=65536) sk_dma(ref+o,0x13A00000u+o,65536);
    for (unsigned c=0;c<(tag>=10?1u:10u);c++) {
    uint32_t bad=0,badw0=0,n=0;
    for (uint32_t o=0;o<262144;o+=4096,n++) {
        if ((o&0x3FFFF)==0) { sk_slow(); sk_iow(0x1FFF0040u,0x53430002u); }
        sk_profile(LP[c][0],LP[c][1]); sk_dma(buf,0x13A00000u+o,4096);
        sk_profile(5,3); sk_dma(buf,0x13A00000u+o,8); sk_dma(buf,0x13A00000u+o,8);
        const uint32_t *a=(const uint32_t *)buf,*b=(const uint32_t *)(ref+o);
        for (uint32_t i=0;i<1024;i++) if (a[i]!=b[i]) { bad++; if (!i) badw0++; }
    }
    sk_slow(); sk_iow(0x1FFF0040u,0x53430000u);
    if (tag>=10) { sm_bad[tag-10]=bad; sm_ad[tag-10]=(uint32_t)buf; } else debugf("LDEC,SOAKMINI,%u,lat=%u,pwd=%u,bad=%lu/%lu,bad_w0=%lu\\n",tag,LP[c][0],LP[c][1],(unsigned long)bad,(unsigned long)n*1024,(unsigned long)badw0);
    }
if (tag<10) {
uint32_t *r0=(uint32_t *)ref; static uint32_t F[4][12];
uint32_t cfgs[4]={40,40,128,48};
sk_slow(); sk_iow(0x1FFF0040u,0x53430002u);
for (unsigned c=0;c<4;c++) { sk_profile(cfgs[c],0); sk_dma(buf,0x13A00000u+0x1000,64); sk_slow(); for (unsigned i=0;i<12;i++) F[c][i]=((uint32_t *)buf)[i]; }
sk_slow(); sk_iow(0x1FFF0040u,0x53430000u);
for (unsigned c=0;c<4;c++) debugf("LDEC,SKD,%u,%08lx %08lx %08lx %08lx %08lx %08lx %08lx %08lx %08lx %08lx\\n",c,(unsigned long)F[c][0],(unsigned long)F[c][1],(unsigned long)F[c][2],(unsigned long)F[c][3],(unsigned long)F[c][4],(unsigned long)F[c][5],(unsigned long)F[c][6],(unsigned long)F[c][7],(unsigned long)F[c][8],(unsigned long)F[c][9]);
debugf("LDEC,SKD,truth,%08lx %08lx %08lx %08lx %08lx %08lx %08lx %08lx %08lx %08lx\\n",(unsigned long)r0[1024],(unsigned long)r0[1025],(unsigned long)r0[1026],(unsigned long)r0[1027],(unsigned long)r0[1028],(unsigned long)r0[1029],(unsigned long)r0[1030],(unsigned long)r0[1031],(unsigned long)r0[1032],(unsigned long)r0[1033]);
}
if (tag<10) {
static uint8_t sb[4096] __attribute__((aligned(64)));
uint8_t *ub=(uint8_t *)(((uint32_t)sb&0x1FFFFFFFu)|0xA0000000u);
uint32_t bad=0,n=0;
sk_slow(); sk_iow(0x1FFF0040u,0x53430002u);
for (uint32_t o=0;o<262144;o+=4096,n++) {
  sk_profile(40,0); sk_dma(ub,0x13A00000u+o,4096); sk_profile(5,3); sk_dma(ub,0x13A00000u+o,8); sk_dma(ub,0x13A00000u+o,8);
  const uint32_t *a=(const uint32_t *)ub,*b=(const uint32_t *)(ref+o);
  for (uint32_t i=0;i<1024;i++) if (a[i]!=b[i]) bad++;
}
sk_slow(); sk_iow(0x1FFF0040u,0x53430000u);
debugf("LDEC,SKS,buf=%08lx,ref=%08lx,sb=%08lx,bad=%lu\\n",(unsigned long)buf,(unsigned long)ref,(unsigned long)ub,(unsigned long)bad);
}
free_uncached(buf); free_uncached(ref);
    if (ints) enable_interrupts();
}
#endif
int main(void) {
    
#if T64_PI_PWD == 0
    pwd0_soakmini(10);
#endif
    t64_crash_recovery_install();
#if T64_PI_PWD == 0
    pwd0_soakmini(11);
    t64_crash_recovery_set_pre_crash_hook(pwd0_precrash);
#endif
    t64_status_init("L1 Decode","R1 V3");
#if T64_PI_PWD == 0
    pwd0_soakmini(12);
    { uint32_t vc=*(volatile uint32_t*)0xA4400000; *(volatile uint32_t*)0xA4400000=0; pwd0_soakmini(13); *(volatile uint32_t*)0xA4400000=vc; }
#endif
    debug_init_usblog();
#if T64_PI_PWD == 0
    pwd0_early(1);
    debugf("LDEC,SMQ,%lu,%lu,%lu,%lu,X=%lu,%lu,%lu,%lu\n",(unsigned long)sm_bad[0],(unsigned long)sm_bad[1],(unsigned long)sm_bad[2],(unsigned long)sm_bad[3],(unsigned long)sm_bad[4],(unsigned long)sm_bad[5],(unsigned long)sm_bad[6],(unsigned long)sm_bad[7]);
    pwd0_soakmini(1);
#endif
    debug_init_emulog();
    sc64aux_init(NULL);
#if T64_PI_PWD == 0
    pwd0_early(2);
#endif
    rsp_init();
#if T64_PI_PWD == 0
    pwd0_early(3);
#endif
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
#if T64_PI_PWD == 0
        pwd0_arm(2); pwd0_on=1; pwd0_ints=get_interrupts_state()==INTERRUPTS_ENABLED; disable_interrupts(); pwd0_fix_ticks=0; pwd0_segments=0;
#endif
        uint32_t fast=t64_pi_set(T64_PI_WINDOW);
        REQUIRE(fast==T64_PI_WINDOW);
        l1_boot_cold();
#if T64_PI_PWD == 0
        pwd0_on=0; pwd0_arm(0); if (pwd0_ints) enable_interrupts();
#endif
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
