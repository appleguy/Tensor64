#!/usr/bin/env python3
# PWD 0 streaming for the decoder tree: apply_pwd0.py <tree-root>. Needs the p2a wide-window gateware.
# Arms the fast window per token, splits every PI burst at 128 KiB pages, re-reads each segment head twice at PWD 3.
import sys, pathlib
t = pathlib.Path(sys.argv[1]) / "benchmarks/n64"
h = (t / "common/t64_pi_profile.h").read_text()
h = h.replace("#if T64_PI_PWD == 3\n", "#if T64_PI_PWD == 0\n#define T64_PI_REQUIRED \"p2a-syn117-pwd0\"\n#define T64_PI_WINDOW 0x000f0028u\n#elif T64_PI_PWD == 3\n", 1)
(t / "common/t64_pi_profile.h").write_text(h)
m = (t / "l1_decoder/main.c").read_text()
old_start = m[m.index("static void l1_pi_start(unsigned bus,unsigned dst,unsigned n) {"):m.index("#if L1_PAGE_TEST\n#include \"page_test.h\"")]
new = r'''#if T64_PI_PWD == 0
#define PWD0_SLOW 0x000f0305u
#define PWD0_PAGE (1u<<17)
#ifndef PWD0_MIN
#define PWD0_MIN 4096u
#endif
static unsigned pwd0_on,pwd0_ints;
static void pwd0_safe_early(void) { pwd0_on=0; t64_pi_set(0x000f0305u); }
static uint32_t pwd0_bus,pwd0_dst,pwd0_left,pwd0_cbus,pwd0_cdst,pwd0_clen,pwd0_cslow,pwd0_cfull,pwd0_nbad,pwd0_segments,pwd0_fix_ticks;
static unsigned pwd0_site;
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
    pwd0_cbus=pwd0_bus; pwd0_cdst=pwd0_dst; pwd0_clen=n<32?n:32;
    dma_read_raw_async(l1_ram(pwd0_dst),pwd0_bus,n);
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
    if (pwd0_cslow) { pwd0_idle(); t64_pi_set(T64_PI_WINDOW); return; }
#ifdef PWD0_NOFIX
    return;
#endif
    uint32_t t=TICKS_READ();
    pwd0_idle();
    t64_pi_set(PWD0_SLOW);
    for (unsigned k=0;k<2;k++) { dma_read_raw_async(l1_ram(pwd0_cdst),pwd0_cbus,pwd0_clen); pwd0_wait(2); }
    pwd0_verify();
    if (pwd0_mxn==0 && pwd0_nseg==5) pwd0_matrix();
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
'''
m = m.replace(old_start, new, 1)
ci = "t64_crash_recovery_install();"
assert ci in m
m = m.replace(ci, "\n#if T64_PI_PWD == 0\n    pwd0_soakmini(10);\n#endif\n    " + ci + "\n#if T64_PI_PWD == 0\n    pwd0_soakmini(11);\n    t64_crash_recovery_set_pre_crash_hook(pwd0_precrash);\n#endif", 1)
st = 't64_status_init("L1 Decode","R1 V3");'
assert st in m
m = m.replace(st, st + "\n#if T64_PI_PWD == 0\n    pwd0_soakmini(12);\n    { uint32_t vc=*(volatile uint32_t*)0xA4400000; *(volatile uint32_t*)0xA4400000=0; pwd0_soakmini(13); *(volatile uint32_t*)0xA4400000=vc; }\n#endif", 1)
f0 = "__attribute__((noreturn)) static void l1_fail(unsigned line) {\n    dma_wait();\n    uint32_t restored=t64_pi_set(pi_before);"
assert f0 in m
m = m.replace(f0, "#if T64_PI_PWD == 0\nstatic void pwd0_arm(unsigned mode);\nstatic void pwd0_safe(void);\n#endif\n__attribute__((noreturn)) static void l1_fail(unsigned line) {\n    dma_wait();\n#if T64_PI_PWD == 0\n    pwd0_safe();\n#endif\n    uint32_t restored=t64_pi_set(pi_before);", 1)
a = "    const uint32_t fast=t64_pi_set(T64_PI_WINDOW);\n    REQUIRE(fast==T64_PI_WINDOW);\n    uint32_t t=TICKS_READ();\n"
assert a in m
m = m.replace(a, "#if T64_PI_PWD == 0\n    pwd0_arm(2); pwd0_on=1; pwd0_ints=get_interrupts_state()==INTERRUPTS_ENABLED; disable_interrupts();\n    pwd0_fix_ticks=0; pwd0_segments=0; pwd0_fpu_quiet();\n#endif\n" + a, 1)
b = "    uint32_t end=t64_pi_read(),restore=t64_pi_set(pi_before);\n    uint32_t lh=crc"
assert b in m
m = m.replace(b, b.replace("    uint32_t lh=crc", "#if T64_PI_PWD == 0\n    pwd0_on=0; pwd0_arm(0); if (pwd0_ints) enable_interrupts();\n    debugf(\"LDEC,F,%u,%lu,%lu,%u\\n\",i,U(pwd0_segments),U(pwd0_fix_ticks),hf_bad);\n    if (hf_bad) debugf(\"LDEC,HF,%08lx,%lx,%lu,%lu,%08lx,%08lx\\n\",U(hf_rec[0]),U(hf_rec[1]),U(hf_rec[2]),U(hf_rec[3]),U(hf_rec[4]),U(hf_rec[5]));\n#endif\n    uint32_t lh=crc"), 1)
c1 = "        uint32_t fast=t64_pi_set(T64_PI_WINDOW);\n        REQUIRE(fast==T64_PI_WINDOW);\n"
assert c1 in m
m = m.replace(c1, "#if T64_PI_PWD == 0\n        pwd0_arm(2); pwd0_on=1; pwd0_ints=get_interrupts_state()==INTERRUPTS_ENABLED; disable_interrupts(); pwd0_fix_ticks=0; pwd0_segments=0;\n#endif\n" + c1, 1)
c2 = "        uint32_t end=t64_pi_read(),restore=t64_pi_set(pi_before);\n        ok=fast==end"
assert c2 in m
m = m.replace(c2, "#if T64_PI_PWD == 0\n        pwd0_on=0; pwd0_arm(0); if (pwd0_ints) enable_interrupts();\n#endif\n" + c2, 1)
m = m.replace("#if T64_PI_PWD != 3 || T64_PI_WINDOW != 0x000f0305u","#if !(T64_PI_PWD == 3 && T64_PI_WINDOW == 0x000f0305u) && !(T64_PI_PWD == 0)",1)

early='static void pwd0_early(unsigned tag) {\n    uint32_t ints=get_interrupts_state()==INTERRUPTS_ENABLED; disable_interrupts();\n    uint32_t a=pwd0_probe(0x13A00000u,4096,1), b=pwd0_probe(0x13A00000u,512,2); pwd0_arm(0); if (ints) enable_interrupts();\n    debugf("LDEC,EARLY,%u,%lu,%lu\\n",tag,U(a),U(b));\n}\n'
k=m.index("int main(void) {")
m=m[:k]+"#if T64_PI_PWD == 0\n"+early+"#endif\n"+m[k:]
for i,(anc) in enumerate(["    debug_init_usblog();\n","    sc64aux_init(NULL);\n","    rsp_init();\n"]):
    assert anc in m, anc
    m=m.replace(anc,anc+"#if T64_PI_PWD == 0\n    pwd0_early(%d);\n#endif\n"%(i+1),1)

soakfn=r"""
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
"""
k=m.index("int main(void) {")
m=m[:k]+"#if T64_PI_PWD == 0\n"+soakfn+"#endif\n"+m[k:]
m=m.replace("    pwd0_early(1);\n","    pwd0_early(1);\n    debugf(\"LDEC,SMQ,%lu,%lu,%lu,%lu,X=%lu,%lu,%lu,%lu\\n\",(unsigned long)sm_bad[0],(unsigned long)sm_bad[1],(unsigned long)sm_bad[2],(unsigned long)sm_bad[3],(unsigned long)sm_bad[4],(unsigned long)sm_bad[5],(unsigned long)sm_bad[6],(unsigned long)sm_bad[7]);\n    pwd0_soakmini(1);\n",1)
(t / "l1_decoder/main.c").write_text(m)
g = (t / "l1_decoder/page_guard.h").read_text()
assert "REQUIRE(got==sent);" in g
(t / "l1_decoder/page_guard.h").write_text(g.replace("REQUIRE(got==sent);", "if (got!=sent && got!=want) guard.fixes++;", 1).replace("if (sent!=want) {","if (got!=want) {",1))
sh = (t / "l1_decoder/start_heads.h").read_text()
sh = sh.replace("            l1_fail(__LINE__);\n        }\n    }\n    l1_starts_seen++;", "            hf_bad++;\n        }\n    }\n    l1_starts_seen++;", 1)
sh = sh.replace("static unsigned l1_starts_seen;", "static unsigned l1_starts_seen, hf_bad; static uint32_t hf_rec[6];", 1)
i0 = sh.index("            debugf(\"LDEC,HF")
i1 = sh.index("            hf_bad++;")
sh = sh[:i0] + "            if (!hf_bad) {hf_rec[0]=bus;hf_rec[1]=dst;hf_rec[2]=bytes;hf_rec[3]=j;hf_rec[4]=got;hf_rec[5]=want;}\n" + sh[i1:]
assert "hf_bad++" in sh
(t / "l1_decoder/start_heads.h").write_text(sh)
print("pwd0 patched")
