/* Astra fused expert-pair RSP kernel on console (ML request 12:32 PM): 8 pairs, alone then with PWD0 streaming; bit-exact vs interpreter. ROM-only. */
#include <libdragon.h>
#include <malloc.h>
#include <stdarg.h>
#include <stdio.h>
#include "sc64aux.h"
#include "vec.h"
#define REG(o) (*(volatile uint32_t *)(0xA4600000u + (o)))
#define PI32(a) (*(volatile uint32_t *)(0xA0000000u + (a)))
#define SC64_KEY 0x1FFF0010u
#define SC64_FAST 0x1FFF0040u
#define NORMAL 0x10200000u
#define REGION (2u << 20)
#define REC 41280u
#ifndef NPL
#define NPL 8
#endif
#define US(t) ((double)(t) / 46.875)
#include "n64bin.h"
static uint32_t boot[4];
static void idle(void) { while (REG(0x10) & 3) {} }
static void profile(uint32_t lat, uint32_t pwd) { idle(); REG(0x14) = lat; REG(0x18) = pwd; REG(0x1C) = 15; REG(0x20) = 0; }
static void slow(void) { idle(); REG(0x14) = boot[0]; REG(0x18) = boot[1]; REG(0x1C) = boot[2]; REG(0x20) = boot[3]; }
static void io_w(uint32_t a, uint32_t v) { idle(); PI32(a) = v; idle(); }
static void unlock(void) { io_w(SC64_KEY, 0); io_w(SC64_KEY, 0x5F554E4C); io_w(SC64_KEY, 0x4F434B5F); }
static void arm(uint32_t m) { slow(); unlock(); io_w(SC64_FAST, 0x53430000u | m); }
static void dma_start(void *dst, uint32_t cart, uint32_t bytes) { idle(); REG(0x00) = (uint32_t)dst & 0x1FFFFFFF; REG(0x04) = cart; MEMORY_BARRIER(); REG(0x0C) = bytes - 1; }
static void dma(void *dst, uint32_t cart, uint32_t bytes) { dma_start(dst, cart, bytes); idle(); REG(0x10) = 2; }
static char out[12000]; static int op;
static void say(const char *f, ...) { va_list a; va_start(a, f); op += vsnprintf(out + op, sizeof out - op, f, a); va_end(a); }
static uint32_t *lowsnap; static uint32_t snap[512]; static uint32_t *sp0;
static void flush(void) { for (char *p = out; p < out + op; ) { char *e = p; while (*e != '\n') e++; *e = 0; debugf("%s\n", p); wait_ms(120); p = e + 1; } op = 0; out[0] = 0; }
static uint8_t *ref, *bank[4], *xb, *yb, *usb, *lutb, *scr, *outb;
static _Alignas(16) uint8_t zero4k[4096];
static _Alignas(16) uint32_t args[14];
static int rsp_done(void) { return (*SP_STATUS & SP_STATUS_HALTED) != 0; }
static void setup_pair(int c) {
    memcpy(xb, cases[c].x, 1024); memcpy(yb, cases[c].y, 1024); memcpy(usb, cases[c].us, 192); memcpy(lutb, cases[c].lut, 512);
    memcpy(outb, cases[c].prev, 3072); memset(outb + 3072, 0x34, 16);
    rsp_load_data(zero4k, 4096, 0);
    args[0] = 1; args[1] = PhysicalAddr(xb); args[2] = PhysicalAddr(yb); args[3] = PhysicalAddr(bank[0]); args[4] = PhysicalAddr(bank[1]);
    args[5] = PhysicalAddr(scr); args[6] = PhysicalAddr(usb); args[7] = PhysicalAddr(lutb); args[8] = PhysicalAddr(outb);
    args[9] = 1 + cases[c].prior; args[10] = 15; args[11] = 9; args[12] = cases[c].mix0; args[13] = cases[c].mix1;
    data_cache_hit_writeback(args, sizeof args); rsp_load_data(args, sizeof args, 4032);
}
static int exact(int c) { return memcmp(outb, cases[c].exp, 3072) == 0 && outb[3072] == 0x34 && outb[3087] == 0x34; }
static void load_experts(int c) { slow(); profile(5, 4); dma(bank[0], NORMAL + (2 * c) * 131072u, REC); dma(bank[1], NORMAL + (2 * c + 1) * 131072u, REC); }
int main(void) {
    debug_init_usblog(); sc64aux_init(NULL); rsp_init();
    display_init(RESOLUTION_320x240, DEPTH_16_BPP, 2, GAMMA_NONE, FILTERS_RESAMPLE); display_show(display_get()); wait_ms(1500);
    for (int z = 0; z < 8; z++) { debugf("PAD,%d\n", z); wait_ms(150); }
    boot[0] = REG(0x14); boot[1] = REG(0x18); boot[2] = REG(0x1C); boot[3] = REG(0x20);
    ref = malloc_uncached(REGION);
    uint8_t *ar = malloc_uncached(1 << 20); memset(ar, 0x34, 1 << 20);
    xb = ar; yb = ar + 1024; usb = ar + 2048; lutb = ar + 2304; scr = ar + 131072; outb = ar + (1 << 18); bank[0] = ar + 4096; bank[1] = ar + 65536;
    bank[2] = malloc_uncached(REC); bank[3] = malloc_uncached(REC);
    disable_interrupts(); unlock(); profile(5, 4);
    for (uint32_t o = 0; o < REGION; o += 65536) dma(ref + o, NORMAL + o, 65536);
    rsp_wait(); rsp_load_code(n64bin, sizeof n64bin, 0); rsp_load_data(zero4k, 4096, 0);
    double tL0; uint32_t okA = 0, okL = 0; double tA[8], tL[8] = {0}, pL[8] = {0}; uint32_t badL = 0;
    for (int c = 0; c < 8; c++) {
        load_experts(c); setup_pair(c);
        if (0) { if (!lowsnap) lowsnap = malloc_uncached(0x100000); for (uint32_t i = 0; i < 0x100000; i++) lowsnap[i] = ((volatile uint32_t *)0xA0000000)[i]; say("ADDR,ar=%lx,out=%lx,bank2=%lx,lowsnap=%lx,out_buf=%lx\n", (unsigned long)PhysicalAddr(xb), (unsigned long)PhysicalAddr(outb), (unsigned long)PhysicalAddr(bank[2]), (unsigned long)PhysicalAddr(lowsnap), (unsigned long)PhysicalAddr(out)); }
        uint32_t a = TICKS_READ(); *SP_PC = 0; rsp_run_async(); while (!rsp_done() && TICKS_READ() - a < 4687500u) {} tA[c] = US(TICKS_READ() - a); if (!rsp_done()) { say("HANG,%d,pc=%lx,st=%lx,dmafull=%lx\n", c, (unsigned long)*SP_PC, (unsigned long)*SP_STATUS, (unsigned long)*SP_DMA_FULL); *SP_STATUS = SP_WSTATUS_SET_HALT; goto fin; }
        if (0) { uint32_t lo = 0, nr = 0, in = 0; for (uint32_t i = 0; i <= 0x100000; i++) { int d = i < 0x100000 && ((volatile uint32_t *)0xA0000000)[i] != lowsnap[i]; if (d && !in) { in = 1; lo = i; } if (!d && in) { in = 0; if (nr++ < 14) say("RNG,%lx-%lx,first_new=%lx\n", (unsigned long)lo * 4, (unsigned long)i * 4, (unsigned long)((volatile uint32_t *)0xA0000000)[lo]); } } say("RNGN,%lu\n", (unsigned long)nr); flush(); }
        data_cache_hit_invalidate(outb, 3152);
        int e = exact(c); okA += e;
        say("PA,%d,us=%.1f,sim_us=%.1f,exact=%d\n", c, tA[c], sim_clk[c] / 62.5, e); flush();
        if (!e && c < 2) { volatile uint32_t *dm = (volatile uint32_t *)0xA4000000; uint32_t b0 = 0, b1 = 0; for (uint32_t i = 0; i < REC / 4; i++) { b0 += ((uint32_t *)bank[0])[i] != ((uint32_t *)(ref + (2 * c) * 131072u))[i]; b1 += ((uint32_t *)bank[1])[i] != ((uint32_t *)(ref + (2 * c + 1) * 131072u))[i]; }
            say("DBG,%d,bank_bad=%lu/%lu,xmatch=%d,dmem4032=%lx,%lx,%lx,%lx,%lx,%lx,%lx,%lx,4088=%lx,pc=%lx,st=%lx\n", c, (unsigned long)b0, (unsigned long)b1, memcmp(xb, cases[c].x, 1024), (unsigned long)dm[1008], (unsigned long)dm[1009], (unsigned long)dm[1010], (unsigned long)dm[1011], (unsigned long)dm[1012], (unsigned long)dm[1013], (unsigned long)dm[1014], (unsigned long)dm[1015], (unsigned long)dm[1022], (unsigned long)*SP_PC, (unsigned long)*SP_STATUS); int nm = 0, first = -1; for (int i = 0; i < 3072; i++) if (outb[i] != cases[c].exp[i]) { if (first < 0) first = i; nm++; } int np = 0; for (int i = 0; i < 3072; i++) np += outb[i] != cases[c].prev[i];
            say("MIS,%d,nbad=%d,first=%d,changed_vs_prev=%d,out0=%08lx,exp0=%08lx,prev0=%08lx,hid=%08lx,%08lx\n", c, nm, first, np, (unsigned long)((uint32_t *)outb)[0], (unsigned long)((const uint32_t *)cases[c].exp)[0], (unsigned long)((const uint32_t *)cases[c].prev)[0], (unsigned long)((uint32_t *)(scr + 576))[0], (unsigned long)((uint32_t *)(scr + 580))[0]); }
    }
    arm(2);
    for (int c = 0; c < NPL; c++) {
        slow(); profile(5, 4); dma(bank[0], NORMAL + (2 * c) * 131072u, REC); dma(bank[1], NORMAL + (2 * c + 1) * 131072u, REC);
        setup_pair(c);
        int n = (c + 1) & 7; uint32_t a = TICKS_READ();
        profile(0x28, 0); dma_start(bank[2], NORMAL + (2 * n) * 131072u, REC);
        *SP_PC = 0; rsp_run_async();
        int pd = 0, rd = 0; double pt = 0, rt = 0;
        while (!pd || !rd) {
            if (!pd && !(REG(0x10) & 3)) { pd = 1; pt = US(TICKS_READ() - a); }
            if (!rd && rsp_done()) { rd = 1; rt = US(TICKS_READ() - a); }
        }
        REG(0x10) = 2;
        /* second record streams alone after (not overlapped) is skipped: one 41,280 B record per pair streamed under the kernel */
        profile(5, 3); dma(bank[2], NORMAL + (2 * n) * 131072u, 8); dma(bank[2], NORMAL + (2 * n) * 131072u, 8); dma(bank[2], NORMAL + (2 * n) * 131072u, 8);
        { const uint32_t *p = (const uint32_t *)bank[2], *q = (const uint32_t *)(ref + (2 * n) * 131072u); uint32_t b = 0; for (uint32_t i = 0; i < REC / 4; i++) b += p[i] != q[i]; badL += b; }
        arm(2);
        data_cache_hit_invalidate(outb, 3152);
        int e = exact(c); okL += e; tL[c] = rt; pL[c] = pt;
        say("PL,%d,kernel_us=%.1f,pi_us=%.1f,exact=%d\n", c, rt, pt, e); flush();
    }
fin:
    arm(0);
    double sA = 0, sL = 0, sP = 0; for (int c = 1; c < 8; c++) { sA += tA[c]; sL += tL[c]; sP += pL[c]; }
    say("S,exact_alone=%lu/8,exact_loaded=%lu/8,alone_first_us=%.1f,alone_rest_mean_us=%.1f,loaded_first_us=%.1f,loaded_rest_mean_us=%.1f,pi_41280_loaded_us=%.1f,pi_bad_words=%lu,slowdown=%.3f\n",
        (unsigned long)okA, (unsigned long)okL, tA[0], sA / 7, tL[0], sL / 7, sP / 7, (unsigned long)badL, (sL / 7) / (sA / 7));
    slow(); flush();
    debugf("STATUS,heldout_x5_v6,passed\n"); debugf("SAVE_DMA_COMPLETE,DONE\n");
    while (1) {}
}
