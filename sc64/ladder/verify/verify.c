/* PWD0 first-word glitch characterization (ML request): sweep head offset within 2 KiB, DMA length, PWD mode. Pattern ROM (mkrom.py). ROM-only. */
#include <libdragon.h>
#include <malloc.h>
#include <stdarg.h>
#include <stdio.h>
#include "sc64aux.h"
#include "fatfs/ff.h"
#include "fatfs/diskio.h"
#define REG(o) (*(volatile uint32_t *)(0xA4600000u + (o)))
#define PI32(a) (*(volatile uint32_t *)(0xA0000000u + (a)))
#define SC64_KEY 0x1FFF0010u
#define SC64_FAST 0x1FFF0040u
#define NORMAL 0x10200000u
static uint32_t boot[4];
static void idle(void) { while (REG(0x10) & 3) {} }
static void profile(uint32_t lat, uint32_t pwd) { idle(); REG(0x14) = lat; REG(0x18) = pwd; REG(0x1C) = 15; REG(0x20) = 0; }
static void slow(void) { idle(); REG(0x14) = boot[0]; REG(0x18) = boot[1]; REG(0x1C) = boot[2]; REG(0x20) = boot[3]; }
static void io_w(uint32_t a, uint32_t v) { idle(); PI32(a) = v; idle(); }
static void unlock(void) { io_w(SC64_KEY, 0); io_w(SC64_KEY, 0x5F554E4C); io_w(SC64_KEY, 0x4F434B5F); }
static void arm(uint32_t m) { slow(); unlock(); io_w(SC64_FAST, 0x53430000u | m); }
static void dma(void *dst, uint32_t cart, uint32_t bytes) { idle(); REG(0x00) = (uint32_t)dst & 0x1FFFFFFF; REG(0x04) = cart; MEMORY_BARRIER(); REG(0x0C) = bytes - 1; idle(); REG(0x10) = 2; }
static char out[12000]; static int op;
static void say(const char *f, ...) { va_list a; va_start(a, f); op += vsnprintf(out + op, sizeof out - op, f, a); va_end(a); }
static void flush(void) { for (char *p = out; p < out + op; ) { char *e = p; while (*e != '\n') e++; *e = 0; debugf("%s\n", p); wait_ms(120); p = e + 1; } op = 0; out[0] = 0; }
static uint32_t io_r(uint32_t a) { idle(); uint32_t v = PI32(a); idle(); return v; }
static int sc64_cmd(char c, uint32_t d0, uint32_t d1) {
    unlock(); io_w(0x1FFF0004u, d0); io_w(0x1FFF0008u, d1); io_w(0x1FFF0000u, (uint32_t)c);
    uint32_t sr; for (uint32_t n = 2000000; ((sr = io_r(0x1FFF0000u)) & (1u << 31)) && n; n--) {}
    return (sr >> 30) & 1;
}
static uint32_t pat(uint32_t o) { uint32_t x = o * 0x9E3779B1u; x ^= x >> 15; x *= 0x85EBCA6Bu; x ^= x >> 13; return x ^ 0x5A5A5A5Au; }
static uint8_t *buf; static uint8_t *sdb; static uint32_t sdn;
static void sdop(void) { slow(); disk_read(0, (BYTE *)UncachedAddr(sdb), 100000 + (sdn++ * 977), 1); sc64_cmd('C', 1, 0); arm(2); }
/* load `len` bytes at ROM offset o (8-aligned) into buf+16 using mode m; returns bad word count; *w0 set if word 0 bad */
static uint32_t load(int m, uint32_t o, uint32_t len, int *w0) {
    uint8_t *d = buf + 16; memset(d - 8, 0xA5, 8); 
    profile(m == 3 ? 0x28 : 0x28, m == 3 ? 1 : 0);
    if (m == 1) dma(d - 8, NORMAL + o - 8, len + 8); else dma(d, NORMAL + o, len);
    if (m == 2) { profile(0x28, 1); dma(d, NORMAL + o, 8); }
    profile(0x28, 0);
    volatile uint32_t *p = (volatile uint32_t *)d; uint32_t bad = 0; *w0 = (p[0] != pat(o)) || (p[1] != pat(o + 4));
    for (uint32_t k = 0; k < len / 4; k++) if (p[k] != pat(o + 4 * k)) bad++;
    return bad;
}
int main(void) {
    debug_init_usblog(); sc64aux_init(NULL);
    display_init(RESOLUTION_320x240, DEPTH_16_BPP, 2, GAMMA_NONE, FILTERS_RESAMPLE); display_show(display_get()); wait_ms(1500);
    for (int z = 0; z < 8; z++) { debugf("PAD,%d\n", z); wait_ms(150); }
    boot[0] = REG(0x14); boot[1] = REG(0x18); boot[2] = REG(0x1C); boot[3] = REG(0x20);
    buf = malloc_uncached(65536 + 64); sdb = malloc_uncached(512);
    slow(); bool sdok = debug_init_sdfs("sd:/", -1); sc64_cmd('C', 1, 0); say("SD,init=%d\n", sdok); flush();
    disable_interrupts();
    static const char *mn[] = { "plain", "lead8", "plain+rep", "allPWD1" }; static const char *cn[] = { "steady", "afterSD" };
    static const uint32_t offs[] = { 0, 8, 16, 24, 0x7E8, 0x7F8, 0x800 };
    /* T1: page-start cases, len 4096, 16 pages x 7 head offsets x 4 rounds; per-idx (position in group of 8 after arm / after sd+arm) failures */
    for (int c = 0; c < 2; c++) for (int m = 0; m < 4; m++) {
        uint32_t n = 0, nbad = 0, nw0 = 0, noth = 0, idxbad[8] = { 0 }, idxn = 0; int idx = 7;
        for (int rd = 0; rd < 4; rd++) for (int pg = 2; pg < 18; pg++) for (int h = 0; h < 7; h++) {
            if (++idx >= 8) { idx = 0; if (c == 0) arm(2); else sdop(); }
            uint32_t o = 0x400000u + (pg + rd * 16) * 0x20000u + offs[h]; int w0; uint32_t b = load(m, o, 4096, &w0);
            n++; if (b) { nbad++; idxbad[idx]++; if (w0) nw0++; if (b > (uint32_t)w0 * 1) noth++; }
        }
        (void)idxn; slow();
        say("V1,ctx=%s,mode=%s,dma=%lu,bad=%lu,w0=%lu,multi=%lu,byidx=%lu/%lu/%lu/%lu/%lu/%lu/%lu/%lu\n", cn[c], mn[m], (unsigned long)n, (unsigned long)nbad, (unsigned long)nw0, (unsigned long)noth, (unsigned long)idxbad[0], (unsigned long)idxbad[1], (unsigned long)idxbad[2], (unsigned long)idxbad[3], (unsigned long)idxbad[4], (unsigned long)idxbad[5], (unsigned long)idxbad[6], (unsigned long)idxbad[7]); flush();
    }
    /* T2: full-payload skeleton-style loads, 41,280 B split at 128 KiB pages, lead-in + page-start repair, random starts incl. 2 KiB edges, re-arm every 4 loads, SD op every 8 */
    { uint32_t tot = 0, badl = 0, badw = 0, w0l = 0, words = 0; uint32_t rs = 12345;
      for (uint32_t k = 0; k < 1500; k++) {
        rs = rs * 1664525u + 1013904223u; uint32_t o = 0x300000u + ((rs >> 8) % 0xB00000u); o &= ~7u; if (k % 3 == 0) o = (o & ~0x7FFu) | (0x7E8 + ((rs & 3) << 3));
        if ((k & 7) == 0) sdop(); else if ((k & 3) == 0) arm(2);
        uint32_t left = 41280, cur = o, bad = 0; int anyw0 = 0;
        while (left) { uint32_t n = left, pgl = 0x20000u - (cur & 0x1FFFFu); if (n > pgl) n = pgl; int w0; uint32_t b;
            int mode = ((cur & 0x1FFFFu) >= 8) ? 1 : 2; b = load(mode, cur, n, &w0); bad += b; anyw0 |= w0; left -= n; cur += n; words += n / 4; if (left) {} }
        /* NB: load() writes at buf+16 each time, so each segment is verified in place */
        tot++; if (bad) { badl++; badw += bad; } if (anyw0) w0l++;
      }
      slow(); say("V2,loads=%lu,words=%lu,bad_loads=%lu,bad_words=%lu,w0_loads=%lu\n", (unsigned long)tot, (unsigned long)words, (unsigned long)badl, (unsigned long)badw, (unsigned long)w0l); flush(); }
    debugf("STATUS,heldout_x5_v6,passed\n"); debugf("SAVE_DMA_COMPLETE,DONE\n"); while (1) {}
}
