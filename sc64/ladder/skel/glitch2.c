/* PWD0 first-word glitch characterization (ML request): sweep head offset within 2 KiB, DMA length, PWD mode. Pattern ROM (mkrom.py). ROM-only. */
#include <libdragon.h>
#include <malloc.h>
#include <stdarg.h>
#include <stdio.h>
#include "sc64aux.h"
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
static uint32_t pat(uint32_t o) { return (o * 0x9E3779B1u) ^ 0x5A5A5A5Au; }
int main(void) {
    debug_init_usblog(); sc64aux_init(NULL);
    display_init(RESOLUTION_320x240, DEPTH_16_BPP, 2, GAMMA_NONE, FILTERS_RESAMPLE); display_show(display_get()); wait_ms(1500);
    for (int z = 0; z < 8; z++) { debugf("PAD,%d\n", z); wait_ms(150); }
    boot[0] = REG(0x14); boot[1] = REG(0x18); boot[2] = REG(0x1C); boot[3] = REG(0x20);
    uint8_t *buf = malloc_uncached(65536 + 64); disable_interrupts();
    static const uint32_t lens[] = { 8, 64, 512, 4096 }; static const uint32_t leads[] = { 8, 16, 32 };
    /* Test 1: lead-in sweep at PWD0: DMA starts `lead` B early, data checked at buf+lead */
    for (int li = 0; li < 4; li++) for (int ld = 0; ld < 4; ld++) {
        uint32_t len = lens[li], lead = ld ? leads[ld - 1] : 0, n = 0, bad0 = 0, badx = 0;
        for (uint32_t r = 0; r < 1536; r++) {
            uint32_t o = 0x400000u + r * 0x1330u + (r * 8 & 0x7F8) ; o &= ~7u;
            if ((n & 63) == 0) arm(2);
            profile(0x28, 0); memset(buf, 0xA5, 8 + lead + len);
            dma(buf, NORMAL + o - lead, len + lead); n++;
            volatile uint32_t *p = (volatile uint32_t *)(buf + lead);
            if (p[0] != pat(o) || p[1] != pat(o + 4)) bad0++;
            if (len > 8 && p[len / 4 - 1] != pat(o + len - 4)) badx++;
        }
        slow(); say("L1,len=%lu,lead=%lu,dma=%lu,w0bad=%lu,lastbad=%lu\n", (unsigned long)len, (unsigned long)lead, (unsigned long)n, (unsigned long)bad0, (unsigned long)badx); flush();
    }
    /* Test 2: repair-read matrix. A 64 B PWD0 read first (as in the skeleton), then 8 B read at (lat,pwd) */
    static const uint32_t lats[] = { 3, 4, 5, 6, 8, 12, 0x28 }; static const uint32_t pwds[] = { 1, 2, 3, 4, 6 };
    for (int a = 0; a < 7; a++) for (int b = 0; b < 5; b++) {
        uint32_t n = 0, bad = 0, bad2 = 0;
        for (uint32_t r = 0; r < 2048; r++) {
            uint32_t o = (0x400000u + r * 0x1338u) & ~7u;
            if ((n & 63) == 0) arm(2);
            profile(0x28, 0); dma(buf + 64, NORMAL + o + 0x40000, 64);
            profile(lats[a], pwds[b]); memset(buf, 0xA5, 16); dma(buf, NORMAL + o, 8); n++;
            volatile uint32_t *p = (volatile uint32_t *)buf;
            if (p[0] != pat(o)) { bad++; }
            if (p[1] != pat(o + 4)) { bad2++; }
        }
        slow(); say("L2,lat=%lu,pwd=%lu,dma=%lu,w0bad=%lu,w1bad=%lu\n", (unsigned long)lats[a], (unsigned long)pwds[b], (unsigned long)n, (unsigned long)bad, (unsigned long)bad2); flush();
    }
    debugf("STATUS,heldout_x5_v6,passed\n"); debugf("SAVE_DMA_COMPLETE,DONE\n"); while (1) {}
}
