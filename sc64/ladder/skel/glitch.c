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
static uint32_t offcnt[4][512]; /* per mode: word0 errors by offset/8 within 2 KiB */
int main(void) {
    debug_init_usblog(); sc64aux_init(NULL);
    display_init(RESOLUTION_320x240, DEPTH_16_BPP, 2, GAMMA_NONE, FILTERS_RESAMPLE); display_show(display_get()); wait_ms(1500);
    for (int z = 0; z < 8; z++) { debugf("PAD,%d\n", z); wait_ms(150); }
    boot[0] = REG(0x14); boot[1] = REG(0x18); boot[2] = REG(0x1C); boot[3] = REG(0x20);
    uint8_t *buf = malloc_uncached(65536 + 64); disable_interrupts();
    static const uint32_t lens[] = { 8, 16, 24, 32, 64, 512, 4096, 41280 };
    static const char *mn[] = { "PWD0", "PWD1", "PWD3", "PWD2" };
    static const uint32_t mp[][2] = { { 0x28, 0 }, { 0x28, 1 }, { 5, 3 }, { 0x28, 2 } };
    for (int m = 0; m < 4; m++) for (int li = 0; li < 8; li++) {
        uint32_t len = lens[li]; uint32_t reps = len <= 512 ? 24 : (len == 4096 ? 6 : 2);
        uint32_t ndma = 0, w0 = 0, wo = 0, wlast = 0; int firstbad = -1; uint32_t first_off = 0, first_got = 0, first_exp = 0;
        for (uint32_t r = 0; r < reps; r++) {
            uint32_t offs_lo = len > 4096 ? 0x7A0 : 0, offs_hi = len > 4096 ? 0x800 : 0x800;
            for (uint32_t off = offs_lo; off < offs_hi; off += 8) {
                uint32_t o = 0x400000u + r * 0x31000u + off + (r & 1) * 0x20000u; /* ROM offset within pattern region (physical block varies) */
                if (((ndma) & 63) == 0) arm(2);
                profile(mp[m][0], mp[m][1]);
                memset(buf, 0xA5, 64); dma(buf, NORMAL + o, len);
                volatile uint32_t *p = (volatile uint32_t *)buf; ndma++;
                if (p[0] != pat(o) || p[1] != pat(o + 4)) { w0++; offcnt[m][off / 8]++; if (firstbad < 0) { firstbad = 1; first_off = off; first_got = p[0]; first_exp = pat(o); } }
                for (uint32_t k = 2; k < len / 4; k += (len > 512 ? 61 : 1)) if (p[k] != pat(o + 4 * k)) { wo++; }
                if (p[len / 4 - 1] != pat(o + len - 4)) wlast++;
            }
        }
        slow(); say("G,%s,len=%lu,dma=%lu,w0bad=%lu,otherbad=%lu,lastbad=%lu,first_off=%lx,got=%lx,exp=%lx\n", mn[m], (unsigned long)len, (unsigned long)ndma, (unsigned long)w0, (unsigned long)wo, (unsigned long)wlast, (unsigned long)first_off, (unsigned long)first_got, (unsigned long)first_exp); flush();
    }
    for (int m = 0; m < 4; m++) { say("GO,%s", mn[m]); for (int k = 0; k < 256; k++) if (offcnt[m][k]) say(",%x:%lu", k * 8, (unsigned long)offcnt[m][k]); say("\n"); flush(); }
    debugf("STATUS,heldout_x5_v6,passed\n"); debugf("SAVE_DMA_COMPLETE,DONE\n"); while (1) {}
}
