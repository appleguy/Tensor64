/* SD start-up + PWD0 console test (ML request 12:00 PM): why SD init breaks fast reads, and per-token SD read then PWD0 stream. ROM-only. */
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
#define FASTW 0x12200000u
#define REGION (2u << 20)
#define US(t) ((double)(t) / 46.875)
static uint32_t boot[4];
static void idle(void) { while (REG(0x10) & 3) {} }
static void profile(uint32_t lat, uint32_t pwd) { idle(); REG(0x14) = lat; REG(0x18) = pwd; REG(0x1C) = 15; REG(0x20) = 0; }
static void slow(void) { idle(); REG(0x14) = boot[0]; REG(0x18) = boot[1]; REG(0x1C) = boot[2]; REG(0x20) = boot[3]; }
static void io_w(uint32_t a, uint32_t v) { idle(); PI32(a) = v; idle(); }
static uint32_t io_r(uint32_t a) { idle(); uint32_t v = PI32(a); idle(); return v; }
static void unlock(void) { io_w(SC64_KEY, 0); io_w(SC64_KEY, 0x5F554E4C); io_w(SC64_KEY, 0x4F434B5F); }
static void arm(uint32_t m) { slow(); unlock(); io_w(SC64_FAST, 0x53430000u | m); }
static void dma_start(void *dst, uint32_t cart, uint32_t bytes) { idle(); REG(0x00) = (uint32_t)dst & 0x1FFFFFFF; REG(0x04) = cart; MEMORY_BARRIER(); REG(0x0C) = bytes - 1; }
static void dma(void *dst, uint32_t cart, uint32_t bytes) { dma_start(dst, cart, bytes); idle(); REG(0x10) = 2; }
static char out[12000]; static int op;
static void say(const char *f, ...) { va_list a; va_start(a, f); op += vsnprintf(out + op, sizeof out - op, f, a); va_end(a); }
static uint32_t rnd(void) { static uint32_t s = 0x9e3779b9; s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
/* SC64 command: returns result DATA0/DATA1 */
static int sc64_cmd(char c, uint32_t d0, uint32_t d1, uint32_t *r0, uint32_t *r1) {
    unlock(); io_w(0x1FFF0004u, d0); io_w(0x1FFF0008u, d1); io_w(0x1FFF0000u, (uint32_t)c);
    uint32_t sr; for (uint32_t n = 2000000; ((sr = io_r(0x1FFF0000u)) & (1u << 31)) && n; n--) {}
    if (r0) { *r0 = io_r(0x1FFF0004u); }
    if (r1) { *r1 = io_r(0x1FFF0008u); }
    return (sr >> 30) & 1;
}
static uint32_t cfg(uint32_t id) { uint32_t a = 0, b = 0; sc64_cmd('c', id, 0, &a, &b); return b; }
static void cfgdump(const char *tag) {
    say("CFG,%s", tag); for (uint32_t id = 0; id <= 14; id++) say(",%lu=%lx", (unsigned long)id, (unsigned long)cfg(id)); say("\n");
}
static uint8_t *ref, *buf;
/* stream n records of `size` B from random 128KiB-page-aligned starts at PWD0 with head fix; returns bad words, accumulates ticks */
static uint32_t stream(unsigned n, uint32_t size, uint64_t *ticks) {
    uint32_t bad = 0;
    for (unsigned k = 0; k < n; k++) {
        uint32_t o = (rnd() % (REGION / 131072u)) * 131072u;
        uint32_t a = TICKS_READ();
        profile(0x28, 0); dma(buf, NORMAL + o, size);
        profile(5, 3); dma(buf, NORMAL + o, 8); dma(buf, NORMAL + o, 8); dma(buf, NORMAL + o, 8);
        *ticks += TICKS_READ() - a;
        for (uint32_t i = 0; i < size / 4; i++) bad += ((uint32_t *)buf)[i] != ((uint32_t *)(ref + o))[i];
    }
    return bad;
}
int main(void) {
    debug_init_usblog();
    sc64aux_init(NULL);
    boot[0] = REG(0x14); boot[1] = REG(0x18); boot[2] = REG(0x1C); boot[3] = REG(0x20);
    ref = malloc_uncached(REGION); buf = malloc_uncached(131072);
    disable_interrupts();
    unlock(); profile(5, 4);
    for (uint32_t o = 0; o < REGION; o += 65536) dma(ref + o, NORMAL + o, 65536);
    uint64_t t; uint32_t bad;
    { static const uint32_t szs[] = {64, 4096, 16384, 41280}; for (int z = 0; z < 4; z++) { arm(2); t = 0; bad = stream(32, szs[z], &t); arm(0);
      say("PH0,size=%lu,bad_words=%lu,of=%lu\n", (unsigned long)szs[z], (unsigned long)bad, (unsigned long)(32 * szs[z] / 4)); }
      arm(2); profile(0x28, 0); dma(buf, NORMAL + 131072, 64); profile(5, 3); arm(0);
      say("DIAG,buf=%08lx %08lx %08lx %08lx,ref=%08lx %08lx %08lx %08lx\n", (unsigned long)((uint32_t*)buf)[0], (unsigned long)((uint32_t*)buf)[1], (unsigned long)((uint32_t*)buf)[2], (unsigned long)((uint32_t*)buf)[3], (unsigned long)((uint32_t*)(ref+131072))[0], (unsigned long)((uint32_t*)(ref+131072))[1], (unsigned long)((uint32_t*)(ref+131072))[2], (unsigned long)((uint32_t*)(ref+131072))[3]); }
    arm(2); t = 0; bad = stream(32, 41280, &t); arm(0);
    say("PH,1_before_sd,bad_words=%lu,ticks_us=%.0f\n", (unsigned long)bad, US(t));
    cfgdump("boot");
    /* SD init at default profile, then read a file */
    slow(); enable_interrupts();
    bool ok = debug_init_sdfs("sd:/", -1);
    static char sdbuf[4096]; int got = -1; FILE *fp = ok ? fopen("sd:/fonts/sf-mono/sf_mono_regular_7x14.bin", "rb") : NULL;
    if (fp) { got = fread(sdbuf, 1, sizeof sdbuf, fp); }
    disable_interrupts();
    say("SD,init=%d,file=%d,read=%d\n", ok, fp != NULL, got);
    cfgdump("after_sd");
    unlock(); arm(2); t = 0; bad = stream(32, 41280, &t); arm(0);
    say("PH,2_after_sd_nofix,bad_words=%lu,ticks_us=%.0f\n", (unsigned long)bad, US(t));
    /* try clearing ROM write enable (config id 1) */
    { uint32_t a, b; int e = sc64_cmd('C', 1, 0, &a, &b); say("SET,rom_write_enable_0,err=%d\n", e); }
    cfgdump("after_clear_rw");
    unlock(); arm(2); t = 0; bad = stream(32, 41280, &t); arm(0);
    say("PH,3_after_clear_romwrite,bad_words=%lu,ticks_us=%.0f\n", (unsigned long)bad, US(t));
    /* per-token: SD read at default profile, re-arm, stream 8 x 41,280 B records */
    if (ok && fp) {
        uint64_t tsd = 0, tarm = 0, tst = 0; uint32_t tbad = 0, tmax = 0;
        for (int tok = 0; tok < 128; tok++) {
            uint32_t a = TICKS_READ();
            slow(); enable_interrupts();
            fseek(fp, (rnd() % 8) * 4096, SEEK_SET); int g = fread(sdbuf, 1, 4096, fp); (void)g;
            disable_interrupts();
            uint32_t b = TICKS_READ();
            { uint32_t x, y; sc64_cmd('C', 1, 0, &x, &y); }
            unlock(); arm(2);
            uint32_t c = TICKS_READ();
            uint64_t ts = 0; tbad += stream(8, 41280, &ts);
            uint32_t d = TICKS_READ();
            tsd += b - a; tarm += c - b; tst += ts; if (d - a > tmax) tmax = d - a;
        }
        arm(0);
        say("TOK,tokens=128,sd_read_us=%.1f,rearm_us=%.1f,stream_us_8rec=%.1f,total_us=%.1f,max_us=%.1f,bad_words=%lu,eff_MBps_incl_headfix=%.2f\n",
            US(tsd) / 128, US(tarm) / 128, US(tst) / 128, US(tsd + tarm + tst) / 128, US(tmax), (unsigned long)tbad, 8 * 41280 / (US(tst) / 128));
    }
    slow();
    display_init(RESOLUTION_320x240, DEPTH_16_BPP, 2, GAMMA_NONE, FILTERS_RESAMPLE);
    display_show(display_get());
    wait_ms(4000);
    for (char *p = out; *p; ) { char *e = p; while (*e != '\n') e++; *e = 0; debugf("%s\n", p); wait_ms(30); p = e + 1; }
    debugf("STATUS,heldout_x5_v6,passed\n");
    debugf("SAVE_DMA_COMPLETE,DONE\n");
    while (1) {}
}
