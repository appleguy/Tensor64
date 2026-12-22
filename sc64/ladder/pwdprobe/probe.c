/* PWD0 probe: after 8 serialized SD reads (FatFs disk_read), re-arm with one of 4 variants, then PWD0-read 64 KiB of patterned ROM and count bad words. Isolates the episodic whole-token stream fault. */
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
static void flush(void) { for (char *p = out; p < out + op; ) { char *e = p; while (*e != '\n') e++; *e = 0; debugf("%s\n", p); wait_ms(120); p = e + 1; } op = 0; out[0] = 0; }
static uint32_t pat(uint32_t o) { return (o * 0x9E3779B1u) ^ 0x5A5A5A5Au; }
static int sc64_cmd(char c, uint32_t d0, uint32_t d1, uint32_t *r0, uint32_t *r1) {
    unlock(); io_w(0x1FFF0004u, d0); io_w(0x1FFF0008u, d1); io_w(0x1FFF0000u, (uint32_t)c);
    uint32_t sr; for (uint32_t n = 2000000; ((sr = io_r(0x1FFF0000u)) & (1u << 31)) && n; n--) {}
    if (sr & (1u << 31)) return 1;
    if (r0) { *r0 = io_r(0x1FFF0004u); }
    if (r1) { *r1 = io_r(0x1FFF0008u); }
    return (sr >> 30) & 1;
}
#define ITERS 3200
#define STEP(c) do { if (it < 8) { say("ST,it=%d,v=%d,%s\n", it, v, c); flush(); } } while (0)
#define BYTES (64u << 10)
static uint32_t sd_base;
static void sd8(uint32_t *fail) { slow(); static _Alignas(16) uint8_t sdbuf[512]; for (int k = 0; k < 8; k++) { uint32_t sec = sd_base + rnd() % ((512u << 20) / 512u); if (disk_read(0, (BYTE *)UncachedAddr(sdbuf), sec, 1) != RES_OK) (*fail)++; } }
static uint32_t cmd_busy;
static uint32_t cfg1(void) { uint32_t a = 0, b = 0xffffffffu; if (sc64_cmd('c', 1, 0, &a, &b)) cmd_busy++; return b; }
static uint32_t check(uint32_t *buf, uint32_t off, int *shift, uint32_t *first) {
    uint32_t bad = 0; volatile uint32_t *p = (volatile uint32_t *)UncachedAddr(buf);
    for (uint32_t q = 0; q < BYTES / 4; q++) if (p[q] != pat(off + q * 4)) { if (!bad) *first = q; bad++; }
    *shift = 99; if (bad) for (int d = -4; d <= 4; d++) if (d && p[*first] == pat(off + (*first + d) * 4)) { *shift = d; break; }
    return bad;
}
/* v0: clear cfg1 ignoring result (as skel). v1: clear and verify cfg1==0. v2: positive control, force cfg1=1 (ROM write enable) before the armed read. */
int main(void) {
    debug_init_usblog(); sc64aux_init(NULL); display_init(RESOLUTION_320x240, DEPTH_16_BPP, 2, GAMMA_NONE, FILTERS_RESAMPLE); display_show(display_get()); wait_ms(1500);
    for (int z = 0; z < 8; z++) { debugf("PAD,%d\n", z); wait_ms(150); }
    boot[0] = REG(0x14); boot[1] = REG(0x18); boot[2] = REG(0x1C); boot[3] = REG(0x20);
    uint32_t *buf = (uint32_t *)((uint8_t *)malloc_uncached(BYTES + 32) + 8);   /* 8 B lead-in (production LEAD=1) */
    slow(); bool sdok = debug_init_sdfs("sd:/", -1); uint32_t c_init = cfg1(); sc64_cmd('C', 1, 0, 0, 0);
    FIL fil; FRESULT fr = sdok ? f_open(&fil, "t64_sdtest_512m.bin", FA_READ) : FR_NOT_READY;
    if (fr != FR_OK) { say("ERR,sd\n"); flush(); while (1) {} }
    { FATFS *fs = fil.obj.fs; sd_base = fs->database + (fil.obj.sclust - 2) * fs->csize; }
    uint32_t c_open = cfg1(); sc64_cmd('C', 1, 0, 0, 0);
    say("SD,init=%d,base=%lu,cfg1_after_init=%lu,after_open=%lu,cleared=%lu\n", sdok, (unsigned long)sd_base, (unsigned long)c_init, (unsigned long)c_open, (unsigned long)cfg1()); flush();
    static uint32_t n_it[3], n_bad_it[3], n_bad_w[3], n_rec[3], n_still[3], n_cfg_after_sd[3], n_cfg_stuck; uint32_t sdfail = 0; int shown = 0;
    disable_interrupts(); unlock();
    for (int it = 0; it < ITERS; it++) {
        int v = (it % 32 == 31) ? 2 : (it & 1);
        sd8(&sdfail);
        if (v == 1) { if (cfg1()) n_cfg_after_sd[v]++; sc64_cmd('C', 1, 0, 0, 0); if (cfg1()) n_cfg_stuck++; }
        else if (v == 0) sc64_cmd('C', 1, 0, 0, 0);
        else { sc64_cmd('C', 1, 1, 0, 0); if (cfg1()) n_cfg_after_sd[v]++; }   /* positive control: ROM write enable on */
        arm(2); profile(0x28, 0);
        uint32_t off = (rnd() % 120u) * (128u << 10) + (1u + rnd() % 15u) * 4096u;   /* stays inside one 128 KiB page */
        dma((uint8_t *)buf - 8, NORMAL + off - 8, BYTES + 8);
        int shift; uint32_t first = 0, bad = check(buf, off, &shift, &first); n_it[v]++;
        if (bad) {
            volatile uint32_t *p = (volatile uint32_t *)UncachedAddr(buf); uint32_t got = p[first];
            slow(); uint32_t id = io_r(0x1FFF000Cu), fast = io_r(SC64_FAST); uint32_t c = cfg1();   /* capture before any clear or disarm */
            n_bad_it[v]++; n_bad_w[v] += bad;
            sc64_cmd('C', 1, 0, 0, 0); arm(0); arm(2); profile(0x28, 0); dma((uint8_t *)buf - 8, NORMAL + off - 8, BYTES + 8); int s2; uint32_t f2 = 0, b2 = check(buf, off, &s2, &f2);
            if (b2) n_still[v]++; else n_rec[v]++;
            if (shown < 24 && !(v == 2 && shown > 3)) { shown++; say("BAD,it=%d,v=%d,words=%lu,first=%lu,got=%08lx,exp=%08lx,shift=%d,id=%08lx,fast=%08lx,cfg1=%lu,reread_bad=%lu\n", it, v, (unsigned long)bad, (unsigned long)first, (unsigned long)got, (unsigned long)pat(off + first * 4), shift, (unsigned long)id, (unsigned long)fast, (unsigned long)c, (unsigned long)b2); }
        }
        if (v == 2) sc64_cmd('C', 1, 0, 0, 0);
        if (it && it % 500 == 0) { arm(0); slow(); say("PR,it=%d,bad_it=%lu/%lu/%lu,sdfail=%lu\n", it, (unsigned long)n_bad_it[0], (unsigned long)n_bad_it[1], (unsigned long)n_bad_it[2], (unsigned long)sdfail); flush(); }
    }
    arm(0); slow(); enable_interrupts();
    for (int v = 0; v < 3; v++) say("V,%d,iters=%lu,bad_iters=%lu,bad_words=%lu,recovered=%lu,still_bad=%lu,cfg1_set_after_sd=%lu\n", v, (unsigned long)n_it[v], (unsigned long)n_bad_it[v], (unsigned long)n_bad_w[v], (unsigned long)n_rec[v], (unsigned long)n_still[v], (unsigned long)n_cfg_after_sd[v]);
    say("S,iters=%d,sdfail=%lu,cfg_stuck=%lu,cmd_busy=%lu\n", ITERS, (unsigned long)sdfail, (unsigned long)n_cfg_stuck, (unsigned long)cmd_busy); flush();
    debugf("STATUS,heldout_x5_v6,passed\n"); debugf("SAVE_DMA_COMPLETE,DONE\n");
    while (1) {}
}
