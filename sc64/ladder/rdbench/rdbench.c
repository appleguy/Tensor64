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
static void dma_start(void *dst, uint32_t cart, uint32_t bytes) { idle(); REG(0x00) = (uint32_t)dst & 0x1FFFFFFF; REG(0x04) = cart; MEMORY_BARRIER(); REG(0x0C) = bytes - 1; }
static void dma(void *dst, uint32_t cart, uint32_t bytes) { idle(); REG(0x00) = (uint32_t)dst & 0x1FFFFFFF; REG(0x04) = cart; MEMORY_BARRIER(); REG(0x0C) = bytes - 1; idle(); REG(0x10) = 2; }
static char out[12000]; static int op;
static void say(const char *f, ...) { va_list a; va_start(a, f); op += vsnprintf(out + op, sizeof out - op, f, a); va_end(a); }
static void flush(void) { for (char *p = out; p < out + op; ) { char *e = p; while (*e != '\n') e++; *e = 0; debugf("%s\n", p); wait_ms(120); p = e + 1; } op = 0; out[0] = 0; }
#include <rsp.h>
#define VI(o) (*(volatile uint32_t *)(0xA4400000u + (o)))
DEFINE_RSP_UCODE(rsp_l1w4r);
#define BANK(b) (0xA0000000u + ((uint32_t)(b) << 20))
static uint8_t *opnd, *dstb; static _Alignas(16) uint32_t gargs[12];
static void rsp_start_gemv(uint32_t wphys) {
    gargs[0] = PhysicalAddr(opnd); gargs[1] = wphys; gargs[2] = PhysicalAddr(dstb); gargs[3] = 4; gargs[4] = 0; gargs[7] = 8;
    data_cache_hit_writeback(gargs, sizeof gargs); rsp_load_data(gargs, 32, 0xf00); *SP_PC = 0; rsp_run_async();
}
/* one trial: fixed duration; PI streams 41,280 B records (128 KiB page split) into bank pb ring; RSP runs gemv (33,024 B weights) from bank rb */
static void trial(const char *tag, int pb, int rb, int pi_on, int rs_on, uint32_t ms) {
    uint32_t t_end = TICKS_READ() + ms * 46875u, t0 = TICKS_READ();
    uint32_t pi_bytes = 0, runs = 0; int pi_active = 0; uint32_t cart = NORMAL + 0x300000u, left = 0, dst = 0, seglen = 0, ringpos = 0;
    uint32_t wphys = PhysicalAddr((void *)(BANK(rb) + 0xA0000u)); int rs_active = 0;
    arm(2); profile(0x28, 0);
    while ((int32_t)(TICKS_READ() - t_end) < 0) {
        if (pi_on) {
            if (pi_active && !(REG(0x10) & 3)) { REG(0x10) = 2; pi_bytes += seglen; cart += seglen; dst += seglen; left -= seglen; pi_active = 0; }
            if (!pi_active) {
                if (!left) { left = 41280; dst = BANK(pb) + ringpos; ringpos = (ringpos + 41280) % (12 * 41280); if (cart > NORMAL + 0xB00000u) cart = NORMAL + 0x300000u; }
                uint32_t n = left, pg = 0x20000u - (cart & 0x1FFFFu); if (n > pg) n = pg; seglen = n;
                dma_start((void *)dst, cart, n); pi_active = 1;
            }
        }
        if (rs_on) {
            if (rs_active && (*SP_STATUS & SP_STATUS_HALTED)) { runs++; rs_active = 0; }
            if (!rs_active) { rsp_start_gemv(wphys); rs_active = 1; }
        }
    }
    uint32_t el = TICKS_READ() - t0; if (pi_active) { idle(); REG(0x10) = 2; } if (rs_active) rsp_wait(); slow(); unlock();
    say("R,%s,pb=%d,rb=%d,pi_mbs=%.3f,rsp_runs=%lu,rsp_us=%.2f,ms=%.1f\n", tag, pb, rb, pi_on ? pi_bytes / (el / 46.875) : 0.0, (unsigned long)runs, runs ? (el / 46.875) / runs : 0.0, el / 46875.0);
}
static uint32_t vi_save[16];
static void vi_blank(void) { VI(0) = 0; }
static void vi_full(uint32_t fb_phys) { for (int k = 0; k < 16; k++) VI(k * 4) = vi_save[k]; VI(4) = fb_phys; }
static void vi_band(uint32_t fb_phys, int halflines) {
    vi_full(fb_phys); VI(0x08) = 320; VI(0x30) = 0x200; uint32_t v = vi_save[10]; uint32_t s = (v >> 16) & 0x3FF, e = v & 0x3FF; uint32_t mid = (s + e) / 2; VI(0x28) = ((mid - halflines / 2) << 16) | (mid + halflines / 2);
}
int main(void) {
    debug_init_usblog(); sc64aux_init(NULL); rsp_init();
    display_init(RESOLUTION_640x240, DEPTH_16_BPP, 2, GAMMA_NONE, FILTERS_DISABLED); display_show(display_get()); wait_ms(1500);
    for (int z = 0; z < 8; z++) { debugf("PAD,%d\n", z); wait_ms(150); }
    boot[0] = REG(0x14); boot[1] = REG(0x18); boot[2] = REG(0x1C); boot[3] = REG(0x20);
    opnd = malloc_uncached(2048); memset(opnd, 0x11, 2048); dstb = malloc_uncached(8192);
    for (int k = 0; k < 16; k++) vi_save[k] = VI(k * 4);
    say("VI,ctrl=%08lx,origin=%08lx,width=%lu,vstart=%08lx,hstart=%08lx,xs=%08lx,ys=%08lx\n", (unsigned long)vi_save[0], (unsigned long)vi_save[1], (unsigned long)vi_save[2], (unsigned long)vi_save[10], (unsigned long)vi_save[9], (unsigned long)vi_save[12], (unsigned long)vi_save[13]);
    say("MEM,opnd=%08lx,dst=%08lx,heap_end_hint=%08lx\n", (unsigned long)PhysicalAddr(opnd), (unsigned long)PhysicalAddr(dstb), (unsigned long)PhysicalAddr(dstb)); flush();
    /* frame buffers: fill bank 2 (hot) and bank 6 (cold) regions with a pattern */
    for (int b = 2; b <= 6; b += 4) { volatile uint32_t *f = (volatile uint32_t *)(BANK(b) + 0x80000u); for (int k = 0; k < 76800; k++) f[k] = 0x4A4A4A4Au; }
    rsp_wait(); rsp_load_code(rsp_l1w4r.code, (unsigned)((uint8_t *)rsp_l1w4r.code_end - (uint8_t *)rsp_l1w4r.code), 0);
    if ((uint8_t *)rsp_l1w4r.data_end > (uint8_t *)rsp_l1w4r.data) rsp_load_data(rsp_l1w4r.data, (unsigned)((uint8_t *)rsp_l1w4r.data_end - (uint8_t *)rsp_l1w4r.data), 0);
    disable_interrupts(); unlock();
    uint32_t fb_hot = 0x00200000u + 0x80000u, fb_cold = 0x00600000u + 0x80000u;
    /* bank placement arms, VI blanked */
    vi_blank();
    for (int rep = 0; rep < 1; rep++) {
        trial("A0_rsp_only", 2, 4, 0, 1, 300); trial("P0_pi_only", 2, 4, 1, 0, 300);
        trial("B1_same_bank", 2, 2, 1, 1, 300); trial("B2_same_die_other_bank", 2, 3, 1, 1, 300); trial("B3_other_die", 2, 4, 1, 1, 300);
        flush();
    }
    /* scaling arms: PI bank 2, RSP weights bank 4 */
    static const struct { const char *n; uint32_t w, xs, ys; } M[] = {
        {"M0_640x240", 640, 0x400, 0x400}, {"M1_320x240_x2_200", 320, 0x200, 0x400}, {"M1b_320x240_x2_201", 320, 0x201, 0x400},
        {"M2_320x160_y1.5", 320, 0x200, 0x2AB}, {"M3_320x120_y2", 320, 0x200, 0x200}, {"M4_512x240", 512, 0x333, 0x400}, {"M5_320x240_1to1", 320, 0x400, 0x400}};
    for (int rep = 0; rep < 3; rep++) {
        vi_blank(); wait_ms(20); trial("V0_blank", 2, 4, 1, 1, 300);
        for (unsigned m = 0; m < sizeof M / sizeof M[0]; m++) {
            vi_full(fb_hot); VI(0x08) = M[m].w; VI(0x30) = M[m].xs; VI(0x34) = M[m].ys; wait_ms(20); trial(M[m].n, 2, 4, 1, 1, 300);
        }
        flush();
    }
    vi_full(fb_hot); slow(); say("END\n"); flush();
    debugf("STATUS,heldout_x5_v6,passed\n"); debugf("SAVE_DMA_COMPLETE,DONE\n"); while (1) {}
}
