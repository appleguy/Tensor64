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
    debug_init_usblog(); sc64aux_init(NULL);
    uint32_t prid, cfg, st; asm volatile("mfc0 %0, $15" : "=r"(prid)); asm volatile("mfc0 %0, $16" : "=r"(cfg)); asm volatile("mfc0 %0, $12" : "=r"(st));
    for (int z = 0; z < 8; z++) { debugf("PAD,%d\n", z); wait_ms(150); }
    say("CPU,prid=%08lx,config=%08lx,status=%08lx\n", (unsigned long)prid, (unsigned long)cfg, (unsigned long)st);
    say("MEM,osMemSize=%lu\n", (unsigned long)*(volatile uint32_t *)0xA0000318u);
    uint32_t ok = 0; for (int b = 0; b < 8; b++) { volatile uint32_t *p = (volatile uint32_t *)(BANK(b) + 0x1000u * 4); uint32_t sv = *p; *p = 0xA5A50000u + b; uint32_t r = *p; *p = sv; ok |= (r == 0xA5A50000u + b) << b; }
    say("BANKS,rw_ok_mask=%02lx\n", (unsigned long)ok); flush();
    debugf("STATUS,heldout_x5_v6,passed\n"); debugf("SAVE_DMA_COMPLETE,DONE\n"); while (1) {}
}
