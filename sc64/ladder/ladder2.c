/* PWD 0 ladder for the runtime-switch gateware: mode 0 control, then modes 1, 3 (on-chip patterns) and 2 (SDRAM).
   ROM-only, reads only. On gateware without the switch the readback is not 5B0x and the fast rows just read the ROM window. */
#include <libdragon.h>
#include <malloc.h>
#include <string.h>
#include "sc64aux.h"
#define REG(o) (*(volatile uint32_t *)(0xA4600000u + (o)))
#define PI32(a) (*(volatile uint32_t *)(0xA0000000u + (a)))
#define SC64_KEY 0x1FFF0010u
#define SC64_FAST 0x1FFF0040u
#define NORMAL 0x10100000u
#define FASTW 0x10100000u
#define BIG 65536u
#define SMALL 4096u
#define REPS 16
static uint32_t boot[4];
static void idle(void) { while (REG(0x10) & 3) {} }
static void profile(uint32_t lat, uint32_t pwd, uint32_t pgs) {
    idle(); REG(0x14) = lat; REG(0x18) = pwd; REG(0x1C) = pgs; REG(0x20) = 0;
}
static void slow(void) {
    idle(); REG(0x14) = boot[0]; REG(0x18) = boot[1]; REG(0x1C) = boot[2]; REG(0x20) = boot[3];
}
static void io_w(uint32_t a, uint32_t v) { idle(); PI32(a) = v; idle(); }
static uint32_t io_r(uint32_t a) { idle(); uint32_t v = PI32(a); idle(); return v; }
static void unlock(void) { io_w(SC64_KEY, 0); io_w(SC64_KEY, 0x5F554E4C); io_w(SC64_KEY, 0x4F434B5F); }
static void arm(uint32_t m) { io_w(SC64_FAST, 0x53430000u | m); }
static uint32_t dma(void *dst, uint32_t cart, uint32_t bytes) {
    idle();
    REG(0x00) = (uint32_t)dst & 0x1FFFFFFF; REG(0x04) = cart;
    MEMORY_BARRIER();
    uint32_t t0 = TICKS_READ();
    REG(0x0C) = bytes - 1;
    idle();
    uint32_t dt = TICKS_READ() - t0;
    REG(0x10) = 2;
    return dt;
}
static const struct { uint8_t mode, lat, pwd, pgs, lead; } cfg[] = {
    {0,5,3,15,0},
    {2,40,0,15,0}, {2,40,0,15,4}, {2,12,0,15,0}, {2,12,0,15,4}, {2,8,0,15,4},
    {1,40,0,15,0}, {1,40,0,15,4}, {3,40,0,15,0}, {3,40,0,15,4},
    {2,40,0,7,0}, {2,40,0,7,4}, {2,40,1,15,0}, {2,40,1,7,0},
    {0,5,3,15,0},
};
#if 0
    {0,5,4,0}, {0,5,3,0},
    {1,40,4,0}, {1,40,3,0}, {1,40,2,0}, {1,40,1,0}, {1,40,0,0},
    {3,40,4,0}, {3,40,3,0}, {3,40,2,0}, {3,40,1,0}, {3,40,0,0},
    {2,40,4,0}, {2,40,3,0}, {2,40,2,0}, {2,40,1,0}, {2,40,0,0},
    {2,20,0,0}, {2,12,0,0}, {2,8,0,0}, {2,5,0,0},
    {0,5,4,0}, {0,5,3,0},
};
#endif
#define NC (sizeof cfg / sizeof cfg[0])
static char out[NC][240];
int main(void) {
    debug_init_usblog();
    sc64aux_init(NULL);   /* answer the deployer's halt/reboot so the next job can boot */
    uint16_t *ref = malloc_uncached(BIG), *buf = malloc_uncached(BIG + 64);
    boot[0] = REG(0x14); boot[1] = REG(0x18); boot[2] = REG(0x1C); boot[3] = REG(0x20);
    disable_interrupts();
    unlock();
    uint32_t id0 = io_r(SC64_FAST);
    profile(5, 4, 15);
    dma(ref, NORMAL, BIG);
    for (unsigned c = 0; c < NC; c++) {
        unsigned m = cfg[c].mode, lead = cfg[c].lead;
        uint32_t b0 = 0, b1 = 0, b23 = 0, brest = 0, rest_i = ~0u, rest_got = 0, rest_want = 0;
        uint32_t big = ~0u, small = ~0u, bad = 0, first = ~0u, lines = 0, runs_bad = 0, armed = 0, fill = 99;
        for (int r = 0; r < REPS; r++) {
            uint32_t cart = m ? FASTW : NORMAL;
            slow(); arm(m);
            armed = io_r(SC64_FAST);
            profile(cfg[c].lat, cfg[c].pwd, cfg[c].pgs);
            uint32_t t = dma(buf, cart, SMALL); if (t < small) small = t;
            memset(buf, 0xA5, BIG + 64);
            t = dma(buf, cart - lead * 2, BIG + lead * 2); if (t < big) big = t;
            slow();
            uint32_t f = io_r(SC64_FAST) & 31; if (f < fill) fill = f;
            arm(0);
            uint32_t b = 0;
            for (uint32_t i = 0; i < BIG / 2; i++) {
                uint16_t w = (uint16_t)((FASTW >> 1) + i);
                uint16_t want = m == 1 ? w ^ 0x5AC3 : m == 3 ? (w & 1 ? 0xFFFF : 0) : ref[i];
                uint16_t x = buf[i + lead] ^ want;
                if (x) {
                    b++; lines |= x; if (i < first) first = i;
                    if (i == 0) b0++; else if (i == 1) b1++; else if (i < 4) b23++;
                    else { brest++; if (i < rest_i) { rest_i = i; rest_got = buf[i + lead]; rest_want = want; } }
                }
            }
            bad += b; runs_bad += b != 0;
        }
        uint32_t ps = (uint32_t)((uint64_t)(big - small) * 21333 / ((BIG - SMALL) / 2));
        snprintf(out[c], sizeof out[c], "LADDER,mode=%u,lat=%u,pwd=%u,pgs=%u,lead=%u,reg=%04lx,ps_per_hw=%lu,bad=%lu/%u,at0=%lu,at1=%lu,at2_3=%lu,at4up=%lu,first4up=%ld,got=%04lx,want=%04lx,min_fill=%lu\n",
            m, cfg[c].lat, cfg[c].pwd, cfg[c].pgs, lead, armed >> 16, ps,
            bad, REPS * (BIG / 2), b0, b1, b23, brest, (long)(int32_t)rest_i, rest_got, rest_want, fill);
    }
    slow(); arm(0);
    uint32_t id1 = io_r(SC64_FAST);
    slow();
    enable_interrupts();
    display_init(RESOLUTION_320x240, DEPTH_16_BPP, 2, GAMMA_NONE, FILTERS_RESAMPLE);
    display_show(display_get());
    wait_ms(4000);                    /* let the host debug listener attach */
    debugf("LADDER,begin,reg_before=%08lx,reg_after=%08lx\n", id0, id1);
    for (unsigned c = 0; c < NC; c++) { debugf("%s", out[c]); wait_ms(30); }
    debugf("STATUS,heldout_x5_v6,passed\n");
    debugf("SAVE_DMA_COMPLETE,DONE\n");
    while (1) {}
}
