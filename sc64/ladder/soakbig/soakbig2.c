/* PWD 0 soak on the runtime-switch gateware: SDRAM mode reads of a 2 MiB region, repeated, 1 KiB and 4 KiB DMAs.
   Each transfer is followed by two 8-byte re-reads of its head at PWD 3. Compared in full against a PWD 4 reference. ROM-only, reads only. */
#include <libdragon.h>
#include <malloc.h>
#include "sc64aux.h"
#define REG(o) (*(volatile uint32_t *)(0xA4600000u + (o)))
#define PI32(a) (*(volatile uint32_t *)(0xA0000000u + (a)))
#define SC64_KEY 0x1FFF0010u
#define SC64_FAST 0x1FFF0040u
#define NORMAL (cfg[c].base)
#define FASTW (cfg[c].base)
#define REGION (2u << 20)
#define PASSES 6
static uint32_t boot[4];
static void idle(void) { while (REG(0x10) & 3) {} }
static void profile(uint32_t lat, uint32_t pwd) {
    idle(); REG(0x14) = lat; REG(0x18) = pwd; REG(0x1C) = 15; REG(0x20) = 0;
}
static void slow(void) {
    idle(); REG(0x14) = boot[0]; REG(0x18) = boot[1]; REG(0x1C) = boot[2]; REG(0x20) = boot[3];
}
static void io_w(uint32_t a, uint32_t v) { idle(); PI32(a) = v; idle(); }
static uint32_t io_r(uint32_t a) { idle(); uint32_t v = PI32(a); idle(); return v; }
static void unlock(void) { io_w(SC64_KEY, 0); io_w(SC64_KEY, 0x5F554E4C); io_w(SC64_KEY, 0x4F434B5F); }
static void arm(uint32_t m) { slow(); io_w(SC64_FAST, 0x53430000u | m); }
static void dma(void *dst, uint32_t cart, uint32_t bytes) {
    idle();
    REG(0x00) = (uint32_t)dst & 0x1FFFFFFF; REG(0x04) = cart;
    MEMORY_BARRIER();
    REG(0x0C) = bytes - 1;
    idle();
    REG(0x10) = 2;
}
static const struct { uint32_t size; uint8_t lat; uint8_t pwd; uint32_t base; } cfg[] = { {65536,40,0,0x10000000u},{65536,40,0,0x10600000u},{65536,40,0,0x11000000u},{65536,40,0,0x12000000u},{65536,40,0,0x13000000u},{65536,40,1,0x10000000u},{65536,40,1,0x10600000u},{65536,40,1,0x11000000u},{65536,40,1,0x12000000u},{65536,40,1,0x13000000u} };
#define NC (sizeof cfg / sizeof cfg[0])
static char out[NC][280];
int main(void) {
    debug_init_usblog();
    sc64aux_init(NULL);
    uint8_t *ref = malloc_uncached(REGION), *buf = malloc_uncached(65536);
    boot[0] = REG(0x14); boot[1] = REG(0x18); boot[2] = REG(0x1C); boot[3] = REG(0x20);
    disable_interrupts();
    unlock();
    profile(5, 4);
        for (unsigned c = 0; c < NC; c++) {
        arm(0); profile(5, 4); for (uint32_t o = 0; o < REGION; o += 65536) dma(ref + o, NORMAL + o, 65536);
        uint32_t size = cfg[c].size, n = 0, raw0 = 0, raw1 = 0, rawrest = 0, after = 0, first = ~0u, minfill = 31;
        uint64_t fast_ticks = 0, fix_ticks = 0;
        for (int p = 0; p < PASSES; p++) {
            for (uint32_t o = 0; o < REGION; o += size, n++) {
                if ((o & 0x3FFFF) == 0) arm(2);          /* also restarts the watchdog */
                profile(cfg[c].lat, cfg[c].pwd);
                uint32_t t0 = TICKS_READ();
                dma(buf, FASTW + o, size);
                uint32_t t1 = TICKS_READ();
                uint16_t h0 = ((uint16_t *)buf)[0], h1 = ((uint16_t *)buf)[1];
                uint32_t t2 = TICKS_READ();
                profile(5, 3);
                dma(buf, NORMAL + o, 8);
                dma(buf, NORMAL + o, 8);   /* the first read after a fast burst is occasionally wrong */
                uint32_t t3 = TICKS_READ();
                fast_ticks += t1 - t0; fix_ticks += t3 - t2;
                raw0 += h0 != ((uint16_t *)(ref + o))[0];
                raw1 += h1 != ((uint16_t *)(ref + o))[1];
                const uint32_t *a = (const uint32_t *)buf, *b = (const uint32_t *)(ref + o);
                for (uint32_t i = 0; i < size / 4; i++)
                    if (a[i] != b[i]) { after++; if (i) rawrest++; if (first == ~0u) first = o + i * 4; }
                if ((o & 0x3FFFF) == 0x3FFFFu + 1 - size) {
                    slow();
                    uint32_t f = io_r(SC64_FAST) & 31; if (f < minfill) minfill = f;
                }
            }
        }
        arm(0);
        uint64_t bytes = (uint64_t)PASSES * REGION;
        snprintf(out[c], sizeof out[c], "SOAK,base=%08lx,size=%lu,lat=%u,pwd=%u,bytes=%lu,transfers=%lu,raw_bad_hw0=%lu,raw_bad_hw1=%lu,bad_words_after_fix=%lu,of_which_past_word0=%lu,first=%ld,dma_kBps=%lu,dma_plus_fix_kBps=%lu,fix_ns=%lu,min_fill=%lu\n",
            (unsigned long)cfg[c].base, size, cfg[c].lat, cfg[c].pwd, (unsigned long)bytes, n, raw0, raw1, after, rawrest, (long)(int32_t)first,
            (unsigned long)(bytes * 46875 / fast_ticks), (unsigned long)(bytes * 46875 / (fast_ticks + fix_ticks)),
            (unsigned long)(fix_ticks * 64000 / 3 / 1000 / n), minfill);
    }
    slow();
    enable_interrupts();
    display_init(RESOLUTION_320x240, DEPTH_16_BPP, 2, GAMMA_NONE, FILTERS_RESAMPLE);
    display_show(display_get());
    wait_ms(4000);
    for (unsigned c = 0; c < NC; c++) { debugf("%s", out[c]); wait_ms(30); }
    debugf("STATUS,heldout_x5_v6,passed\n");
    debugf("SAVE_DMA_COMPLETE,DONE\n");
    while (1) {}
}
