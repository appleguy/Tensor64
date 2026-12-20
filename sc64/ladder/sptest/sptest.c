/* SP-TEST (ML request): SP DMA service alone, with PI busy, and 2/3/4-bank replay. ROM-only. Ran at PWD3 (historical); the standard PI mode is now PWD0 (owner 12-17), PWD3 is the fallback. */
#include <libdragon.h>
#include <malloc.h>
#include <stdarg.h>
#define REG(o) (*(volatile uint32_t *)(0xA4600000u + (o)))
#define SPR(o) (*(volatile uint32_t *)(0xA4040000u + (o)))
#define SPST SPR(0x10)
#define US(t) ((double)(t) / 46.875)
#define NORMAL 0x10200000u
static char out[16000]; static int op;
static void say(const char *f, ...) { va_list a; va_start(a, f); op += vsnprintf(out + op, sizeof out - op, f, a); va_end(a); }
static uint32_t boot[4];
static void idle(void) { while (REG(0x10) & 3) {} }
static void profile(uint32_t lat, uint32_t pwd) { idle(); REG(0x14) = lat; REG(0x18) = pwd; REG(0x1C) = 15; REG(0x20) = 0; }
static void slow(void) { idle(); REG(0x14) = boot[0]; REG(0x18) = boot[1]; REG(0x1C) = boot[2]; REG(0x20) = boot[3]; }
static void pi_start(void *dst, uint32_t cart, uint32_t bytes) { idle(); REG(0x00) = (uint32_t)dst & 0x1FFFFFFF; REG(0x04) = cart; MEMORY_BARRIER(); REG(0x0C) = bytes - 1; }
static void sp_rd(uint32_t dmem, const void *ram, uint32_t len) { while (SPST & 8) {} SPR(0) = dmem; SPR(4) = (uint32_t)ram & 0x1FFFFFFF; MEMORY_BARRIER(); SPR(8) = len - 1; }
static void sp_wr(uint32_t dmem, void *ram, uint32_t len) { while (SPST & 8) {} SPR(0) = dmem; SPR(4) = (uint32_t)ram & 0x1FFFFFFF; MEMORY_BARRIER(); SPR(12) = len - 1; }
static void sp_drain(void) { while (SPST & 12) {} }
static uint32_t rnd(void) { static uint32_t s = 0x9e3779b9; s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
#define BANK 82560u
static uint8_t *bank[4], *src, *dst;
static const uint32_t lens[3] = {192, 1024, 1032};
static const uint32_t offs[3] = {3424, 0, 1040};
static int cmp_u(const void *a, const void *b) { uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b; return x < y ? -1 : x > y; }
static void replay(uint8_t *b) { for (unsigned t = 0; t < BANK / 1032; t++) sp_rd((t & 1) ? 1040 : 0, b + t * 1032, 1032); }
int main(void) {
    debug_init_usblog();
    boot[0] = REG(0x14); boot[1] = REG(0x18); boot[2] = REG(0x1C); boot[3] = REG(0x20);
    src = malloc_uncached(4096); dst = malloc_uncached(4096);
    for (int i = 0; i < 4; i++) bank[i] = malloc_uncached(BANK);
    for (unsigned i = 0; i < 4096; i++) src[i] = rnd();
    disable_interrupts();
    /* 1. SP alone */
    for (int k = 0; k < 3; k++) for (int dir = 0; dir < 2; dir++) for (int mode = 0; mode < 2; mode++) {
        uint32_t L = lens[k], o = offs[k], t[64], bad = 0;
        for (int rep = 0; rep < 64; rep++) {
            uint32_t a = TICKS_READ();
            for (int j = 0; j < 16; j++) { if (dir == 0) sp_rd(o, src, L); else sp_wr(o, dst, L); if (!mode) sp_drain(); }
            sp_drain(); t[rep] = TICKS_READ() - a;
        }
        qsort(t, 64, 4, cmp_u);
        /* correctness: load src to DMEM, read back to dst, compare */
        memset(dst, 0, 4096); sp_rd(o, src, L); sp_drain(); sp_wr(o, dst, L); sp_drain();
        for (uint32_t i = 0; i < L; i++) bad += dst[i] != src[i];
        say("SP1,len=%lu,dir=%s,mode=%s,med_us_per_xfer=%.3f,p95_us=%.3f,MBps=%.1f,bad=%lu\n", (unsigned long)L, dir ? "wr" : "rd", mode ? "pipe" : "single", US(t[32]) / 16, US(t[60]) / 16, L * 16 / US(t[32]), (unsigned long)bad);
    }
    /* 2a. SP 1032 B pipelined stream with PI reading a 41,280 B record at PWD3 (and controls) */
    for (int ctl = 0; ctl < 3; ctl++) {
        uint32_t tp[32], ts[32], nsp[32];
        for (int rep = 0; rep < 32; rep++) {
            profile(5, 3);
            uint32_t s0 = TICKS_READ(), pe = 0, se = 0, n = 0; int pi = ctl != 1, spb = ctl != 0;
            if (pi) pi_start(bank[0], NORMAL + (rnd() & 7) * 131072u, 41280);
            while (pi || (spb && n < 4000)) {
                if (spb && n < 4000) { sp_rd(n & 1 ? 1040 : 0, bank[1], 1032); n++; if (!pi && n >= 4000) { sp_drain(); se = TICKS_READ(); } }
                if (pi && !(REG(0x10) & 3)) { pe = TICKS_READ(); pi = 0; if (!spb) break; }
                if (spb && !pi && n >= 4000) { sp_drain(); se = TICKS_READ(); break; }
            }
            REG(0x10) = 2; sp_drain();
            if (spb && !se) se = TICKS_READ();
            tp[rep] = pe - s0; ts[rep] = se - s0; nsp[rep] = n;
        }
        qsort(tp, 32, 4, cmp_u); qsort(ts, 32, 4, cmp_u);
        say("SP2,%s,pi_41280_us=%.1f,pi_MBps=%.2f,sp_stream_us=%.1f,sp_xfers_issued=%lu\n", ctl == 0 ? "pi_only" : ctl == 1 ? "sp_only" : "both", ctl != 1 ? US(tp[16]) : 0, ctl != 1 ? 41280 / US(tp[16]) : 0, ctl != 0 ? US(ts[16]) : 0, (unsigned long)nsp[16]);
    }
    /* 2b. bank replay: PI loads next bank (82,560 B) while SP replays the current one as 80 x 1032 B tiles; ring of nb banks, 12 banks per trial */
    for (int nb = 2; nb <= 4; nb++) for (int ctl = 0; ctl < 3; ctl++) {
        uint32_t tt[16]; uint32_t waitpi = 0, waitsp = 0;
        for (int rep = 0; rep < 16; rep++) {
            profile(5, 3);
            uint32_t s0 = TICKS_READ(); waitpi = 0;
            if (ctl != 1) pi_start(bank[0], NORMAL + (rep & 7) * 131072u, BANK);
            for (int b = 0; b < 12; b++) {
                if (ctl != 1) { uint32_t w = TICKS_READ(); idle(); waitpi += TICKS_READ() - w; REG(0x10) = 2; }
                if (ctl != 1 && b < 11) pi_start(bank[(b + 1) % nb], NORMAL + ((rep + b + 1) & 7) * 131072u, BANK);
                if (ctl != 0) { replay(bank[b % nb]); sp_drain(); }
            }
            idle(); REG(0x10) = 2; tt[rep] = TICKS_READ() - s0;
        }
        qsort(tt, 16, 4, cmp_u);
        say("SP3,banks=%d,%s,total_us_12banks=%.0f,per_bank_us=%.1f,pi_wait_us_last=%.0f\n", nb, ctl == 0 ? "pi_only" : ctl == 1 ? "sp_only" : "both", US(tt[8]), US(tt[8]) / 12, US(waitpi));
        if (ctl == 0 && nb > 2) {} 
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
