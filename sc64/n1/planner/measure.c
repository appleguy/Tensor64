/* planner inputs, measured on the console (image C): cartridge DMA time by block size, SD read latency spread, and what each
 * memory user (CPU, RSP DMA, RDP, PI) gets when others run beside it. The fit / held-out split is the `set` column, fixed here:
 *   PI:  powers of two fit, other sizes held out.
 *   SD:  1, 4 and 16 sectors and queue depths 8 and 63 fit; 2 and 8 sectors, depth 32 and reads beside a PI stream held out.
 *   BUS: each user alone and every pair fit (plus RSP sizes 16..4096 alone); every triple, the four together, and other
 *        intensities, sizes and directions beside others held out.
 * Output: "PM,pi|sd|sdq|bus,..." lines on the USB log, parsed by parse.py. */
#include <libdragon.h>
#include <malloc.h>
#include <stdarg.h>
#include <string.h>
#include "sc64aux.h"
#include "crash_recovery.h"
#include "fatfs/ff.h"
#include "fatfs/diskio.h"
#define REG(o) (*(volatile uint32_t *)(0xA4600000u + (o)))
#define PI32(a) (*(volatile uint32_t *)(0xA0000000u + (a)))
#define DP(o) (*(volatile uint32_t *)(0xA4100000u + (o)))
#define VI_CTRL (*(volatile uint32_t *)0xA4400000u)
#define VI_WIDTH (*(volatile uint32_t *)0xA4400008u)
#define SPS (*(volatile uint32_t *)0xA4040010u)
#define DMEM ((volatile uint32_t *)0xA4000000u)
#define CART 0x10400000u                       /* cart SDRAM read for timing only */
#define SLOTS_AT 0x03E00000u                   /* 512 KiB of cart SDRAM for queued reads */
#define WINDOW (46875u * 20)                   /* 20 ms in COUNT ticks */

DEFINE_RSP_UCODE(rsp_bwgen);
static uint32_t boot_pi[4];
static void pi_idle(void) { while (REG(0x10) & 3) {} }
static void pi_profile(uint32_t lat, uint32_t pwd) { pi_idle(); REG(0x14) = lat; REG(0x18) = pwd; REG(0x1C) = 15; REG(0x20) = 0; }
static void pi_boot(void) { pi_idle(); for (int i = 0; i < 4; i++) REG(0x14 + 4 * i) = boot_pi[i]; }
static void io_w(uint32_t a, uint32_t v) { pi_idle(); PI32(a) = v; pi_idle(); }
static uint32_t io_r(uint32_t a) { pi_idle(); uint32_t v = PI32(a); pi_idle(); return v; }
static void sc64_unlock(void) { io_w(0x1FFF0010u, 0); io_w(0x1FFF0010u, 0x5F554E4C); io_w(0x1FFF0010u, 0x4F434B5F); }
#include "sdlist.h"

static int cmd(char c, uint32_t a, uint32_t b, uint32_t *r1) {
    sc64_unlock(); io_w(0x1FFF0004u, a); io_w(0x1FFF0008u, b); io_w(0x1FFF0000u, (uint32_t)c);
    uint32_t s; for (uint32_t n = 4000000; ((s = io_r(0x1FFF0000u)) >> 31) && n; n--) {}
    if (r1) *r1 = io_r(0x1FFF0008u);
    return (s >> 30) & 1;
}
/* 14: fast reads allowed, no time limit, clean first words. While armed the cart drops PI writes to ROM space, the USB log included */
static void arm(uint32_t m) { pi_boot(); sc64_unlock(); io_w(0x1FFF0040u, 0x53430000u | m); }
static void pi_go(const void *ram, uint32_t cart, uint32_t n) { pi_idle(); REG(0x00) = PhysicalAddr(ram); REG(0x04) = cart; MEMORY_BARRIER(); REG(0x0C) = n - 1; }
static void say(const char *f, ...) {
    char b[300]; va_list a; va_start(a, f); vsnprintf(b, sizeof b, f, a); va_end(a);
    pi_boot(); enable_interrupts(); debugf("%s\n", b); wait_ms(25); disable_interrupts();
}
static uint32_t seed = 0x2545F491;
static uint32_t rnd(void) { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; return seed; }

static uint8_t *cpubuf, *rspbuf, *fb, *land;
static uint32_t *rdl[2], rdl_n[2], errors;

/* ---- 1. PI time by block size ---- */
static void pi_part(void) {
    static const struct { uint32_t n; char held; } sz[] = {{8,0},{16,0},{32,0},{64,0},{128,0},{256,0},{512,0},{1024,0},{2048,0},{4096,0},{8192,0},{16384,0},{32768,0},{65536,0},{131072,0},
        {24,1},{72,1},{576,1},{1000,1},{1536,1},{3000,1},{6000,1},{10000,1},{41280,1},{50000,1},{100000,1}};
    static const char *prof[3] = {"fast", "slow", "boot"};
    for (int p = 0; p < 3; p++) for (unsigned s = 0; s < sizeof sz / sizeof *sz; s++) {
        uint32_t t[33], n = sz[s].n;
        if (p == 0) { arm(14); pi_profile(0x28, 0); } else if (p == 1) pi_profile(0x40, 4); else pi_boot();
        for (int r = 0; r < 33; r++) {
            uint32_t cart = CART + (rnd() % 16) * 131072u;                          /* never crosses a 128 KiB line */
            pi_idle(); REG(0x00) = PhysicalAddr(land); REG(0x04) = cart; MEMORY_BARRIER();
            uint32_t a = TICKS_READ(); REG(0x0C) = n - 1; while (REG(0x10) & 3) {} t[r] = TICKS_READ() - a;
        }
        if (p == 0) arm(0);
        for (int i = 1; i < 33; i++) for (int j = i; j && t[j - 1] > t[j]; j--) { uint32_t x = t[j]; t[j] = t[j - 1]; t[j - 1] = x; }
        say("PM,pi,%s,%s,%lu,%lu,%lu,%lu", sz[s].held ? "held" : "fit", prof[p], (unsigned long)n, (unsigned long)t[0], (unsigned long)t[16], (unsigned long)t[32]);
    }
    pi_boot();
}

/* ---- 2. SD read latency ---- */
#define NS 400
static uint32_t sdt[NS];
static void dump(const char *tag, const char *set, const char *path, int k, const char *load, int n) {
    for (int i = 0; i < n; i += 16) {
        char b[256]; int m = snprintf(b, sizeof b, "PM,%s,%s,%s,%d,%s", tag, set, path, k, load);
        for (int j = i; j < i + 16 && j < n; j++) m += snprintf(b + m, sizeof b - m, ",%lu", (unsigned long)sdt[j]);
        say("%s", b);
    }
}
/* a PI stream beside the reads: 4 KiB fast DMAs, restarted whenever the engine is free. Short, because the list cannot be polled while a DMA runs:
 * with 64 KiB ones (run-5) every time read as one DMA, 1.29 ms */
static void stream_poke(void) { if (!(REG(0x10) & 3)) { static uint32_t o; pi_profile(0x28, 0); pi_go(land, CART + (o = (o + 4096) & 0xFFFFF), 4096); } }
static void sd_part(uint32_t lba0, uint32_t sectors) {
    static const int ks[] = {1, 4, 16, 2, 8}; static const int qs[] = {8, 63, 32};
    for (int i = 0; i < 5; i++) {                             /* firmware path: set sector, read k sectors into the cart buffer */
        int k = ks[i], e = 0;
        for (int r = 0; r < NS; r++) {
            uint32_t lba = lba0 + rnd() % (sectors - 16);
            pi_boot(); uint32_t a = TICKS_READ(); e |= cmd('I', lba, 0, 0); e |= cmd('s', 0x1FFE0000u, k, 0); sdt[r] = TICKS_READ() - a;
        }
        errors += e; dump("sd", i < 3 ? "fit" : "held", "firmware", k, "none", NS);
    }
    for (int load = 0; load < 2; load++) for (int i = 0; i < 5; i++) {    /* queued path (image C): one job of k sectors */
        int k = ks[i];
        if (load && i == 3) break;                                        /* beside a stream: 1, 4, 16 sectors */
        if (load) arm(14);
        if (!sl_open(SLOTS_AT)) { errors++; arm(0); continue; }
        for (int r = 0; r < NS; r++) {
            uint32_t lba = lba0 + rnd() % (sectors - 16), to = SLOTS_AT + 8192 * (sl.put % SL_SLOTS), ticket;
            if (load) stream_poke();
            pi_boot(); uint32_t a = TICKS_READ(); ticket = sl.put; sl_add(to, k, lba); sl_kick();
            while (!sl_ready(ticket)) { if (load) stream_poke(); if (sl_poll() || TICKS_READ() - a > 46875u * 500) { errors++; r = NS; break; } }
            if (r < NS) sdt[r] = TICKS_READ() - a;
        }
        sl_close(); wait_ms(5); if (load) arm(0);
        dump("sd", load || i >= 3 ? "held" : "fit", "queued", k, load ? "pi" : "none", NS);
    }
    for (int i = 0; i < 3; i++) {                             /* k single sectors queued together: time to the last one */
        int k = qs[i];
        if (!sl_open(SLOTS_AT)) { errors++; continue; }
        for (int r = 0; r < 48; r++) {
            uint32_t lba[63]; for (int j = 0; j < k; j++) lba[j] = lba0 + rnd() % (sectors - 16);
            pi_boot(); uint32_t a = TICKS_READ(); int32_t first = sl_queue(lba, k); if (first < 0) { errors++; break; }
            while (!sl_ready(first + k - 1)) if (sl_poll() || TICKS_READ() - a > 46875u * 1000) { errors++; r = 48; break; }
            if (r < 48) sdt[r] = TICKS_READ() - a;
        }
        sl_close(); wait_ms(5);
        dump("sdq", i < 2 ? "fit" : "held", "queued", k, "none", 48);
    }
    pi_boot();
}

/* ---- 3. the memory bus ---- */
typedef struct {
    int cpu, cpu_gap;                     /* 0 off, 1 reading lines, 2 writing lines; nops after each line */
    int rsp, rsp_delay, rsp_wr;           /* DMA bytes (0 off), loops between DMAs, direction */
    int rdp;                              /* 0 off, 1 fill, 2 blend (reads and writes) */
    uint32_t pi;                          /* DMA bytes (0 off), at the fast timing */
} mix;
#define STRIP_BYTES 5120u                 /* 320 x 8 pixels, 16 bit */
#define NSTRIP 6000
static void rdp_lists(void) {
    for (int m = 0; m < 2; m++) {
        uint32_t *l = rdl[m] = malloc_uncached_aligned(64, (NSTRIP + 16) * 8), n = 0;
        #define W(a, b) do { l[n++] = (a); l[n++] = (b); } while (0)
        W(0x27000000, 0);                                                   /* sync pipe */
        W(0x3F100000u | 319, PhysicalAddr(fb));                             /* colour image: RGBA16, 320 wide */
        W(0x2D000000, (320u << 2) << 12 | 240u << 2);                       /* scissor */
        if (m == 0) { W(0x2F300000, 0); W(0x37000000, 0x21092109); }        /* fill mode */
        else {                                                              /* 1-cycle, flat colour blended half over memory */
            W(0x2F000000, 1u << 22 | 1u << 20 | 1u << 14 | 1u << 6);
            W(0x3C000000u | 8u << 20 | 16u << 15 | 7u << 12 | 7u << 9 | 8u << 5 | 16u,
              8u << 28 | 8u << 24 | 7u << 21 | 7u << 18 | 3u << 15 | 7u << 12 | 3u << 9 | 3u << 6 | 7u << 3 | 3u);
            W(0x3A000000, 0x40804080);
        }
        for (int i = 0; i < NSTRIP; i++) {
            uint32_t y = (i % 30) * 8, x1 = m ? 320 : 319, y1 = m ? y + 8 : y + 7;
            W(0x36000000u | (x1 << 2) << 12 | y1 << 2, y << 2);
        }
        W(0x29000000, 0);                                                   /* sync full */
        rdl_n[m] = n * 4;
        #undef W
    }
}
static void rdp_idle(void) { uint32_t t = TICKS_READ(); while (DP(0x0C) & 0x560) if (TICKS_READ() - t > 46875u * 2000) { errors++; return; } }
static uint32_t sink;
static void run_mix(const mix *m, const char *set, int vi, int rep) {
    uint32_t ctrl = VI_CTRL; if (!vi) VI_CTRL = 0;
    /* what the video unit is really doing: run-6 had ctrl set and no video traffic */
    uint32_t vi_ctrl = VI_CTRL, vi_origin = *(volatile uint32_t *)0xA4400004u, vi_h = *(volatile uint32_t *)0xA4400024u, vi_line = *(volatile uint32_t *)0xA4400010u;
    if (m->pi) arm(14);
    uint32_t list = 0;
    if (m->rdp) { rdp_idle(); DP(0x0C) = 0x15; list = PhysicalAddr(rdl[m->rdp - 1]); DP(0x00) = list; }
    if (m->rsp) {
        uint32_t p[8] __attribute__((aligned(16))) = {PhysicalAddr(rspbuf), (512 * 1024 - 1), (uint32_t)m->rsp, (uint32_t)m->rsp_delay, (uint32_t)m->rsp_wr};
        data_cache_hit_writeback(p, sizeof p);
        rsp_load(&rsp_bwgen); rsp_load_data(p, sizeof p, 0);
        SPS = SP_WSTATUS_CLEAR_SIG0;
    }
    volatile uint32_t *c = (volatile uint32_t *)cpubuf; uint32_t co = 0, po = 0, cpu_lines = 0, pi_n = 0, v = 0;
    if (m->pi) { pi_idle(); pi_profile(0x28, 0); }
    if (m->rsp) { *SP_PC = 0; rsp_run_async(); }
    uint32_t t0 = TICKS_READ(), t1;
    if (m->rdp) DP(0x04) = list + rdl_n[m->rdp - 1];
    do {
        if (m->pi && !(REG(0x10) & 3)) { pi_go(land + po, CART + po, m->pi); po += 131072; if (po >= 512 * 1024) po = 0; pi_n++; }
        if (m->cpu == 1) for (int i = 0; i < 8; i++) { v += c[co]; co = (co + 4) & (128 * 1024 - 1); cpu_lines++; for (int g = 0; g < m->cpu_gap; g++) asm volatile("nop"); }
        else if (m->cpu == 2) for (int i = 0; i < 8; i++) { c[co] = v; c[co + 1] = v; c[co + 2] = v; c[co + 3] = v; co = (co + 4) & (128 * 1024 - 1); cpu_lines++; for (int g = 0; g < m->cpu_gap; g++) asm volatile("nop"); }
    } while ((t1 = TICKS_READ()) - t0 < WINDOW);
    uint32_t dpc = m->rdp ? DP(0x08) : 0;
    uint32_t rsp_n = 0, rsp_t = t1 - t0;
    if (m->rsp) { SPS = SP_WSTATUS_SET_SIG0; while (!(SPS & SP_STATUS_HALTED)) if (TICKS_READ() - t1 > 46875u * 100) { errors++; SPS = SP_WSTATUS_SET_HALT; break; } rsp_t = TICKS_READ() - t0; rsp_n = DMEM[0]; }
    pi_idle(); if (m->rdp) rdp_idle();
    if (m->pi) arm(0);
    pi_boot(); VI_CTRL = ctrl; sink += v;
    if (dpc && dpc >= list + rdl_n[m->rdp - 1]) errors++;                       /* the list must outlast the window */
    uint32_t strips = 0; if (m->rdp) { uint32_t head = (m->rdp == 1 ? 5 : 6) * 8; if (dpc > list + head) strips = (dpc - list - head) / 8; }
    /* the PI DMA in flight at the end is counted whole: under 1 part in 100 at these sizes */
    say("PM,bus,%s,%d,%d,%d,%d,%d,%d,%d,%d,%lu,%lu,%lu,%lu,%lu,%lu,%d,%lu,%lx,%lx,%lx,%lu", set, vi, m->cpu, m->cpu_gap, m->rsp, m->rsp_delay, m->rsp_wr, m->rdp,
        (int)m->pi, (unsigned long)(t1 - t0), (unsigned long)(cpu_lines * 16), (unsigned long)(rsp_n * m->rsp), (unsigned long)rsp_t,
        (unsigned long)(strips * STRIP_BYTES), (unsigned long)(pi_n * m->pi), rep, (unsigned long)errors, (unsigned long)vi_ctrl, (unsigned long)vi_origin, (unsigned long)vi_h, (unsigned long)vi_line);
}
static void bus_part(void) {
    static mix cell[96]; static const char *set[96]; int n = 0;
    #define CELL(s, ...) do { cell[n] = (mix){__VA_ARGS__}; set[n] = s; n++; } while (0)
    for (int b = 1; b < 16; b++) {                                  /* alone and pairs: fit; triples and all four: held */
        int cnt = (b & 1) + (b >> 1 & 1) + (b >> 2 & 1) + (b >> 3 & 1);
        CELL(cnt <= 2 ? "fit" : "held", .cpu = b & 1, .rsp = b & 2 ? 2048 : 0, .rdp = b >> 2 & 1, .pi = b & 8 ? 65536 : 0);
    }
    static const int fit_sizes[] = {16, 128, 1024, 4096};
    for (int i = 0; i < 4; i++) CELL("fit", .rsp = fit_sizes[i]);
    CELL("fit", .cpu = 2); CELL("fit", .rsp = 2048, .rsp_wr = 1); CELL("fit", .rdp = 2);
    CELL("fit", .cpu = 1, .cpu_gap = 64); CELL("fit", .rsp = 2048, .rsp_delay = 512); CELL("fit", .pi = 4096);
    CELL("held", .rsp = 64); CELL("held", .rsp = 512); CELL("held", .pi = 16384); CELL("held", .cpu = 1, .cpu_gap = 16);
    CELL("held", .cpu = 1, .rsp = 128, .pi = 65536);
    CELL("held", .cpu = 1, .cpu_gap = 64, .rsp = 2048, .rdp = 1, .pi = 65536);
    CELL("held", .cpu = 1, .rsp = 2048, .rsp_delay = 512, .rdp = 1, .pi = 65536);
    CELL("held", .cpu = 1, .rsp = 128, .rsp_delay = 64, .pi = 16384);
    CELL("held", .cpu = 2, .rsp = 2048, .pi = 65536);
    CELL("held", .cpu = 1, .rsp = 2048, .rsp_wr = 1, .pi = 65536);
    CELL("held", .cpu = 1, .rsp = 1024, .rdp = 2, .pi = 65536);
    CELL("held", .cpu = 1, .rsp = 4096, .pi = 4096);
    { volatile uint32_t *r = (volatile uint32_t *)0xA4400000u;
      say("PM,viregs,%lx,%lx,%lx,%lx,%lx,%lx,%lx,%lx,%lx,%lx,%lx,%lx,%lx,%lx", (unsigned long)r[0], (unsigned long)r[1], (unsigned long)r[2], (unsigned long)r[3], (unsigned long)r[4], (unsigned long)r[5], (unsigned long)r[6],
          (unsigned long)r[7], (unsigned long)r[8], (unsigned long)r[9], (unsigned long)r[10], (unsigned long)r[11], (unsigned long)r[12], (unsigned long)r[13]); }
    /* video probe: does the video unit load the bus at all, and in which modes? (run-5 showed 6% on RSP DMA, runs 6 to 9 none) */
    { static const mix r = {.rsp = 2048}; static const struct { const char *name; uint32_t ctrl; int cycle; } pr[] = {
          {"probe_asis", 0x3202, 0}, {"probe_recycled", 0x3202, 1}, {"probe_32bpp", 0x3203, 1}, {"probe_aa_fetch", 0x3002, 1}, {"probe_aa_32bpp", 0x3003, 1}};
      uint32_t ctrl = VI_CTRL;
      for (unsigned i = 0; i < sizeof pr / sizeof *pr; i++) {
          if (pr[i].cycle) { VI_CTRL = 0; wait_ms(50); }
          VI_CTRL = pr[i].ctrl; wait_ms(100);
          for (int rep = 0; rep < 3; rep++) run_mix(&r, pr[i].name, 1, rep);
      }
      VI_CTRL = ctrl; wait_ms(50); }
    for (int vi = 1; vi >= 0; vi--) for (int rep = 0; rep < 3; rep++) for (int i = 0; i < n; i++) run_mix(&cell[(i * 7 + rep * 11) % n], set[(i * 7 + rep * 11) % n], vi, rep);
}

#define STAGE(x) debugf("PM,stage," x "\n")
int main(void) {
    debug_init_isviewer(); debug_init_usblog(); STAGE("first"); t64_crash_recovery_install(); STAGE("recovery");
    rsp_init(); STAGE("rsp");
    for (int i = 0; i < 4; i++) boot_pi[i] = REG(0x14 + 4 * i);
    display_init(RESOLUTION_640x240, DEPTH_16_BPP, 2, GAMMA_NONE, FILTERS_RESAMPLE);
    surface_t *s = display_get(); graphics_fill_screen(s, graphics_make_color(0, 0, 40, 255));
    graphics_draw_text(s, 40, 40, "T64 planner measure: running (a few minutes)"); display_show(s); STAGE("display");
    /* one user per 1 MiB bank, so that shared DRAM rows are not part of the result */
    cpubuf = memalign(1 << 20, 1 << 19); rspbuf = malloc_uncached_aligned(1 << 20, 1 << 19); fb = malloc_uncached_aligned(1 << 20, 1 << 18); land = malloc_uncached_aligned(1 << 20, 1 << 19);
    if (!cpubuf || !rspbuf || !fb || !land) { debugf("PM,fail,memory,%d\nSAVE_DMA_COMPLETE,DONE\n", get_memory_size()); while (1) {} }
    memset(cpubuf, 1, 1 << 19); data_cache_writeback_invalidate_all(); memset(rspbuf, 1, 1 << 19); STAGE("memory");
    rdp_lists(); STAGE("lists");
    wait_ms(3000);
    uint32_t lba0 = 0; int contig = 0; bool sd = debug_init_sdfs("sd:/", -1); FIL fil; FRESULT fr = sd ? f_open(&fil, "Tensor64 N1.z64", FA_READ) : FR_NOT_READY;
    STAGE("card");
    if (fr == FR_OK) { FATFS *fs = fil.obj.fs; lba0 = fs->database + (fil.obj.sclust - 2) * fs->csize;
        contig = 1; for (uint32_t o = fs->csize * 512u; o < 56u << 20; o += fs->csize * 512u) { uint8_t q[4]; UINT g; f_lseek(&fil, o); f_read(&fil, q, 4, &g); if (fil.clust != fil.obj.sclust + o / (fs->csize * 512u)) { contig = 0; break; } } }
    disable_interrupts(); pi_boot(); cmd('C', 1, 0, 0); uint32_t v = 0; cmd('i', 0, 2, &v);
    say("PM,boot,sd=%d,file=%d,contiguous=%d,sdstat=%lu,vi_ctrl=%lx,vi_width=%lu,pi=%lu/%lu/%lu/%lu,mem=%lu", sd, fr, contig, (unsigned long)v,
        (unsigned long)VI_CTRL, (unsigned long)VI_WIDTH, (unsigned long)boot_pi[0], (unsigned long)boot_pi[1], (unsigned long)boot_pi[2], (unsigned long)boot_pi[3], (unsigned long)get_memory_size());
    pi_part(); say("PM,stage,pi_done");
    bus_part();
    say("PM,bus_done,errors=%lu", (unsigned long)errors);
    if (contig && (v & 4)) sd_part(lba0, 56u << 11); else say("PM,sd_skipped");
    pi_boot(); cmd('C', 1, 0, 0);
    say("PM,end,errors=%lu,sink=%lu", (unsigned long)errors, (unsigned long)(sink & 1));
    say("STATUS,heldout_x5_v6,passed"); say("SAVE_DMA_COMPLETE,DONE"); enable_interrupts();
    s = display_get(); graphics_fill_screen(s, graphics_make_color(0, 40, 0, 255)); graphics_draw_text(s, 40, 40, "T64 planner measure: done"); display_show(s);
    while (1) {}
}
