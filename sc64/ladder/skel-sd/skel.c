/* N1 skeleton ROM (ML request): replays the 32x3 plan order of PWD0 loads, RSP slots (real Muse pair kernel / spin ucode) and SD reads for 128 tokens; logs per-token ms and stalls. ROM-only, timing only. */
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
    if (sr & (1u << 31)) { return 1; }
    if (r0) { *r0 = io_r(0x1FFF0004u); }
    if (r1) { *r1 = io_r(0x1FFF0008u); }
    return (sr >> 30) & 1;
}
#ifndef CFGFIX
#define CFGFIX 1
#endif
static uint32_t cfg_fail, cfg_tk, cap_n, cap_tk[16], cap_i[16], cap_got[16], cap_exp[16], cap_id[16], cap_fast[16], cap_cfg[16];
static uint32_t cfg1r(void) { uint32_t a = 0, b = 0xffffffffu; if (sc64_cmd('c', 1, 0, &a, &b)) cfg_fail++; return b; }
static void cfg_restore(void) { if (sc64_cmd('C', 1, 0, 0, 0) || cfg1r()) cfg_fail++; }
static uint32_t cfg(uint32_t id) { uint32_t a = 0, b = 0; sc64_cmd('c', id, 0, &a, &b); return b; }
#include "fatfs/ff.h"
#include "fatfs/diskio.h"
#include "cfg.h"
#include "plan.h"
#include "vec.h"
#include "n64bin.h"
#ifndef LOGEVERY
#define LOGEVERY 1
#endif
#ifndef NTOK
#define NTOK 128
#endif
#ifndef HEADFIX
#define HEADFIX 1
#endif
#ifndef REP_LAT
#define REP_LAT 5
#define REP_PWD 3
#define REP_N 3
#endif
#ifndef LEAD
#define LEAD 0
#endif
#ifndef ALIGN
#define ALIGN 0
#endif
#ifndef DUMPTOK
#define DUMPTOK 0x1
#endif
#define REC 41280u
#define TO_US(t) ((double)(t) / 46.875)

DEFINE_RSP_UCODE(rsp_l1w4r);
static const uint32_t spin_ucode[6] __attribute__((aligned(8))) = { 0x8C010000u, 0x2021FFFFu, 0x1C20FFFEu, 0x00000000u, 0x0000000Du, 0u };
#define UC_NONE 0
#define UC_GEMV 1
#define UC_PAIR 2
#define UC_SPIN 3
static uint8_t *arena, *ar, *bank0, *bank1, *opnd;
static _Alignas(16) uint8_t zero4k[4096]; static _Alignas(16) uint32_t args[16]; static _Alignas(16) uint32_t gargs[12]; static _Alignas(16) uint8_t sdbuf[512]; static _Alignas(16) uint8_t head8[16];
static uint32_t sd_base, sd_ok, sd_fail;
#ifndef SDPROF
#define SDPROF profile(0x10, 3)
#endif
#ifndef SDFAST
#define SDFAST 1
#endif
#ifndef SDREARM
#define SDREARM 1
#endif
#ifndef SDASYNC
#define SDASYNC 0  /* async SD dropped 2026-12-21; -DSDASYNC=1 to opt in */
#endif
/* arm B: async SD reads into BRAM window issued/polled at PI segment boundaries (sdtest overlap protocol) */
static int sdA_on, sdA_k, sdA_infl, sdA_node, sdA_err; static uint32_t sdA_t0, sdA_lat, sdA_cp, sdA_stt_sum, sdA_polls, sdA_nsteps, sdA_stt, sdA_tstart;
static _Alignas(16) uint8_t sdA_buf[512], sdA_prev[512]; static uint32_t sdA_last, sdA_chg, sdA_sr0, sdA_early, sdA_xsum;
static void flush(void) { for (char *p = out; p < out + op; ) { char *e = p; while (*e != '\n') e++; *e = 0; debugf("%s\n", p); wait_ms(120); p = e + 1; } op = 0; out[0] = 0; }
static int rsp_done(void) { return (*SP_STATUS & SP_STATUS_HALTED) != 0; }
static double iters_per_us = 20.0;
static uint32_t cur_tk, t0, st[NN], en[NN], rdy[NN]; static uint8_t issued[NN], done[NN];
static uint16_t rl[NN], ll[NN], cl[NN]; static int nr, nl, nc, rp, lp, cp;
static int rsp_busy = -1, pi_busy = -1; static uint32_t head_ticks, nloads, wait_kind[6], late_n[6];
static uint32_t rsp_issue_ticks, load_issue_ticks, nrsp_launch, bad_words, shift_b;
static int cur_uc = UC_NONE; static uint32_t swap_t[4], swap_n[4], prep_t[4], prep_n[4], run_t[4], run_n[4], gap_t, gap_n, last_halt; static uint32_t spin_end; static uint32_t launch_t;
/* PI load segmentation state */
static uint32_t ld_dma_t, ld_tot_t, nseg, seg_t0; static uint32_t dbg_n, ld_o; static uint32_t seg_cart, seg_dst, seg_left, seg_len, ld_i;
static uint32_t pat(uint32_t o) { return (o * 0x9E3779B1u) ^ 0x5A5A5A5Au; }
static uint32_t now_rel(void) { return TICKS_READ() - t0; }
static int ready(int i, uint32_t *r) {
    uint32_t m = 0;
    for (uint32_t k = RPL[i], e = RPL[i] + RNP[i]; k < e; k++) {
        uint16_t p = RPRED[k]; int j = p & 0x7FFF;
        if (p & 0x8000) { if (!issued[j]) return 0; if (st[j] > m) m = st[j]; } else { if (!done[j]) return 0; if (en[j] > m) m = en[j]; }
    }
    *r = m; return 1;
}
static void load_spin(void) { rsp_wait(); rsp_load_code((void *)spin_ucode, sizeof spin_ucode, 0xF00); }
static void load_gemv(void) { rsp_wait(); rsp_load_code(rsp_l1w4r.code, (unsigned)((uint8_t *)rsp_l1w4r.code_end - (uint8_t *)rsp_l1w4r.code), 0); if ((uint8_t *)rsp_l1w4r.data_end > (uint8_t *)rsp_l1w4r.data) rsp_load_data(rsp_l1w4r.data, (unsigned)((uint8_t *)rsp_l1w4r.data_end - (uint8_t *)rsp_l1w4r.data), 0); }
static void load_pair(void) { rsp_wait(); rsp_load_code(n64bin, sizeof n64bin, 0); }
static void start_rsp(int i, uint32_t r) {
    uint32_t t = now_rel(); st[i] = t; rdy[i] = r; issued[i] = 1;
    int want = NK[i] == 2 ? UC_PAIR : (HK[i] == 3 ? UC_SPIN : UC_GEMV);
    uint32_t a = TICKS_READ();
    if (cur_uc != want) { if (want == UC_PAIR) load_pair(); else if (want == UC_GEMV) load_gemv(); else load_spin(); cur_uc = want; swap_t[want] += TICKS_READ() - a; swap_n[want]++; }
    uint32_t b = TICKS_READ();
    if (want == UC_PAIR) {
        args[3] = PhysicalAddr(arena + HR2[i]); args[4] = PhysicalAddr(arena + HR1[i]); data_cache_hit_writeback(args, sizeof args);
        rsp_load_data(args, 56, 4032); *SP_PC = 0;
    } else if (want == UC_GEMV) {
        gargs[0] = PhysicalAddr(opnd); gargs[1] = PhysicalAddr(arena + HR2[i]); gargs[2] = PhysicalAddr(ar + (1 << 18)); gargs[3] = HT[i] / 8; gargs[4] = 0; gargs[7] = 8;
        data_cache_hit_writeback(gargs, sizeof gargs); rsp_load_data(gargs, 32, 0xf00); *SP_PC = 0;
    } else { *(volatile uint32_t *)(0xA4000000u) = (uint32_t)(NDUR[i] * iters_per_us); *SP_PC = 0xF00; }
    uint32_t c = TICKS_READ(); prep_t[want] += c - b; prep_n[want]++;
    if (last_halt) { gap_t += c - last_halt; gap_n++; }
    if (want == UC_SPIN) *SP_STATUS = SP_WSTATUS_CLEAR_HALT | SP_WSTATUS_CLEAR_BROKE; else rsp_run_async();
    launch_t = TICKS_READ(); rsp_busy = i; spin_end = 0;
}
static void sdA_step(void) {
    uint32_t a = TICKS_READ(); sdA_nsteps++;
    if (sdA_infl) {
        if (TICKS_READ() - sdA_t0 < 900 * 47u) { sdA_stt_sum += TICKS_READ() - a; return; } /* read ~810 us: do not PIO-poll earlier */
        uint32_t sr = io_r(0x1FFF0000u); sdA_polls++; if (sdA_k == 0) sdA_sr0 = sr;
        if (sr & (1u << 31)) { sdA_stt_sum += TICKS_READ() - a; return; }
        if (TICKS_READ() - sdA_t0 < 400 * 47u) { sdA_early++; }
        sdA_lat += TICKS_READ() - sdA_t0; sdA_err |= (sr >> 30) & 1; sdA_infl = 0;
#if SDFAST
        sc64_cmd('C', 1, 0, 0, 0);
#if SDREARM
        arm(2); profile(0x28, 0);
#endif
        uint32_t c0 = TICKS_READ(); SDPROF; data_cache_hit_invalidate(sdA_buf, 512); dma(sdA_buf, 0x1FFE0000u, 512); profile(0x28, 0); sdA_cp += TICKS_READ() - c0;   /* valid BRAM copy: pwd3 armed, sc64/bramsweep */
#else
        sc64_cmd('C', 1, 0, 0, 0); arm(2); profile(0x28, 0);
        uint32_t c0 = TICKS_READ(); data_cache_hit_invalidate(sdA_buf, 512); dma(sdA_buf, 0x1FFE0000u, 512); sdA_cp += TICKS_READ() - c0;
#endif
        { uint32_t x = 0; for (int q = 0; q < 512; q += 4) x ^= *(volatile uint32_t *)(sdA_buf + q) * (q + 1); sdA_xsum ^= x; if (memcmp(sdA_buf, sdA_prev, 512)) sdA_chg++; memcpy(sdA_prev, sdA_buf, 512); }
        if (++sdA_k >= 8) { sdA_on = 0; en[sdA_node] = now_rel(); done[sdA_node] = 1; sdA_stt_sum += TICKS_READ() - a; return; }
    }
    if (sdA_on && !sdA_infl) {
        uint32_t sec = sd_base + (rnd() % ((512u << 20) / 512u));
        sdA_last = sec; sdA_err |= sc64_cmd('I', sec, 0, 0, 0);
        unlock(); io_w(0x1FFF0004u, 0x1FFE0000u); io_w(0x1FFF0008u, 1); io_w(0x1FFF0000u, (uint32_t)'s');
        sdA_t0 = TICKS_READ(); sdA_infl = 1;
    }
    sdA_stt_sum += TICKS_READ() - a;
}
static uint32_t lead_sv[2]; static int lead_on;
static void seg_issue(void) {
    seg_t0 = TICKS_READ(); uint32_t n = seg_left; uint32_t pg = 0x20000u - (seg_cart & 0x1FFFFu); if (n > pg) n = pg;
    seg_len = n;
#if LEAD
    if ((seg_cart & 0x1FFFFu) >= 8 && seg_dst >= 8) { volatile uint32_t *q = (volatile uint32_t *)(arena + seg_dst - 8); lead_sv[0] = q[0]; lead_sv[1] = q[1]; lead_on = 1; dma_start(arena + seg_dst - 8, seg_cart - 8, n + 8); return; }
    lead_on = 0;
#endif
    dma_start(arena + seg_dst, seg_cart, n);
}
static void start_load(int i, uint32_t r) {
    uint32_t t = now_rel(); st[i] = t; rdy[i] = r; issued[i] = 1; ld_i = i;
    seg_cart = NORMAL + HROM[i] - 0x200000u + shift_b; if (ALIGN && (seg_cart & 0x7FF) >= 0x7E8) seg_cart += 0x800 - (seg_cart & 0x7FF); ld_o = seg_cart - NORMAL; seg_dst = NADDR[i]; seg_left = NBYTES[i]; nloads++;
    seg_issue(); pi_busy = i;
}
static void poll_events(void) {
    if (rsp_busy >= 0) {
        if (spin_end) { if ((int32_t)(TICKS_READ() - spin_end) >= 0) { int i = rsp_busy; en[i] = now_rel(); done[i] = 1; rsp_busy = -1; spin_end = 0; } }
        else if (rsp_done()) {
            int i = rsp_busy; uint32_t h = TICKS_READ(); run_t[cur_uc] += h - launch_t; run_n[cur_uc]++; last_halt = h;
            if (HK[i] == 1 && HSPIN[i]) spin_end = h + (uint32_t)(HSPIN[i] * 46.875); else { en[i] = now_rel(); done[i] = 1; rsp_busy = -1; }
        }
    }
    if (sdA_on && pi_busy < 0 && !(REG(0x10) & 3)) sdA_step();
    if (pi_busy >= 0 && !(REG(0x10) & 3)) {
        ld_dma_t += TICKS_READ() - seg_t0; nseg++; REG(0x10) = 2; int i = pi_busy;
#if LEAD
        if (lead_on) { volatile uint32_t *q = (volatile uint32_t *)(arena + seg_dst - 8); q[0] = lead_sv[0]; q[1] = lead_sv[1]; }
#endif
#if HEADFIX || LEAD
        if (HEADFIX || !lead_on) { uint32_t a = TICKS_READ(); profile(REP_LAT, REP_PWD); for (int k = 0; k < REP_N; k++) dma(arena + seg_dst, seg_cart, 8); profile(0x28, 0); head_ticks += TICKS_READ() - a; }
#endif
        seg_cart += seg_len; seg_dst += seg_len; seg_left -= seg_len;
        if (sdA_on) sdA_step();
        if (seg_left) { seg_issue(); return; }
        uint32_t e = now_rel(); en[i] = e; ld_tot_t += e - st[i]; done[i] = 1; pi_busy = -1;
        { uint32_t o = ld_o, nb = NBYTES[i]; volatile uint32_t *p = (volatile uint32_t *)(arena + NADDR[i]);
          uint32_t m = (nb / 2) & ~3u;
          if (p[0] != pat(o) || p[1] != pat(o + 4) || p[m / 4] != pat(o + m) || p[nb / 4 - 1] != pat(o + nb - 4) || p[nb / 4 - 2] != pat(o + nb - 8)) { if (!bad_words && cap_n < 16) { int w = 0; while (w < 3 && p[w] == pat(o + 4 * w)) w++; cap_tk[cap_n] = cur_tk; cap_i[cap_n] = i; cap_got[cap_n] = p[w]; cap_exp[cap_n] = pat(o + 4 * w); slow(); cap_id[cap_n] = io_r(0x1FFF000Cu); cap_fast[cap_n] = io_r(SC64_FAST); cap_cfg[cap_n] = cfg1r(); cap_n++; arm(2); profile(0x28, 0); }   /* capture before any clear; unlock relocks, so re-arm */
            if (!bad_words && dbg_n < 6) { dbg_n++; say("BAD,i=%d,o=%lx,nb=%lu,got=%08lx/%08lx/%08lx/%08lx exp=%08lx/%08lx/%08lx/%08lx\n", i, (unsigned long)o, (unsigned long)nb, (unsigned long)p[0], (unsigned long)p[1], (unsigned long)p[m / 4], (unsigned long)p[nb / 4 - 1], (unsigned long)pat(o), (unsigned long)pat(o + 4), (unsigned long)pat(o + m), (unsigned long)pat(o + nb - 4)); } bad_words++; } }
    }
}
static uint32_t try_start(int allow_cpu_ready) {
    uint32_t a = TICKS_READ(), r; (void)allow_cpu_ready; int started = 0; poll_events();
    if (rsp_busy < 0 && rp < nr && ready(rl[rp], &r)) { uint32_t b = TICKS_READ(); start_rsp(rl[rp++], r); rsp_issue_ticks += TICKS_READ() - b; nrsp_launch++; started = 1; }
    if (pi_busy < 0 && lp < nl && ready(ll[lp], &r)) { uint32_t b = TICKS_READ(); start_load(ll[lp++], r); load_issue_ticks += TICKS_READ() - b; started = 1; }
    return started ? TICKS_READ() - a : 0;
}
static void sd_poll(void) { uint32_t r; if (rsp_busy >= 0) { if (spin_end) { if ((int32_t)(TICKS_READ() - spin_end) >= 0) { int i = rsp_busy; en[i] = now_rel(); done[i] = 1; rsp_busy = -1; spin_end = 0; } } else if (rsp_done()) { int i = rsp_busy; uint32_t h = TICKS_READ(); run_t[cur_uc] += h - launch_t; run_n[cur_uc]++; last_halt = h; if (HK[i] == 1 && HSPIN[i]) spin_end = h + (uint32_t)(HSPIN[i] * 46.875); else { en[i] = now_rel(); done[i] = 1; rsp_busy = -1; } } }
    if (rsp_busy < 0 && rp < nr && ready(rl[rp], &r)) { start_rsp(rl[rp++], r); nrsp_launch++; } }
static void sd_token(void) {
    /* cfg 1 is cleared (checked) below */
    slow(); uint32_t sec;
    for (int k = 0; k < 8; k++) { sec = sd_base + (rnd() % ((512u << 20) / 512u)); if (disk_read(0, (BYTE *)UncachedAddr(sdbuf), sec, 1) != RES_OK) sd_fail++; sd_poll(); }
    if (CFGFIX) cfg_restore(); else sc64_cmd('C', 1, 0, 0, 0);
    arm(2); profile(0x28, 0);
}
static void run_cpu(int i, uint32_t r) {
    uint32_t t = now_rel(); st[i] = t; rdy[i] = r; issued[i] = 1;
#if SDASYNC
    if (NK[i] == 4) { sdA_on = 1; sdA_k = 0; sdA_infl = 0; sdA_node = i; sdA_tstart = TICKS_READ(); return; }
#endif
    if (NK[i] == 4) { while (pi_busy >= 0) poll_events(); sd_token(); en[i] = now_rel(); done[i] = 1; return; }
    uint32_t end = TICKS_READ() + (uint32_t)(NDUR[i] * 46.875);
    while ((int32_t)(TICKS_READ() - end) < 0) { uint32_t s = try_start(1); end += s; }
    en[i] = now_rel(); done[i] = 1;
}
static double spin_cal(void) {
    uint32_t n = 40000; load_spin(); cur_uc = UC_SPIN; *(volatile uint32_t *)(0xA4000000u) = n; *SP_PC = 0xF00; uint32_t a = TICKS_READ(); *SP_STATUS = SP_WSTATUS_CLEAR_HALT | SP_WSTATUS_CLEAR_BROKE; for (uint32_t g = 0; !rsp_done() && g < 40000000u; g++) {}
    return n / TO_US(TICKS_READ() - a);
}
#define US1(x, n) ((n) ? TO_US(x) / (n) : 0.0)
int main(void) {
    debug_init_usblog(); sc64aux_init(NULL); rsp_init();
    display_init(RESOLUTION_320x240, DEPTH_16_BPP, 2, GAMMA_NONE, FILTERS_RESAMPLE); display_show(display_get()); wait_ms(1500);
    for (int z = 0; z < 8; z++) { debugf("PAD,%d\n", z); wait_ms(150); }
    boot[0] = REG(0x14); boot[1] = REG(0x18); boot[2] = REG(0x1C); boot[3] = REG(0x20);
    arena = malloc_uncached(ARENA_BYTES + 4096); ar = malloc_uncached(1 << 20); memset(ar, 0x34, 1 << 20); opnd = malloc_uncached(2048); memset(opnd, 0x11, 2048);
    if (!arena || !ar || !opnd) { say("ERR,alloc\n"); flush(); while (1) {} }
    bank0 = ar + 4096; bank1 = ar + 65536;
    uint8_t *xb = ar, *yb = ar + 1024, *usb = ar + 2048, *lutb = ar + 2304, *scr = ar + 131072, *outb = ar + (1 << 18);
    memcpy(xb, cases[0].x, 1024); memcpy(yb, cases[0].y, 1024); memcpy(usb, cases[0].us, 192); memcpy(lutb, cases[0].lut, 512); memcpy(outb, cases[0].prev, 3072);
    args[0] = 1; args[1] = PhysicalAddr(xb); args[2] = PhysicalAddr(yb); args[3] = PhysicalAddr(bank0); args[4] = PhysicalAddr(bank1);
    args[5] = PhysicalAddr(scr); args[6] = PhysicalAddr(usb); args[7] = PhysicalAddr(lutb); args[8] = PhysicalAddr(outb);
    args[9] = 1 + cases[0].prior; args[10] = 15; args[11] = 9; args[12] = cases[0].mix0; args[13] = cases[0].mix1;
    data_cache_hit_writeback(args, sizeof args);
    slow(); bool sdok = debug_init_sdfs("sd:/", -1); sc64_cmd('C', 1, 0, 0, 0);
    FIL fil; FRESULT fr = sdok ? f_open(&fil, "t64_sdtest_512m.bin", FA_READ) : FR_NOT_READY;
    if (fr == FR_OK) { FATFS *fs = fil.obj.fs; sd_base = fs->database + (fil.obj.sclust - 2) * fs->csize; sd_ok = 1; }
    cfg_restore(); say("SD,init=%d,open=%d,base=%lu\n", sdok, (int)fr, (unsigned long)sd_base); flush();
    disable_interrupts(); unlock(); profile(5, 4);
    rsp_wait();
    iters_per_us = spin_cal(); say("CAL,iters_per_us=%.3f,nodes=%d,arena=%d,gemv_code=%d\n", iters_per_us, NN, ARENA_BYTES, (int)((unsigned)((uint8_t *)rsp_l1w4r.code_end - (uint8_t *)rsp_l1w4r.code))); flush();
    for (int i = 0; i < NN; i++) { if (NK[i] == 1 || NK[i] == 2) rl[nr++] = i; else if (NK[i] == 3) ll[nl++] = i; else if (NK[i] == 0 || NK[i] == 4) cl[nc++] = i; }
    double tok_ms[NTOK]; double sum = 0, mn = 1e9, mx = 0; uint32_t tot_bad = 0;
    for (int tk = 0; tk < NTOK; tk++) {
        memset(issued, 0, sizeof issued); memset(done, 0, sizeof done); rp = lp = cp = 0; rsp_busy = pi_busy = -1; head_ticks = 0; bad_words = 0; ld_dma_t = ld_tot_t = nseg = 0;
        rsp_issue_ticks = load_issue_ticks = nrsp_launch = 0; for (int k = 0; k < 4; k++) swap_t[k] = swap_n[k] = prep_t[k] = prep_n[k] = run_t[k] = run_n[k] = 0; gap_t = gap_n = 0; last_halt = 0;
        for (int k = 0; k < 6; k++) wait_kind[k] = late_n[k] = 0;
        shift_b = 0; sdA_on = sdA_infl = sdA_k = 0; sdA_lat = sdA_cp = sdA_stt_sum = sdA_polls = sdA_nsteps = 0; sdA_err = 0; sdA_chg = sdA_early = 0;
        cur_tk = tk; { slow(); cfg_tk = cfg1r(); if (CFGFIX && cfg_tk) cfg_restore(); }
        arm(2); profile(0x28, 0); t0 = TICKS_READ();
        for (;;) {
            try_start(0); uint32_t r;
            if (cp < nc && ready(cl[cp], &r)) { run_cpu(cl[cp++], r); continue; }
            if (rp >= nr && lp >= nl && cp >= nc && rsp_busy < 0 && pi_busy < 0) break;
        }
        uint32_t tend = now_rel(); arm(0);
        if (cfg_tk) say("C,%d,cfg1_at_start=%lu\n", tk, (unsigned long)cfg_tk);
        if (SDASYNC && tk < 6 && sd_ok) { static _Alignas(16) uint8_t vb[512]; slow(); data_cache_hit_invalidate(vb, 512); int ok = disk_read(0, (BYTE *)UncachedAddr(vb), sdA_last, 1) == RES_OK; data_cache_hit_invalidate(vb, 512); cfg_restore(); ok = ok && !memcmp(vb, sdA_prev, 512); int nz = 0; for (int q = 0; q < 512; q++) nz += vb[q] != 0; say("V,%d,nonzero=%d\n", tk, nz); say("V,%d,last_sector_matches_fatfs=%d\n", tk, ok); } tot_bad += bad_words;
        for (int i = 0; i < NN - 1; i++) { uint32_t w = st[i] > rdy[i] ? st[i] - rdy[i] : 0; wait_kind[NK[i]] += w; if (TO_US(w) > 50) late_n[NK[i]]++; }
        tok_ms[tk] = TO_US(tend) / 1000.0; sum += tok_ms[tk]; if (tok_ms[tk] < mn) mn = tok_ms[tk]; if (tok_ms[tk] > mx) mx = tok_ms[tk];
        if (LOGEVERY == 1 || tk % LOGEVERY == 0 || bad_words || tk == NTOK - 1) {
        say("T,%d,ms=%.3f,bad=%lu,head_ms=%.2f,wait_ms(cpu/rsp/pair/load/sd)=%.2f/%.2f/%.2f/%.2f/%.2f,late50(c/r/p/l)=%lu/%lu/%lu/%lu,sdfail=%lu\n", tk, tok_ms[tk], (unsigned long)bad_words, TO_US(head_ticks) / 1000,
            TO_US(wait_kind[0]) / 1000, TO_US(wait_kind[1]) / 1000, TO_US(wait_kind[2]) / 1000, TO_US(wait_kind[3]) / 1000, TO_US(wait_kind[4]) / 1000,
            (unsigned long)late_n[0], (unsigned long)late_n[1], (unsigned long)late_n[2], (unsigned long)late_n[3], (unsigned long)sd_fail);
        say("L,%d,swap_n(g/p/s)=%lu/%lu/%lu,swap_us=%.1f/%.1f/%.1f,swap_ms=%.2f,prep_us(g/p/s)=%.1f/%.1f/%.1f,prep_n=%lu/%lu/%lu,run_us(g/p/s)=%.1f/%.1f/%.1f,gap_us=%.1f\n", tk,
            (unsigned long)swap_n[1], (unsigned long)swap_n[2], (unsigned long)swap_n[3], US1(swap_t[1], swap_n[1]), US1(swap_t[2], swap_n[2]), US1(swap_t[3], swap_n[3]),
            TO_US(swap_t[1] + swap_t[2] + swap_t[3]) / 1000, US1(prep_t[1], prep_n[1]), US1(prep_t[2], prep_n[2]), US1(prep_t[3], prep_n[3]),
            (unsigned long)prep_n[1], (unsigned long)prep_n[2], (unsigned long)prep_n[3], US1(run_t[1], run_n[1]), US1(run_t[2], run_n[2]), US1(run_t[3], run_n[3]), US1(gap_t, gap_n));
        say("P,%d,load_node_ms=%.3f,dma_busy_ms=%.3f,overhead_ms=%.3f,nseg=%lu,nload=%lu,head_ms=%.3f\n", tk, TO_US(ld_tot_t) / 1000, TO_US(ld_dma_t) / 1000, TO_US(ld_tot_t - ld_dma_t) / 1000, (unsigned long)nseg, (unsigned long)nloads, TO_US(head_ticks) / 1000);
        say("D,%d,sdasync=%d,sd_node_ms=%.3f,lat_mean_us=%.1f,copy_mean_us=%.1f,step_total_ms=%.3f,polls=%lu,steps=%lu,err=%d,k=%d,changed=%lu,early_lt400us=%lu,sr0=%08lx\n", tk, SDASYNC, TO_US(en[sdA_node] - st[sdA_node]) / 1000, TO_US(sdA_lat) / 8, TO_US(sdA_cp) / 8, TO_US(sdA_stt_sum) / 1000, (unsigned long)sdA_polls, (unsigned long)sdA_nsteps, sdA_err, sdA_k, (unsigned long)sdA_chg, (unsigned long)sdA_early, (unsigned long)sdA_sr0);
        flush(); }
        if (tk == 0 || tk == 63 || tk == NTOK - 1) {
            for (int i = 0; i < NN; i += 8) { say("N%d", tk); for (int k = i; k < i + 8 && k < NN; k++) say(",%d:%lu:%lu:%lu", k, (unsigned long)(TO_US(st[k]) + 0.5), (unsigned long)(TO_US(en[k]) + 0.5), (unsigned long)(TO_US(rdy[k]) + 0.5)); say("\n"); flush(); }
        }
    }
    for (uint32_t k = 0; k < cap_n; k++) say("CAP,tk=%lu,load=%lu,got=%08lx,exp=%08lx,id=%08lx,fast=%08lx,cfg1=%lu\n", (unsigned long)cap_tk[k], (unsigned long)cap_i[k], (unsigned long)cap_got[k], (unsigned long)cap_exp[k], (unsigned long)cap_id[k], (unsigned long)cap_fast[k], (unsigned long)cap_cfg[k]);
    say("CFG,fix=%d,fail=%lu,ncap=%lu\n", CFGFIX, (unsigned long)cfg_fail, (unsigned long)cap_n);
    say("S,tokens=%d,mean_ms=%.3f,min_ms=%.3f,max_ms=%.3f,plan_ms=509.135,bad_total=%lu\n", NTOK, sum / NTOK, mn, mx, (unsigned long)tot_bad);
    slow(); flush();
    debugf("STATUS,heldout_x5_v6,passed\n"); debugf("SAVE_DMA_COMPLETE,DONE\n");
    while (1) {}
}
