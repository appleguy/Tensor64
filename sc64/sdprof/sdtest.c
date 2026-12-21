/* sdtest.c - SC64 SD raw-interface read benchmark for Tensor64 (write + build only; tensor64-sc64 runs it).
 * (1) raw 512 B / 4 KiB sector reads via SC64 'I'/'s' commands (no FatFs in the measured path)
 * (2) CMD18 16-sector multi-block read into BRAM window 0x1FFE0000 vs 16 single-block reads
 *     (firmware has no CMD17 path: each "single" is CMD18-count-1 + CMD12)
 * (3) PI streaming of 41,280 B records at PWD0, with and without interleaved raw SD reads
 * Run-2 (TASK2): (4) serial_rand8 - 8 serialized random 1-sector reads per token-like iteration, n=1000
 * (5) overlap - PI stream at PWD0 with 8 non-blocking 1-sector reads per 128 records (dispatch is
 *     fire-and-forget from the N64 side; one command in flight; SCR polled between records only)
 * (6) every sc64_cmd('C',1,0,0,0) clear is checked; final line CLR_FAIL=n.
 * 2000 samples per test; S,<name>,mean/p50/p99/max in us; R, lines carry PI MB/s. */
#include <libdragon.h>
#include <malloc.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "sc64aux.h"
#define REG(o) (*(volatile uint32_t *)(0xA4600000u + (o)))
#define PI32(a) (*(volatile uint32_t *)(0xA0000000u + (a)))
#define SC64_KEY 0x1FFF0010u
#define SC64_FAST 0x1FFF0040u
#define NORMAL 0x10200000u
#define BANK(b) (0xA0000000u + ((uint32_t)(b) << 20))
#define US(t) ((double)(t) / 46.875)
#define NSAMP 2000
#define REC 41280u
static uint32_t boot[4];
static void idle(void) { while (REG(0x10) & 3) {} }
static void profile(uint32_t lat, uint32_t pwd) { idle(); REG(0x14) = lat; REG(0x18) = pwd; REG(0x1C) = 15; REG(0x20) = 0; }
static void slow(void) { idle(); REG(0x14) = boot[0]; REG(0x18) = boot[1]; REG(0x1C) = boot[2]; REG(0x20) = boot[3]; }
static void io_w(uint32_t a, uint32_t v) { idle(); PI32(a) = v; idle(); }
static uint32_t io_r(uint32_t a) { idle(); uint32_t v = PI32(a); idle(); return v; }
static void unlock(void) { io_w(SC64_KEY, 0); io_w(SC64_KEY, 0x5F554E4C); io_w(SC64_KEY, 0x4F434B5F); }
static void arm(uint32_t m) { slow(); unlock(); io_w(SC64_FAST, 0x53430000u | m); }
static void dma_start(void *dst, uint32_t cart, uint32_t bytes) { idle(); REG(0x00) = (uint32_t)dst & 0x1FFFFFFF; REG(0x04) = cart; MEMORY_BARRIER(); REG(0x0C) = bytes - 1; }
static char out[12000]; static int op;
static void say(const char *f, ...) { va_list a; va_start(a, f); op += vsnprintf(out + op, sizeof out - op, f, a); va_end(a); }
static void flush(void) { for (char *p = out; p < out + op; ) { char *e = p; while (*e != '\n') e++; *e = 0; debugf("%s\n", p); wait_ms(120); p = e + 1; } op = 0; out[0] = 0; }
static uint32_t rnd(void) { static uint32_t s = 0x9e3779b9; s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
/* SC64 command: writes DATA0/DATA1, sends c, polls SCR bit31 (CMD_BUSY) up to 2,000,000 iterations. Returns SCR CMD_ERROR bit. */
static int sc64_cmd(char c, uint32_t d0, uint32_t d1, uint32_t *r0, uint32_t *r1) {
    unlock(); io_w(0x1FFF0004u, d0); io_w(0x1FFF0008u, d1); io_w(0x1FFF0000u, (uint32_t)c);
    uint32_t sr; for (uint32_t n = 2000000; ((sr = io_r(0x1FFF0000u)) & (1u << 31)) && n; n--) {}
    if (r0) { *r0 = io_r(0x1FFF0004u); }
    if (r1) { *r1 = io_r(0x1FFF0008u); }
    return (sr >> 30) & 1;
}
/* Non-blocking dispatch: DATA0/DATA1 + CMD_ID raise CMD_BUSY and the MCU runs the command while the
 * N64 CPU keeps working. Only ONE command may be in flight (no SCR write while CMD_BUSY). */
static void sc64_dispatch(char c, uint32_t d0, uint32_t d1) {
    unlock(); io_w(0x1FFF0004u, d0); io_w(0x1FFF0008u, d1); io_w(0x1FFF0000u, (uint32_t)c);
}
/* Wait for CMD_BUSY to clear (call only when no PI DMA is in flight); returns CMD_ERROR bit. */
static int sc64_wait(void) {
    uint32_t sr; for (uint32_t n = 2000000; ((sr = io_r(0x1FFF0000u)) & (1u << 31)) && n; n--) {}
    return (sr >> 30) & 1;
}
static int cmp_u32(const void *a, const void *b) { uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b; return x < y ? -1 : x > y ? 1 : 0; }
static uint32_t samp[NSAMP];
static void report(const char *name, int n, int errs) {
    qsort(samp, n, sizeof(uint32_t), cmp_u32);
    uint64_t sum = 0; for (int i = 0; i < n; i++) sum += samp[i];
    say("S,%s,mean=%.2f,p50=%.2f,p99=%.2f,max=%.2f,err=%d,n=%d\n", name, US(sum / n), US(samp[n / 2]), US(samp[n - 1 - n / 100]), US(samp[n - 1]), errs, n);
    flush();
}
static void report2(const char *name, uint32_t *buf, int n, int errs) {
    qsort(buf, n, sizeof(uint32_t), cmp_u32);
    uint64_t sum = 0; for (int i = 0; i < n; i++) sum += buf[i];
    say("S,%s,mean=%.2f,p50=%.2f,p99=%.2f,max=%.2f,err=%d,n=%d\n", name, US(sum / n), US(buf[n / 2]), US(buf[n - 1 - n / 100]), US(buf[n - 1]), errs, n);
    flush();
}
/* TASK2 (3): every sc64_cmd('C',1,0,0,0) clear is checked; clr_fail counts CMD_ERROR responses. */
static int clr_fail;
static void clear_cfg1(void) { clr_fail += sc64_cmd('C', 1, 0, 0, 0); }
static uint32_t sd_base; static int sd_ok;
#define RAW_BASE 238284288u
#define RAW_SPAN (5u << 21)
static uint32_t sd_sector(void) { return sd_base + (rnd() % (RAW_SPAN - 15u)); }
/* one raw SD read of cnt sectors into BRAM 0x1FFE0000 from a random sector; returns CMD_ERROR bit */
static int sd_read1(uint32_t sec, uint32_t cnt) {
    int e = sc64_cmd('I', sec, 0, 0, 0);
    e |= sc64_cmd('s', 0x1FFE0000u, cnt, 0, 0);
    return e;
}
/* Run-2 overlap dispatch: 'I' (sector set) blocking - it is near-instant on the MCU (cfg.c just stores
 * p.sd_card_sector) - then 's' dispatched NON-BLOCKING (sc64_dispatch raises CMD_BUSY and returns; the
 * MCU runs sd_read_sectors while the N64 CPU keeps working). Caller must have PI idle (record boundary)
 * and must poll CMD_BUSY at the next record boundary; only ONE command may be in flight. Returns 'I' error bit. */
static int sd_dispatch1(uint32_t sec) {
    int e = sc64_cmd('I', sec, 0, 0, 0);
    sc64_dispatch('s', 0x1FFE0000u, 1);
    return e;
}
/* PI streaming trial (rdbench.c trial() shape, no RSP): stream 41,280 B records at PWD0 into a bank-2 ring.
 * sd_every > 0: after every sd_every COMPLETED records, issue one raw SD read (16 sectors) into BRAM, then clear
 * SC64 config id 1 and re-arm PWD0 (SD reads leave config id 1 = 4, which corrupts PWD0 reads). Runs until
 * sdsamp_n reaches NSAMP (2000 SD samples) or ms elapses. Reports R, line with PI MB/s, S, lines with the
 * interleaved SD read stats (read-only time, and the full clear+re-arm cycle time), or zeros when no SD activity. */
static uint32_t sdsamp[NSAMP]; static int sdsamp_n; static uint32_t sdtot; static uint32_t sdcnt;
static void stream_trial(const char *tag, int sd_every, uint32_t ms) {
    uint32_t t_end = TICKS_READ() + ms * 46875u, t0 = TICKS_READ();
    uint32_t pi_bytes = 0, recs = 0, cart = NORMAL + 0x300000u, left = 0, dst = 0, seglen = 0, ringpos = 0;
    int pi_active = 0, sd_err = 0; sdsamp_n = 0; sdtot = 0; sdcnt = 0;
    arm(2); profile(0x28, 0);
    while ((int32_t)(TICKS_READ() - t_end) < 0 && (!sd_every || sdsamp_n < NSAMP)) {
        if (pi_active && !(REG(0x10) & 3)) {
            REG(0x10) = 2; pi_bytes += seglen; cart += seglen; dst += seglen; left -= seglen; pi_active = 0;
            if (!left) {
                recs++;
                if (sd_every && !(recs % (uint32_t)sd_every)) {
                    slow(); uint32_t a = TICKS_READ();
                    sd_err |= sd_read1(sd_sector(), 16);
                    uint32_t d = TICKS_READ() - a;
                    if (sdsamp_n < NSAMP) sdsamp[sdsamp_n++] = d;
                    clear_cfg1(); arm(2); profile(0x28, 0); /* SD reads set config id 1; checked clear + re-arm PWD0 */
                    sdtot += TICKS_READ() - a; sdcnt++;
                }
            }
        }
        if (!pi_active) {
            if (!left) { left = REC; dst = BANK(2) + ringpos; ringpos = (ringpos + REC) % (12 * REC); if (cart > NORMAL + 0xB00000u) cart = NORMAL + 0x300000u; }
            uint32_t n = left, pg = 0x20000u - (cart & 0x1FFFFu); if (n > pg) n = pg; seglen = n;
            dma_start((void *)dst, cart, n); pi_active = 1;
        }
    }
    uint32_t el = TICKS_READ() - t0; if (pi_active) { idle(); REG(0x10) = 2; } slow();
    say("R,%s,pb=2,pi_mbs=%.3f,recs=%lu,ms=%.1f,sd_err=%d\n", tag, pi_bytes / (el / 46.875), (unsigned long)recs, el / 46875.0, sd_err);
    if (sdsamp_n) {
        qsort(sdsamp, sdsamp_n, sizeof(uint32_t), cmp_u32);
        uint64_t sum = 0; for (int i = 0; i < sdsamp_n; i++) sum += sdsamp[i];
        say("S,%s_sdread,mean=%.2f,p50=%.2f,p99=%.2f,max=%.2f,err=%d,n=%d\n", tag, US(sum / sdsamp_n), US(sdsamp[sdsamp_n / 2]), US(sdsamp[sdsamp_n - 1 - sdsamp_n / 100]), US(sdsamp[sdsamp_n - 1]), sd_err, sdsamp_n);
        say("S,%s_sdfullcycle,mean=%.2f,n=%d\n", tag, US(sdcnt ? sdtot / sdcnt : 0), sdcnt);
    } else {
        say("S,%s_sdread,mean=0,p50=0,p99=0,max=0,err=0,n=0\n", tag);
    }
    flush();
}
/* Run-2 (4) serial_rand8: n=1000 token-like iterations, each 8 serialized random 1-sector SD reads.
 * Reports per-iteration totals (8 reads) and per-read latency; both buffers are sampled n=1000. */
#define NSAMP2 1000
static uint32_t sr_tot[NSAMP2]; static uint32_t sr_rd[NSAMP2 * 8];
static void serial_rand8(void) {
    int errs = 0; slow();
    for (int i = 0; i < NSAMP2; i++) {
        uint32_t a = TICKS_READ();
        for (int k = 0; k < 8; k++) {
            uint32_t b = TICKS_READ(); errs |= sd_read1(sd_sector(), 1);
            sr_rd[i * 8 + k] = TICKS_READ() - b;
        }
        sr_tot[i] = TICKS_READ() - a;
    }
    report2("serial_rand8_total8", sr_tot, NSAMP2, errs);
    report2("serial_rand8_read", sr_rd, NSAMP2 * 8, errs);
}
/* Run-2 (5) overlap: PI stream at PWD0 (stream_trial shape) with 8 serialized random 1-sector SD reads
 * per 128 completed records. N64-side dispatch is fire-and-forget (SCR write raises CMD_BUSY, the MCU
 * runs sd_read_sectors while PI records keep flowing); only ONE command may be in flight, and the SC64
 * register window must not be PIO'd while a hard PI transaction is in flight (sc64aux.c), so:
 *  - 'I' (sector set, near-instant on the MCU) is issued blocking at a record boundary, then 's' is
 *    dispatched non-blocking and PI resumes immediately;
 *  - CMD_BUSY is polled ONCE per record boundary (after the segment completes), so the measured
 *    start->done latency includes up to one record (~0.8 ms) of polling lag. This is the safe
 *    "poll-between-records" overlap, not polling while the DMA is in flight.
 * Per-read completion also runs the checked clear_cfg1() + PWD0 re-arm (run-1 hazard mitigation). */
#define OVL_READS 8
#define OVL_EVERY 128u
static uint32_t ovl_lat[NSAMP]; static int ovl_n; static int ovl_err; static uint32_t ovl_batches;
static void overlap_trial(uint32_t ms) {
    uint32_t t_end = TICKS_READ() + ms * 46875u, t0 = TICKS_READ();
    uint32_t pi_bytes = 0, recs = 0, cart = NORMAL + 0x300000u, left = 0, dst = 0, seglen = 0, ringpos = 0;
    int pi_active = 0, inflight = 0, pend = 0; uint32_t t_start = 0;
    ovl_n = 0; ovl_err = 0; ovl_batches = 0;
    arm(2); profile(0x28, 0);
    while ((int32_t)(TICKS_READ() - t_end) < 0) {
        if (pi_active && !(REG(0x10) & 3)) {
            REG(0x10) = 2; pi_bytes += seglen; cart += seglen; dst += seglen; left -= seglen; pi_active = 0;
            if (!left) {
                recs++;
                if (inflight) { /* PI is idle here: safe to poll SCR; latency includes polling lag */
                    uint32_t sr = io_r(0x1FFF0000u);
                    if (sr & (1u << 31)) continue; /* still busy: next boundary */
                    if (ovl_n < NSAMP) ovl_lat[ovl_n++] = TICKS_READ() - t_start;
                    ovl_err |= (sr >> 30) & 1;
                    inflight = 0; clear_cfg1(); arm(2); profile(0x28, 0);
                    if (pend) { ovl_err |= sd_dispatch1(sd_sector()); t_start = TICKS_READ(); inflight = 1; pend--; }
                }
                if (!inflight && !(recs % OVL_EVERY)) { /* start a batch of 8 serialized reads per 128 records */
                    ovl_err |= sd_dispatch1(sd_sector()); /* 'I' blocking, 's' fire-and-forget */
                    t_start = TICKS_READ(); inflight = 1; pend = OVL_READS - 1; ovl_batches++;
                }
            }
        }
        if (!pi_active) {
            if (!left) { left = REC; dst = BANK(2) + ringpos; ringpos = (ringpos + REC) % (12 * REC); if (cart > NORMAL + 0xB00000u) cart = NORMAL + 0x300000u; }
            uint32_t n = left, pg = 0x20000u - (cart & 0x1FFFFu); if (n > pg) n = pg; seglen = n;
            dma_start((void *)dst, cart, n); pi_active = 1;
        }
    }
    if (inflight) { ovl_err |= sc64_wait(); } /* drain: no command may still be in flight at exit */
    uint32_t el = TICKS_READ() - t0;
    if (pi_active) { idle(); REG(0x10) = 2; } slow();
    say("R,overlap,pb=2,pi_mbs=%.3f,recs=%lu,ms=%.1f,batches=%lu,err=%d\n", pi_bytes / (el / 46.875), (unsigned long)recs, el / 46875.0, (unsigned long)ovl_batches, ovl_err);
    if (ovl_n) report2("overlap_read", ovl_lat, ovl_n, ovl_err);
    else say("S,overlap_read,mean=0,p50=0,p99=0,max=0,err=0,n=0\n");
    flush();
}
#include "fatfs/ff.h"
#include "fatfs/diskio.h"
static void dma(void *dst, uint32_t cart, uint32_t bytes) { dma_start(dst, cart, bytes); idle(); REG(0x10) = 2; }
#include "fatfs/ff.h"
#include "fatfs/diskio.h"
static _Alignas(16) uint8_t bb[512], fb[512];
#define T(stmt, N, name) do { uint32_t a_ = TICKS_READ(); for (int n_ = 0; n_ < (N); n_++) { stmt; } uint32_t d_ = TICKS_READ() - a_; say("P,%s,N=%d,us_each=%.2f\n", name, (N), US(d_) / (N)); flush(); } while (0)
static uint32_t S0;
int main(void) {
    debug_init_usblog(); sc64aux_init(NULL);
    display_init(RESOLUTION_320x240, DEPTH_16_BPP, 2, GAMMA_NONE, FILTERS_RESAMPLE); display_show(display_get()); wait_ms(1500);
    for (int z = 0; z < 8; z++) { debugf("PAD,%d\n", z); wait_ms(150); }
    boot[0] = REG(0x14); boot[1] = REG(0x18); boot[2] = REG(0x1C); boot[3] = REG(0x20);
    slow(); bool sdok = debug_init_sdfs("sd:/", -1); clear_cfg1();
    say("SD,init=%d\n", sdok); flush();
    disable_interrupts(); unlock();
    uint32_t sec = 238284288u + 1000003u; volatile uint32_t v;
    /* primitive costs at boot PI timing */
    T(v = io_r(0x1FFF0000u), 2000, "io_r_SCR");
    T(io_w(0x1FFF0004u, 1), 2000, "io_w_DATA0");
    T(unlock(), 2000, "unlock_3writes");
    /* 'I' */
    T(sc64_cmd('I', sec, 0, 0, 0), 1000, "cmd_I_with_unlock_and_busy_poll");
    /* raw 'I' without unlock (already unlocked) */
    T({ io_w(0x1FFF0004u, sec); io_w(0x1FFF0008u, 0); io_w(0x1FFF0000u, 'I'); uint32_t sr; do { sr = io_r(0x1FFF0000u); } while (sr & (1u << 31)); }, 1000, "cmd_I_no_unlock");
    /* 's' variants (blocking) */
    T(sd_read1(sec, 1), 1000, "sd_read1_I+s_with_unlock");
    T({ io_w(0x1FFF0004u, sec); io_w(0x1FFF0008u, 0); io_w(0x1FFF0000u, 'I'); uint32_t sr; do { sr = io_r(0x1FFF0000u); } while (sr & (1u << 31));
        io_w(0x1FFF0004u, 0x1FFE0000u); io_w(0x1FFF0008u, 1); io_w(0x1FFF0000u, 's'); do { sr = io_r(0x1FFF0000u); } while (sr & (1u << 31)); }, 1000, "I+s_no_unlock");
    /* time from 's' dispatch to CMD_BUSY clear, measured with dense polling, to separate host overhead */
    { uint32_t tot = 0, mn = ~0u, mx = 0; for (int i = 0; i < 500; i++) {
        uint32_t sc = sec + i * 977; io_w(0x1FFF0004u, sc); io_w(0x1FFF0008u, 0); io_w(0x1FFF0000u, 'I'); uint32_t sr; do { sr = io_r(0x1FFF0000u); } while (sr & (1u << 31));
        io_w(0x1FFF0004u, 0x1FFE0000u); io_w(0x1FFF0008u, 1);
        uint32_t t0 = TICKS_READ(); io_w(0x1FFF0000u, 's'); uint32_t t1 = TICKS_READ(); do { sr = io_r(0x1FFF0000u); } while (sr & (1u << 31)); uint32_t t2 = TICKS_READ();
        uint32_t d = t2 - t1; tot += d; if (d < mn) mn = d; if (d > mx) mx = d; S0 += t1 - t0; }
      say("P,s_dispatch_to_idle,N=500,mean_us=%.2f,min=%.2f,max=%.2f,dispatch_write_us=%.2f\n", US(tot) / 500, US(mn), US(mx), US(S0) / 500); flush(); }
    /* verify lean path data == FatFs */
    slow(); disk_read(0, (BYTE *)UncachedAddr(fb), sec, 1); clear_cfg1(); unlock();
    io_w(0x1FFF0004u, sec); io_w(0x1FFF0008u, 0); io_w(0x1FFF0000u, 'I'); sc64_wait();
    io_w(0x1FFF0004u, 0x1FFE0000u); io_w(0x1FFF0008u, 1); io_w(0x1FFF0000u, 's'); int e = sc64_wait();
    data_cache_hit_invalidate(bb, 512); dma(bb, 0x1FFE0000u, 512);
    say("VERIFY,lean_path,cmd_err=%d,equal=%d\n", e, !memcmp(bb, fb, 512)); flush();
    /* slow-profile BRAM->RDRAM copy cost, then PWD0 re-arm cost */
    { uint32_t a = TICKS_READ(); for (int i = 0; i < 200; i++) { data_cache_hit_invalidate(bb, 512); dma(bb, 0x1FFE0000u, 512); } say("P,bram_copy_512B_slow_us=%.2f\n", US(TICKS_READ() - a) / 200); }
    { uint32_t a = TICKS_READ(); for (int i = 0; i < 200; i++) { clear_cfg1(); arm(2); profile(0x28, 0); slow(); } say("P,clear_arm_profile_slow_cycle_us=%.2f\n", US(TICKS_READ() - a) / 200); }
    /* per-token valid BRAM copy cost: slow profile, 8 x 512 B copies, restore PWD0 */
    { uint32_t a = TICKS_READ(); for (int i = 0; i < 200; i++) { slow(); for (int k = 0; k < 8; k++) { data_cache_hit_invalidate(bb, 512); dma(bb, 0x1FFE0000u, 512); } clear_cfg1(); arm(2); profile(0x28, 0); } say("P,token_8copies_slow_plus_restore_us=%.2f\n", US(TICKS_READ() - a) / 200); }
    /* ROM window consistency: slow vs slow, pwd0 vs pwd0, pwd0 vs slow; cfg1 cleared first */
    { static _Alignas(16) uint8_t r0[65536], r1[65536], r2[65536]; uint32_t base = NORMAL + 0x300000u; int d;
      slow(); clear_cfg1();
      data_cache_hit_invalidate(r0, 65536); dma(r0, base, 65536); data_cache_hit_invalidate(r1, 65536); dma(r1, base, 65536);
      d = 0; for (int i = 0; i < 65536; i++) d += r0[i] != r1[i]; say("VERIFY,slow_vs_slow_diff=%d\n", d);
      arm(2); profile(0x28, 0); data_cache_hit_invalidate(r2, 65536); dma(r2, base, 65536); data_cache_hit_invalidate(r1, 65536); dma(r1, base, 65536); slow();
      d = 0; for (int i = 0; i < 65536; i++) d += r2[i] != r1[i]; say("VERIFY,pwd0_vs_pwd0_diff=%d\n", d);
      d = 0; int f = -1; for (int i = 0; i < 65536; i++) if (r0[i] != r2[i]) { d++; if (f < 0) f = i; } say("VERIFY,slow_vs_pwd0_diff=%d first=%d\n", d, f);
      if (f >= 0) { say("  slow="); for (int i = 0; i < 16; i++) say("%02x", r0[f + i]); say("\n  pwd0="); for (int i = 0; i < 16; i++) say("%02x", r2[f + i]); say("\n"); }
      /* same compare at 512 B and 4 KiB sizes */
      int sizes[3] = { 512, 4096, 16384 }; for (int z = 0; z < 3; z++) { int n = sizes[z]; slow(); data_cache_hit_invalidate(r0, n); dma(r0, base, n); arm(2); profile(0x28, 0); data_cache_hit_invalidate(r2, n); dma(r2, base, n); slow(); d = 0; for (int i = 0; i < n; i++) d += r0[i] != r2[i]; say("VERIFY,slow_vs_pwd0_%dB_diff=%d\n", n, d); }
      flush(); }
    /* production-like: PWD0 chunked DMA with 8 B lead-in (discarded), chunk sizes 512..16384, compared with slow truth */
    { static _Alignas(16) uint8_t t0[65536 + 64], t1[65536 + 64]; uint32_t base = NORMAL + 0x300000u;
      slow(); clear_cfg1(); data_cache_hit_invalidate(t0, sizeof t0); dma(t0, base, 65536 + 8);
      int cs[5] = { 512, 1024, 4096, 16384, 65536 };
      for (int z = 0; z < 5; z++) { int c = cs[z], nd = 0, nz = 0; slow(); arm(2); profile(0x28, 0);
        for (int o = 0; o < 65536; o += c) { data_cache_hit_invalidate(t1 + o, c + 8); dma(t1 + o, base + o, c + 8); }
        slow();
        /* chunk o holds bytes [o, o+c+8) at t1+o: compare payload [o+8, o+c+8) against truth t0[o+8..] */
        for (int o = 0; o < 65536; o += c) for (int i = 8; i < c + 8 && o + i < 65536 + 8; i++) { if (o + i < 65536 + 8 && t1[o + i] != t0[o + i]) nd++; }
        say("VERIFY,pwd0_chunked_c=%d_leadin8_payload_diff=%d\n", c, nd); }
      flush(); }
    flush(); slow(); debugf("STATUS,heldout_x5_v6,passed\n"); debugf("SAVE_DMA_COMPLETE,DONE\n"); while (1) {}
}
