/* CPU data-path probe (Beads b-5fbif.9).
 *
 * Measures the fastest ways data gets into and out of the VR4300: cached
 * 64-bit LD/SD streams (D-cache line fill and write-allocate), stores through
 * CACHE Create Dirty Exclusive (no fill), forced Hit Writeback Invalidate,
 * uncached LD/LW/SD/SW, CPU reads/writes of SP DMEM and CPU reads direct from
 * cartridge space.  Every row runs alone, under a concurrent PI DMA, under a
 * concurrent SP DMA (an RSP loop streaming 2 KiB RDRAM->DMEM reads back to
 * back), with compute-only RSP activity, and under both (PI+SP+CPU contention).
 *
 * Output: T64CPU lines on the SC64 USB log (console) or ISViewer (Ares).
 * Ticks are CP0 Count (TICKS_PER_SECOND, 46.875 MHz nominal).  Each timed
 * window has interrupts masked; cache maintenance, DMA issue and validation
 * are outside it.  PI DMA uses DOM1 PWD0 (40,0,15,0) "fast" timing inside windows and
 * the (5,5,15,1) control timing for all debug output (named slow control).  Build-only lane: the
 * console lane runs this through run_physical.py under sc64_session. */
#include <libdragon.h>
#include "../common/t64_pwd0.h"
#include <inttypes.h>
#include <stdint.h>
#include <string.h>
#include "../crash_recovery.h"
#include "../sc64aux.h"
#include "../common/t64_status.h"

#ifndef T64_BUILD_SHA
#define T64_BUILD_SHA "unknown"
#endif

#ifndef STEP9_SUSTAINED
#define STEP9_SUSTAINED 0
#endif

DEFINE_RSP_UCODE(rsp_dma_loop);
DEFINE_RSP_UCODE(rsp_compute_loop);

#define KB 1024u
#define STREAM (64u * KB)       /* cached stream rows: 8x the 8 KiB D-cache */
#define UNC (16u * KB)          /* uncached / DMEM / cart rows */
#define WARM (4u * KB)
#define WBB (8u * KB)           /* forced-writeback row: the whole D-cache */
#define DMEM_ROW (1u * KB)      /* DMEM 0x000..0x3FF, 16 passes = 16 KiB */
#define DMEM_PASSES (UNC / DMEM_ROW)
#define REPS 7u
#define PI_BYTES (512u * KB)    /* ~27 ms at the measured 19.47 MB/s fast PI */
#define PAYLOAD_CART 0x10200000u   /* append_payload.py: 2 MiB at ROM+2 MiB */
#define CART_ROW_CART (PAYLOAD_CART + 0x100000u)
#define SP_COUNTER_OFF 0x7F0u
#define SP_BASE_OFF 0x7F4u
#define SP_DMA_BYTES 2048u
#define IDLE_TICKS 93750u       /* 2 ms nominal */

#define PI_DRAM (*(volatile uint32_t *)0xA4600000u)
#define PI_CARTA (*(volatile uint32_t *)0xA4600004u)
#define PI_WRLEN (*(volatile uint32_t *)0xA460000Cu)
#define PI_STAT (*(volatile uint32_t *)0xA4600010u)
#define PI_LAT (*(volatile uint32_t *)0xA4600014u)
#define PI_PWD (*(volatile uint32_t *)0xA4600018u)
#define PI_PGS (*(volatile uint32_t *)0xA460001Cu)
#define PI_RLS (*(volatile uint32_t *)0xA4600020u)

static uint64_t srcbuf[STREAM / 8] __attribute__((aligned(16)));
static uint64_t dstbase[(STREAM + 8 * KB) / 8] __attribute__((aligned(16)));
static uint64_t warmbuf[WARM / 8] __attribute__((aligned(16)));
static uint64_t spring[64 * KB / 8] __attribute__((aligned(16)));
static uint8_t pibuf[PI_BYTES] __attribute__((aligned(16)));
static uint64_t *dst;            /* dst - src == 4 KiB (mod 8 KiB): no index alias */
static volatile int16_t q15a[1024], q15b[1024];
static int64_t q15_expected;

static uint64_t sum_src, sum_src_even, sum_src_unc, sum_src_unc_w, sum_warm, sum_dmem, sum_cart;
static uint64_t g_seed;
static uint32_t g_dmem_last;

enum { C_SOLO = 0, C_PI = 1, C_SP = 2, C_SP_COMPUTE = 3, C_PISP = 4, NCOND = 5 };
static const char *const cname[NCOND] = {"solo", "pi", "sp", "sp_compute", "pisp"};

static inline uint32_t payload_word(uint32_t k) { return (k * 0x9E3779B1u) ^ 0xA5A5F00Du; }

static bool dom1_set(uint32_t lat, uint32_t pwd, uint32_t pgs, uint32_t rls)
{
    while (PI_STAT & 3u) {}
    if (pwd == 0u) return t64_pwd0_enable_or_boot();
    PI_LAT = lat; PI_PWD = pwd; PI_PGS = pgs; PI_RLS = rls;
    return true;
}
static bool dom1_fast(void) { return dom1_set(40u, 0u, 15u, 0u); }
static void dom1_control(void) { dom1_set(5u, 5u, 15u, 1u); } /* named slow control, replay only */
static void pi_wait_idle(void) { while (PI_STAT & 3u) {} }

static inline void cache_cde(volatile void *p) { __asm__ volatile("cache 0x0D, 0(%0)" :: "r"(p) : "memory"); }
static inline void cache_hwbi(volatile void *p) { __asm__ volatile("cache 0x15, 0(%0)" :: "r"(p) : "memory"); }

/* ---------------------------------------------------------------- kernels */
static uint64_t k_idle(void)
{
    uint32_t t = C0_COUNT();
    while (C0_COUNT() - t < IDLE_TICKS) {}
    return 0;
}

/* 64-bit accumulator retains full signed Q15 products without saturation. */
static uint64_t k_q15_mac(void)
{
    int64_t sum = 0;
    for (unsigned pass = 0; pass < 16; pass++)
        for (unsigned i = 0; i < 1024; i++)
            sum += (int32_t)q15a[i] * (int32_t)q15b[i];
    return (uint64_t)sum;
}

static uint64_t ld_stream(const volatile uint64_t *p, unsigned n)
{
    uint64_t a = 0, b = 0;
    for (unsigned i = 0; i < n; i += 4) { a += p[i]; b += p[i + 1]; a += p[i + 2]; b += p[i + 3]; }
    return a + b;
}
static uint64_t k_ld_warm(void)
{
    uint64_t s = 0;
    for (unsigned pass = 0; pass < STREAM / WARM; pass++) s += ld_stream(warmbuf, WARM / 8);
    return s;
}
static uint64_t k_ld_cold(void) { return ld_stream(srcbuf, STREAM / 8); }
static uint64_t k_ld_line(void)
{
    const volatile uint64_t *p = srcbuf;
    uint64_t a = 0, b = 0;
    for (unsigned i = 0; i < STREAM / 8; i += 4) { a += p[i]; b += p[i + 2]; }
    return a + b;
}
static uint64_t k_sd_alloc(void)
{
    volatile uint64_t *d = dst;
    uint64_t v = g_seed;
    for (unsigned i = 0; i < STREAM / 8; i += 4) { d[i] = v; d[i + 1] = v; d[i + 2] = v + 1; d[i + 3] = v + 1; v += 2; }
    return 0;
}
static uint64_t k_cde_sd(void)
{
    volatile uint64_t *d = dst;
    uint64_t v = g_seed;
    for (unsigned i = 0; i < STREAM / 8; i += 2) { cache_cde(d + i); d[i] = v; d[i + 1] = v; v++; }
    return 0;
}
static uint64_t k_hwbi_8k(void)
{
    volatile uint8_t *d = (volatile uint8_t *)dst;
    for (unsigned o = 0; o < WBB; o += 32) { cache_hwbi(d + o); cache_hwbi(d + o + 16); }
    return 0;
}
static uint64_t k_cde_sd_wb(void)
{
    volatile uint64_t *d = dst;
    uint64_t v = g_seed;
    for (unsigned c = 0; c < STREAM / 8; c += 512) {          /* 4 KiB chunks */
        for (unsigned i = c; i < c + 512; i += 2) { cache_cde(d + i); d[i] = v; d[i + 1] = v; v++; }
        for (unsigned i = c; i < c + 512; i += 2) cache_hwbi(d + i);
    }
    return 0;
}
static uint64_t k_copy_cde(void)
{
    const volatile uint64_t *s = srcbuf;
    volatile uint64_t *d = dst;
    for (unsigned i = 0; i < STREAM / 8; i += 2) {
        uint64_t a = s[i], b = s[i + 1];
        cache_cde(d + i); d[i] = a; d[i + 1] = b;
    }
    return 0;
}
static uint64_t k_unc_ld(void) { return ld_stream((const volatile uint64_t *)UncachedAddr(srcbuf), UNC / 8); }
static uint64_t lw_stream(const volatile uint32_t *p, unsigned n)
{
    uint64_t a = 0, b = 0;
    for (unsigned i = 0; i < n; i += 4) { a += p[i]; b += p[i + 1]; a += p[i + 2]; b += p[i + 3]; }
    return a + b;
}
static uint64_t k_unc_lw(void) { return lw_stream((const volatile uint32_t *)UncachedAddr(srcbuf), UNC / 4); }
static uint64_t k_unc_sd(void)
{
    volatile uint64_t *d = (volatile uint64_t *)UncachedAddr(dst);
    uint64_t v = g_seed;
    for (unsigned i = 0; i < UNC / 8; i += 4) { d[i] = v; d[i + 1] = v; d[i + 2] = v + 1; d[i + 3] = v + 1; v += 2; }
    return 0;
}
static uint64_t k_unc_sw(void)
{
    volatile uint32_t *d = (volatile uint32_t *)UncachedAddr(dst);
    uint32_t v = (uint32_t)g_seed;
    for (unsigned i = 0; i < UNC / 4; i += 4) { d[i] = v; d[i + 1] = v; d[i + 2] = v + 1; d[i + 3] = v + 1; v += 2; }
    return 0;
}
static uint64_t k_dmem_lw(void)
{
    uint64_t s = 0;
    for (unsigned pass = 0; pass < DMEM_PASSES; pass++) s += lw_stream(SP_DMEM, DMEM_ROW / 4);
    return s;
}
static uint64_t k_dmem_sw(void)
{
    volatile uint32_t *d = SP_DMEM;
    uint32_t v = (uint32_t)g_seed;
    for (unsigned pass = 0; pass < DMEM_PASSES; pass++)
        for (unsigned i = 0; i < DMEM_ROW / 4; i += 4) { d[i] = v; d[i + 1] = v; d[i + 2] = v + 1; d[i + 3] = v + 1; v += 2; }
    g_dmem_last = v;
    return 0;
}
static uint64_t k_cart_lw(void) { return lw_stream((const volatile uint32_t *)(0xA0000000u | CART_ROW_CART), UNC / 4); }

/* ------------------------------------------------------------- prep/check */
static uint64_t pattern_sum(uint64_t seed, unsigned bytes)  /* (v,v,v+1,v+1,...) per 16 B */
{
    uint64_t n = bytes / 16;
    return 2 * (n * seed + n * (n - 1) / 2);
}
static uint64_t pattern_sum32(uint32_t seed, unsigned bytes)
{
    uint64_t s = 0; uint32_t v = seed;
    for (unsigned i = 0; i < bytes / 8; i++) { s += 2ull * v; v++; }
    return s;
}
static void inval_src(void) { data_cache_hit_writeback_invalidate(srcbuf, STREAM); }
static void clean_dst(void) { data_cache_hit_writeback_invalidate(dst, STREAM); }
static void prep_none(void) {}
static void prep_warm(void) { volatile uint64_t s = ld_stream(warmbuf, WARM / 8); (void)s; }
static void prep_src(void) { inval_src(); clean_dst(); }
static void prep_dst(void) { clean_dst(); }
static void prep_copy(void) { inval_src(); clean_dst(); }
static void prep_hwbi(void)
{
    clean_dst();
    volatile uint64_t *d = dst;
    uint64_t v = g_seed;
    for (unsigned i = 0; i < WBB / 8; i += 2) { cache_cde(d + i); d[i] = v; d[i + 1] = v; v++; }
}
static void prep_dmem_lw(void)
{
    for (unsigned i = 0; i < DMEM_ROW / 4; i++) SP_DMEM[i] = payload_word(i + 7u);
}
static void prep_cart(void) { pi_wait_idle(); }

static uint64_t dst_unc_sum(unsigned bytes)
{
    data_cache_hit_writeback_invalidate(dst, STREAM);
    return ld_stream((const volatile uint64_t *)UncachedAddr(dst), bytes / 8);
}
static uint64_t dst_unc_sum32(unsigned bytes)
{
    data_cache_hit_writeback_invalidate(dst, STREAM);
    return lw_stream((const volatile uint32_t *)UncachedAddr(dst), bytes / 4);
}
/* No cache maintenance first: proves the timed HWBI itself reached RDRAM. */
static uint64_t dst_unc_sum_nowb(unsigned bytes)
{
    return ld_stream((const volatile uint64_t *)UncachedAddr(dst), bytes / 8);
}
static int chk_true(uint64_t r) { (void)r; return 1; }
static int chk_q15(uint64_t r) { return r == (uint64_t)q15_expected; }
static int chk_warm(uint64_t r) { return r == (STREAM / WARM) * sum_warm; }
static int chk_src(uint64_t r) { return r == sum_src; }
static int chk_src_even(uint64_t r) { return r == sum_src_even; }
static int chk_dst64k(uint64_t r) { (void)r; return dst_unc_sum(STREAM) == pattern_sum(g_seed, STREAM); }
static int chk_dst8k(uint64_t r) { (void)r; return dst_unc_sum_nowb(WBB) == pattern_sum(g_seed, WBB); }
static int chk_dst64k_nowb(uint64_t r) { (void)r; return dst_unc_sum_nowb(STREAM) == pattern_sum(g_seed, STREAM); }
static int chk_copy(uint64_t r) { (void)r; return dst_unc_sum(STREAM) == sum_src; }
static int chk_unc_src(uint64_t r) { return r == sum_src_unc; }
static int chk_unc_src_w(uint64_t r) { return r == sum_src_unc_w; }
static int chk_dst16k(uint64_t r) { (void)r; return dst_unc_sum(UNC) == pattern_sum(g_seed, UNC); }
static int chk_dst16k_w(uint64_t r) { (void)r; return dst_unc_sum32(UNC) == pattern_sum32((uint32_t)g_seed, UNC); }
static int chk_dmem_lw(uint64_t r) { return r == DMEM_PASSES * sum_dmem; }
static int chk_dmem_sw(uint64_t r)
{
    (void)r;
    uint32_t v = g_dmem_last - DMEM_ROW / 8;   /* value at start of the last pass */
    for (unsigned i = 0; i < DMEM_ROW / 4; i += 2, v++) if (SP_DMEM[i] != v || SP_DMEM[i + 1] != v) return 0;
    return 1;
}
static int chk_cart(uint64_t r) { return r == sum_cart; }

#if STEP9_SUSTAINED
/* ------------------ step 9: sustained cart->RDRAM PI stream ----------------
 * STEP9_RUN_SHEET.md (archive/paperclip-workspace/lead/pebble25-opt): the
 * adopted 25M pack is 18,361,720 B and the ledger prices the PI term with
 * 2.4078 COUNT ticks/B (19.468 MB/s) measured at 512 KiB.  This mode repeats
 * that byte count as one timed sequence of sequential PI DMAs into a staging
 * buffer (the pebble pack reader's access shape) with the sheet's anchor,
 * load matrix and chunk sweep.  Read-only, no flash writes, no model work.
 * Priority order per the sheet: anchor, sustained PI-only, load matrix, sweep.
 */
#ifndef STEP9_TOTAL_BYTES
#define STEP9_TOTAL_BYTES 18361720u
#endif
#define S9_CHUNK_MAX (2u * 1024u * 1024u)
#define S9_MAX_TRIALS 30u
#define S9_ANCHOR_BYTES (512u * 1024u)
static void rsp_start(int compute_only);   /* defined with the row driver below */
static void rsp_stop(void);
static uint8_t s9buf[S9_CHUNK_MAX] __attribute__((aligned(16)));

static void pi_issue_s9(uint32_t cart_off, uint32_t len)
{
    pi_wait_idle();
    PI_STAT = 2u;
    PI_DRAM = PhysicalAddr(s9buf);
    PI_CARTA = PAYLOAD_CART + cart_off;
    PI_WRLEN = len - 1u;
}

/* First, middle and last word of the last staged chunk (outside the window).
 * data_cache_hit_invalidate needs a 16-byte multiple: round the length down
 * (the 8-byte tail of the 11,640 B pack remainder) and validate within it.
 * The payload is deterministic, so a line left un-invalidated still holds the
 * same cart bytes the DMA just wrote. */
static int pi_data_ok_s9(uint32_t cart_off, uint32_t len)
{
    pi_wait_idle();
    const uint32_t ilen = (len / 16u) * 16u;
    data_cache_hit_invalidate(s9buf, ilen);
    const volatile uint32_t *w = (const volatile uint32_t *)UncachedAddr(s9buf);
    const uint32_t n = ilen / 4u, k0 = cart_off / 4u;
    if (w[0] != payload_word(k0)) return 0;
    if (w[n / 2] != payload_word(k0 + n / 2)) return 0;
    return w[n - 1] == payload_word(k0 + n - 1);
}

/* Concurrent CPU RDRAM reads while the DMA is in flight (invalidated each pass
 * so every pass misses to RDRAM: the additive-cost case the ledger assumes). */
static void s9_cpu_load(void)
{
    while (PI_STAT & 3u) { inval_src(); (void)ld_stream(srcbuf, STREAM / 8); }
}

/* One timed sequential PI stream of `total` bytes in `chunk`-sized DMAs.
 * load: 0 = PI only, 1 = concurrent CPU RDRAM reads, 2 = concurrent SP DMA. */
static int s9_once(uint32_t total, uint32_t chunk, int load,
                   uint32_t *out_ticks, uint32_t *out_last_off, uint32_t *out_last_len)
{
    uint32_t off = 0, last_off = 0, last_len = 0;
    if (chunk == 0u || chunk > total || chunk > S9_CHUNK_MAX) return 0;
    if (load == 2) rsp_start(0);
    if (!dom1_fast()) return 0;
    pi_wait_idle();
    disable_interrupts();
    const uint32_t t0 = C0_COUNT();
    while (total - off >= chunk) {
        pi_issue_s9(off, chunk);
        if (load == 1) s9_cpu_load(); else pi_wait_idle();
        last_off = off; last_len = chunk;
        off += chunk;
    }
    if (off < total) {
        const uint32_t rest = total - off;
        pi_issue_s9(off, rest);
        if (load == 1) s9_cpu_load(); else pi_wait_idle();
        last_off = off; last_len = rest;
    }
    const uint32_t t1 = C0_COUNT();
    enable_interrupts();
    if (load == 2) rsp_stop();
    *out_ticks = t1 - t0;
    *out_last_off = last_off;
    *out_last_len = last_len;
    return pi_data_ok_s9(last_off, last_len);
}

static uint32_t s9_mb100(uint32_t bytes, uint32_t ticks)
{
    return (uint32_t)(((uint64_t)bytes * 100ull * (uint64_t)TICKS_PER_SECOND) /
                      ((uint64_t)ticks * 1000000ull));
}

static void s9_sort(uint32_t *a, unsigned n)
{
    for (unsigned i = 1; i < n; i++) {
        uint32_t v = a[i]; unsigned j = i;
        while (j > 0 && a[j - 1] > v) { a[j] = a[j - 1]; j--; }
        a[j] = v;
    }
}

static void s9_group(const char *group, uint32_t total, uint32_t chunk, int load, unsigned trials)
{
    static uint32_t ticks[S9_MAX_TRIALS];
    static const char *const loadname[3] = {"none", "cpu_rdram", "sp_dma"};
    unsigned good = 0, bad = 0;
    for (unsigned r = 0; r < trials; r++) {
        uint32_t t = 0, lo = 0, ll = 0;
        const int ok = s9_once(total, chunk, load, &t, &lo, &ll);
        ticks[r] = t;
        (void)ll;
        if (ok) good++; else bad++;
        debugf("T64CPU,STEP9,group=%s,rep=%u,chunk=%" PRIu32 ",total=%" PRIu32 ",ticks=%" PRIu32
               ",mb100=%" PRIu32 ",tpb1000=%" PRIu32 ",load=%s,ok=%u,last_off=%" PRIu32 "\n",
               group, r, chunk, total, t, s9_mb100(total, t),
               (uint32_t)(((uint64_t)t * 1000ull) / total), loadname[load], ok ? 1u : 0u, lo);
        sc64aux_poll();
    }
    s9_sort(ticks, trials);
    const uint32_t tmin = ticks[0], tmed = ticks[trials / 2], tmax = ticks[trials - 1];
    debugf("T64CPU,STEP9_SUMMARY,group=%s,trials=%u,good=%u,bad=%u,chunk=%" PRIu32
           ",total=%" PRIu32 ",load=%s,ticks_min=%" PRIu32 ",ticks_med=%" PRIu32
           ",ticks_max=%" PRIu32 ",mb100_min=%" PRIu32 ",mb100_med=%" PRIu32
           ",mb100_max=%" PRIu32 ",spread_ppm=%" PRIu32 "\n",
           group, trials, good, bad, chunk, total, loadname[load],
           tmin, tmed, tmax, s9_mb100(total, tmin), s9_mb100(total, tmed), s9_mb100(total, tmax),
           (uint32_t)(((uint64_t)(tmax - tmin) * 1000000ull) / tmed));
    t64_status_update(&(t64_status_data){.phase = group, .token = good, .tokens = trials});
}

static void step9_sustained(void)
{
    debugf("T64CPU,STEP9_START,total=%u,chunk_max=%u,anchor_bytes=%u,ticks_per_sec=%u\n",
           (unsigned)STEP9_TOTAL_BYTES, (unsigned)S9_CHUNK_MAX, (unsigned)S9_ANCHOR_BYTES,
           (unsigned)TICKS_PER_SECOND);
    t64_status_update(&(t64_status_data){.phase = "step9 anchor", .token = 0, .tokens = 1});
    s9_group("anchor512k", S9_ANCHOR_BYTES, S9_ANCHOR_BYTES, 0, 10);
    s9_group("sustained_idle", STEP9_TOTAL_BYTES, 512u * 1024u, 0, 30);
    s9_group("sustained_cpu", STEP9_TOTAL_BYTES, 512u * 1024u, 1, 10);
    s9_group("sustained_spdma", STEP9_TOTAL_BYTES, 512u * 1024u, 2, 10);
    s9_group("sweep_64k", STEP9_TOTAL_BYTES, 64u * 1024u, 0, 5);
    s9_group("sweep_256k", STEP9_TOTAL_BYTES, 256u * 1024u, 0, 5);
    s9_group("sweep_512k", STEP9_TOTAL_BYTES, 512u * 1024u, 0, 5);
    s9_group("sweep_1m", STEP9_TOTAL_BYTES, 1024u * 1024u, 0, 5);
    s9_group("sweep_2m", STEP9_TOTAL_BYTES, 2048u * 1024u, 0, 5);
    debugf("T64CPU,STEP9_DONE\n");
}
#endif

typedef struct {
    const char *name;
    uint32_t bytes;           /* payload bytes counted for MB/s */
    void (*prep)(void);
    uint64_t (*run)(void);
    int (*check)(uint64_t);
    const char *desc;
} row_t;

static const row_t rows[] = {
    {"idle", 0, prep_none, k_idle, chk_true, "CPU spins on CP0 Count 2 ms, no data access (DMA-side baseline)"},
    {"q15_mac", 0, prep_none, k_q15_mac, chk_q15, "16384 signed Q15 multiplies, 64-bit accumulator; MACs=16384"},
    {"ld_warm", STREAM, prep_warm, k_ld_warm, chk_warm, "cached LD, 4 KiB resident in D-cache, 16 passes"},
    {"ld_cold", STREAM, prep_src, k_ld_cold, chk_src, "cached LD every doubleword, 64 KiB cold (line fill, all bytes consumed)"},
    {"ld_line", STREAM, prep_src, k_ld_line, chk_src_even, "cached LD one doubleword per 16 B line, 64 KiB cold (pure fill rate)"},
    {"sd_alloc", STREAM, prep_dst, k_sd_alloc, chk_dst64k, "cached SD every doubleword, 64 KiB cold (write-allocate fill + victim writeback)"},
    {"cde_sd", STREAM, prep_dst, k_cde_sd, chk_dst64k, "CACHE Create Dirty Exclusive + 2 SD per line, 64 KiB (no fill; victim writeback)"},
    {"hwbi_8k", WBB, prep_hwbi, k_hwbi_8k, chk_dst8k, "CACHE Hit Writeback Invalidate of 8 KiB dirty lines (forced writeback)"},
    {"cde_sd_wb", STREAM, prep_dst, k_cde_sd_wb, chk_dst64k_nowb, "CDE + 2 SD per line then HWBI per 4 KiB chunk, 64 KiB (bulk write-out)"},
    {"copy_cde", STREAM, prep_copy, k_copy_cde, chk_copy, "cached LD src (cold) -> CDE + SD dst, 64 KiB copied (in+out)"},
    {"unc_ld", UNC, prep_src, k_unc_ld, chk_unc_src, "uncached LD (KSEG1) RDRAM, 16 KiB"},
    {"unc_lw", UNC, prep_src, k_unc_lw, chk_unc_src_w, "uncached LW (KSEG1) RDRAM, 16 KiB"},
    {"unc_sd", UNC, prep_dst, k_unc_sd, chk_dst16k, "uncached SD (KSEG1) RDRAM, 16 KiB"},
    {"unc_sw", UNC, prep_dst, k_unc_sw, chk_dst16k_w, "uncached SW (KSEG1) RDRAM, 16 KiB"},
    {"dmem_lw", UNC, prep_dmem_lw, k_dmem_lw, chk_dmem_lw, "CPU LW from SP DMEM 0x000..0x3FF, 16 passes"},
    {"dmem_sw", UNC, prep_none, k_dmem_sw, chk_dmem_sw, "CPU SW to SP DMEM 0x000..0x3FF, 16 passes"},
    {"cart_lw", UNC, prep_cart, k_cart_lw, chk_cart, "CPU LW direct from cart space (PI single reads, DOM1 PWD0 40,0,15,0), 16 KiB"},
};
#define NROWS (sizeof rows / sizeof rows[0])
#define ROW_CART (NROWS - 1)

/* ----------------------------------------------------------------- driver */
static unsigned g_fail, g_conflict_bad, g_expected_invalid;

static void rsp_start(int compute_only)
{
    rsp_load(compute_only ? &rsp_compute_loop : &rsp_dma_loop);
    SP_DMEM[SP_COUNTER_OFF / 4] = 0;
    SP_DMEM[SP_BASE_OFF / 4] = PhysicalAddr(spring);
    *SP_STATUS = SP_WSTATUS_CLEAR_SIG0;
    rsp_run_async();
}
static void rsp_stop(void)
{
    *SP_STATUS = SP_WSTATUS_SET_SIG0;
    rsp_wait();
    *SP_STATUS = SP_WSTATUS_CLEAR_SIG0;
}

static void pi_issue(void)
{
    pi_wait_idle();
    PI_STAT = 2u;
    PI_DRAM = PhysicalAddr(pibuf);
    PI_CARTA = PAYLOAD_CART;
    PI_WRLEN = PI_BYTES - 1u;
}

static int pi_data_ok(void)
{
    pi_wait_idle();
    data_cache_hit_invalidate(pibuf, PI_BYTES);
    const volatile uint32_t *w = (const volatile uint32_t *)UncachedAddr(pibuf);
    for (unsigned k = 0; k < PI_BYTES / 4; k += 4093u) if (w[k] != payload_word(k)) return 0;
    return w[PI_BYTES / 4 - 1] == payload_word(PI_BYTES / 4 - 1);
}

static void run_block(unsigned r, unsigned c, int conflict)
{
    const row_t *row = &rows[r];
    const int with_pi = (c == C_PI || c == C_PISP);
    const int with_sp_dma = (c == C_SP || c == C_PISP);
    const int with_sp = with_sp_dma || c == C_SP_COMPUTE;
    uint32_t ticks[REPS], pib[REPS], spd[REPS], spiters[REPS];
    uint8_t ok[REPS], piend[REPS], spok[REPS];
    for (unsigned rep = 0; rep < REPS; rep++) {
        g_seed = 0x0123456789ABCDEFull + 0x10001ull * rep + 0x100000000ull * r + 0x1000000000ull * c;
        row->prep();
        if (!dom1_fast()) { debugf("T64CPU,pi_arm_failed\n"); ok[rep]=0; continue; }
        disable_interrupts();
        const uint32_t pd0 = PI_DRAM, sc0 = SP_DMEM[SP_COUNTER_OFF / 4];
        const uint32_t t0 = C0_COUNT();
        const uint64_t res = row->run();
        const uint32_t t1 = C0_COUNT();
        const uint32_t pd1 = PI_DRAM, pst = PI_STAT, sc1 = SP_DMEM[SP_COUNTER_OFF / 4], sps = *SP_STATUS;
        enable_interrupts();
        pi_wait_idle();
        dom1_control();
        ticks[rep] = t1 - t0;
        pib[rep] = with_pi ? pd1 - pd0 : 0;
        piend[rep] = with_pi ? (pst & 1u) : 0;
        spd[rep] = with_sp_dma ? sc1 - sc0 : 0;
        spiters[rep] = c == C_SP_COMPUTE ? sc1 - sc0 : 0;
        spok[rep] = with_sp ? (!(sps & SP_STATUS_HALTED) && sc1 > sc0) : 1;
        ok[rep] = (uint8_t)row->check(res);
    }
    const int pdok = with_pi ? pi_data_ok() : 1;
    for (unsigned rep = 0; rep < REPS; rep++) {
        const char *invalid_reason = NULL;
        if ((!strcmp(row->name, "dmem_lw") || !strcmp(row->name, "dmem_sw")) &&
                (c == C_SP || c == C_PISP)) invalid_reason = "sp_dmem";
        if (r == ROW_CART && (c == C_PI || c == C_PISP)) invalid_reason = "cart_pi";
        const int expected_invalid = invalid_reason != NULL;
        const int good = spok[rep] && pdok && (ok[rep] || expected_invalid);
        if (expected_invalid) g_expected_invalid++;
        if (conflict && !ok[rep]) g_conflict_bad++;
        if (!good) g_fail++;
        debugf("T64CPU,S,row=%s,cond=%s,rep=%u,bytes=%" PRIu32 ",ticks=%" PRIu32 ",ok=%u,pi_busy_end=%u,pi_dram_delta=%" PRIu32
               ",sp_dmas=%" PRIu32 ",sp_compute_iters=%" PRIu32 ",sp_ok=%u,pi_data_ok=%d,conflict=%d,expected_invalid=%u,invalid_reason=%s\n",
               row->name, cname[c], rep, row->bytes, ticks[rep], ok[rep], piend[rep], pib[rep], spd[rep], spiters[rep], spok[rep], pdok, conflict,
               expected_invalid, invalid_reason ? invalid_reason : "none");
    }
    sc64aux_poll();
}

static void init_data(void)
{
    q15_expected = 0;
    for (unsigned i = 0; i < 1024; i++) {
        int16_t a = (int16_t)(i * 53u + 17u), b = (int16_t)(i * 71u + 29u);
        q15a[i] = a; q15b[i] = b;
        q15_expected += (int64_t)a * b * 16;
    }
    uintptr_t s = (uintptr_t)srcbuf, d = (uintptr_t)dstbase;
    const uintptr_t want = (s + 4096u) & 8191u;
    dst = (uint64_t *)(d + ((want - (d & 8191u)) & 8191u));
    uint64_t x = 0x9E3779B97F4A7C15ull;
    sum_src = sum_src_even = sum_src_unc = sum_src_unc_w = 0;
    for (unsigned i = 0; i < STREAM / 8; i++) {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        srcbuf[i] = x; sum_src += x;
        if (!(i & 1)) sum_src_even += x;
        if (i < UNC / 8) { sum_src_unc += x; sum_src_unc_w += (x >> 32) + (x & 0xFFFFFFFFull); }
    }
    sum_warm = 0;
    for (unsigned i = 0; i < WARM / 8; i++) { warmbuf[i] = srcbuf[i] ^ 0x5555AAAA5555AAAAull; sum_warm += warmbuf[i]; }
    for (unsigned i = 0; i < 64 * KB / 8; i++) spring[i] = srcbuf[i] + i;
    memset(dstbase, 0, sizeof dstbase);
    data_cache_hit_writeback_invalidate(srcbuf, sizeof srcbuf);
    data_cache_hit_writeback_invalidate(dstbase, sizeof dstbase);
    data_cache_hit_writeback_invalidate(warmbuf, sizeof warmbuf);
    data_cache_hit_writeback_invalidate(spring, sizeof spring);
    data_cache_hit_writeback_invalidate(pibuf, sizeof pibuf);
    sum_dmem = 0;
    for (unsigned i = 0; i < DMEM_ROW / 4; i++) sum_dmem += payload_word(i + 7u);
    sum_cart = 0;
    const uint32_t k0 = (CART_ROW_CART - PAYLOAD_CART) / 4u;
    for (unsigned i = 0; i < UNC / 4; i++) sum_cart += payload_word(k0 + i);
}

int main(void)
{
    t64_crash_recovery_install(); /* First executable line, mandatory. */
    t64_status_init("cpu_data_path_probe", T64_BUILD_SHA);
    debug_init_usblog();
    debug_init_emulog(); /* Ares channel; never physical timing evidence. */
    sc64aux_init(NULL);
    rsp_init();
    init_data();
    dom1_control();
    debugf("T64CPU,START,build=%s,ticks_per_sec=%u,reps=%u,pi_bytes=%u,sp_dma_bytes=%u,dom1_fast=5/4/15/0,dom1_control=5/5/15/1,"
           "src=%08" PRIx32 ",dst=%08" PRIx32 ",spring=%08" PRIx32 ",pibuf=%08" PRIx32 "\n",
           T64_BUILD_SHA, (unsigned)TICKS_PER_SECOND, REPS, PI_BYTES, SP_DMA_BYTES,
           (uint32_t)PhysicalAddr(srcbuf), (uint32_t)PhysicalAddr(dst), (uint32_t)PhysicalAddr(spring), (uint32_t)PhysicalAddr(pibuf));
    for (unsigned r = 0; r < NROWS; r++)
        debugf("T64CPU,ROW,id=%u,name=%s,bytes=%" PRIu32 ",desc=%s\n", r, rows[r].name, rows[r].bytes, rows[r].desc);

    static const unsigned order[NCOND] = {C_SOLO, C_SP, C_SP_COMPUTE, C_PI, C_PISP};
    for (unsigned oi = 0; oi < NCOND; oi++) {
        const unsigned c = order[oi];
        t64_status_update(&(t64_status_data){.phase = cname[c], .token = oi, .tokens = NCOND});
        if (c == C_SP || c == C_SP_COMPUTE || c == C_PISP) rsp_start(c == C_SP_COMPUTE);
        for (unsigned r = 0; r < NROWS; r++) {
            if (r == ROW_CART && (c == C_PI || c == C_PISP)) continue;  /* run last, see below */
            run_block(r, c, 0);
        }
        if (c == C_SP || c == C_SP_COMPUTE || c == C_PISP) rsp_stop();
        debugf("T64CPU,COND_DONE,cond=%s,fail=%u\n", cname[c], g_fail);
    }
    /* CPU reads of PI space while a PI DMA is in flight share the PI bus; the
     * result is architecturally a conflict.  Run it last so earlier rows are
     * already logged; data mismatches here are reported, not failures. */
    run_block(ROW_CART, C_PI, 1);
    rsp_start(0);
    run_block(ROW_CART, C_PISP, 1);
    rsp_stop();
    debugf("T64CPU,DONE,ok=%d,fail=%u,conflict_bad=%u,expected_invalid=%u\n", g_fail == 0, g_fail, g_conflict_bad, g_expected_invalid);
#if STEP9_SUSTAINED
    step9_sustained();
#endif
    for (;;) { sc64aux_poll(); wait_ms(10); }
}
