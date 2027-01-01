/*
 * SD -> SC64-BRAM async read overlapped with the PI weight stream (read-only SD).
 *
 * Raw SC64 command interface (SECTOR_SET 'I' + SD_READ 's' into the 8 KiB BRAM
 * buffer at 0x1FFE0000) is issued without waiting, so the MCU's SD transfer can
 * run while a PI DMA streams weights from cart SDRAM. No SD_WRITE is ever issued.
 * All SC64 register access happens only with the PI idle and IRQs masked, under
 * libcart's DOM1 timing, and DOM1 is restored to 5/5/15/1 and read back each time.
 * No debugf inside any window: libdragon's USB log shares the BRAM buffer.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <libdragon.h>
#include "../common/t64_pwd0.h"
#include <libcart/cart.h>
#include <malloc.h>

#include "../crash_recovery.h"
#include "../sd_probe_geometry.h"
#include "../common/t64_status.h"

#define TPS 46875000u
#define SD_LBA_MIN 8192u
#define SD_LBA_MAX 524288u
#define SD_LBA_SPAN (SD_LBA_MAX - SD_LBA_MIN + 1u)
#define SD_GEOMETRY_LAST_LBA (SD_LBA_MAX + 256u)
#define TIMEOUT_TICKS (2u * TPS)

#define SC_BASE   0x1FFF0000u
#define SC_STATUS (SC_BASE + 0x00u)
#define SC_DATA0  (SC_BASE + 0x04u)
#define SC_DATA1  (SC_BASE + 0x08u)
#define SC_BUF    0x1FFE0000u
#define SC_BUSY   0x80000000u
#define SC_ERR    0x40000000u
#define SC_SD_SECTOR_SET 'I'
#define SC_SD_READ       's'
#define SC_SLOTS 16u

#define PIR_STATUS (*(volatile uint32_t *)0xA4600010u)
#define PIR_LAT (*(volatile uint32_t *)0xA4600014u)
#define PIR_PWD (*(volatile uint32_t *)0xA4600018u)
#define PIR_PGS (*(volatile uint32_t *)0xA460001Cu)
#define PIR_RLS (*(volatile uint32_t *)0xA4600020u)

#define CART 0x10000000u
#define CHUNK 65536u
#define CONTIG_OFF 0x03E00000u            /* 16 x 64 KiB, ends at SD staging 0x03F00000 */
#define WIN_OFF 0x00800000u               /* scatter window: 48 MiB, ROM is < 1 MiB */
#define WIN_CHUNKS 768u
#define STAGING 0x13F00000u
#define TOKEN_CHUNKS 16u
#define TOKEN_READS 8u
#define PAIRS 50u
#define N_BLOCK 200u
#define N_ASYNC 200u
#define N_DMA 200u
#define N_OVL 200u
#define N_COPY 100u
#define N_SDRAM 20u

#ifndef T64_ROM_BUILD_ID
#define T64_ROM_BUILD_ID "sd-pi-overlap-v1"
#endif

enum { SEED_C0 = 0x5436F100u, SEED_C1, SEED_C3_4K, SEED_C3_16K, SEED_C3_64K,
       SEED_C4_CONTIG, SEED_C4_SCATTER, SEED_C5, SEED_C6 };

static uint32_t prng_state;
static uint32_t slow_dom1[4];             /* ROM-header timing captured at boot */
static uint32_t dom1_bad;                 /* DOM1 read-back mismatches */
static uint32_t crc_table[256];
static uint32_t ref_contig[3][TOKEN_CHUNKS];  /* [4K,16K,64K prefix][chunk] */
static uint32_t ref_c4_contig[TOKEN_CHUNKS];
static uint32_t ref_c4_scatter[PAIRS][TOKEN_CHUNKS];
static uint32_t scatter_off[PAIRS][TOKEN_CHUNKS];
static uint8_t *wbuf[TOKEN_CHUNKS];       /* cached, 64 KiB each */
static uint8_t *sbuf[TOKEN_READS];        /* per-read 512 B destinations */
static uint8_t *sref;                     /* reference re-read buffer */
static uint8_t *cbuf, *cbuf2;             /* 4 KiB copy buffers */
static uint32_t err_d0, err_d1;
static bool g_pass = true;
static bool g_c6_complete;

static uint32_t prng_next(void)
{
    prng_state = prng_state * 1664525u + 1013904223u;
    return prng_state;
}

static uint32_t random_lba(void)
{
    const uint64_t domain = UINT64_C(1) << 32;
    const uint64_t accepted = domain - (domain % SD_LBA_SPAN);
    uint32_t v;
    do { v = prng_next(); } while ((uint64_t)v >= accepted);
    return SD_LBA_MIN + v % SD_LBA_SPAN;
}

static uint32_t crc32(const uint8_t *p, uint32_t n)
{
    uint32_t c = 0xFFFFFFFFu;
    while (n--) c = crc_table[(c ^ *p++) & 0xFFu] ^ (c >> 8);
    return ~c;
}

/* ---- DOM1 / PI helpers ---- */
static bool pi_idle(void)
{
    uint32_t t0 = TICKS_READ();
    while (PIR_STATUS & 3u)
        if (TICKS_READ() - t0 > TIMEOUT_TICKS) return false;
    return true;
}

static bool dom1_set(uint32_t lat, uint32_t pwd, uint32_t pgs, uint32_t rls)
{
    if (pwd == 0u) return t64_pwd0_enable_or_boot();
    PIR_LAT = lat; PIR_PWD = pwd; PIR_PGS = pgs; PIR_RLS = rls;
    return true;
}

static bool dom1_fast_ok(void)
{
    return PIR_LAT == 40u && PIR_PWD == 0u && PIR_PGS == 15u && PIR_RLS == 0u;
}

/* libcart sc_init sets __cart_dom1 = 0x802F0C05: LAT 5, PWD 0x0C, PGS 0xF, RLS 2. */
static bool acs_get(void)
{
    if (!pi_idle()) return false;
    dom1_set(5u, 0x0Cu, 15u, 2u);
    return true;
}

static void acs_rel(void)
{
    (void)pi_idle();
    dom1_set(40u, 0u, 15u, 0u);
    if (!dom1_fast_ok()) dom1_bad++;
}

/* ---- raw async SC64 interface ---- */
static bool sc_wait_clear(uint32_t *status)
{
    uint32_t t0 = TICKS_READ();
    uint32_t s;
    while ((s = io_read(SC_STATUS)) & SC_BUSY)
        if (TICKS_READ() - t0 > TIMEOUT_TICKS) { *status = s; return false; }
    *status = s;
    return true;
}

typedef struct { uint32_t t_set, t_issue, t_all; } issue_t;

/* Returns 0 ok, -1 timeout/PI hang, -2 ERROR bit (err_d0/err_d1 set), -3 issued while busy. */
static int sc_issue_to(uint32_t lba, uint32_t dst, uint32_t count, issue_t *it)
{
    uint32_t st;
    int rc = 0;
    disable_interrupts();
    if (!acs_get()) { enable_interrupts(); return -1; }
    uint32_t t0 = TICKS_READ();
    if (io_read(SC_STATUS) & SC_BUSY) { rc = -3; goto out; }
    io_write(SC_DATA0, lba);
    io_write(SC_STATUS, SC_SD_SECTOR_SET);
    if (!sc_wait_clear(&st)) { rc = -1; goto out; }
    uint32_t t1 = TICKS_READ();
    if (st & SC_ERR) { err_d0 = io_read(SC_DATA0); err_d1 = io_read(SC_DATA1); rc = -2; goto out; }
    io_write(SC_DATA0, dst);
    io_write(SC_DATA1, count);
    io_write(SC_STATUS, SC_SD_READ);
    uint32_t t2 = TICKS_READ();
    if (it) { it->t_set = t1 - t0; it->t_issue = t2 - t1; it->t_all = t2 - t0; }
out:
    acs_rel();
    enable_interrupts();
    return rc;
}

static int sc_issue(uint32_t lba, uint32_t slot, issue_t *it)
{
    return sc_issue_to(lba, SC_BUF + 512u * slot, 1u, it);
}

/* 0 busy, 1 done, -1 hang, -2 ERROR (err_d0/err_d1 set). */
static int sc_poll(void)
{
    disable_interrupts();
    if (!acs_get()) { enable_interrupts(); return -1; }
    uint32_t s = io_read(SC_STATUS);
    int rc = (s & SC_BUSY) ? 0 : 1;
    if (rc == 1 && (s & SC_ERR)) {
        err_d0 = io_read(SC_DATA0); err_d1 = io_read(SC_DATA1); rc = -2;
    }
    acs_rel();
    enable_interrupts();
    return rc;
}

/* Spin sc_poll until done; counts polls. */
static int sc_wait(uint32_t *polls)
{
    uint32_t t0 = TICKS_READ();
    uint32_t n = 0;
    int rc;
    while ((rc = sc_poll()) == 0) {
        n++;
        if (TICKS_READ() - t0 > TIMEOUT_TICKS) { rc = -1; break; }
    }
    if (polls) *polls = n;
    return rc;
}

/* PI DMA BRAM -> RDRAM, then invalidate. slow = ROM-header timing. */
static bool sc_copy(uint8_t *dst, uint32_t slot0, uint32_t nslots, bool slow)
{
    uint32_t bytes = 512u * nslots;
    if (!pi_idle()) return false;
    if (slow) dom1_set(slow_dom1[0], slow_dom1[1], slow_dom1[2], slow_dom1[3]);
    dma_read_raw_async(dst, SC_BUF + 512u * slot0, bytes);
    dma_wait();
    if (slow) {
        if (!dom1_set(40u, 0u, 15u, 0u)) dom1_bad++;
        if (!dom1_fast_ok()) dom1_bad++;
    }
    data_cache_hit_invalidate(dst, bytes);
    return true;
}

static inline void wdma_start(uint8_t *dst, uint32_t cart_off, uint32_t bytes)
{
    dma_read_raw_async(dst, CART + cart_off, bytes);
}

static void wbuf_invalidate(uint32_t nbufs, uint32_t bytes)
{
    for (uint32_t i = 0; i < nbufs; ++i)
        data_cache_hit_invalidate(wbuf[i], bytes);
}

/* Today's path, outside any window (reference re-read). */
static bool ref_read(uint32_t lba)
{
    return cart_card_rd_dram(sref, lba, 1u) == 0;
}

static void log_err(const char *case_name, uint32_t idx, const char *what, int rc)
{
    g_pass = false;
    debugf("T64BENCH,OVL_ERROR,case=%s,idx=%lu,what=%s,rc=%d,data0=0x%08lX,data1=0x%08lX\n",
           case_name, (unsigned long)idx, what, rc,
           (unsigned long)err_d0, (unsigned long)err_d1);
}

static void case_begin(const char *name, uint32_t n, uint32_t seed)
{
    prng_state = seed;
    debugf("T64BENCH,OVL_CASE,case=%s,n=%lu,seed=0x%08lX\n", name,
           (unsigned long)n, (unsigned long)seed);
}

static void case_end(const char *name, uint32_t done, uint32_t integ_bad)
{
    debugf("T64BENCH,OVL_SUMMARY,case=%s,done=%lu,integ_fail=%lu\n", name,
           (unsigned long)done, (unsigned long)integ_bad);
}

#define D(x) ((unsigned long)(x))

/* ---- C0 BLOCK ---- */
static bool run_c0(void)
{
    const char *cn = "C0_BLOCK";
    uint32_t bad = 0, i;
    case_begin(cn, N_BLOCK, SEED_C0);
    for (i = 0; i < N_BLOCK; ++i) {
        uint32_t lba = random_lba();
        uint32_t d0 = dom1_bad;
        uint32_t t0 = TICKS_READ();
        int rc = cart_card_rd_dram(sbuf[0], lba, 1u);
        uint32_t t = TICKS_READ() - t0;
        if (rc) { log_err(cn, i, "cart_card_rd_dram", rc); return false; }
        bool ok = ref_read(lba) && !memcmp(sbuf[0], sref, 512);
        bad += !ok;
        debugf("T64BENCH,OVL_TRIAL,case=%s,idx=%lu,lba=%lu,total_ticks=%lu,integ=%u,dom1=%u\n",
               cn, D(i), D(lba), D(t), ok, dom1_bad == d0);
    }
    case_end(cn, i, bad);
    return true;
}

/* ---- C1 ASYNC_ALONE ---- */
static bool run_c1(void)
{
    const char *cn = "C1_ASYNC_ALONE";
    uint32_t bad = 0, i;
    case_begin(cn, N_ASYNC, SEED_C0 + 1u);
    for (i = 0; i < N_ASYNC; ++i) {
        uint32_t lba = random_lba();
        uint32_t d0 = dom1_bad;
        issue_t it;
        uint32_t t0 = TICKS_READ();
        int rc = sc_issue(lba, 0u, &it);
        if (rc) { log_err(cn, i, "issue", rc); return false; }
        uint32_t t1 = TICKS_READ();
        uint32_t polls;
        rc = sc_wait(&polls);
        if (rc != 1) { log_err(cn, i, "wait", rc); return false; }
        uint32_t t2 = TICKS_READ();
        if (!sc_copy(cbuf, 0u, 1u, false)) { log_err(cn, i, "copy", -1); return false; }
        uint32_t t3 = TICKS_READ();
        bool ok = ref_read(lba) && !memcmp(cbuf, sref, 512);
        bad += !ok;
        debugf("T64BENCH,OVL_TRIAL,case=%s,idx=%lu,lba=%lu,set_ticks=%lu,issue_ticks=%lu"
               ",issue_all_ticks=%lu,busy_ticks=%lu,copy_ticks=%lu,total_ticks=%lu,polls=%lu"
               ",integ=%u,dom1=%u\n", cn, D(i), D(lba), D(it.t_set), D(it.t_issue),
               D(t1 - t0), D(t2 - t1), D(t3 - t2), D(t3 - t0), D(polls), ok, dom1_bad == d0);
    }
    case_end(cn, i, bad);
    return true;
}

/* ---- C2 / C3 ---- */
static bool crc_ok(uint32_t chunk, uint32_t size_idx, uint32_t bytes)
{
    return crc32(wbuf[0], bytes) == ref_contig[size_idx][chunk];
}

static bool run_c2(const char *cn, uint32_t size_idx, uint32_t bytes, uint32_t seed)
{
    uint32_t bad = 0, i;
    case_begin(cn, N_DMA, seed);
    for (i = 0; i < N_DMA; ++i) {
        uint32_t chunk = i % TOKEN_CHUNKS;
        uint32_t d0 = dom1_bad;
        if (!pi_idle()) { log_err(cn, i, "pi_idle", -1); return false; }
        uint32_t t0 = TICKS_READ();
        wdma_start(wbuf[0], CONTIG_OFF + chunk * CHUNK, bytes);
        dma_wait();
        uint32_t t = TICKS_READ() - t0;
        wbuf_invalidate(1, bytes);
        bool ok = crc_ok(chunk, size_idx, bytes);
        bad += !ok;
        debugf("T64BENCH,OVL_TRIAL,case=%s,idx=%lu,chunk=%lu,dma_ticks=%lu,total_ticks=%lu"
               ",integ=%u,dom1=%u\n", cn, D(i), D(chunk), D(t), D(t), ok, dom1_bad == d0);
    }
    case_end(cn, i, bad);
    return true;
}

static bool run_c3(const char *cn, uint32_t size_idx, uint32_t bytes, uint32_t seed)
{
    uint32_t bad = 0, i;
    case_begin(cn, N_OVL, seed);
    for (i = 0; i < N_OVL; ++i) {
        uint32_t chunk = i % TOKEN_CHUNKS;
        uint32_t lba = random_lba();
        uint32_t d0 = dom1_bad;
        issue_t it;
        uint32_t t0 = TICKS_READ();
        int rc = sc_issue(lba, 0u, &it);
        if (rc) { log_err(cn, i, "issue", rc); return false; }
        if (!pi_idle()) { log_err(cn, i, "pi_idle", -1); return false; }
        uint32_t t1 = TICKS_READ();
        wdma_start(wbuf[0], CONTIG_OFF + chunk * CHUNK, bytes);
        dma_wait();
        uint32_t t2 = TICKS_READ();
        int first = sc_poll();            /* 0 = still busy after the DMA */
        uint32_t t3 = TICKS_READ();
        if (first < 0) { log_err(cn, i, "poll", first); return false; }
        uint32_t polls = 0;
        if (first == 0) {
            rc = sc_wait(&polls);
            if (rc != 1) { log_err(cn, i, "wait", rc); return false; }
        }
        uint32_t t4 = TICKS_READ();
        if (!sc_copy(cbuf, 0u, 1u, false)) { log_err(cn, i, "copy", -1); return false; }
        uint32_t t5 = TICKS_READ();
        wbuf_invalidate(1, bytes);
        bool ok = crc_ok(chunk, size_idx, bytes);
        bool sec = ref_read(lba) && !memcmp(cbuf, sref, 512);
        bad += !(ok && sec);
        debugf("T64BENCH,OVL_TRIAL,case=%s,idx=%lu,chunk=%lu,lba=%lu,set_ticks=%lu"
               ",issue_ticks=%lu,issue_all_ticks=%lu,dma_ticks=%lu,first_poll_ticks=%lu"
               ",busy_at_first_poll=%u,extra_spin_ticks=%lu,polls=%lu,copy_ticks=%lu"
               ",total_ticks=%lu,crc_ok=%u,sector_ok=%u,integ=%u,dom1=%u\n",
               cn, D(i), D(chunk), D(lba), D(it.t_set), D(it.t_issue), D(t1 - t0),
               D(t2 - t1), D(t3 - t2), first == 0, D(t4 - t3), D(polls), D(t5 - t4),
               D(t5 - t0), ok, sec, ok && sec, dom1_bad == d0);
    }
    case_end(cn, i, bad);
    return true;
}

/* ---- C4 TOKEN8 ---- */
typedef struct {
    uint32_t total, drain, issued_in_overlap, polls_busy, copy;
    bool dma_ok;
} tok_t;

static const uint32_t *g_offs;
static const uint32_t *g_refs;
static uint32_t g_lba[TOKEN_READS];

static bool token_serial(tok_t *r)
{
    memset(r, 0, sizeof *r);
    if (!pi_idle()) return false;
    uint32_t t0 = TICKS_READ();
    for (uint32_t c = 0; c < TOKEN_CHUNKS; ++c) {
        if (c < TOKEN_READS &&
            cart_card_rd_dram(sbuf[c], g_lba[c], 1u) != 0) return false;
        wdma_start(wbuf[c], g_offs[c], CHUNK);
        dma_wait();
    }
    r->total = TICKS_READ() - t0;
    return true;
}

static bool token_overlap(tok_t *r)
{
    memset(r, 0, sizeof *r);
    uint32_t next = 0;           /* next read to issue */
    bool inflight = false;
    if (!pi_idle()) return false;
    uint32_t t0 = TICKS_READ();
    for (uint32_t c = 0; c < TOKEN_CHUNKS; ++c) {
        if (inflight) {
            int p = sc_poll();
            if (p < 0) return false;
            if (p == 0) r->polls_busy++;
            else inflight = false;
        }
        if (!inflight && next < TOKEN_READS) {
            if (sc_issue(g_lba[next], next, NULL) != 0) return false;
            next++; inflight = true; r->issued_in_overlap++;
        }
        if (!pi_idle()) return false;
        wdma_start(wbuf[c], g_offs[c], CHUNK);
        dma_wait();
    }
    uint32_t t1 = TICKS_READ();
    for (;;) {                   /* drain the rest */
        if (inflight) {
            if (sc_wait(NULL) != 1) return false;
            inflight = false;
        }
        if (next >= TOKEN_READS) break;
        if (sc_issue(g_lba[next], next, NULL) != 0) return false;
        next++; inflight = true;
    }
    uint32_t t2 = TICKS_READ();
    if (!sc_copy(cbuf, 0u, TOKEN_READS, false)) return false;
    uint32_t t3 = TICKS_READ();
    r->drain = t2 - t1; r->copy = t3 - t2; r->total = t3 - t0;
    return true;
}

static uint32_t token_check(bool overlap, uint32_t *crc_bad, uint32_t *sec_bad)
{
    wbuf_invalidate(TOKEN_CHUNKS, CHUNK);
    *crc_bad = 0; *sec_bad = 0;
    for (uint32_t c = 0; c < TOKEN_CHUNKS; ++c)
        *crc_bad += crc32(wbuf[c], CHUNK) != g_refs[c];
    for (uint32_t j = 0; j < TOKEN_READS; ++j) {
        const uint8_t *got = overlap ? cbuf + 512u * j : sbuf[j];
        *sec_bad += !(ref_read(g_lba[j]) && !memcmp(got, sref, 512));
    }
    return *crc_bad + *sec_bad;
}

static bool run_c4(const char *cn, bool scatter, uint32_t seed)
{
    uint32_t bad = 0, i;
    case_begin(cn, PAIRS, seed);
    for (i = 0; i < PAIRS; ++i) {
        for (uint32_t j = 0; j < TOKEN_READS; ++j) g_lba[j] = random_lba();
        if (scatter) {
            g_offs = scatter_off[i]; g_refs = ref_c4_scatter[i];
        } else {
            static uint32_t contig_offs[TOKEN_CHUNKS];
            for (uint32_t c = 0; c < TOKEN_CHUNKS; ++c) contig_offs[c] = CONTIG_OFF + c * CHUNK;
            g_offs = contig_offs; g_refs = ref_c4_contig;
        }
        tok_t ser, ov;
        uint32_t cb[2], sb[2];
        uint32_t d0 = dom1_bad;
        bool serial_first = (i & 1u) == 0;
        for (uint32_t k = 0; k < 2; ++k) {
            bool do_serial = (k == 0) == serial_first;
            bool ok = do_serial ? token_serial(&ser) : token_overlap(&ov);
            if (!ok) { log_err(cn, i, do_serial ? "serial" : "overlap", -1); return false; }
            token_check(!do_serial, &cb[do_serial ? 0 : 1], &sb[do_serial ? 0 : 1]);
        }
        bool ok = !(cb[0] | cb[1] | sb[0] | sb[1]);
        bad += !ok;
        debugf("T64BENCH,OVL_TRIAL,case=%s,idx=%lu,first=%c,serial_ticks=%lu,overlap_ticks=%lu"
               ",overlap_drain_ticks=%lu,overlap_copy_ticks=%lu,overlap_issued_in_stream=%lu"
               ",overlap_polls_busy=%lu,serial_crc_bad=%lu,overlap_crc_bad=%lu"
               ",serial_sector_bad=%lu,overlap_sector_bad=%lu,integ=%u,dom1=%u\n",
               cn, D(i), serial_first ? 'S' : 'O', D(ser.total), D(ov.total), D(ov.drain),
               D(ov.copy), D(ov.issued_in_overlap), D(ov.polls_busy), D(cb[0]), D(cb[1]),
               D(sb[0]), D(sb[1]), ok, dom1_bad == d0);
    }
    case_end(cn, i, bad);
    return true;
}

/* ---- C5 COPY_TIMING ---- */
static bool run_c5(void)
{
    const char *cn = "C5_COPY_TIMING";
    uint32_t bad = 0, i;
    case_begin(cn, N_COPY, SEED_C5);
    for (i = 0; i < N_COPY; ++i) {
        uint32_t lba = random_lba();
        uint32_t d0 = dom1_bad;
        if (cart_card_rd_dram(cbuf2, lba, 8u) != 0) { log_err(cn, i, "stage", -1); return false; }
        uint32_t tt[2], tbad = 0;
        bool slow_first = i & 1u;
        for (uint32_t k = 0; k < 2; ++k) {
            bool slow = (k == 0) == slow_first;
            memset(cbuf, 0, 4096u);
            data_cache_hit_writeback_invalidate(cbuf, 4096u);
            uint32_t t0 = TICKS_READ();
            if (!sc_copy(cbuf, 0u, 8u, slow)) { log_err(cn, i, "copy", -1); return false; }
            tt[slow] = TICKS_READ() - t0;
            if (memcmp(cbuf, cbuf2, 4096u)) tbad++;
        }
        bad += tbad != 0;
        bool ok = tbad == 0;
        debugf("T64BENCH,OVL_TRIAL,case=%s,idx=%lu,lba=%lu,fast_ticks=%lu,slow_ticks=%lu"
               ",integ=%u,dom1=%u\n", cn, D(i), D(lba), D(tt[0]), D(tt[1]), ok, dom1_bad == d0);
    }
    case_end(cn, i, bad);
    if (bad) g_pass = false;
    return true;
}

/* ---- C6 SDRAM_TARGET (exploratory; errors are data) ---- */
static void c6_trial(const char *cn, uint32_t i, bool overlap, uint32_t lba, bool *stop)
{
    issue_t it;
    err_d0 = err_d1 = 0;
    if (!pi_idle()) { *stop = true; return; }
    /* pre-image of staging to distinguish "landed" from stale */
    dma_read_raw_async(cbuf2, STAGING, 512u); dma_wait();
    data_cache_hit_invalidate(cbuf2, 512u);
    uint32_t t0 = TICKS_READ();
    int rc = sc_issue_to(lba, STAGING, 1u, &it);
    uint32_t t1 = TICKS_READ(), dma_ticks = 0;
    int poll = 0, first = 0;
    uint32_t polls = 0, t3 = t1;
    if (rc == 0) {
        if (overlap) {
            wdma_start(wbuf[0], CONTIG_OFF, CHUNK);
            dma_wait();
            dma_ticks = TICKS_READ() - t1;
        }
        uint32_t t2 = TICKS_READ();
        first = sc_poll();
        t3 = TICKS_READ();
        (void)t2;
        poll = first;
        if (first == 0) poll = sc_wait(&polls);
    }
    uint32_t t4 = TICKS_READ();
    bool landed = false, same_as_pre = false;
    if (rc == 0 && poll == 1) {
        memcpy(cbuf, cbuf2, 512u);
        if (pi_idle()) {
            dma_read_raw_async(cbuf2, STAGING, 512u); dma_wait();
            data_cache_hit_invalidate(cbuf2, 512u);
            same_as_pre = !memcmp(cbuf, cbuf2, 512u);
            landed = ref_read(lba) && !memcmp(cbuf2, sref, 512u);
        }
    }
    if (rc == -1 || poll == -1) *stop = true;
    debugf("T64BENCH,OVL_TRIAL,case=%s,idx=%lu,lba=%lu,issue_rc=%d,poll_rc=%d,first_poll_busy=%u"
           ",polls=%lu,err_data0=0x%08lX,err_data1=0x%08lX,issue_ticks=%lu,dma_ticks=%lu"
           ",first_poll_ticks=%lu,complete_ticks=%lu,landed=%u,same_as_pre=%u,integ=1,dom1=%u\n",
           cn, D(i), D(lba), rc, poll, first == 0, D(polls), D(err_d0), D(err_d1),
           D(t1 - t0), D(dma_ticks), D(t3 - t1), D(t4 - t0), landed, same_as_pre,
           dom1_fast_ok());
}

static bool run_c6(void)
{
    static const char *names[2] = {"C6_SDRAM_TARGET_ALONE", "C6_SDRAM_TARGET_OVERLAP"};
    for (uint32_t v = 0; v < 2; ++v) {
        bool stop = false;
        uint32_t i;
        case_begin(names[v], N_SDRAM, SEED_C6 + v);
        for (i = 0; i < N_SDRAM && !stop; ++i)
            c6_trial(names[v], i, v == 1, random_lba(), &stop);
        case_end(names[v], i, 0);
        if (stop) {
            debugf("T64BENCH,OVL_ERROR,case=%s,idx=%lu,what=c6_hang_or_timeout,rc=-1,data0=0x0,data1=0x0\n",
                   names[v], D(i));
            return false;
        }
    }
    return true;
}

/* ---- boot: buffers, reference CRCs ---- */
static void crc_init(void)
{
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int k = 0; k < 8; ++k) c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
        crc_table[i] = c;
    }
}

/* Reference CRC of a cart SDRAM range, ROM-header (slow) DOM1 timing. */
static bool ref_crc(uint32_t cart_off, uint32_t *out)
{
    if (!pi_idle()) return false;
    dom1_set(slow_dom1[0], slow_dom1[1], slow_dom1[2], slow_dom1[3]);
    data_cache_hit_writeback_invalidate(wbuf[0], CHUNK);
    dma_read_raw_async(wbuf[0], CART + cart_off, CHUNK);
    dma_wait();
    dom1_set(40u, 0u, 15u, 0u);
    data_cache_hit_invalidate(wbuf[0], CHUNK);
    *out = crc32(wbuf[0], CHUNK);
    return dom1_fast_ok();
}

static bool boot_refs(void)
{
    static const uint32_t sizes[3] = {4096u, 16384u, CHUNK};
    uint32_t t0 = TICKS_READ();
    for (uint32_t c = 0; c < TOKEN_CHUNKS; ++c) {
        uint32_t crc;
        if (!ref_crc(CONTIG_OFF + c * CHUNK, &crc)) return false;
        ref_c4_contig[c] = crc;
        for (uint32_t s = 0; s < 3; ++s) ref_contig[s][c] = crc32(wbuf[0], sizes[s]);
    }
    /* scatter offsets come from a dedicated stream so refs match the case's draws */
    uint32_t st = 0x5436F1A0u;
    for (uint32_t i = 0; i < PAIRS; ++i)
        for (uint32_t c = 0; c < TOKEN_CHUNKS; ++c) {
            st = st * 1664525u + 1013904223u;
            scatter_off[i][c] = WIN_OFF + ((st >> 8) % WIN_CHUNKS) * CHUNK;
            if (!ref_crc(scatter_off[i][c], &ref_c4_scatter[i][c])) return false;
        }
    debugf("T64BENCH,OVL_REFS,contig_chunks=%lu,scatter_chunks=%lu,ticks=%lu,scatter_seed=0x5436F1A0\n",
           D(TOKEN_CHUNKS), D(PAIRS * TOKEN_CHUNKS), D(TICKS_READ() - t0));
    return true;
}

static bool run_probe(void)
{
    slow_dom1[0] = PIR_LAT; slow_dom1[1] = PIR_PWD; slow_dom1[2] = PIR_PGS; slow_dom1[3] = PIR_RLS;
    debugf("META,schema=1,kind=sd_pi_overlap_probe,build_id=%s,ticks_per_second=%lu"
           ",ticks_class=CP0_COUNT,sd_lba_min=%lu,sd_lba_max=%lu,sd_path=raw_sc64_bram"
           ",acs_dom1=5/12/15/2,fast_dom1=5/5/15/1,slow_dom1=%lu/%lu/%lu/%lu"
           ",contig_off=0x%08lX,win_off=0x%08lX,win_chunks=%lu,staging=0x%08lX,read_only=1"
           ",n_block=%lu,n_async=%lu,n_dma=%lu,n_ovl=%lu,pairs=%lu,n_copy=%lu,n_sdram=%lu\n",
           T64_ROM_BUILD_ID, D(TPS), D(SD_LBA_MIN), D(SD_LBA_MAX), D(slow_dom1[0]),
           D(slow_dom1[1]), D(slow_dom1[2]), D(slow_dom1[3]), D(CONTIG_OFF), D(WIN_OFF),
           D(WIN_CHUNKS), D(STAGING), D(N_BLOCK), D(N_ASYNC), D(N_DMA), D(N_OVL), D(PAIRS),
           D(N_COPY), D(N_SDRAM));
    debugf("STATUS,sd_read_only,enabled\n");

    int rc = cart_init();
    if (rc != 0 || cart_type != CART_SC) {
        debugf("STATUS,cart_init,failed,code=%d,cart_type=%d\n", rc, cart_type);
        return false;
    }
    if (cart_size < 0x03F00000u + 0x10000u) {
        debugf("STATUS,cart_size,failed,cart_size=%lu\n", D(cart_size));
        return false;
    }
    rc = cart_card_init();
    if (rc != 0) { debugf("STATUS,sd_card_init,failed,code=%d\n", rc); return false; }
    debugf("STATUS,sd_card_init,ok\n");

    crc_init();
    for (uint32_t i = 0; i < TOKEN_CHUNKS; ++i) wbuf[i] = memalign(64, CHUNK);
    for (uint32_t i = 0; i < TOKEN_READS; ++i) sbuf[i] = memalign(64, 512u);
    sref = memalign(64, 512u); cbuf = memalign(64, 4096u); cbuf2 = memalign(64, 4096u);
    for (uint32_t i = 0; i < TOKEN_CHUNKS; ++i)
        if (!wbuf[i]) { debugf("STATUS,buffer_alloc,failed\n"); return false; }
    if (!sref || !cbuf || !cbuf2) { debugf("STATUS,buffer_alloc,failed\n"); return false; }
    for (uint32_t i = 0; i < TOKEN_READS; ++i)
        if (!sbuf[i]) { debugf("STATUS,buffer_alloc,failed\n"); return false; }

    if (cart_card_rd_dram(cbuf, 0u, 1u) != 0) { debugf("STATUS,sd_geometry,failed,lba0_read=1\n"); return false; }
    t64_sd_geometry_t g;
    if (!t64_sd_geometry_from_sector0(cbuf, SD_LBA_MIN, SD_GEOMETRY_LAST_LBA, &g)) {
        debugf("STATUS,sd_geometry,failed,range_not_covered=1\n");
        return false;
    }
    debugf("STATUS,sd_geometry,validated\n");

    if (!boot_refs()) { debugf("STATUS,boot_refs,failed\n"); return false; }
    dom1_set(40u, 0u, 15u, 0u);
    debugf("STATUS,pi_timing_set,lat=40,pwd=0,pgs=15,rls=0\n");

    bool ok = run_c0() && run_c1()
        && run_c2("C2_DMA_ALONE_4K", 0, 4096u, SEED_C1 + 1u)
        && run_c2("C2_DMA_ALONE_16K", 1, 16384u, SEED_C1 + 2u)
        && run_c2("C2_DMA_ALONE_64K", 2, CHUNK, SEED_C1 + 3u)
        && run_c3("C3_OVERLAP_BRAM_4K", 0, 4096u, SEED_C3_4K)
        && run_c3("C3_OVERLAP_BRAM_16K", 1, 16384u, SEED_C3_16K)
        && run_c3("C3_OVERLAP_BRAM_64K", 2, CHUNK, SEED_C3_64K)
        && run_c4("C4_TOKEN8_contig", false, SEED_C4_CONTIG)
        && run_c4("C4_TOKEN8_scatter", true, SEED_C4_SCATTER)
        && run_c5();
    g_c6_complete = ok && run_c6();
    dom1_set(slow_dom1[0], slow_dom1[1], slow_dom1[2], slow_dom1[3]);
    return ok;
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("sd_pi_overlap_probe", T64_BUILD_SHA);
    if (!debug_init_usblog())
        return 1;
    debugf("T64BENCH,OVERLAP_BEGIN,1\n");
    bool ok = run_probe();
    bool pass = ok && g_pass && dom1_bad == 0;
    debugf("T64BENCH,OVERLAP_DONE,pass=%u,dom1_bad=%lu,c6_complete=%u\n", pass, D(dom1_bad),
           g_c6_complete);
    return pass ? 0 : 1;
}
