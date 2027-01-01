/*
 * SD_READ into cart-SDRAM staging (0x3900000 and up): busy time vs request size,
 * landed-bytes CRC vs libcart cart_card_rd_dram, and PI SDRAM->RDRAM at 256 KiB.
 * Read-only SD: SECTOR_SET 'I' + SD_READ 's' only, never SD_WRITE.
 * Raw SC64 register access only with the PI idle and IRQs masked under libcart's DOM1
 * timing (same pattern as sd_pi_overlap_probe). No debugf inside an SD_READ window.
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
#define SD_GEOMETRY_LAST_LBA (SD_LBA_MAX + 256u)
#define MAX_SECTORS 2048u
#define TIMEOUT_TICKS (2u * TPS)

#define SC_BASE   0x1FFF0000u
#define SC_STATUS (SC_BASE + 0x00u)
#define SC_DATA0  (SC_BASE + 0x04u)
#define SC_DATA1  (SC_BASE + 0x08u)
#define SC_BUSY   0x80000000u
#define SC_ERR    0x40000000u
#define SC_SD_SECTOR_SET 'I'
#define SC_SD_READ       's'

#define PIR_STATUS (*(volatile uint32_t *)0xA4600010u)
#define PIR_LAT (*(volatile uint32_t *)0xA4600014u)
#define PIR_PWD (*(volatile uint32_t *)0xA4600018u)
#define PIR_PGS (*(volatile uint32_t *)0xA460001Cu)
#define PIR_RLS (*(volatile uint32_t *)0xA4600020u)

#define CART 0x10000000u
#define STAGE_OFF 0x03900000u
#define STAGE_END 0x03FC0000u             /* libcart cart_size is 0x3FE0000: top 128 KiB unusable */
#define SLOT_BYTES 0x40000u               /* 256 KiB */
#define SLOT_SECTORS (SLOT_BYTES / 512u)
#define N_SLOTS ((STAGE_END - STAGE_OFF) / SLOT_BYTES)

#ifndef T64_ROM_BUILD_ID
#define T64_ROM_BUILD_ID "sd-stage-v1"
#endif
#define D(x) ((unsigned long)(x))

static uint32_t prng_state = 0x5436F200u;
static uint32_t slow_dom1[4];
static uint32_t dom1_bad;
static uint32_t crc_table[256];
static uint8_t *ref_buf, *land_buf, *fast_buf;
static uint32_t err_d0, err_d1;
static bool g_pass = true;

static uint32_t prng_next(void)
{
    prng_state = prng_state * 1664525u + 1013904223u;
    return prng_state;
}

static uint32_t random_lba(uint32_t sectors)
{
    uint32_t span = SD_LBA_MAX - sectors - SD_LBA_MIN + 1u;
    return SD_LBA_MIN + (prng_next() >> 8) % span;
}

static void crc_init(void)
{
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int k = 0; k < 8; ++k) c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
        crc_table[i] = c;
    }
}

static uint32_t crc32(const uint8_t *p, uint32_t n)
{
    uint32_t c = 0xFFFFFFFFu;
    while (n--) c = crc_table[(c ^ *p++) & 0xFFu] ^ (c >> 8);
    return ~c;
}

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

static bool acs_get(void)
{
    if (!pi_idle()) return false;
    dom1_set(5u, 0x0Cu, 15u, 2u);
    return true;
}

static void acs_rel(void)
{
    (void)pi_idle();
    if (!dom1_set(40u, 0u, 15u, 0u)) dom1_bad++;
    if (!dom1_fast_ok()) dom1_bad++;
}

static bool sc_wait_clear(uint32_t *status)
{
    uint32_t t0 = TICKS_READ();
    uint32_t s;
    while ((s = io_read(SC_STATUS)) & SC_BUSY)
        if (TICKS_READ() - t0 > TIMEOUT_TICKS) { *status = s; return false; }
    *status = s;
    return true;
}

/* 0 ok, -1 timeout/PI hang, -2 ERROR bit, -3 issued while busy. */
static int sc_issue_to(uint32_t lba, uint32_t dst, uint32_t count, uint32_t *issue_ticks)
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
    if (st & SC_ERR) { err_d0 = io_read(SC_DATA0); err_d1 = io_read(SC_DATA1); rc = -2; goto out; }
    io_write(SC_DATA0, dst);
    io_write(SC_DATA1, count);
    io_write(SC_STATUS, SC_SD_READ);
    *issue_ticks = TICKS_READ() - t0;
out:
    acs_rel();
    enable_interrupts();
    return rc;
}

/* 0 busy, 1 done, -1 hang, -2 ERROR. */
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

static int sc_wait(uint32_t *polls)
{
    uint32_t t0 = TICKS_READ(), n = 0;
    int rc;
    while ((rc = sc_poll()) == 0) {
        n++;
        if (TICKS_READ() - t0 > TIMEOUT_TICKS) { rc = -1; break; }
    }
    *polls = n;
    return rc;
}

/* Reference: libcart in 16-sector requests (today's Falcon path). */
static bool ref_read(uint32_t lba, uint32_t sectors)
{
    for (uint32_t i = 0; i < sectors; i += 16u) {
        uint32_t n = sectors - i < 16u ? sectors - i : 16u;
        if (cart_card_rd_dram(ref_buf + 512u * i, lba + i, n) != 0) return false;
    }
    return true;
}

/* Readback of landed bytes with ROM-header (slow) DOM1 timing, 64 KiB pieces. */
static bool land_read(uint32_t cart_off, uint32_t bytes)
{
    if (!pi_idle()) return false;
    dom1_set(slow_dom1[0], slow_dom1[1], slow_dom1[2], slow_dom1[3]);
    data_cache_hit_writeback_invalidate(land_buf, bytes);
    for (uint32_t o = 0; o < bytes; o += 65536u) {
        uint32_t n = bytes - o < 65536u ? bytes - o : 65536u;
        dma_read_raw_async(land_buf + o, CART + cart_off + o, n);
        dma_wait();
    }
    dom1_set(40u, 0u, 15u, 0u);
    data_cache_hit_invalidate(land_buf, bytes);
    return dom1_fast_ok();
}

/* One staged read. Timing windows hold no debugf. */
static bool stage_trial(const char *cn, uint32_t idx, uint32_t sectors, uint32_t lba,
                        uint32_t slot_off)
{
    uint32_t bytes = sectors * 512u;
    uint32_t fast_bytes = bytes < SLOT_BYTES ? bytes : SLOT_BYTES;
    uint32_t issue = 0, polls = 0;
    err_d0 = err_d1 = 0;
    if (!pi_idle()) return false;
    uint32_t t0 = TICKS_READ();
    int rc = sc_issue_to(lba, CART + slot_off, sectors, &issue);
    int prc = -9;
    if (rc == 0) prc = sc_wait(&polls);
    uint32_t t_busy = TICKS_READ() - t0;
    bool landed = false, fast_ok = false;
    uint32_t fast_ticks = 0;
    if (rc == 0 && prc == 1) {
        /* timed PI SDRAM->RDRAM at fast timing, first 256 KiB */
        data_cache_hit_writeback_invalidate(fast_buf, fast_bytes);
        if (pi_idle()) {
            uint32_t f0 = TICKS_READ();
            dma_read_raw_async(fast_buf, CART + slot_off, fast_bytes);
            dma_wait();
            fast_ticks = TICKS_READ() - f0;
            data_cache_hit_invalidate(fast_buf, fast_bytes);
        }
        landed = land_read(slot_off, bytes) && ref_read(lba, sectors)
            && crc32(land_buf, bytes) == crc32(ref_buf, bytes);
        fast_ok = !memcmp(fast_buf, land_buf, fast_bytes);
    }
    debugf("T64BENCH,STG_TRIAL,case=%s,idx=%lu,sectors=%lu,lba=%lu,slot_off=0x%08lX,issue_rc=%d"
           ",poll_rc=%d,err_data0=0x%08lX,err_data1=0x%08lX,issue_ticks=%lu,busy_all_ticks=%lu"
           ",polls=%lu,fast_dma_bytes=%lu,fast_dma_ticks=%lu,landed=%u,fast_ok=%u,dom1=%u\n",
           cn, D(idx), D(sectors), D(lba), D(slot_off), rc, prc, D(err_d0), D(err_d1), D(issue),
           D(t_busy), D(polls), D(fast_bytes), D(fast_ticks), landed, fast_ok, dom1_fast_ok());
    if (rc != 0 || prc != 1 || !landed || !fast_ok) g_pass = false;
    return rc != -1 && prc != -1;
}

static bool run_stage(uint32_t sectors, uint32_t n)
{
    char cn[24];
    snprintf(cn, sizeof cn, "STAGE_%lu", D(sectors));
    debugf("T64BENCH,STG_CASE,case=%s,n=%lu,sectors=%lu\n", cn, D(n), D(sectors));
    for (uint32_t i = 0; i < n; ++i)
        if (!stage_trial(cn, i, sectors, random_lba(sectors), STAGE_OFF)) return false;
    return true;
}

/* Reference cost: libcart blocking reads, same bytes in 16-sector requests. */
static bool run_libcart(uint32_t sectors, uint32_t n)
{
    char cn[24];
    snprintf(cn, sizeof cn, "LIBCART_%lu", D(sectors));
    debugf("T64BENCH,STG_CASE,case=%s,n=%lu,sectors=%lu\n", cn, D(n), D(sectors));
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t lba = random_lba(sectors);
        uint32_t t0 = TICKS_READ();
        bool ok = ref_read(lba, sectors);
        uint32_t t = TICKS_READ() - t0;
        debugf("T64BENCH,STG_TRIAL,case=%s,idx=%lu,sectors=%lu,lba=%lu,ok=%u,total_ticks=%lu\n",
               cn, D(i), D(sectors), D(lba), ok, D(t));
        if (!ok) { g_pass = false; return false; }
    }
    return true;
}

/* Every 256 KiB slot of 0x3900000-0x3FBFFFF takes an SD_READ and reads back right. */
static bool run_slots(void)
{
    debugf("T64BENCH,STG_CASE,case=SLOTS,n=%lu,sectors=%lu\n", D(N_SLOTS), D(SLOT_SECTORS));
    for (uint32_t k = 0; k < N_SLOTS; ++k)
        if (!stage_trial("SLOTS", k, SLOT_SECTORS, random_lba(SLOT_SECTORS), STAGE_OFF + k * SLOT_BYTES))
            return false;
    return true;
}

/* PI DOM1 PWD sweep: 256 KiB SDRAM->RDRAM at each PWD (LAT 5, PGS 15, RLS 2), CRC of every landing
 * against a read at the SC64 profile 05/0C/0F/02. 4 fills x 5 reps = 20 reps per PWD. */
static bool run_pwd_sweep(void)
{
    static const uint32_t pwds[] = {0u, 12u, 7u, 5u, 4u, 3u, 5u, 4u, 4u, 3u, 3u};
    static const uint32_t rlss[] = {0u, 2u, 2u, 2u, 2u, 2u, 0u, 0u, 1u, 0u, 1u};
    enum { NC = 11 };
    _Static_assert(sizeof(pwds) / sizeof(pwds[0]) == NC, "pwds must have NC entries");
    _Static_assert(sizeof(rlss) / sizeof(rlss[0]) == NC, "rlss must have NC entries");
    debugf("T64BENCH,PWD_SWEEP_PAIRS,");
    for (uint32_t k = 0; k < NC; ++k) debugf("pwd=%lu,rls=%lu ", (unsigned long)pwds[k], (unsigned long)rlss[k]);
    debugf("\n");
    uint32_t bad[NC] = {0}, ticks[NC] = {0}, best[NC] = {0}, n[NC] = {0};
    debugf("T64BENCH,PWD_BOOT,lat=%lu,pwd=%lu,pgs=%lu,rls=%lu\n", D(slow_dom1[0]), D(slow_dom1[1]),
           D(slow_dom1[2]), D(slow_dom1[3]));
    for (uint32_t fill = 0; fill < 4u; ++fill) {
        uint32_t lba = random_lba(SLOT_SECTORS), issue = 0, polls = 0;
        if (sc_issue_to(lba, CART + STAGE_OFF, SLOT_SECTORS, &issue) != 0 || sc_wait(&polls) != 1) return false;
        if (!pi_idle()) return false;
        dom1_set(5u, 0x0Cu, 15u, 2u);
        data_cache_hit_writeback_invalidate(land_buf, SLOT_BYTES);
        dma_read_raw_async(land_buf, CART + STAGE_OFF, SLOT_BYTES);
        dma_wait();
        data_cache_hit_invalidate(land_buf, SLOT_BYTES);
        uint32_t ref = crc32(land_buf, SLOT_BYTES);
        for (uint32_t k = 0; k < NC; ++k) {
            for (uint32_t r = 0; r < 5u; ++r) {
                if (!pi_idle()) return false;
                if (!dom1_set(pwds[k] == 0u ? 40u : 5u, pwds[k], 15u, rlss[k])) bad[k]++;
                data_cache_hit_writeback_invalidate(fast_buf, SLOT_BYTES);
                uint32_t f0 = TICKS_READ();
                dma_read_raw_async(fast_buf, CART + STAGE_OFF, SLOT_BYTES);
                dma_wait();
                uint32_t dt = TICKS_READ() - f0;
                dom1_set(5u, 0x0Cu, 15u, 2u);
                data_cache_hit_invalidate(fast_buf, SLOT_BYTES);
                bool ok = crc32(fast_buf, SLOT_BYTES) == ref;
                if (!ok) bad[k]++;
                ticks[k] += dt; n[k]++;
                if (!best[k] || dt < best[k]) best[k] = dt;
            }
        }
    }
    dom1_set(slow_dom1[0], slow_dom1[1], slow_dom1[2], slow_dom1[3]);
    for (uint32_t k = 0; k < NC; ++k)
        debugf("T64BENCH,PWD_SWEEP,pwd=%lu,lat=%lu,pgs=15,rls=%lu,reps=%lu,crc_bad=%lu,mean_ticks=%lu,best_ticks=%lu,bytes=%lu\n",
               D(pwds[k]), D(pwds[k] == 0u ? 40u : 5u), D(rlss[k]), D(n[k]), D(bad[k]), D(ticks[k] / n[k]), D(best[k]), D(SLOT_BYTES));
    for (uint32_t k = 0; k < NC; ++k) if (bad[k] && pwds[k] >= 4u && rlss[k] == 2u) g_pass = false;
    return true;
}

static bool run_probe(void)
{
    slow_dom1[0] = PIR_LAT; slow_dom1[1] = PIR_PWD; slow_dom1[2] = PIR_PGS; slow_dom1[3] = PIR_RLS;
    debugf("META,schema=1,kind=sd_stage_probe,build_id=%s,ticks_per_second=%lu,sd_lba_min=%lu"
           ",sd_lba_max=%lu,stage_off=0x%08lX,slot_bytes=%lu,n_slots=%lu,read_only=1"
           ",slow_dom1=%lu/%lu/%lu/%lu\n", T64_ROM_BUILD_ID, D(TPS), D(SD_LBA_MIN), D(SD_LBA_MAX),
           D(STAGE_OFF), D(SLOT_BYTES), D(N_SLOTS), D(slow_dom1[0]), D(slow_dom1[1]),
           D(slow_dom1[2]), D(slow_dom1[3]));
    debugf("STATUS,sd_read_only,enabled\n");

    int rc = cart_init();
    if (rc != 0 || cart_type != CART_SC) {
        debugf("STATUS,cart_init,failed,code=%d,cart_type=%d\n", rc, cart_type);
        return false;
    }
    if (cart_size < STAGE_END) {
        debugf("STATUS,cart_size,failed,cart_size=%lu\n", D(cart_size));
        return false;
    }
    rc = cart_card_init();
    if (rc != 0) { debugf("STATUS,sd_card_init,failed,code=%d\n", rc); return false; }
    debugf("STATUS,sd_card_init,ok\n");

    crc_init();
    ref_buf = memalign(64, MAX_SECTORS * 512u);
    land_buf = memalign(64, MAX_SECTORS * 512u);
    fast_buf = memalign(64, SLOT_BYTES);
    if (!ref_buf || !land_buf || !fast_buf) { debugf("STATUS,buffer_alloc,failed\n"); return false; }

    if (cart_card_rd_dram(ref_buf, 0u, 1u) != 0) { debugf("STATUS,sd_geometry,failed,lba0_read=1\n"); return false; }
    t64_sd_geometry_t g;
    if (!t64_sd_geometry_from_sector0(ref_buf, SD_LBA_MIN, SD_GEOMETRY_LAST_LBA, &g)) {
        debugf("STATUS,sd_geometry,failed,range_not_covered=1\n");
        return false;
    }
    debugf("STATUS,sd_geometry,validated\n");
    dom1_set(40u, 0u, 15u, 0u);
    debugf("STATUS,pi_timing_set,lat=40,pwd=0,pgs=15,rls=0\n");

    bool ok = run_pwd_sweep() && run_libcart(16u, 20u) && run_libcart(SLOT_SECTORS, 5u)
        && run_stage(16u, 30u) && run_stage(128u, 20u) && run_stage(512u, 20u)
        && run_stage(2048u, 10u) && run_slots();
    dom1_set(slow_dom1[0], slow_dom1[1], slow_dom1[2], slow_dom1[3]);
    return ok;
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("sd_stage_probe", T64_BUILD_SHA);
    if (!debug_init_usblog())
        return 1;
    debugf("T64BENCH,STG_BEGIN,1\n");
    bool ok = run_probe();
    bool pass = ok && g_pass && dom1_bad == 0;
    debugf("T64BENCH,STG_DONE,pass=%u,dom1_bad=%lu\n", pass, D(dom1_bad));
    return pass ? 0 : 1;
}
