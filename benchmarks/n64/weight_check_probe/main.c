/*
 * Per-pack weight-check probe ROM (fast-PI runtime check, protocol validation).
 *
 * Streams 6 packs of 1,378,688 B (the x5v6 layer-record size) from cart ROM with raw PI DMA at the fast timing
 * (5,4,15,0), verifies each pack against a stored check (crc32 slice-by-4, Fletcher-64, or the RSP-style lane sum
 * computed on the CPU), and on mismatch re-reads the same pack at the slow timing (5,5,15,1), verifies again and
 * restores fast timing. Faults are injected through the uncached alias after the DMA (the cart itself is not
 * faulty); ground truth is the regenerated PRNG stream (residual mismatching words).
 *
 * Design, prices and predictions: docs/research_notes/2026-10-24_fast_pi_per_pack_check_design_v1.md
 * Four phases per check kind: C clean, R recoverable, U unrecoverable, M modes (bit flip, stale word, swap 16 B apart).
 *
 * CONTRACT: t64_crash_recovery_install() first; IRQs off around each DMA and each timing switch; DOM1 timing is
 * slow (5,5,15,1) and read back whenever a log line is written (no USB/debugf at the fast timing).
 * Lines: T64WC,START | T64WC,PACK | T64WC,PHASE | T64WC,DONE. Ares = EMULATOR counts, not physical timing.
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <libdragon.h>
#include <malloc.h>

#include "../crash_recovery.h"
#include "../sc64aux.h"
#include "wc_checks.h"
#include "../common/t64_status.h"

#define TPS 46875000u
#define TIMEOUT_TICKS (2u * TPS)

#define PI_REG_DRAM   (*(volatile uint32_t *)0xA4600000u)
#define PI_REG_CART   (*(volatile uint32_t *)0xA4600004u)
#define PI_REG_WR_LEN (*(volatile uint32_t *)0xA460000Cu)
#define PI_REG_STATUS (*(volatile uint32_t *)0xA4600010u)
#define PIR_LAT       (*(volatile uint32_t *)0xA4600014u)
#define PIR_PWD       (*(volatile uint32_t *)0xA4600018u)
#define PIR_PGS       (*(volatile uint32_t *)0xA460001Cu)
#define PIR_RLS       (*(volatile uint32_t *)0xA4600020u)
#define N64_PI_RESET    0x00000001u
#define N64_PI_CLR_INTR 0x00000002u

#ifndef T64_ROM_BUILD_ID
#define T64_ROM_BUILD_ID "weight-check-probe-v1"
#endif

enum { PH_C = 0, PH_R = 1, PH_U = 2, PH_M = 3, PH_N = 4 };
static const char PH_NAME[PH_N] = {'C', 'R', 'U', 'M'};
static const char *const KIND_NAME[WC_NKINDS] = {"crc32", "fl64", "sig16"};

typedef struct {
    int inj1[WC_PACKS]; /* injection after the first (fast) read */
    int inj2[WC_PACKS]; /* injection after the slow re-read */
    unsigned npacks;
} phase_t;

static const phase_t g_phase[PH_N] = {
    /* C clean */
    {{0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 6},
    /* R recover: 1-bit flip on packs 1 and 3, first read only */
    {{0, WC_INJ_BITFLIP, 0, WC_INJ_BITFLIP, 0, 0}, {0, 0, 0, 0, 0, 0}, 6},
    /* U unrecoverable: flip on pack 4 on both reads; the stream stops there (packs 0..4 are read) */
    {{0, 0, 0, 0, WC_INJ_BITFLIP, 0}, {0, 0, 0, 0, WC_INJ_BITFLIP, 0}, 6},
    /* M modes: bit flip, stale word, swap of words 16 B apart; first read only */
    {{WC_INJ_BITFLIP, WC_INJ_STALE, WC_INJ_SWAP4, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 3},
};

typedef struct {
    unsigned pack, read, inj, ok, truth;
    uint32_t t_dma, t_check;
    uint32_t pi; /* DOM1 LAT/PWD/PGS/RLS (one byte each) sampled when the DMA was issued */
} pack_rec_t;

typedef struct {
    unsigned packs, detected, rereads, recovered, failed, undetected, false_pos, residual_words;
    unsigned fast_n, fast_ok, dma_timeouts, nrec;
    uint64_t t_dma, t_verify, t_reread, t_truth;
    pack_rec_t rec[2 * WC_PACKS];
} phase_res_t;

static uint8_t *g_buf;           /* pack buffer, cached KSEG0, 64-byte aligned */
static uint8_t *g_checks;        /* checks.bin */
static uint32_t g_payload_cart;  /* cart address of payload.bin */
static unsigned g_dom1_bad = 0;
static uint32_t g_pi_at_issue = 0;

static inline void dom1_set(uint32_t lat, uint32_t pwd, uint32_t pgs, uint32_t rls)
{
    PIR_LAT = lat; PIR_PWD = pwd; PIR_PGS = pgs; PIR_RLS = rls;
}
static inline bool dom1_check(uint32_t lat, uint32_t pwd, uint32_t pgs, uint32_t rls)
{
    return PIR_LAT == lat && PIR_PWD == pwd && PIR_PGS == pgs && PIR_RLS == rls;
}

/* Switch the DOM1 timing: IRQs off, wait PI idle (bounded), write 4 registers, read back. Fast = (5,4,15,0), slow = (5,5,15,1). */
static bool pi_timing(bool fast)
{
    const uint32_t pwd = fast ? 4u : 5u, rls = fast ? 0u : 1u;
    disable_interrupts();
    uint32_t t0 = TICKS_READ();
    while (PI_REG_STATUS & 3u) {
        if ((uint32_t)(TICKS_READ() - t0) > TIMEOUT_TICKS) { PI_REG_STATUS = N64_PI_RESET | N64_PI_CLR_INTR; break; }
    }
    dom1_set(5u, pwd, 15u, rls);
    bool ok = dom1_check(5u, pwd, 15u, rls);
    enable_interrupts();
    if (!ok) g_dom1_bad++;
    return ok;
}

/* One pack DMA cart -> g_buf at whatever timing is active; invalidates before and after. Returns false on timeout. */
static bool dma_pack(unsigned pack)
{
    data_cache_hit_invalidate(g_buf, WC_PACK_BYTES);
    disable_interrupts();
    uint32_t t0 = TICKS_READ();
    while (PI_REG_STATUS & 3u) {
        if ((uint32_t)(TICKS_READ() - t0) > TIMEOUT_TICKS) { PI_REG_STATUS = N64_PI_RESET | N64_PI_CLR_INTR; break; }
    }
    g_pi_at_issue = (PIR_LAT << 24) | (PIR_PWD << 16) | (PIR_PGS << 8) | PIR_RLS;
    uint32_t t_start = TICKS_READ();
    PI_REG_DRAM = ((uint32_t)g_buf) & 0x1FFFFFFFu;
    PI_REG_CART = g_payload_cart + pack * WC_PACK_BYTES;
    PI_REG_WR_LEN = WC_PACK_BYTES - 1u;
    bool ok = true;
    while (PI_REG_STATUS & 3u) {
        if ((uint32_t)(TICKS_READ() - t_start) > TIMEOUT_TICKS * 4u) { ok = false; PI_REG_STATUS = N64_PI_RESET | N64_PI_CLR_INTR; break; }
    }
    enable_interrupts();
    data_cache_hit_invalidate(g_buf, WC_PACK_BYTES); /* drop any line the CPU touched while the DMA ran */
    return ok;
}

static void inject(int mode, unsigned pack)
{
    if (mode == WC_INJ_NONE) return;
    /* the uncached alias writes RDRAM directly; the cached lines were invalidated, so the next cached read refills */
    wc_inject((void *)(0xA0000000u | (((uint32_t)g_buf) & 0x1FFFFFFFu)), mode, pack);
}

static bool check_ok(int kind, unsigned pack)
{
    const uint8_t *e = g_checks + pack * WC_CHECK_ENTRY_BYTES;
    if (kind == WC_KIND_CRC32) return wc_crc32(g_buf, WC_PACK_BYTES) == wc_be32(e);
    if (kind == WC_KIND_FL64) {
        uint64_t fl[2];
        wc_fl64(g_buf, WC_PACK_BYTES, fl);
        return fl[0] == wc_be64(e + 8) && fl[1] == wc_be64(e + 16);
    }
    uint16_t s[8];
    wc_sig16(g_buf, WC_PACK_BYTES, s);
    for (unsigned i = 0; i < 8; ++i) {
        unsigned want = ((unsigned)e[24 + 2 * i] << 8) | e[25 + 2 * i];
        if (s[i] != want) return false;
    }
    return true;
}

/* Ground truth: words of g_buf that differ from the regenerated PRNG stream. */
static unsigned truth_words(unsigned pack)
{
    uint32_t s = wc_payload_seed(pack);
    unsigned bad = 0;
    for (unsigned w = 0; w < WC_PACK_WORDS; ++w) {
        if (wc_be32(g_buf + 4u * w) != wc_xorshift32(&s)) bad++;
    }
    return bad;
}

static void add_rec(phase_res_t *r, unsigned pack, unsigned read, unsigned inj, unsigned ok, unsigned truth, uint32_t t_dma, uint32_t t_check)
{
    pack_rec_t *p = &r->rec[r->nrec++];
    p->pack = pack; p->read = read; p->inj = inj; p->ok = ok; p->truth = truth; p->t_dma = t_dma; p->t_check = t_check;
    p->pi = g_pi_at_issue;
}

static void run_phase(int kind, int ph, phase_res_t *r)
{
    const phase_t *pd = &g_phase[ph];
    memset(r, 0, sizeof *r);
    r->fast_n++;
    r->fast_ok += pi_timing(true) ? 1u : 0u;
    for (unsigned pack = 0; pack < pd->npacks; ++pack) {
        uint32_t a = TICKS_READ();
        if (!dma_pack(pack)) r->dma_timeouts++;
        uint32_t b = TICKS_READ();
        inject(pd->inj1[pack], pack);
        uint32_t c = TICKS_READ();
        bool ok = check_ok(kind, pack);
        uint32_t d = TICKS_READ();
        unsigned truth = truth_words(pack);
        uint32_t e = TICKS_READ();
        r->packs++;
        r->t_dma += b - a; r->t_verify += d - c; r->t_truth += e - d;
        add_rec(r, pack, 1, (unsigned)pd->inj1[pack], ok ? 1u : 0u, truth, b - a, d - c);
        if (ok) {
            if (truth) { r->undetected++; r->residual_words += truth; }
            continue;
        }
        r->detected++;
        if (truth == 0) r->false_pos++;
        /* re-read the same pack at the slow timing, verify, restore the fast timing */
        r->rereads++;
        pi_timing(false);
        uint32_t f = TICKS_READ();
        if (!dma_pack(pack)) r->dma_timeouts++;
        uint32_t g = TICKS_READ();
        inject(pd->inj2[pack], pack);
        bool ok2 = check_ok(kind, pack);
        uint32_t h = TICKS_READ();
        unsigned truth2 = truth_words(pack);
        r->t_reread += h - f; r->t_truth += TICKS_READ() - h;
        add_rec(r, pack, 2, (unsigned)pd->inj2[pack], ok2 ? 1u : 0u, truth2, g - f, h - g);
        if (ok2 && truth2 == 0) {
            r->recovered++;
            r->fast_n++;
            r->fast_ok += pi_timing(true) ? 1u : 0u;
        } else if (ok2) {
            r->undetected++; r->residual_words += truth2; /* the second check passed on bad data */
            r->fast_n++;
            r->fast_ok += pi_timing(true) ? 1u : 0u;
        } else {
            r->failed++; /* stream stops: the fast timing is not restored */
            break;
        }
    }
}

int main(void)
{
    t64_crash_recovery_install(); /* First executable line, mandatory. */
    t64_status_init("weight_check_probe", T64_BUILD_SHA);
    debug_init_usblog();
    debug_init_emulog(); /* Ares channel, not physical timing evidence. */
    sc64aux_init(NULL);

    int dfs_rc = dfs_init(DFS_DEFAULT_LOCATION);
    uint32_t raw_payload_addr = dfs_rc == DFS_ESUCCESS ? dfs_rom_addr("payload.bin") : 0u;
    g_payload_cart = (raw_payload_addr & 0x1FFFFFFFu) | 0x10000000u;
    g_buf = memalign(64, WC_PACK_BYTES);
    g_checks = memalign(64, WC_PACKS * WC_CHECK_ENTRY_BYTES);
    bool ready = dfs_rc == DFS_ESUCCESS && raw_payload_addr != 0u && g_buf && g_checks;
    if (ready) {
        int fd = dfs_open("checks.bin");
        ready = fd >= 0 && dfs_read(g_checks, 1, (int)(WC_PACKS * WC_CHECK_ENTRY_BYTES), (uint32_t)fd) == (int)(WC_PACKS * WC_CHECK_ENTRY_BYTES);
        if (fd >= 0) dfs_close((uint32_t)fd);
    }
    if (!ready) {
        debugf("T64WC,START,rom_build_id=%s,error=setup_failed,dfs_rc=%d\n", T64_ROM_BUILD_ID, dfs_rc);
        debugf("T64WC,DONE,ok=0,dom1_bad=0\n");
        for (;;) { sc64aux_poll(); wait_ms(10); }
    }
    wc_crc_init();
    dom1_set(5u, 5u, 15u, 1u);
    if (!dom1_check(5u, 5u, 15u, 1u)) g_dom1_bad++;

    debugf("T64WC,START,rom_build_id=%s,packs=%u,pack_bytes=%u,payload_cart_base=0x%08X,kinds=%u,phases=%u,ticks_per_second=%u,mode=EMULATOR_OR_CONSOLE_PER_LOG\n",
           T64_ROM_BUILD_ID, (unsigned)WC_PACKS, (unsigned)WC_PACK_BYTES, (unsigned)g_payload_cart, (unsigned)WC_NKINDS, (unsigned)PH_N, (unsigned)TPS);
    /* Allow the host USB debug listener to attach before the first sample. */
    wait_ms(3000);

    static phase_res_t res;
    bool ok = true;
    for (int kind = 0; kind < WC_NKINDS; ++kind) {
        for (int ph = 0; ph < PH_N; ++ph) {
            run_phase(kind, ph, &res);
            bool slow_ok = pi_timing(false); /* log lines only at the slow timing */
            for (unsigned i = 0; i < res.nrec; ++i) {
                const pack_rec_t *p = &res.rec[i];
                debugf("T64WC,PACK,kind=%s,phase=%c,pack=%u,read=%u,inj=%u,check_ok=%u,truth_words=%u,pi=%u.%u.%u.%u,ticks_dma=%lu,ticks_check=%lu\n",
                       KIND_NAME[kind], PH_NAME[ph], p->pack, p->read, p->inj, p->ok, p->truth,
                       (unsigned)(p->pi >> 24), (unsigned)((p->pi >> 16) & 0xFFu), (unsigned)((p->pi >> 8) & 0xFFu), (unsigned)(p->pi & 0xFFu),
                       (unsigned long)p->t_dma, (unsigned long)p->t_check);
            }
            debugf("T64WC,PHASE,kind=%s,phase=%c,packs=%u,detected=%u,rereads=%u,recovered=%u,failed=%u,undetected=%u,false_pos=%u,residual_words=%u"
                   ",fast_switches=%u,fast_readback_ok=%u,slow_final_ok=%u,dma_timeouts=%u"
                   ",ticks_dma=%llu,ticks_verify=%llu,ticks_reread=%llu,ticks_truth=%llu\n",
                   KIND_NAME[kind], PH_NAME[ph], res.packs, res.detected, res.rereads, res.recovered, res.failed, res.undetected, res.false_pos,
                   res.residual_words, res.fast_n, res.fast_ok, slow_ok ? 1u : 0u, res.dma_timeouts,
                   (unsigned long long)res.t_dma, (unsigned long long)res.t_verify, (unsigned long long)res.t_reread, (unsigned long long)res.t_truth);
            ok = ok && slow_ok && res.dma_timeouts == 0 && res.fast_ok == res.fast_n;
        }
    }
    ok = ok && g_dom1_bad == 0;
    debugf("T64WC,DONE,ok=%u,dom1_bad=%u\n", ok ? 1u : 0u, g_dom1_bad);
    for (;;) { sc64aux_poll(); wait_ms(10); }
}
