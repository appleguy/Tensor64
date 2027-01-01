/* Pebble-25M on the physical N64: greedy generation demo.
 *
 * Streams a T64PBL01 cartridge pack straight out of the ROM image through PI DMA
 * and runs the portable core (pebble_core.c / pebble_ops.c) unchanged. The pack
 * lives in the ROM filesystem, so the per-token stream is a pure PI cart read:
 * no SD card, no host involvement while a token is being produced.
 *
 * On screen: generated text tail, tokens, ms/token (t64_status band). Over USB:
 * one T64BENCH,PEBBLE_TOKEN line per generated token with id, ticks, PI ticks,
 * PI bytes and DMA count, so the physical numbers are auditable afterwards.
 * Two PEBBLE_MEM rows report newlib mallinfo (arena/uordblks/fordblks) after
 * model init and after generation, so the demo's own RDRAM high-water is
 * measured rather than inferred.
 *
 * Evidence class: everything printed by this ROM is PHYSICAL. */

#include <libdragon.h>
#include "../common/t64_pwd0.h"
#include <inttypes.h>
#include <malloc.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../crash_recovery.h"
#include "../sc64aux.h"
#include "../common/t64_status.h"
#include "pebble_core.h"
#include "pebble_rsp.h"

#ifndef PEBBLE_GEN_TOKENS
#define PEBBLE_GEN_TOKENS 20
#endif
/* Wall-clock budget for the whole demo, in guest CP0 ticks (46.875 MHz). A
 * console window is scarce: if tokens come out slower than predicted the guest
 * stops starting new work and still ends on a complete, readable result screen
 * instead of being killed mid-run with no summary. 15 min. */
#ifndef PEBBLE_BUDGET_SECONDS
#define PEBBLE_BUDGET_SECONDS 900
#endif
#define PEBBLE_BUDGET_TICKS ((uint64_t)PEBBLE_BUDGET_SECONDS * 46875000ull)

#ifndef PEBBLE_MAX_CTX
#define PEBBLE_MAX_CTX 128
#endif
/* 0 = allocate the attention KV cache for PEBBLE_MAX_CTX (default builds).
 * 1 = size it to the longest sequence this demo actually runs (longest prompt
 * plus the generation tail) and hand the freed heap to the read-ahead ring.
 * The attention kernel only bounds `len` by ctx, so a shorter ctx is
 * numerically identical for every sequence that stays under it; the ring
 * feeds the same bytes in the same order. */
#ifndef PEBBLE_CTX_FIT
#define PEBBLE_CTX_FIT 0
#endif
/* Decoding (t64-lead 2026-12-01). PEBBLE_SAMPLING=0 keeps the original greedy
 * argmax. =1 uses pb_sample(): repetition penalty over the last
 * PEBBLE_REP_WINDOW fed tokens, top-k, temperature (Q8), xorshift32 seed. */
#ifndef PEBBLE_EMU_LOG
#define PEBBLE_EMU_LOG 0
#endif
/* 1 = PI-only roofline replay before the demo (t64-lead 12-07). */
#ifndef PEBBLE_PI_ROOFLINE
#define PEBBLE_PI_ROOFLINE 0
#endif
#ifndef PEBBLE_SAMPLING
#define PEBBLE_SAMPLING 0
#endif
#ifndef PEBBLE_TOP_K
#define PEBBLE_TOP_K 40
#endif
#ifndef PEBBLE_TEMP_Q8
#define PEBBLE_TEMP_Q8 179 /* 0.70 */
#endif
#ifndef PEBBLE_REP_Q8
#define PEBBLE_REP_Q8 333 /* 1.30 */
#endif
#ifndef PEBBLE_REP_WINDOW
#define PEBBLE_REP_WINDOW 64
#endif
#ifndef PEBBLE_SEED
#define PEBBLE_SEED 0x54363434u
#endif
/* Opt-in decoder-side fence suppression (t64-lead 2026-12-04).
 * PEBBLE_NO_FENCES=1 bans, before sampling or argmax, every vocab token whose
 * text contains a backtick (0x60): the smol-smoltalk code-fence habit. Nothing
 * is rewritten, no prompts are touched; the ban is in the logits, so a banned
 * token can neither be sampled nor argmaxed. Default 0. */
#ifndef PEBBLE_NO_FENCES
#define PEBBLE_NO_FENCES 0
#endif
static pb_sampler g_sampler;
#if PEBBLE_NO_FENCES
static uint8_t *g_banned;
static uint32_t g_banned_count;
static uint32_t g_banned_n;
#endif

static bool feed(pb_model *m, uint16_t token)
{
    pb_sampler_push(&g_sampler, token);
    return pb_step(m, token);
}

static uint16_t pick_next(pb_model *m)
{
#ifdef PB_HOST_PLATFORM
    {
        /* Host-only diagnostics: the top-2 logit gap that decides the step.
         * A cross-build token flip on a near-tie is a sampler basin change,
         * not a kernel error; PB_MARGIN is set only by host gates. */
        static int on = -1;
        if (on < 0)
            on = getenv("PEBBLE_MARGIN") != NULL;
        if (on) {
            uint32_t i, i1 = 0, i2 = 0;
            float v1 = -1.0e30f, v2 = -1.0e30f;
            for (i = 0; i < m->h.vocab; i++) {
                const float v = m->w.logits[i];
                if (v > v1) { v2 = v1; i2 = i1; v1 = v; i1 = i; }
                else if (v > v2) { v2 = v; i2 = i; }
            }
            debugf("T64BENCH,PEBBLE_MARGIN,t1=%u,t2=%u,v1=%.6f,v2=%.6f,"
                   "gap=%.6f\n", i1, i2, v1, v2, v1 - v2);
        }
    }
#endif
#if PEBBLE_NO_FENCES
    if (g_banned) {
        uint32_t n = m->h.vocab < g_banned_n ? m->h.vocab : g_banned_n;
        for (uint32_t i = 0; i < n; i++)
            if (g_banned[i])
                m->w.logits[i] = -1.0e30f;
    }
#endif
#if PEBBLE_SAMPLING
    return pb_sample(&g_sampler, m->w.logits, m->h.vocab);
#else
    return pb_argmax(m->w.logits, m->h.vocab);
#endif
}
#ifndef T64_BUILD_SHA
#define T64_BUILD_SHA "unset"
#endif

#define TPS 46875000.0
#ifndef PEBBLE_PI_PWD
#define PEBBLE_PI_PWD 0u
#endif
#ifdef PB_HOST_PLATFORM
/* Host harness (host_demo.c) substitutes plain variables for the PI registers. */
extern uint32_t g_pir[4];
#define PIR_LAT g_pir[0]
#define PIR_PWD g_pir[1]
#define PIR_PGS g_pir[2]
#define PIR_RLS g_pir[3]
#else
#define PIR_LAT (*(volatile uint32_t *)0xA4600014u)
#define PIR_PWD (*(volatile uint32_t *)0xA4600018u)
#define PIR_PGS (*(volatile uint32_t *)0xA460001Cu)
#define PIR_RLS (*(volatile uint32_t *)0xA4600020u)
#endif

/* Reserve the top 256 KiB of the 8 MiB RDRAM for libdragon's stack. */
#define PEBBLE_HEAP_TOP 0x807C0000u

#define PROMPTS_MAGIC 0x50425031u /* 'PBP1' */
#define VOCAB_MAGIC   0x50425631u /* 'PBV1' */
#define TEXT_CAP      3072u

typedef struct {
    uint32_t addr;   /* PI address of pack byte 0 */
    uint32_t bytes;
} cart_pack;

static cart_pack g_pack;
static uint32_t g_pi_ticks;   /* ticks spent inside the pack reader */
static uint32_t g_dma_count;  /* PI transfers issued */
/* PI bytes outside the weight stream (metadata, norms, conv weights, ...):
 * the activation/stage traffic the weight-only 19.8 MB figure omits. */
static uint64_t g_other_pi_bytes;

/* ---------------------------------------------------------------- pack reader */

/* One PI transfer. dma_read_async accepts any length as long as RAM and PI
 * addresses share the same 1-bit alignment; anything else bounces through an
 * aligned staging buffer (only the odd-sized metadata reads need this). */
static uint8_t g_bounce[512] __attribute__((aligned(16)));

/* Zero-copy read-ahead: the core names the buffer its next read will fill, the
 * PI DMAs straight into it while the CPU works, and that read only waits for the
 * remainder.  (An earlier staging ring copied every slab; on the VR4300 the
 * memcpy costs more than the transfer it hides.)
 * Up to three transfers queue at a matvec boundary, so the cart keeps streaming
 * through the CPU-only work between two matvecs. */
#define PB_AHEAD_MAX 3
static struct { const void *dst; uint32_t off, bytes; bool valid; }
    g_ahead[PB_AHEAD_MAX];

static void cart_dma(void *dst, uint32_t off, uint32_t n)
{
    uint32_t src = g_pack.addr + off;
    if ((((uintptr_t)dst) ^ (uintptr_t)src) & 1u) {
        /* Parity mismatch: stage through the aligned bounce buffer.
         * Cache rule for every PI DMA here (t64-lead 2026-12-01): write back +
         * invalidate the destination BEFORE the transfer, never invalidate after.
         * data_cache_hit_invalidate() asserts on any range not 16-byte aligned
         * (odd metadata reads hit that: the demo died at model init in ares),
         * while writeback_invalidate accepts any range and keeps neighbours
         * that share a cache line intact. */
        while (n) {
            uint32_t take = n > sizeof g_bounce ? (uint32_t)sizeof g_bounce : n;
            data_cache_hit_writeback_invalidate(g_bounce, take);
            dma_read_async(g_bounce, src, take);
            dma_wait();
            memcpy(dst, g_bounce, take);
            dst = (uint8_t *)dst + take;
            src += take;
            n -= take;
            g_other_pi_bytes += take;
            g_dma_count++;
        }
        return;
    }
    data_cache_hit_writeback_invalidate(dst, n);
    dma_read_async(dst, src, n);
    dma_wait();
    g_other_pi_bytes += n;
    g_dma_count++;
}

static bool cart_read(void *ctx, uint32_t off, void *dst, uint32_t bytes)
{
    uint8_t *d = (uint8_t *)dst;
    uint32_t start = TICKS_READ();
    (void)ctx;

    if (off > g_pack.bytes || bytes > g_pack.bytes - off)
        return false;
    for (uint32_t i = 0; i < PB_AHEAD_MAX; i++)
        if (g_ahead[i].valid && g_ahead[i].dst == dst &&
            g_ahead[i].off == off && g_ahead[i].bytes == bytes) {
            dma_wait();
            g_ahead[i].valid = false;
            g_pi_ticks += TICKS_READ() - start;
            return true;
        }
    /* Reading into another buffer leaves queued transfers valid: their bytes
     * are still what a later read of that (off, dst, bytes) expects.  Only a
     * write into a queued destination makes its entry stale. */
    for (uint32_t i = 0; i < PB_AHEAD_MAX; i++)
        if (g_ahead[i].valid && g_ahead[i].dst == dst)
            g_ahead[i].valid = false;
    while (bytes) {
        uint32_t here = g_pack.addr + off;
        uint32_t chunk = 0x10000u - (here & 0xFFFFu); /* align to 64 KiB */
        if (chunk > bytes)
            chunk = bytes;
        cart_dma(d, off, chunk);
        d += chunk;
        off += chunk;
        bytes -= chunk;
    }
    g_pi_ticks += TICKS_READ() - start;
    return true;
}

/* One queued DMA, returns at once.  Skipped (the read stays synchronous)
 * unless dst and bytes are whole cache lines and the PI address is even. */
static bool cart_prefetch(void *ctx, uint32_t off, void *dst, uint32_t bytes)
{
    uint32_t start = TICKS_READ(), slot;
    (void)ctx;

    if (off > g_pack.bytes || bytes == 0u || bytes > g_pack.bytes - off)
        return false;
    if ((((uintptr_t)dst | bytes) & 15u) || ((g_pack.addr + off) & 1u))
        return false;
    /* A new transfer into this buffer supersedes any queued entry for it. */
    for (uint32_t i = 0; i < PB_AHEAD_MAX; i++)
        if (g_ahead[i].valid && g_ahead[i].dst == dst)
            g_ahead[i].valid = false;
    for (slot = 0; slot < PB_AHEAD_MAX; slot++)
        if (!g_ahead[slot].valid)
            break;
    if (slot == PB_AHEAD_MAX)
        return false;           /* queue full: leave this group synchronous */
    data_cache_hit_writeback_invalidate(dst, bytes);
    dma_read_async(dst, g_pack.addr + off, bytes);
    g_ahead[slot].dst = dst;
    g_ahead[slot].off = off;
    g_ahead[slot].bytes = bytes;
    g_ahead[slot].valid = true;
    g_other_pi_bytes += bytes;
    g_dma_count++;
    g_pi_ticks += TICKS_READ() - start;
    return true;
}

/* PI busy accounting.  Completion is only observable at a pump, so the true
 * busy time of a DMA lies in [last pump seen busy, this pump]: report both. */
static uint64_t g_pi_busy_hi, g_pi_busy_lo, g_pi_lag_max, g_pi_lag_sum, g_pi_obs;
static uint32_t g_pi_seen_busy;
/* PI idle attribution: a burst starts when a pump finds the engine clear and
 * has nothing to issue, and ends at the next issue.  qfull = the producer is
 * ahead (queue full), noent = nothing to produce, noslot = arena full. */
#define PI_IDLE_NONE 0
#define PI_IDLE_QFULL 1
#define PI_IDLE_NOENT 2
#define PI_IDLE_NOSLOT 3
#define PI_IDLE_OTHER 4
static uint32_t g_pi_idle_start, g_pi_idle_reason, g_pi_idle_phase;
static uint64_t g_pi_idle_ticks[5], g_pi_idle_phase_ticks[8];
static uint64_t g_pi_idle_max, g_pi_idle_n;
static uint32_t g_pi_phase;
int pb_pi_phase = 0;

void pb_pi_phase_set(int phase) { pb_pi_phase = phase; }
int pb_pi_phase_get(void) { return pb_pi_phase; }

static void pi_idle_mark(int reason)
{
    if (g_pi_idle_start == 0u) {
        g_pi_idle_start = TICKS_READ();
        g_pi_idle_reason = (uint32_t)reason;
        g_pi_idle_phase = (uint32_t)(pb_pi_phase & 7);
    }
}

void pb_pi_idle_flush(void)
{
    if (g_pi_idle_start != 0u) {
        uint32_t d = TICKS_READ() - g_pi_idle_start;
        g_pi_idle_ticks[g_pi_idle_reason] += d;
        g_pi_idle_phase_ticks[g_pi_idle_phase] += d;
        if (d > g_pi_idle_max)
            g_pi_idle_max = d;
        g_pi_idle_n++;
        g_pi_idle_start = 0u;
    }
}
uint64_t pb_pi_idle_tick(int r) { return r >= 0 && r < 5 ? g_pi_idle_ticks[r] : 0; }
uint64_t pb_pi_idle_phase_tick(int p) { return p >= 0 && p < 8 ? g_pi_idle_phase_ticks[p] : 0; }
uint64_t pb_pi_idle_max_ticks(void) { return g_pi_idle_max; }
uint64_t pb_pi_idle_count(void) { return g_pi_idle_n; }

/* Tensors held whole in RDRAM (defined with the residency block below). */
static const uint8_t *resident_ptr(const pb_entry *e);

/* Bytes a resident tensor keeps in RDRAM: the code stream is read in place by
 * the RSP; with the scale arrays preloaded the per-tensor scales stay in
 * m->scale_res, so only the code is copied.  Kept outside the
 * PEBBLE_RSP&&PEBBLE_STREAM block because resident_init compiles on the CPU
 * path too. */
static uint32_t pb_resident_payload(const pb_entry *e)
{
#if PEBBLE_SCALES_RESIDENT || PEBBLE_SCALE_DMA
    return e->code_bytes;
#else
    return e->code_bytes + e->scale_bytes;
#endif
}

/* --------------------------------------------------------- read-ahead ring */
#if PEBBLE_RSP && PEBBLE_STREAM
#ifndef PB_RESIDENT_MARGIN
#define PB_RESIDENT_MARGIN 16384u  /* heap kept free for later allocations */
#endif
/* Diagnostic only: heap bytes the ring must leave free so libdragon's RSP
 * crash screen can console_init() (it dies in display_init otherwise) and
 * reach the register dump.  0 = normal runs. */
#ifndef PEBBLE_CRASH_RESERVE
#define PEBBLE_CRASH_RESERVE 0u
#endif
/* Heap bytes kept for whole-weight residency instead of the PI ring.  A byte
 * held here is one cart byte not re-read per token; the stream skips those
 * tensors and the RSP reads their groups in place.  0 = the ring owns it all
 * (the pre-residency behaviour). */
#ifndef PEBBLE_RESIDENT_BYTES
#define PEBBLE_RESIDENT_BYTES 0u
#endif
static uint32_t heap_avail(void);
/* The token's matvec order is fixed, so the whole weight stream can be queued
 * before the CPU asks for it. The pump starts one PI DMA only when PI is
 * idle and never blocks. The RSP reads the ring directly. With scale relay
 * the CPU never reads or writes the weight bytes at all; the RSP fence is
 * the last reader. Static residency is skipped in streaming mode. */
#define PB_STREAM_LINEAR_MAX 12u
#if PEBBLE_PACKED_RING
#if !PEBBLE_SCALE_DMA
#error The packed PI arena requires scale relay
#endif
#define PB_STREAM_MAX 64u
#else
#define PB_STREAM_MAX PB_STREAM_LINEAR_MAX
#endif
enum { PB_CH_FREE = 0, PB_CH_DMA, PB_CH_READY, PB_CH_USED };

static struct {
    uint8_t *buf;
    const pb_entry *e;
    uint32_t g;
    uint32_t bytes;
    uint8_t state;
} g_str_slot[PB_STREAM_MAX];
static uint8_t g_str_q[PB_STREAM_MAX];  /* slot ids, FIFO = execution order */
static uint32_t g_str_qhead, g_str_qn;
static int g_str_busy;                  /* first slot whose DMA is in flight */
static uint32_t g_str_busy_n = 1u;      /* slots covered by that DMA */
static uint32_t g_str_slots, g_str_group;
static const pb_entry *g_str_e;         /* next group to enqueue */
static uint32_t g_str_g;
static pb_model *g_str_m;
static bool g_str_on;
static uint64_t g_str_stall, g_str_bytes;
/* s3y4 ring-depth sweep: 0 keeps the full-heap depth, otherwise the packed
 * pool is allocated at exactly that many groups for the whole prompt. */
#ifndef PEBBLE_DEPTH_SWEEP
#define PEBBLE_DEPTH_SWEEP 0
#endif
static uint32_t g_ring_groups_cap;
#if PEBBLE_DEPTH_SWEEP
static const uint32_t g_ring_depth_cycle[5] = { 14u, 10u, 8u, 6u, 4u };
#endif
/* s3y5: groups per PI DMA.  1 is the s3y4 one-group transfer; one value per
 * prompt so the per-DMA cost is measured on the console in a single run. */
static uint32_t g_dma_batch = 1u;
static const uint32_t g_dma_batch_cycle[5] = { 4u, 4u, 4u, 4u, 4u };
#ifndef PB_HOST_PLATFORM
static uint32_t g_str_pi_start;   /* TICKS_READ at ring DMA issue */
#endif
static uint64_t g_str_pi_ticks;   /* issue-to-observed-completion, ring only */

static uint32_t g_str_misses;

#if PEBBLE_PACKED_RING
/* Descriptor allocation and consumption are FIFO. A taken slice still
 * occupies bytes until its last reader releases it; if releases arrive
 * out of order, only the free prefix can be reclaimed. */
static uint8_t *g_str_pool;
static uint32_t g_pool_cap, g_pool_wr, g_pool_head, g_pool_n;
static uint32_t g_pool_live, g_pool_high, g_pool_wraps;

static int stream_pool_find(uint32_t bytes, uint32_t *off)
{
    if (g_pool_n == PB_STREAM_MAX)
        return -1;
    const uint32_t wr = g_pool_wr;
    if (g_pool_n == 0u) {
        *off = 0u;
    } else {
        const uint32_t rd = (uint32_t)(g_str_slot[g_pool_head].buf - g_str_pool);
        if (wr == rd)
            return -1;
        if (wr < rd) {
            if (bytes > rd - wr)
                return -1;
            *off = wr;
        } else if (bytes <= g_pool_cap - wr) {
            *off = wr;
        } else {
            if (bytes > rd)
                return -1;
            *off = 0u;
        }
    }
    return (int)((g_pool_head + g_pool_n) % PB_STREAM_MAX);
}

static void stream_pool_commit(int slot, uint32_t off, uint32_t bytes)
{
    g_str_slot[slot].buf = g_str_pool + off;
    if (off < g_pool_wr || off + bytes == g_pool_cap)
        ++g_pool_wraps;
    g_pool_wr = (off + bytes == g_pool_cap) ? 0u : off + bytes;
    ++g_pool_n;
    g_pool_live += bytes;
    if (g_pool_live > g_pool_high)
        g_pool_high = g_pool_live;
}

static void stream_pool_retire(void)
{
    while (g_pool_n != 0u && g_str_slot[g_pool_head].state == PB_CH_FREE) {
        g_pool_live -= g_str_slot[g_pool_head].bytes;
        g_pool_head = (g_pool_head + 1u) % PB_STREAM_MAX;
        --g_pool_n;
    }
    if (g_pool_n == 0u)
        g_pool_wr = 0u;
}
#endif


/* Bytes one group of this tensor occupies in the pack.  With an exact-fit
 * pack the short last group holds 24 planes (208 B/record) instead of 48;
 * a T64TIL06 pack's 4-bit tensors use 256/128 B records. */
static uint32_t stream_group_bytes(const pb_model *m, const pb_entry *e,
                                   uint32_t g)
{
    const uint32_t rec = pb_rec_bytes(e, pb_exact_tail_group(m, e, g));
    return ((e->rows + 7u) / 8u) * rec;
}

/* Tensors held whole in RDRAM (defined with the residency block below). */
static const uint8_t *resident_ptr(const pb_entry *e);

static bool stream_ok(const pb_model *m, const pb_entry *e)
{
    return e && e->kind == 0u && pb_rec_width_ok(e) && !resident_ptr(e) &&
           (m->h.flags & PB_REC_FLAG) != 0u && m->h.group == 64u &&
           e->cols_padded % 64u == 0u && e->cols_padded != 0u;
}

void pb_stream_shutdown(pb_model *m)
{
    (void)m;
#if PEBBLE_PACKED_RING
    if (g_str_pool) {
        free(g_str_pool);
        g_str_pool = NULL;
    }
#else
    for (uint32_t i = 0; i < g_str_slots; i++)
        if (g_str_slot[i].buf)
            free(g_str_slot[i].buf);
#endif
    g_str_slots = g_str_group = 0;
    g_str_on = false;
    g_str_busy = -1;
    g_str_e = NULL;
    g_str_g = 0;
    g_str_qhead = g_str_qn = 0;
    g_str_busy_n = 1u;
#if PEBBLE_PACKED_RING
    g_pool_cap = g_pool_wr = g_pool_head = g_pool_n = 0;
    g_pool_live = g_pool_high = g_pool_wraps = 0;
#endif
}

void pb_stream_init(pb_model *m)
{
    uint32_t avail, n, i;

    g_str_m = m;
    g_str_e = NULL;
    g_str_g = 0;
    g_str_qhead = g_str_qn = 0;
    g_str_busy = -1;
    g_str_slots = g_str_group = 0;
    g_str_on = false;
    g_str_busy_n = 1u;
    if (pb_rsp_slots() == 0u)
        return;

    for (i = 0; i < m->h.tensor_count; i++)
        if (stream_ok(m, &m->tensors[i])) {
            uint32_t b = stream_group_bytes(m, &m->tensors[i], 0u);
            if (b > g_str_group)
                g_str_group = b;
        }
    if (g_str_group == 0u)
        return;

    /* s_grp/s_out/s_x16 are already allocated; fit the ring in what is left
     * with the same margin residency used, so a failed ring leaves the old
     * path intact. */
    /* Residency is already allocated when this runs, so the free bytes below
     * exclude it and the ring can use all of them.  g_str_group is also the
     * largest *streamed* group, so a resident 108 KB group no longer forces
     * every ring slot to that size. */
    avail = heap_avail();
#if PEBBLE_CRASH_RESERVE
    avail = avail > PEBBLE_CRASH_RESERVE ? avail - PEBBLE_CRASH_RESERVE : 0u;
#endif
    n = avail > PB_RESIDENT_MARGIN ? (avail - PB_RESIDENT_MARGIN) / g_str_group : 0u;
#if PEBBLE_PACKED_RING
    if (n > PB_STREAM_MAX)
        n = PB_STREAM_MAX;
#else
    if (n > PB_STREAM_LINEAR_MAX)
        n = PB_STREAM_LINEAR_MAX;
#endif
    if (g_ring_groups_cap != 0u && n > g_ring_groups_cap)
        n = g_ring_groups_cap;
#if PEBBLE_PACKED_RING
    /* Same byte budget as the old fixed-slot ring. Four maximum-size
     * groups leave a contiguous allocation even across wrap when only one
     * RSP group is held. If allocation fails keep the fixed-slot path. */
    if (n >= 4u) {
        g_pool_cap = n * g_str_group;
        g_str_pool = memalign(16, g_pool_cap);
        if (g_str_pool) {
            memset(g_str_slot, 0, sizeof(g_str_slot));
            g_pool_wr = g_pool_head = g_pool_n = 0u;
            g_pool_live = g_pool_high = g_pool_wraps = 0u;
            data_cache_hit_writeback_invalidate(g_str_pool, g_pool_cap);
            g_str_slots = PB_STREAM_MAX;
            g_str_on = true;
            debugf("T64BENCH,PEBBLE_STREAM,slots=%u,bytes=%" PRIu32
                   ",group=%" PRIu32 ",avail=%" PRIu32 ",on=1,packed=1,linear_slots=%" PRIu32 "\n",
                   PB_STREAM_MAX, g_pool_cap, g_str_group, avail, n);
            return;
        }
    }
#endif
    for (i = 0; i < n; i++) {
        g_str_slot[i].buf = memalign(16, g_str_group);
        if (!g_str_slot[i].buf)
            break;
#if PEBBLE_SCALE_DMA
        /* Only PI/SP DMA will access this aligned buffer after allocation.
         * Remove any old cached data once, not before every PI transfer. */
        data_cache_hit_writeback_invalidate(g_str_slot[i].buf, g_str_group);
#endif
        g_str_slot[i].state = PB_CH_FREE;
        g_str_slot[i].e = NULL;
        g_str_slots = i + 1u;
    }
    g_str_on = g_str_slots >= 2u;
    if (!g_str_on) {
        for (i = 0; i < g_str_slots; i++)
            free(g_str_slot[i].buf);
        g_str_slots = 0;
    }
    debugf("T64BENCH,PEBBLE_STREAM,slots=%" PRIu32 ",bytes=%" PRIu32
           ",group=%" PRIu32 ",avail=%" PRIu32 ",on=%d\n",
           g_str_slots, g_str_slots * g_str_group, g_str_group, avail,
           (int)g_str_on);
}

void pb_stream_prime(pb_model *m)
{
    if (!g_str_on)
        return;
    if (!g_str_e) {
        g_str_e = pb_rsp_first(m);
        g_str_g = 0;
    }
    pb_stream_pump();
}

static void stream_advance(void)
{
    uint32_t guard = 0;
    while (g_str_e && guard++ < 4096u) {
        if (!stream_ok(g_str_m, g_str_e)) {
            g_str_e = pb_rsp_successor(g_str_e);
            g_str_g = 0;
            continue;
        }
        if (g_str_g < g_str_e->cols_padded / 64u)
            return;
        g_str_e = pb_rsp_successor(g_str_e);
        g_str_g = 0;
    }
}

static int stream_free_slot(void)
{
    for (uint32_t i = 0; i < g_str_slots; i++)
        if (g_str_slot[i].state == PB_CH_FREE)
            return (int)i;
    return -1;
}

void pb_stream_pump(void)
{
    int slot;
    const pb_entry *e;
    uint32_t bytes, off, k = 1u, run;
#if PEBBLE_PACKED_RING
    uint32_t pool_off = 0u;
#endif

    if (!g_str_on)
        return;

    if (g_str_busy >= 0) {
#ifdef PB_HOST_PLATFORM
        /* Host dma_read_async copies synchronously. */
#else
        if (*(volatile uint32_t *)0xA4600010u & 3u) {
            g_pi_seen_busy = TICKS_READ();
            return;
        }
        {
            uint32_t tnow = TICKS_READ();
            uint32_t lag = tnow - g_pi_seen_busy;
            g_str_pi_ticks += tnow - g_str_pi_start;
            g_pi_busy_hi += tnow - g_str_pi_start;
            g_pi_busy_lo += g_pi_seen_busy - g_str_pi_start;
            g_pi_lag_sum += lag;
            if (lag > g_pi_lag_max)
                g_pi_lag_max = lag;
            g_pi_obs++;
        }
#endif
        for (uint32_t b = 0; b < g_str_busy_n; b++)
            g_str_slot[(uint32_t)(g_str_busy + (int)b) % PB_STREAM_MAX].state =
                PB_CH_READY;
        g_str_busy = -1;
        g_str_busy_n = 1u;
    }

    stream_advance();
    if (!g_str_e || g_str_qn >= g_str_slots) {
        pi_idle_mark(g_str_e ? PI_IDLE_QFULL : PI_IDLE_NOENT);
        return;
    }
    e = g_str_e;
    bytes = stream_group_bytes(g_str_m, e, g_str_g);
#if PEBBLE_PACKED_RING
    if (g_str_pool && g_dma_batch > 1u) {
        uint32_t ng = e->cols_padded / 64u;
        k = ng > g_str_g ? ng - g_str_g : 1u;
        if (k > g_dma_batch)
            k = g_dma_batch;
        /* The exact-fit tail is smaller than the other groups; give it its
         * own transfer so a batch keeps one record pitch. */
        if (pb_exact_tail_group(g_str_m, e, g_str_g + k - 1u)) {
            k = ng > g_str_g ? (ng - 1u) - g_str_g : 0u;
            if (k == 0u) {
                k = 1u;
                bytes = stream_group_bytes(g_str_m, e, g_str_g);
            }
        }
    }
#endif
    run = bytes * k;
    off = g_str_m->h.data_off + e->code_off +
          g_str_g * (((e->rows + 7u) / 8u) * pb_rec_bytes(e, false));
    if (bytes > g_str_group || off > g_pack.bytes ||
        run > g_pack.bytes - off) {
        pi_idle_mark(PI_IDLE_OTHER);
        return;
    }

#if PEBBLE_PACKED_RING
    if (g_str_pool) {
        slot = -1;
        while (k > 1u) {
            if (g_pool_n + k <= PB_STREAM_MAX) {
                slot = stream_pool_find(run, &pool_off);
                if (slot >= 0)
                    break;
            }
            k >>= 1;
            run = bytes * k;
        }
        if (slot < 0) {
            k = 1u;
            run = bytes;
            slot = stream_pool_find(bytes, &pool_off);
        }
    } else {
        k = 1u;
        run = bytes;
        slot = stream_free_slot();
    }
#else
    k = 1u;
    run = bytes;
    slot = stream_free_slot();
#endif
    if (slot < 0) {
        pi_idle_mark(PI_IDLE_NOSLOT);
        return;
    }
    {
#ifndef PB_HOST_PLATFORM
        if (*(volatile uint32_t *)0xA4600010u & 3u)
            return;
#endif
#if PEBBLE_PACKED_RING
        if (g_str_pool)
            for (uint32_t b = 0; b < k; b++)
                stream_pool_commit((uint32_t)(slot + (int)b) % PB_STREAM_MAX,
                                   pool_off + b * bytes, bytes);
#endif
        uint8_t *dst = g_str_slot[slot].buf;
#if !PEBBLE_SCALE_DMA
        data_cache_hit_writeback_invalidate(dst, run);
#endif
#ifndef PB_HOST_PLATFORM
        pb_pi_idle_flush();
        dma_read_async(dst, g_pack.addr + off, run);
        g_str_pi_start = TICKS_READ();
        g_pi_seen_busy = g_str_pi_start;
        for (uint32_t b = 0; b < k; b++)
            g_str_slot[(uint32_t)(slot + (int)b) % PB_STREAM_MAX].state =
                PB_CH_DMA;
        g_str_busy = slot;
        g_str_busy_n = k;
#else
        dma_read_async(dst, g_pack.addr + off, run);
        dma_wait();
        for (uint32_t b = 0; b < k; b++)
            g_str_slot[(uint32_t)(slot + (int)b) % PB_STREAM_MAX].state =
                PB_CH_READY;
#endif
        g_dma_count++;
    }
    for (uint32_t b = 0; b < k; b++) {
        uint32_t s = (uint32_t)(slot + (int)b) % PB_STREAM_MAX;
        g_str_slot[s].e = e;
        g_str_slot[s].g = g_str_g + b;
        g_str_slot[s].bytes = bytes;
        g_str_q[(g_str_qhead + g_str_qn + b) % PB_STREAM_MAX] = (uint8_t)s;
    }
    g_str_qn += k;
    g_str_m->bytes_read += run;
    g_str_bytes += run;
    g_str_g += k;
}

#if PEBBLE_PIPELINE
const uint8_t *pb_stream_try_take(const pb_entry *e, uint32_t g,
                                  uint32_t bytes, int *ring, bool *waiting)
{
    *waiting = false;
    *ring = -1;
    if (!g_str_on)
        return NULL;
    pb_stream_pump();
    if (g_str_qn != 0u) {
        const uint32_t slot = g_str_q[g_str_qhead];
        if (g_str_slot[slot].e == e && g_str_slot[slot].g == g &&
            g_str_slot[slot].bytes == bytes) {
            if (g_str_slot[slot].state != PB_CH_READY) {
                *waiting = true;
                return NULL;
            }
            g_str_qhead = (g_str_qhead + 1u) % PB_STREAM_MAX;
            g_str_qn--;
            g_str_slot[slot].state = PB_CH_USED;
            *ring = (int)slot;
            return g_str_slot[slot].buf;
        }
    }
    g_str_misses++;
    return NULL;
}

void pb_stream_note_stall(uint32_t ticks)
{
    g_str_stall += ticks;
}

const uint8_t *pb_stream_take(pb_model *m, const pb_entry *e, uint32_t g,
                              uint32_t bytes, int *ring)
{
    bool waiting;
    (void)m;
    const uint8_t *src = pb_stream_try_take(e, g, bytes, ring, &waiting);
    if (waiting) {
        const uint32_t t0 = TICKS_READ();
        do {
            src = pb_stream_try_take(e, g, bytes, ring, &waiting);
        } while (waiting);
        pb_stream_note_stall(TICKS_READ() - t0);
    }
    return src;
}
#else
const uint8_t *pb_stream_take(pb_model *m, const pb_entry *e, uint32_t g,
                              uint32_t bytes, int *ring)
{
    *ring = -1;
    if (!g_str_on)
        return NULL;

    pb_stream_pump();
    if (g_str_qn != 0u) {
        uint32_t slot = g_str_q[g_str_qhead];
        if (g_str_slot[slot].e == e && g_str_slot[slot].g == g &&
            g_str_slot[slot].bytes == bytes) {
            if (g_str_slot[slot].state != PB_CH_READY) {
                uint32_t t0 = TICKS_READ();
                while (g_str_slot[slot].state != PB_CH_READY)
                    pb_stream_pump();
                g_str_stall += TICKS_READ() - t0;
            }
            g_str_qhead = (g_str_qhead + 1u) % PB_STREAM_MAX;
            g_str_qn--;
            g_str_slot[slot].state = PB_CH_USED;
            *ring = (int)slot;
            return g_str_slot[slot].buf;
        }
    }
    /* Not queued at the head (first group of a run, or the pump had no room):
     * the caller reads synchronously into its own staging buffer. */
    (void)m;
    g_str_misses++;
    return NULL;
}
#endif

void pb_stream_release(int ring)
{
    if (g_str_on && ring >= 0 && (uint32_t)ring < g_str_slots &&
        g_str_slot[ring].state == PB_CH_USED) {
        g_str_slot[ring].state = PB_CH_FREE;
        g_str_slot[ring].e = NULL;
#if PEBBLE_PACKED_RING
        if (g_str_pool)
            stream_pool_retire();
#endif
    }
}

void pb_stream_tensor_done(pb_model *m, const pb_entry *e)
{
    if (!g_str_on)
        return;
    if (g_str_e == e) {
        g_str_e = pb_rsp_successor(e);
        g_str_g = 0;
    }
    (void)m;
}

bool pb_stream_enabled(void) { return g_str_on; }
uint64_t pb_stream_stall_ticks(void) { return g_str_stall; }
uint64_t pb_stream_bytes_total(void) { return g_str_bytes; }
uint64_t pb_stream_pi_ticks(void) { return g_str_pi_ticks; }
uint64_t pb_pi_busy_hi(void) { return g_pi_busy_hi; }
uint64_t pb_pi_busy_lo(void) { return g_pi_busy_lo; }
uint64_t pb_pi_lag_max(void) { return g_pi_lag_max; }
uint64_t pb_pi_lag_sum(void) { return g_pi_lag_sum; }
uint64_t pb_pi_obs(void) { return g_pi_obs; }
uint32_t pb_stream_slots(void) { return g_str_slots; }
uint32_t pb_stream_misses(void) { return g_str_misses; }

#if PEBBLE_PI_ROOFLINE
/* PI-only roofline (t64-lead 12-07): replay the real group list the demo
 * streams, back to back, through the ring pump with no RSP work and no CPU
 * decode, and report the PI service time that list actually costs.  Three
 * passes one group per DMA (per-size rows) and three with the k<=4 batching
 * the demo issues.  Compile-time opt-in; the default build is unchanged. */
#define PIR_MAX_GROUPS 400u
#define PIR_MAX_SIZES  8u
static const pb_entry *g_pir_e[PIR_MAX_GROUPS];
static uint16_t g_pir_g[PIR_MAX_GROUPS];
static uint32_t g_pir_b[PIR_MAX_GROUPS];
static uint32_t g_pir_n;
static uint32_t g_pir_size[PIR_MAX_SIZES];
static uint32_t g_pir_sizes;

static uint32_t pir_size_bin(uint32_t bytes)
{
    for (uint32_t i = 0; i < g_pir_sizes; i++)
        if (g_pir_size[i] == bytes)
            return i;
    if (g_pir_sizes == PIR_MAX_SIZES)
        return PIR_MAX_SIZES - 1u;
    g_pir_size[g_pir_sizes] = bytes;
    return g_pir_sizes++;
}

static void pir_build(pb_model *m)
{
    const pb_entry *first = pb_rsp_first(m);
    const pb_entry *e = first;
    g_pir_n = 0;
    g_pir_sizes = 0;
    while (e) {
        if (stream_ok(m, e)) {
            const uint32_t ng = e->cols_padded / 64u;
            for (uint32_t g = 0; g < ng && g_pir_n < PIR_MAX_GROUPS; g++) {
                const uint32_t bytes = stream_group_bytes(m, e, g);
                g_pir_e[g_pir_n] = e;
                g_pir_g[g_pir_n] = (uint16_t)g;
                g_pir_b[g_pir_n] = bytes;
                (void)pir_size_bin(bytes);
                g_pir_n++;
            }
        }
        e = pb_rsp_successor(e);
        if (e == first)
            break;
    }
}

static void pir_replay(uint32_t batch, uint32_t passes)
{
    const char *mode = batch > 1u ? "batch" : "group";
    uint64_t sum_ticks = 0, sum_bytes = 0;
    uint32_t p;

    if (!g_str_on || g_pir_n == 0u) {
        debugf("T64BENCH,PI_ROOFLINE,mode=%s,groups=%" PRIu32 ",on=%d\n",
               mode, g_pir_n, (int)g_str_on);
        return;
    }
    g_dma_batch = batch;
    for (p = 0; p < passes; p++) {
        uint64_t bt[PIR_MAX_SIZES], bn[PIR_MAX_SIZES], bb[PIR_MAX_SIZES];
        uint32_t dma0 = g_dma_count, miss0 = g_str_misses, i, spins = 0;
        uint64_t t0 = TICKS_READ(), acc = 0, bytes = 0;
        uint64_t pibh0 = pb_pi_busy_hi(), pibl0 = pb_pi_busy_lo();
        int held[4];
        uint32_t nh = 0;

        for (i = 0; i < PIR_MAX_SIZES; i++)
            bt[i] = bn[i] = bb[i] = 0u;
        for (i = 0; i < g_pir_n; i++) {
            const uint32_t b = g_pir_b[i], bi = pir_size_bin(b);
            const uint8_t *src;
            int ring = -1;
            uint32_t ts, dt;
            /* Release the slot from `batch` groups back, as the pipeline's
             * recombine does: holding a whole batch in the pool is what lets
             * the pump issue the next DMA as one run (the demo's 105/token),
             * instead of one group at a time. */
            if (nh == batch) {
                pb_stream_release(held[0]);
                for (uint32_t h = 1; h < nh; h++)
                    held[h - 1u] = held[h];
                nh--;
            }
            ts = TICKS_READ();
            do {
                src = pb_stream_take(g_str_m, g_pir_e[i], g_pir_g[i], b, &ring);
            } while (!src && ++spins < 1000000u);
            if (!src)
                break;
            dt = TICKS_READ() - ts;
            held[nh++] = ring;
            acc += dt;
            bytes += b;
            bt[bi] += dt;
            bn[bi]++;
            bb[bi] += b;
        }
        while (nh)
            pb_stream_release(held[--nh]);
        {
            uint64_t wall = TICKS_READ() - t0;
            debugf("T64BENCH,PI_ROOFLINE,pass=%" PRIu32 ",mode=%s,batch=%" PRIu32
                   ",groups=%" PRIu32 ",dmas=%" PRIu32 ",bytes=%" PRIu64
                   ",ticks=%" PRIu64 ",total_ms=%.3f,ms_per_kb=%.4f"
                   ",mb_s=%.3f,misses=%" PRIu32
                   ",pi_busy_hi_ms=%.3f,pi_busy_lo_ms=%.3f\n",
                   p + 1u, mode, batch, i, g_dma_count - dma0, bytes, wall,
                   (double)wall * 1000.0 / TPS,
                   bytes ? (double)wall * 1000.0 * 1024.0 / (TPS * (double)bytes) : 0.0,
                   wall ? (double)bytes * TPS / (1048576.0 * (double)wall) : 0.0,
                   g_str_misses - miss0,
                   (double)(pb_pi_busy_hi() - pibh0) * 1000.0 / TPS,
                   (double)(pb_pi_busy_lo() - pibl0) * 1000.0 / TPS);
            (void)acc;
            sum_ticks += wall;
            sum_bytes += bytes;
            if (batch == 1u)
                for (i = 0; i < g_pir_sizes; i++)
                    if (bn[i])
                        debugf("T64BENCH,PI_ROOFLINE_SIZE,pass=%" PRIu32
                               ",size=%" PRIu32 ",n=%" PRIu64 ",bytes=%" PRIu64
                               ",total_ms=%.3f,ms_per_kb=%.4f\n",
                               p + 1u, g_pir_size[i], bn[i], bb[i],
                               (double)bt[i] * 1000.0 / TPS,
                               bb[i] ? (double)bt[i] * 1000.0 * 1024.0 /
                                           (TPS * (double)bb[i]) : 0.0);
            if (batch > 1u)
                debugf("T64BENCH,PI_ROOFLINE_BATCH,pass=%" PRIu32 ",batch=%" PRIu32
                       ",groups=%" PRIu32 ",dmas=%" PRIu32 ",bytes=%" PRIu64
                       ",total_ms=%.3f,ms_per_kb=%.4f,dmas_per_group=%.3f\n",
                       p + 1u, batch, i, g_dma_count - dma0, bytes,
                       (double)wall * 1000.0 / TPS,
                       bytes ? (double)wall * 1000.0 * 1024.0 / (TPS * (double)bytes) : 0.0,
                       i ? (double)(g_dma_count - dma0) / (double)i : 0.0);
        }
    }
    debugf("T64BENCH,PI_ROOFLINE_SUM,mode=%s,passes=%" PRIu32 ",bytes=%" PRIu64
           ",total_ms=%.3f,ms_per_kb=%.4f,mb_s=%.3f\n",
           mode, passes, sum_bytes, (double)sum_ticks * 1000.0 / TPS,
           sum_bytes ? (double)sum_ticks * 1000.0 * 1024.0 /
                           (TPS * (double)sum_bytes) : 0.0,
           sum_ticks ? (double)sum_bytes * TPS /
                           (1048576.0 * (double)sum_ticks) : 0.0);
}

static void pi_roofline(pb_model *m)
{
    debugf("T64BENCH,PI_ROOFLINE_START,pi_set=%u:%u:%u:%u,group_max=%" PRIu32 "\n",
           (unsigned)PIR_LAT, (unsigned)PIR_PWD, (unsigned)PIR_PGS,
           (unsigned)PIR_RLS, g_str_group);
    pir_build(m);
    pir_replay(1u, 3u);
    pir_replay(4u, 3u);
}
#else
static void pi_roofline(pb_model *m) { (void)m; }
#endif
#endif /* PEBBLE_RSP && PEBBLE_STREAM */

/* Tensors kept whole in RDRAM for the run: the largest streamed tensors that
 * fit what is left after the RSP staging slots.  The RSP path reads each group
 * in place instead of the cart. */
#define PB_RESIDENT_MAX 96u
#ifndef PB_RESIDENT_MARGIN
#define PB_RESIDENT_MARGIN 65536u  /* heap kept free for later allocations */
#endif
static struct { const pb_entry *e; const uint8_t *base; uint32_t bytes; }
    g_resident[PB_RESIDENT_MAX];
static uint32_t g_resident_n, g_resident_bytes;
#ifdef PB_HOST_PLATFORM
/* KV bytes a PEBBLE_CTX_FIT build frees for the ring (harness mirror only). */
static uint32_t g_ctx_heap;
/* Scale bytes the model preloaded before the ring sizes itself (mirror). */
static uint32_t g_scale_heap;
#endif

static const uint8_t *resident_ptr(const pb_entry *e)
{
    for (uint32_t i = 0; i < g_resident_n; i++)
        if (g_resident[i].e == e)
            return g_resident[i].base;
    return NULL;
}

/* Stream hook: non-NULL means this tensor's groups live in RDRAM. */
const uint8_t *pb_stream_resident(const pb_entry *e) { return resident_ptr(e); }

/* Bytes the allocator can still hand out: free chunks in the current arena
 * plus the RDRAM between the sbrk break and the heap top libdragon enforces
 * (main sets __heap_top).  mallinfo().fordblks is only the first part; the
 * step-1 build sized residency from it and, once the three slots were taken
 * first, saw 11,520 B and kept nothing. */
static uint32_t heap_avail(void)
{
#ifdef PB_HOST_PLATFORM
    /* Harness mirror of the guest budget after the three staging slots:
     * measured avail at pb_stream_init on the s3y2 console run.  A
     * PEBBLE_CTX_FIT build never allocates the KV beyond its run context and
     * adds those bytes back here (see g_ctx_heap in main). */
    return 1921336u + g_ctx_heap - g_resident_bytes - g_scale_heap;
#else
    extern char *__heap_top;
    extern void *sbrk(int);
    struct mallinfo mi = mallinfo();
    uintptr_t top = (uintptr_t)__heap_top;
    uintptr_t brk = (uintptr_t)sbrk(0);
    return (top > brk ? (uint32_t)(top - brk) : 0u) + (uint32_t)mi.fordblks;
#endif
}

static const uint8_t *cart_map(void *ctx, const pb_entry *e, uint32_t *bytes)
{
    (void)ctx;
    for (uint32_t i = 0; i < g_resident_n; i++)
        if (g_resident[i].e == e) {
            *bytes = g_resident[i].bytes;
            return g_resident[i].base;
        }
    return NULL;
}

/* One cart read per tensor at init.  Any failure leaves the rest streaming. */
static void resident_init(pb_model *m)
{
    int32_t order[PB_RESIDENT_MAX];
    uint32_t n = 0, avail;

#if PEBBLE_RSP && PEBBLE_STREAM
    /* resident_init runs before pb_stream_init so the ring is sized on the
     * heap residency leaves, so the compile-time budget decides here, not
     * pb_stream_enabled() (false until the ring exists): no budget = the ring
     * owns the whole heap. */
    if (PEBBLE_RESIDENT_BYTES == 0u) {
        m->map = NULL;
        debugf("T64BENCH,PEBBLE_RESIDENT,bytes=0,tensors=0,slots=%" PRIu32
               ",free=%" PRIu32 "\n", pb_rsp_slots(), heap_avail());
        return;
    }
#endif
    if (pb_rsp_slots() == 0u)
        return;                 /* CPU path: nothing streams through the map */
    avail = heap_avail();

    /* Largest first, by payload bytes; only tensors the RSP stages. */
    for (uint32_t t = 0; t < m->h.tensor_count && n < PB_RESIDENT_MAX; t++) {
        const pb_entry *e = &m->tensors[t];
        uint32_t bytes;
        uint32_t k;
        if (e->kind != 0u || !pb_rec_width_ok(e))
            continue;
        bytes = pb_resident_payload(e);
        for (k = n; k > 0u; k--) {
            const pb_entry *p = &m->tensors[(uint32_t)order[k - 1u]];
            if (pb_resident_payload(p) >= bytes)
                break;
            order[k] = order[k - 1u];
        }
        order[k] = (int32_t)t;
        n++;
    }

    for (uint32_t i = 0; i < n; i++) {
        const pb_entry *e = &m->tensors[(uint32_t)order[i]];
        uint32_t bytes = pb_resident_payload(e);
        uint8_t *p;
#if PEBBLE_RESIDENT_BYTES > 0u
        if (g_resident_bytes + bytes > PEBBLE_RESIDENT_BYTES)
            continue;           /* over the residency budget: try a smaller one */
#endif
        if (bytes + PB_RESIDENT_MARGIN > avail)
            continue;           /* would eat the margin: keep it streaming */
        p = memalign(16, ((size_t)bytes + 15u) & ~(size_t)15u);
        if (!p)
            continue;
        if (!cart_read(NULL, m->h.data_off + e->code_off, p, bytes)) {
            free(p);
            continue;
        }
        data_cache_hit_writeback(p, bytes);
        g_resident[g_resident_n].e = e;
        g_resident[g_resident_n].base = p;
        g_resident[g_resident_n].bytes = bytes;
        g_resident_n++;
        g_resident_bytes += bytes;
        avail = heap_avail();
    }
    m->map = g_resident_n ? cart_map : NULL;
    debugf("T64BENCH,PEBBLE_RESIDENT,bytes=%" PRIu32 ",tensors=%" PRIu32
           ",slots=%" PRIu32 ",free=%" PRIu32 "\n", g_resident_bytes,
           g_resident_n, pb_rsp_slots(), heap_avail());
}

/* ------------------------------------------------------------ demo assets */

typedef struct {
    uint16_t *ids;
    uint32_t n_ids;
    const char *label;
    char label_buf[96];
} demo_prompt;

static uint8_t *rom_copy(const char *name, uint32_t *out_bytes)
{
    /* dfs_rom_addr() returns the KSEG1 view (0xB0000000 + PI offset); the PI
     * wants the physical bus address, as the pack reader already masks. Without
     * the mask ares returned open-bus data and the demo failed prompts_magic. */
    uint32_t addr = dfs_rom_addr(name) & 0x1FFFFFFFu;
    int size = dfs_rom_size(name);
    uint8_t *p;
    if (!addr || size <= 0)
        return NULL;
    p = memalign(16, ((size_t)size + 15u) & ~(size_t)15u);
    if (!p)
        return NULL;
    for (uint32_t done = 0; done < (uint32_t)size;) {
        uint32_t here = addr + done;
        uint32_t chunk = 0x10000u - (here & 0xFFFFu);
        if (chunk > (uint32_t)size - done)
            chunk = (uint32_t)size - done;
        data_cache_hit_writeback_invalidate(p + done, chunk);
        dma_read_async(p + done, here, chunk);
        dma_wait();
        done += chunk;
    }
    *out_bytes = (uint32_t)size;
    return p;
}

static inline uint32_t rd32(const uint8_t *p)
{
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static inline uint16_t rd16(const uint8_t *p)
{
    return (uint16_t)(((uint16_t)p[0] << 8) | (uint16_t)p[1]);
}

static uint32_t align4(uint32_t v) { return (v + 3u) & ~3u; }

/* --------------------------------------------------------------- generation */

static char g_text[TEXT_CAP];
static uint32_t g_text_len;

static void text_reset(const char *label)
{
    g_text_len = 0;
    g_text[0] = '\0';
    if (!label)
        return;
    while (*label && g_text_len + 1u < TEXT_CAP) {
        char c = *label++;
        if (c == '\n' || c == '\r' || (unsigned char)c < 0x20)
            c = ' ';
        g_text[g_text_len++] = c;
    }
    g_text[g_text_len] = '\0';
}

static void text_append(const char *s)
{
    while (*s && g_text_len + 1u < TEXT_CAP)
        g_text[g_text_len++] = *s++;
    g_text[g_text_len] = '\0';
}

static const char *token_text(const uint8_t *vocab, uint32_t vocab_count,
                              uint32_t id, char *scratch, uint32_t cap)
{
    uint32_t i, off = 8u;
    if (id >= vocab_count)
        return "";
    for (i = 0; i < id; i++) {
        uint32_t len = rd32(vocab + off);
        off += 4u + align4(len);
    }
    {
        uint32_t len = rd32(vocab + off);
        const char *src = (const char *)vocab + off + 4u;
        uint32_t n = 0;
        while (n < len && n + 1u < cap)
            scratch[n] = src[n], n++;
        scratch[n] = '\0';
    }
    return scratch;
}

#if PEBBLE_NO_FENCES
/* Build the ban mask over the vocab: a token whose text contains a backtick
 * is marked. Cheap one-shot pass at model init, before any generation. Purely
 * decoder-side suppression; the model, prompts and pack are untouched. */
static void build_ban_mask(const uint8_t *vocab, uint32_t vocab_count)
{
    static char scratch[32];
    uint32_t i, banned = 0;
    g_banned_n = vocab_count;
    g_banned = (uint8_t *)malloc(vocab_count ? vocab_count : 1u);
    if (!g_banned) {
        g_banned_count = 0;
        return;
    }
    memset(g_banned, 0, vocab_count);
    for (i = 0; i < vocab_count; i++) {
        const char *text = token_text(vocab, vocab_count, i, scratch,
                                      sizeof scratch);
        if (strchr(text, (int)0x60) != NULL) {
            g_banned[i] = 1;
            banned++;
        }
    }
    g_banned_count = banned;
}
#endif

static int run_demo(pb_model *m, const demo_prompt *prompts, uint32_t n_prompts,
                    const uint8_t *vocab, uint32_t vocab_count, uint32_t gen_tokens,
                    t64_status_data *status)
{
    uint64_t total_ticks = 0, total_pi = 0, total_bytes = 0;
    uint64_t total_pi_bhi = 0, total_pi_blo = 0;
    uint32_t total_pi_lag = 0;
    uint32_t total_tokens = 0, p, budget_hit = 0;

    status->prompts = n_prompts;
    for (p = 0; p < n_prompts; p++) {
        const demo_prompt *pr = &prompts[p];
        uint32_t i, made = 0;
        uint16_t next;
        char scratch[64];
        char phase[24];

        pb_reset(m);
        pb_sampler_clear(&g_sampler);
#if PEBBLE_RSP && PEBBLE_STREAM
#if PEBBLE_DEPTH_SWEEP
        /* s3y4: prompt p runs at depth g_ring_depth_cycle[p].  p=0 keeps the
         * boot ring (full heap); later prompts free and resize the pool. */
        if (p != 0u) {
            g_ring_groups_cap = g_ring_depth_cycle[p % 5u];
            pb_stream_shutdown(m);
            pb_stream_init(m);
            pb_stream_prime(m);
        }
        debugf("T64BENCH,PEBBLE_DEPTH,prompt=%u,depth=%u\n",
               (unsigned)(p + 1u),
               (unsigned)(p != 0u ? g_ring_depth_cycle[p % 5u] : 14u));
#endif
        /* s3y5: groups per PI DMA, one value per prompt; the ring keeps the
         * full-depth s3y2 layout (PEBBLE_DEPTH_SWEEP=0). */
        g_dma_batch = g_dma_batch_cycle[p % 5u];
        debugf("T64BENCH,PEBBLE_DMA,prompt=%u,batch=%u\n",
               (unsigned)(p + 1u), (unsigned)g_dma_batch);
#endif
        text_reset(pr->label);
        snprintf(phase, sizeof phase, "PREFILL %u/%u", (unsigned)(p + 1u),
                 (unsigned)n_prompts);
        status->phase = phase;
        status->prompt = p + 1u;
        status->token = 0;
        status->tokens = gen_tokens;
        status->text = g_text;
        status->verification = "RUN";
        t64_status_update(status);

        for (i = 0; i < pr->n_ids; i++)
            if (!feed(m, pr->ids[i])) {
                debugf("T64BENCH,PEBBLE_FAIL,stage=prefill,prompt=%u\n",
                       (unsigned)(p + 1u));
                return 1;
            }

        next = pick_next(m);
        snprintf(phase, sizeof phase, "GEN %u/%u", (unsigned)(p + 1u),
                 (unsigned)n_prompts);
        status->phase = phase;

        for (i = 0; i < gen_tokens; i++) {
            uint16_t in = next;
            pb_pi_phase_set(0);
            if (total_ticks >= PEBBLE_BUDGET_TICKS) {
                budget_hit = 1;
                break;
            }
            uint32_t t0 = TICKS_READ();
            uint32_t pi0 = g_pi_ticks, dma0 = g_dma_count;
            uint32_t rsp0 = pb_rsp_ticks(), rspc0 = pb_rsp_commands();
            uint64_t bytes0 = m->bytes_read;
            uint64_t other0 = g_other_pi_bytes;
            uint64_t scan0 = pb_scan_ticks();
            uint64_t scanp0 = pb_scan_prep_ticks();
            uint64_t scank0 = pb_scan_kernel_ticks();
            uint64_t spt0 = pb_scan_table_ticks(), spk0 = pb_scan_k_ticks();
            uint64_t spq0 = pb_scan_q_ticks(), spw0 = pb_scan_wb_ticks();
            uint64_t spi0 = pb_scan_inv_ticks();
#if PEBBLE_RSP && PEBBLE_STREAM
            uint64_t stall0 = pb_stream_stall_ticks();
            uint64_t ringb0 = pb_stream_bytes_total();
            uint64_t ringpi0 = pb_stream_pi_ticks();
            uint64_t pibh0 = pb_pi_busy_hi(), pibl0 = pb_pi_busy_lo();
            uint64_t pils0 = pb_pi_lag_sum(), pilm0 = pb_pi_lag_max(), pio0 = pb_pi_obs();
            uint64_t pii0[5], piip0[6], pimax0, pin0;
            uint32_t pir, piph;
            for (pir = 0; pir < 5u; pir++)
                pii0[pir] = pb_pi_idle_tick((int)pir);
            for (piph = 0; piph < 6u; piph++)
                piip0[piph] = pb_pi_idle_phase_tick((int)piph);
            pimax0 = pb_pi_idle_max_ticks();
            pin0 = pb_pi_idle_count();
#else
            uint64_t pibh0 = 0, pibl0 = 0, pils0 = 0, pilm0 = 0, pio0 = 0;
            uint64_t pii0[5] = {0, 0, 0, 0, 0}, piip0[6] = {0, 0, 0, 0, 0, 0};
            uint64_t pimax0 = 0, pin0 = 0;
            uint64_t pii[5] = {0, 0, 0, 0, 0}, piip[6] = {0, 0, 0, 0, 0, 0};
            uint64_t pimax = 0, pin = 0;
#endif
            bool ok = feed(m, next);
#if !defined(T64_GUEST)
            {
                static int idlog = -1;
                if (idlog < 0) idlog = getenv("PEBBLE_IDLOG") != NULL;
                if (idlog)
                    debugf("T64BENCH,PEBBLE_ID,prompt=%u,step=%u,id=%u\n",
                           (unsigned)(p + 1u), (unsigned)i, (unsigned)next);
            }
#endif
            uint32_t t1 = TICKS_READ();
            pb_pi_idle_flush();
            uint32_t ticks = t1 - t0;
            uint32_t pi_ticks = g_pi_ticks - pi0;
            uint32_t rsp_ticks = pb_rsp_ticks() - rsp0;
            uint32_t rsp_cmds = pb_rsp_commands() - rspc0;
            uint32_t dmas = g_dma_count - dma0;
            uint64_t bytes = m->bytes_read - bytes0;
            uint64_t other_bytes = g_other_pi_bytes - other0;
            uint64_t scan_ticks = pb_scan_ticks() - scan0;
            uint64_t scan_prep = pb_scan_prep_ticks() - scanp0;
            uint64_t scan_kernel = pb_scan_kernel_ticks() - scank0;
            uint64_t spt = pb_scan_table_ticks() - spt0;
            uint64_t spk = pb_scan_k_ticks() - spk0;
            uint64_t spq = pb_scan_q_ticks() - spq0;
            uint64_t spw = pb_scan_wb_ticks() - spw0;
            uint64_t spi = pb_scan_inv_ticks() - spi0;
#if PEBBLE_RSP && PEBBLE_STREAM
            uint64_t stall_ticks = pb_stream_stall_ticks() - stall0;
            uint64_t ringb = pb_stream_bytes_total() - ringb0;
            uint64_t ringpi = pb_stream_pi_ticks() - ringpi0;
            uint64_t pibh = pb_pi_busy_hi() - pibh0;
            uint64_t pibl = pb_pi_busy_lo() - pibl0;
            uint64_t pils = pb_pi_lag_sum() - pils0;
            uint64_t pilm = pb_pi_lag_max() - pilm0;
            uint64_t pio = pb_pi_obs() - pio0;
            uint64_t pii[5], piip[6], pimax, pin;
            for (pir = 0; pir < 5u; pir++)
                pii[pir] = pb_pi_idle_tick((int)pir) - pii0[pir];
            for (piph = 0; piph < 6u; piph++)
                piip[piph] = pb_pi_idle_phase_tick((int)piph) - piip0[piph];
            pimax = pb_pi_idle_max_ticks() - pimax0;
            pin = pb_pi_idle_count() - pin0;
            (void)pibh0; (void)pibl0; (void)pils0; (void)pilm0;
#else
            uint64_t stall_ticks = 0;
            uint64_t ringb = 0;
            uint64_t ringpi = 0;
            uint64_t pibh = 0, pibl = 0, pils = 0, pilm = 0, pio = 0;
#endif

            if (!ok) {
                debugf("T64BENCH,PEBBLE_FAIL,stage=step,prompt=%u,step=%u\n",
                       (unsigned)(p + 1u), (unsigned)i);
                return 1;
            }
            total_ticks += ticks;
            total_pi += pi_ticks;
            total_pi_bhi += pibh;
            total_pi_blo += pibl;
            if (pilm > total_pi_lag)
                total_pi_lag = (uint32_t)pilm;
            total_bytes += bytes;
            total_tokens++;
            made++;
            {
                next = pick_next(m);
                text_append(token_text(vocab, vocab_count, in, scratch,
                                       sizeof scratch));
                status->token = made;
                status->measured_tokens = total_tokens;
                status->total_ticks = total_ticks;
                status->last_ticks = ticks;
                status->pi_bytes += bytes;
                status->text = g_text;
                status->verification = "RUN";
                t64_status_update(status);
                debugf("T64BENCH,PEBBLE_TOKEN,prompt=%u,step=%u,in=%u,out=%u,"
                       "ticks=%" PRIu32 ",ms=%.3f,pi_ticks=%" PRIu32
                       ",pi_ms=%.3f,pi_bytes=%" PRIu64 ",pi_dma=%" PRIu32
                       ",rsp_ticks=%" PRIu32 ",rsp_ms=%.3f,rsp_cmds=%" PRIu32
                       ",cpu_ms=%.3f,stream_mb_s=%.4f,scan_ms=%.3f"
                       ",scan_prep_ms=%.3f,scan_kernel_ms=%.3f"
                       ",stall_ms=%.3f,ring_bytes=%" PRIu64
                       ",ring_pi_ms=%.3f,pi_busy_hi_ms=%.3f"
                       ",pi_busy_lo_ms=%.3f,pi_lag_max_ms=%.3f"
                       ",pi_lag_avg_us=%.1f,pi_obs=%" PRIu64
                       ",pi_idle_qfull_ms=%.3f,pi_idle_noent_ms=%.3f"
                       ",pi_idle_noslot_ms=%.3f,pi_idle_other_ms=%.3f"
                       ",pi_idle_max_ms=%.3f,pi_idle_n=%" PRIu64
                       ",other_pi_bytes=%" PRIu64 ",ok=1\n",
                       (unsigned)(p + 1u), (unsigned)i, (unsigned)in,
                       (unsigned)next, ticks, (double)ticks * 1000.0 / TPS,
                       pi_ticks, (double)pi_ticks * 1000.0 / TPS,
                       bytes, dmas,
                       rsp_ticks, (double)rsp_ticks * 1000.0 / TPS,
                       rsp_cmds,
                       ticks >= pi_ticks + rsp_ticks
                           ? (double)(ticks - pi_ticks - rsp_ticks) * 1000.0 / TPS
                           : 0.0,
                       pi_ticks ? (double)bytes * TPS / (1048576.0 * (double)pi_ticks)
                                : 0.0,
                       (double)scan_ticks * 1000.0 / TPS,
                       (double)scan_prep * 1000.0 / TPS,
                       (double)scan_kernel * 1000.0 / TPS,
                       (double)stall_ticks * 1000.0 / TPS, ringb,
                       (double)ringpi * 1000.0 / TPS,
                       (double)pibh * 1000.0 / TPS,
                       (double)pibl * 1000.0 / TPS,
                       (double)pilm * 1000.0 / TPS,
                       pio ? (double)pils * 1000000.0 / (TPS * (double)pio) : 0.0,
                       pio,
                       (double)pii[PI_IDLE_QFULL] * 1000.0 / TPS,
                       (double)pii[PI_IDLE_NOENT] * 1000.0 / TPS,
                       (double)pii[PI_IDLE_NOSLOT] * 1000.0 / TPS,
                       (double)pii[PI_IDLE_OTHER] * 1000.0 / TPS,
                       (double)pimax * 1000.0 / TPS,
                       pin, other_bytes);
                debugf("T64BENCH,PI_PHASE,recomb_ms=%.3f,prep_ms=%.3f"
                       ",drain_ms=%.3f,wait_ms=%.3f,boundary_ms=%.3f"
                       ",other_ms=%.3f\n",
                       (double)piip[1] * 1000.0 / TPS,
                       (double)piip[2] * 1000.0 / TPS,
                       (double)piip[3] * 1000.0 / TPS,
                       (double)piip[4] * 1000.0 / TPS,
                       (double)piip[5] * 1000.0 / TPS,
                       (double)piip[0] * 1000.0 / TPS);
                debugf("T64BENCH,SCAN_SPLIT,table_ms=%.3f,k_ms=%.3f,q_ms=%.3f,"
                       "wb_ms=%.3f,inv_ms=%.3f\n",
                       (double)spt * 1000.0 / TPS, (double)spk * 1000.0 / TPS,
                       (double)spq * 1000.0 / TPS, (double)spw * 1000.0 / TPS,
                       (double)spi * 1000.0 / TPS);
            }
            if (next == 0) /* <|eos|> */
                break;
        }

        debugf("T64BENCH,PEBBLE_PROMPT,prompt=%u,tokens=%u,budget=%s,text=%s\n",
               (unsigned)(p + 1u), (unsigned)made,
               budget_hit ? "exhausted" : "ok", g_text);
        if (budget_hit)
            break;
    }

    status->phase = "DONE";
    status->measured_tokens = total_tokens;
    status->total_ticks = total_ticks;
    status->text = g_text;
    status->verification = "PASS";
    t64_status_update(status);

    debugf("T64BENCH,PEBBLE_STAGES,stage_ms=%.3f,recomb_ms=%.3f,"
           "submit_ms=%.3f,wait_ms=%.3f,scan_ms=%.3f,stall_ms=%.3f"
           ",slots=%" PRIu32 ",resident=%" PRIu32
#if PEBBLE_RSP && PEBBLE_STREAM
           ",ring_slots=%" PRIu32 ",ring_bytes=%" PRIu64 ",ring_misses=%" PRIu32
           ",ring_pi_s=%.3f,pi_busy_hi_ms=%.3f,pi_busy_lo_ms=%.3f"
           ",pi_lag_max_ms=%.3f"
#endif
#if PEBBLE_RSP_SCAN
           ",max_mb=%.5f,da_clamp=%" PRIu32 ",state_sat=%" PRIu32
           ",k_clamp=%" PRIu32 ",max_state=%" PRId32 ",max_dotq=%" PRId32
#endif
           "\n",
           total_tokens ? (double)pb_rsp_stage_ticks() * 1000.0 / (TPS * total_tokens) : 0.0,
           total_tokens ? (double)pb_rsp_recomb_ticks() * 1000.0 / (TPS * total_tokens) : 0.0,
           total_tokens ? (double)pb_rsp_submit_ticks() * 1000.0 / (TPS * total_tokens) : 0.0,
           total_tokens ? (double)pb_rsp_ticks() * 1000.0 / (TPS * total_tokens) : 0.0,
           total_tokens ? (double)pb_scan_ticks() * 1000.0 / (TPS * total_tokens) : 0.0,
           total_tokens ? (double)(
#if PEBBLE_RSP && PEBBLE_STREAM
               pb_stream_stall_ticks()
#else
               (uint64_t)0
#endif
           ) * 1000.0 / (TPS * total_tokens) : 0.0,
           pb_rsp_slots(), g_resident_bytes
#if PEBBLE_RSP && PEBBLE_STREAM
           , pb_stream_slots(), pb_stream_bytes_total(), pb_stream_misses(),
           (double)pb_stream_pi_ticks() / TPS,
           total_tokens ? (double)total_pi_bhi * 1000.0 / (TPS * total_tokens) : 0.0,
           total_tokens ? (double)total_pi_blo * 1000.0 / (TPS * total_tokens) : 0.0,
           (double)total_pi_lag * 1000.0 / TPS
#endif
#if PEBBLE_RSP_SCAN
           , (double)pb_scan_max_mb(), pb_scan_da_clamps(),
           pb_scan_state_sats(), pb_scan_k_clamps(),
           pb_scan_max_state(), pb_scan_max_dotq()
#endif
           );

#if PEBBLE_RSP && PEBBLE_STREAM && PEBBLE_PIPELINE
    debugf("T64BENCH,PEBBLE_PIPE,early_jobs=%" PRIu32 ",early_ms=%.3f\n",
           pb_rsp_early_jobs(),
           total_tokens ? (double)pb_rsp_early_ticks() * 1000.0 / (TPS * total_tokens) : 0.0);
#endif

#if PEBBLE_TIMELINE && PEBBLE_PIPELINE
    debugf("T64BENCH,PEBBLE_TL,submits=%" PRIu64 ",rsp_busy_ms=%.3f,"
           "recomb_in_rsp_ms=%.3f\n",
           pb_tl_submits(),
           total_tokens ? (double)pb_tl_rsp_busy() * 1000.0 / (TPS * total_tokens) : 0.0,
           total_tokens ? (double)pb_tl_recomb_in_rsp() * 1000.0 / (TPS * total_tokens) : 0.0);
#endif

#if PEBBLE_RSP && PEBBLE_STREAM && PEBBLE_PACKED_RING
    if (g_str_pool)
        debugf("T64BENCH,PEBBLE_ARENA,cap=%" PRIu32 ",peak=%" PRIu32
               ",wraps=%" PRIu32 "\n", g_pool_cap, g_pool_high, g_pool_wraps);
#endif

    debugf("T64BENCH,PEBBLE_DONE,build=%s,pack_bytes=%" PRIu32 ",vocab=%u,"
           "d_model=%u,layers=%u,prompts=%u,tokens=%u,gen_target=%u,"
           "ticks=%" PRIu64 ",ms_per_token=%.3f,pi_ms_per_token=%.3f,"
           "rsp_ms_per_token=%.3f,rsp_cmds=%" PRIu32
           ",pi_bytes=%" PRIu64 ",budget=%s,text=%s\n",
           T64_BUILD_SHA, g_pack.bytes, (unsigned)m->h.vocab,
           (unsigned)m->h.d_model, (unsigned)m->h.n_layers, (unsigned)n_prompts,
           (unsigned)total_tokens, (unsigned)gen_tokens, total_ticks,
           total_tokens ? (double)total_ticks * 1000.0 / (TPS * total_tokens) : 0.0,
           total_tokens ? (double)total_pi * 1000.0 / (TPS * total_tokens) : 0.0,
           total_tokens
               ? (double)pb_rsp_ticks() * 1000.0 / (TPS * total_tokens) : 0.0,
           pb_rsp_commands(),
           total_bytes, budget_hit ? "exhausted" : "ok", g_text);
    return 0;
}

/* --------------------------------------------------------------------- main */

/* Physical RDRAM use of the demo as newlib sees it. arena is how far the heap
 * break has grown from _end, uordblks is live allocation; both come from the
 * console's own allocator, not a host model. */
static void report_mem(const pb_model *m, const char *phase)
{
#ifdef PB_HOST_PLATFORM
    /* macOS/glibc host builds have no newlib mallinfo(); the host harness is
     * control-flow evidence only, so the allocator row is zero there. */
    debugf("T64BENCH,PEBBLE_MEM,phase=%s,arena=0,uordblks=0,fordblks=0,"
           "keepcost=0,resident_f32=%" PRIu32 "\n",
           phase, m->r_const_words * 4u);
#else
    struct mallinfo mi = mallinfo();
    debugf("T64BENCH,PEBBLE_MEM,phase=%s,arena=%d,uordblks=%d,fordblks=%d,"
           "keepcost=%d,resident_f32=%" PRIu32 "\n",
           phase, mi.arena, mi.uordblks, mi.fordblks, mi.keepcost,
           m->r_const_words * 4u);
#endif
}


static void mem_row(const char *phase)
{
#ifdef PB_HOST_PLATFORM
    debugf("T64BENCH,PEBBLE_MEM,phase=%s,arena=0,uordblks=0,fordblks=0,"
           "keepcost=0,resident_f32=0\n", phase);
#else
    struct mallinfo mi = mallinfo();
    debugf("T64BENCH,PEBBLE_MEM,phase=%s,arena=%d,uordblks=%d,fordblks=%d,"
           "keepcost=%d,resident_f32=0\n", phase, mi.arena, mi.uordblks,
           mi.fordblks, mi.keepcost);
#endif
}

static int fail(const char *stage, t64_status_data *status)
{
    debugf("T64BENCH,PEBBLE_FAIL,stage=%s\n", stage);
    if (status) {
        status->phase = "FAILED";
        status->reason = stage;
        status->verification = "FAIL";
        t64_status_update(status);
    }
    return 1;
}

int main(void)
{
    extern char *__heap_top;
    t64_status_data status = { .phase = "BOOT" };
    pb_model model;
    uint8_t *prompts_raw = NULL, *vocab_raw = NULL;
    uint32_t prompts_bytes = 0, vocab_bytes = 0;
    demo_prompt prompts[16];
    uint32_t n_prompts = 0, vocab_count = 0, off, p;
    uint32_t ctx_run;
    uint32_t boot_state[4];

    t64_crash_recovery_install();
    mem_row("boot");
    t64_status_init("pebble25 demo", T64_BUILD_SHA);
    mem_row("status");
    /* Diagnostic boot row: proves the console is executing this ROM and reports
     * the installed RDRAM before any asset or model work. The short wait lets
     * the host's debug listener attach after upload. */
    wait_ms(2000);
    debugf("T64BENCH,PEBBLE_BOOT,build=%s,mem=%u\n",
           T64_BUILD_SHA, (unsigned)get_memory_size());
    t64_status_update(&status);

    if (get_memory_size() < 8 * 1024 * 1024)
        return fail("no_expansion_pak", &status);

    __heap_top = (char *)PEBBLE_HEAP_TOP;
    debug_init_usblog();
    mem_row("usb");
#if PEBBLE_EMU_LOG
    /* EMU builds only (Makefile PEBBLE_EMU_LOG=1): also log to the emulator
     * ISViewer channel so ares captures T64BENCH lines. Never physical evidence. */
    debug_init_emulog();
#endif
    sc64aux_init(NULL);
    mem_row("aux");

    boot_state[0] = PIR_LAT;
    boot_state[1] = PIR_PWD;
    boot_state[2] = PIR_PGS;
    boot_state[3] = PIR_RLS;

    if (dfs_init(DFS_DEFAULT_LOCATION) != DFS_ESUCCESS)
        return fail("dfs_init", &status);
    mem_row("dfs");

    {
        int pack_size = dfs_rom_size("pack.t64p");
        g_pack.addr = dfs_rom_addr("pack.t64p") & 0x1FFFFFFFu;
        g_pack.bytes = pack_size > 0 ? (uint32_t)pack_size : 0u;
    }
    if (!g_pack.addr || g_pack.bytes == 0)
        return fail("no_pack", &status);
    status.phase = "LOAD";
    t64_status_update(&status);

    prompts_raw = rom_copy("prompts.bin", &prompts_bytes);
    vocab_raw = rom_copy("vocab.bin", &vocab_bytes);
    if (!prompts_raw || !vocab_raw)
        return fail("assets", &status);
    mem_row("assets");
    if (prompts_bytes < 8u || rd32(prompts_raw) != PROMPTS_MAGIC)
        return fail("prompts_magic", &status);
    if (vocab_bytes < 8u || rd32(vocab_raw) != VOCAB_MAGIC)
        return fail("vocab_magic", &status);

    n_prompts = rd32(prompts_raw + 4);
    vocab_count = rd32(vocab_raw + 4);
    if (n_prompts == 0 || n_prompts > 16u)
        return fail("prompt_count", &status);
    off = 8u;
    for (p = 0; p < n_prompts; p++) {
        demo_prompt *pr = &prompts[p];
        uint32_t n_ids, label_len, k;
        if (off + 8u > prompts_bytes)
            return fail("prompts_parse", &status);
        n_ids = rd32(prompts_raw + off);
        label_len = rd32(prompts_raw + off + 4u);
        off += 8u;
        if (n_ids == 0 || n_ids > PEBBLE_MAX_CTX || off + align4(n_ids * 2u) + label_len > prompts_bytes)
            return fail("prompts_size", &status);
        pr->n_ids = n_ids;
        pr->ids = memalign(16, align4(n_ids * 2u));
        if (!pr->ids)
            return fail("prompts_alloc", &status);
        for (k = 0; k < n_ids; k++)
            pr->ids[k] = rd16(prompts_raw + off + 2u * k);
        off += align4(n_ids * 2u);
        {
            /* Truncate only the displayed copy; advance by the stored length so
             * labels >= 96 bytes do not desynchronise the following prompts. */
            uint32_t shown = label_len;
            if (shown >= sizeof pr->label_buf)
                shown = sizeof pr->label_buf - 1u;
            memcpy(pr->label_buf, prompts_raw + off, shown);
            pr->label_buf[shown] = '\0';
        }
        pr->label = pr->label_buf;
        off += align4(label_len);
    }

    /* Fast cartridge timing used by every measured SC64 run in this repo. */
    #ifndef PB_HOST_PLATFORM
    if (PEBBLE_PI_PWD == 0u && !t64_pwd0_enable_or_boot()) { t64_hwtelemetry_logf("ERROR,pebble_pi_pwd0_arm_failed\n"); status.phase = "PI_ARM_FAILED"; t64_status_update(&status); for (;;) { sc64aux_poll(); wait_ms(10); } }
    #endif
    PIR_LAT = (PEBBLE_PI_PWD == 0u ? 40u : 5u); PIR_PWD = PEBBLE_PI_PWD; PIR_PGS = 15u; PIR_RLS = 0u;

#if PEBBLE_NO_FENCES
    build_ban_mask(vocab_raw, vocab_count);
#endif
    status.phase = "INIT";
    t64_status_update(&status);
    ctx_run = PEBBLE_MAX_CTX;
#if PEBBLE_CTX_FIT
    {
        uint32_t need = 0, max_prompt = 0;
        for (p = 0; p < n_prompts; p++)
            if (prompts[p].n_ids > max_prompt)
                max_prompt = prompts[p].n_ids;
        need = max_prompt + (uint32_t)PEBBLE_GEN_TOKENS + 1u; /* gen tail + last slot */
        if (need < 8u)
            need = 8u;
        if (need < PEBBLE_MAX_CTX)
            ctx_run = need;
        debugf("T64BENCH,PEBBLE_CTX,fit=1,ctx=%" PRIu32 ",max_prompt=%" PRIu32
               ",gen=%u,max_ctx=%u\n", ctx_run, max_prompt,
               (unsigned)PEBBLE_GEN_TOKENS, (unsigned)PEBBLE_MAX_CTX);
    }
#endif
    if (!pb_model_init(&model, NULL, cart_read, ctx_run))
        return fail("model_init", &status);
#ifdef PB_HOST_PLATFORM
    g_scale_heap = model.scale_res_bytes;
#endif
#if defined(PB_HOST_PLATFORM) && PEBBLE_CTX_FIT
    /* The harness mirror of the guest heap below is a fixed measurement from a
     * PEBBLE_MAX_CTX build; add back the KV bytes this build never allocates so
     * the host ring depth tracks the console one. Values only, no numerics. */
    g_ctx_heap = (uint32_t)((size_t)(PEBBLE_MAX_CTX - ctx_run) *
                            (size_t)model.n_attn * 2u * model.h.attn_heads *
                            pb_head_dim(&model.h) * sizeof(float));
#endif
    model.prefetch = cart_prefetch;
    report_mem(&model, "model");
    pb_rsp_prealloc(&model);   /* slots first: residency is sized after them */
    report_mem(&model, "slots");
    /* Residency before the ring: the ring then sizes its slots from the
     * largest *streamed* group and takes whatever heap is left. */
    resident_init(&model);
#if PEBBLE_RSP && PEBBLE_STREAM
    pb_stream_init(&model);    /* ring takes the heap left by the residency budget */
    report_mem(&model, "ring");
#endif
    report_mem(&model, "init");
#if PEBBLE_RSP && PEBBLE_STREAM
    pb_stream_prime(&model);   /* first requests only after residency is known */
#endif

    pb_sampler_init(&g_sampler, PEBBLE_SEED, PEBBLE_TOP_K, PEBBLE_TEMP_Q8,
                    PEBBLE_REP_Q8, PEBBLE_REP_WINDOW);
    debugf("T64BENCH,PEBBLE_DECODE,sampling=%d,top_k=%u,temp_q8=%u,rep_q8=%u,"
           "rep_window=%u,seed=0x%08" PRIx32
#if PEBBLE_NO_FENCES
           ",fences=1,banned=%u"
#endif
           "\n", (int)PEBBLE_SAMPLING,
           (unsigned)PEBBLE_TOP_K, (unsigned)PEBBLE_TEMP_Q8, (unsigned)PEBBLE_REP_Q8,
           (unsigned)PEBBLE_REP_WINDOW, (uint32_t)PEBBLE_SEED
#if PEBBLE_NO_FENCES
           , (unsigned)g_banned_count
#endif
    );
    debugf("T64BENCH,PEBBLE_START,build=%s,pack_addr=0x%" PRIx32 ",pi_set=%u:%u:%u:%u,"
           "pack=%" PRIu32 ",payload=%" PRIu32
           ",vocab=%u,d_model=%u,layers=%u,mamba=%d,attn=%d,group=%u,rsp=%d,"
           "resident_f32=%" PRIu32 ",prompts=%u,gen=%u,ctx=%u,pi=%u:%u:%u:%u\n",
           T64_BUILD_SHA, g_pack.addr, (unsigned)PIR_LAT, (unsigned)PIR_PWD,
           (unsigned)PIR_PGS, (unsigned)PIR_RLS, g_pack.bytes, pb_pack_bytes(&model),
           (unsigned)model.h.vocab, (unsigned)model.h.d_model,
           (unsigned)model.h.n_layers, (int)model.n_mamba, (int)model.n_attn,
           (unsigned)model.h.group, (int)PEBBLE_RSP, model.r_const_words * 4u,
           (unsigned)n_prompts, (unsigned)PEBBLE_GEN_TOKENS, (unsigned)model.ctx,
           (unsigned)boot_state[0],
           (unsigned)boot_state[1], (unsigned)boot_state[2], (unsigned)boot_state[3]);

#if PEBBLE_RSP && PEBBLE_STREAM && PEBBLE_PI_ROOFLINE
    /* ROOF-2: after PEBBLE_START and after the pack/ring are live, so the
     * group list is the one the demo will stream. */
    pi_roofline(&model);       /* no-op unless PEBBLE_PI_ROOFLINE=1 */
#endif

    if (run_demo(&model, prompts, n_prompts, vocab_raw, vocab_count,
                 PEBBLE_GEN_TOKENS, &status) != 0)
        return 1;
    report_mem(&model, "done");

    /* Stay alive showing the result so the owner can read the TV. 10 Hz redraw
     * is plenty and keeps AUX (halt/reboot) responsive. */
    for (;;) {
        sc64aux_poll();
        wait_ms(100);
        t64_status_update(&status);
    }
    return 0; /* not reached */
}
