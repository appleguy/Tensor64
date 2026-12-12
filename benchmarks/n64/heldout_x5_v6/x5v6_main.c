/* Held-out X5 v6: X5 v5 with the group count G (X5V6_G) and loops per group R (X5V6_R) as compile-time parameters
 * (default 3 x 2 = v5), and the two steady cases only (p5_steady, p5_sd8_hold_steady).
 * Held-out X5 v5 (parent): the G2 combo schedule + sd8_hold + 4-token steady-state mode.
 * P5 interrupt-chained ring (the W7 ROM B v3 chain, fix 1537efd) plus 8 SD reads
 * per token under POL_SD_DEFERRED and POL_SD_HOLD policies, an Engram stand-in compute after layer-pass 0,
 * and a full event trace covering the timed decode window(s). FFN width comes from E_F_CFG (1024 or 1344).
 * Logits stay bit-exact: Engram output never feeds the model. See docs/research_notes/2026-10-20_heldout_x5_v6_build_receipt_v1.md. */
#if X5V6_CDB3
#define X5V6_CDB3_IMPL 1
#endif
#include <libcart/cart.h>
#include "x5v6_common.h"
#include "../kernels/t64_kernels.h"
#include "crash_recovery.h"
#include "common/t64_status.h"
static t64_status_data x5_screen = {.phase="BOOT"};
#include "sd_probe_geometry.h"
#include "x5v6_chain.h"
#include "x5v6_trace.h"
#include "x5v6_engram.h"
#include "x5v6_engram_real.h"
#include "x5v6_expected.h"
#include "x5v6_moe.h"
#include "e2e_probe.h"
#include "x5v6_sd_bram_sched.h"
#if X5V6_SD_STAGE_CHECK
#include "x5v6_sd_stage_gate.h"
#endif

#ifndef X5V6_SD_BRAM
#define X5V6_SD_BRAM 0
#endif
/* Experimental CDB3 schedule; the builder strips this declaration for OFF. */
#ifndef X5V6_SD_STAGE_CHECK
#define X5V6_SD_STAGE_CHECK 0
#endif
/* Opt-in only: legacy ROMs compile with identical code when this is zero. */
#ifndef X5V6_VI_OFF
#define X5V6_VI_OFF 0
#endif
#if X5V6_VI_OFF
static volatile uint32_t *const x5v6_vi_ctrl = (volatile uint32_t *)(uintptr_t)0xA4400000u;
#endif
#ifndef X5V6_ENGRAM_REAL
#define X5V6_ENGRAM_REAL 0   /* 0 = stand-in (today's behavior), 1 = SOL11 real Engram v2 compute */
#endif
#ifndef X5V6_FFN_DATA_PAD
#define X5V6_FFN_DATA_PAD 0
#endif
#ifndef X5V6_CDB3_CONFIG_SHA
#define X5V6_CDB3_CONFIG_SHA "unbound"
#endif
#if X5V6_FFN_DATA_PAD < 0 || (X5V6_FFN_DATA_PAD & 63)
#error "X5V6_FFN_DATA_PAD must be a nonnegative multiple of 64"
#endif
DEFINE_RSP_UCODE(rsp_scaled_i4);
DEFINE_RSP_UCODE(rsp_attention_kv);

#ifndef X5V6_RDRAM_LIMIT
#error "X5V6_RDRAM_LIMIT must be set by the Makefile"
#endif
enum { X5_GROUPS = X5V6_G, LAYERS_PER_GROUP = 2, LOOPS_PER_GROUP = X5V6_R,
       LOADS_PER_STEP = X5_GROUPS * LAYERS_PER_GROUP, PASSES_PER_STEP = LOADS_PER_STEP * LOOPS_PER_GROUP,
       ROM_CART_BASE = 0x10000000u, ROM_CART_SIZE = 0x03fe0000u,
       TRACE_MAIN_CAP = X5V6_TRACE_MAIN_CAP, TRACE_ISR_CAP = 2048, ENGRAM_PROJ_CODES = 512 * 512 / 2, ENGRAM_PROJ_BYTES = 512 * 512 / 2 + 512 * 512 / 256,
       ENGRAM_NORMS_BYTES = 2 * X5E_D * 4, EV_TOKENS = 4 };

typedef enum { POL_RING, POL_P5, POL_SD_DEFERRED, POL_SD_HOLD, POL_SD_SCHED, POL_SD_BRAM } sched_policy;
typedef struct { const char *name, *policy_name; sched_policy policy; bool steady; } case_cfg;
static const case_cfg CASES[] = {
#if X5V6_SD_BRAM
    {"p5_sd8_hold_steady", "p5_sd8_hold", POL_SD_HOLD, true},
    {"p5_sd8_bram_steady", "p5_sd8_bram", POL_SD_BRAM, true},
#else
    {"p5_steady", "p5", POL_P5, true},
    {"p5_sd8_hold_steady", "p5_sd8_hold", POL_SD_HOLD, true},
    {"p5_sd8_sched_steady", "p5_sd8_sched", POL_SD_SCHED, true},
#endif
};
enum { N_CASES = sizeof(CASES) / sizeof(CASES[0]) };
static inline bool policy_irq(sched_policy p) { return p != POL_RING; }
static inline bool policy_sd(sched_policy p) { return p == POL_SD_DEFERRED || p == POL_SD_HOLD || p == POL_SD_SCHED || p == POL_SD_BRAM; }

typedef struct {
    uint32_t rom_addr, file_bytes;
    uint32_t layer_off[LAYERS_PER_GROUP], layer_bytes[LAYERS_PER_GROUP];
#if X5V6_MOE_E
    uint32_t expert_off[LAYERS_PER_GROUP], expert_bytes[LAYERS_PER_GROUP];
#endif
} core_image;
typedef struct { uint32_t pre_ticks, transfer_ticks, wait_ticks, post_ticks; } load_info;
typedef struct {
    uint8_t group, pass, layer, cold, loaded;
    uint32_t transfer_ticks, wait_ticks, pre_ticks, post_ticks, map_ticks;
} boundary_rec;
typedef struct {
    uint8_t *buffer;
    core_image images[X5_GROUPS];
#if X5V6_MOE_E
    uint8_t routes[E_CTX][LOADS_PER_STEP];
    volatile uint8_t route_ready[E_CTX];
    uint8_t slot_route[RING_SLOTS];
#endif
#if X5V6_A2 && X5V6_MOE_ROUTER_GEMV
    int32_t route_margin_units[E_CTX][LOADS_PER_STEP];
#endif
    sched_policy policy;
    size_t slot_bytes, cpu_off;
#if X5V6_MOE_E && X5V6_EXPERT_SLOTS < RING_SLOTS
    size_t shared_stride, expert_stride;   /* split ring (X5V6_EXPERT_SLOTS < RING_SLOTS) only */
#endif
    ring_sched ring;                       /* RING control only; P5 uses chain.ring */
    unsigned active_group, prepare_visits, model_pass_index, token_rep;
    uint64_t next_load, finalized, total_loads, pending_k;
    bool pending, trace_decode_boundaries;
    unsigned in_flight, max_in_flight;
    unsigned tok_pass;                     /* layer-pass index inside the current token, 0..PASSES_PER_STEP-1 */
    bool sd_active;                        /* case policy reads SD and runs the Engram stand-in */
    uint32_t transfer_start;
    uint32_t pi_reset_at_issue;
    load_info info[RING_SLOTS];
    boundary_rec bnd[PASSES_PER_STEP]; unsigned nbnd;
    const char *case_name;
    uint64_t pi_bytes, pi_window_ticks, pi_wait_ticks, pre_ticks, post_ticks, map_ticks, transfers, polls_issued;
    uint64_t kernel_cache_ticks, engram_ticks;
} stream_context;

static uint32_t scaled_overlay, kv_overlay;
static uint8_t *guard_mem;
static uint16_t *raw;
static uint8_t *core_buffer;
static e_model model;
static e_state state;
static unsigned heap_peak, heap_total, rdram_peak, rdram_global_peak, heap_samples;
static stream_context stream;
/* Opt-in ares emulator build (EMULATOR evidence only, never the console); the builder strips it for OFF. */
#ifndef X5V6_EMU
#define X5V6_EMU 0
#endif
#ifndef X5V6_A2_ROUTER_DEFER
#define X5V6_A2_ROUTER_DEFER 0
#endif
/* X5V6_OVERLAP_BLOCK_BEGIN */
#ifndef X5V6_OVERLAP
#define X5V6_OVERLAP 0
#endif
/* X5V6_OVERLAP_BLOCK_END */
/* Opt-in fast PI DOM1 for the timed decode tokens; the builder strips it for OFF. */
#ifndef X5V6_PI_FAST
#define X5V6_PI_FAST 0
#endif
#if X5V6_A2_ROUTER_DEFER
/* A2 P3: the next token's routes are computed in 128-element chunks inside the PI fence waits; token_end finishes
 * whatever is left (counted as forced, exposed). A load is issued once its own layer's route is final. */
#include "x5v6_router_defer.h"
static x5v6_router_job router_job;
static unsigned router_pos;
static uint8_t *router_core_next;
static volatile uint8_t route_count[E_CTX];
static struct { uint32_t wait_chunks, forced_chunks, forced_ticks, tokens; } router_stats;
static void router_chunk(void) {
    if (!x5v6_router_step(&router_job)) return;
    unsigned l = router_job.done - 1u;
    uint8_t r = router_job.routes[l];
    if (router_core_next) router_core_next[l] = r;
    if (router_pos >= E_CTX) return;
    stream.route_margin_units[router_pos][l] = router_job.margin_units[l];
    disable_interrupts();
    stream.routes[router_pos][l] = r;
    route_count[router_pos] = (uint8_t)(l + 1u);
    if (l + 1u == LOADS_PER_STEP) stream.route_ready[router_pos] = 1;
    enable_interrupts();
}
static void router_finish(void) {
    if (!router_job.active) return;
    uint32_t t = TICKS_READ();
    while (router_job.active) { router_chunk(); router_stats.forced_chunks++; }
    router_stats.forced_ticks += TICKS_READ() - t;
}
static inline bool route_known(unsigned tok, unsigned idx) {
    return stream.route_ready[tok] || route_count[tok] > idx;
}
#endif
static w7_chain chain;                      /* P5 */
static volatile uint32_t p5_active;
static unsigned rsp_cnt[4], rsp_kind_next;  /* trace: RSP command counters per kind (gemv, key, val, engram) */
static uint8_t *trace_mem;
static uint8_t *engram_proj;               /* stand-in: engram_proj.bin; real: engram_kv_fused.bin (1024x512) */
static e_mat engram_mat;
static float *engram_norms;                /* real: h_norm then k_norm, 512 f32 each (host-endian after load) */
/* ---- SD / Engram stand-in state ---- */
#ifndef X5V6_SD_VERIFY_REUSE
#define X5V6_SD_VERIFY_REUSE 0
#endif
static uint8_t sd_buf[X5E_LOOKUPS][512] __attribute__((aligned(64)));
#if X5V6_SD_VERIFY_REUSE
/* Each verification read is compared before the next read is issued. */
static uint8_t sd_buf2[1][512] __attribute__((aligned(64)));
#else
static uint8_t sd_buf2[X5E_LOOKUPS][512] __attribute__((aligned(64)));
#endif
static uint32_t sd_lba[X5E_LOOKUPS], sd_ent[X5E_LOOKUPS], sd_rd_ticks[X5E_LOOKUPS];
static float eng_x[X5E_VEC] __attribute__((aligned(16)));
static e_quant eng_q __attribute__((aligned(16)));
#if !X5V6_ENGRAM_REAL
static int32_t eng_dots[X5E_VEC];
#endif
/* Per-timed-token engram sub-stage ticks and evidence (copied/recorded in the window, formatted after it). */
typedef struct { uint32_t decode, quant, gemv, epilogue, total, evidence, rewritten; } eng_tok_rec;
static eng_tok_rec eng_rec[EV_TOKENS];
static unsigned eng_tok_j;                   /* timed-token index the next engram call belongs to */
static bool eng_timed, eng_apply;            /* record sub-stages / write the update into state.x (real, timed tokens only) */
#if X5V6_ENGRAM_REAL
static int32_t eng_q6[EV_TOKENS][2 * X5E_D] __attribute__((aligned(16)));
static float eng_xb[EV_TOKENS][X5E_D], eng_xa[EV_TOKENS][X5E_D];
static uint8_t eng_rows[EV_TOKENS][X5E_LOOKUPS][X5R_ROW_BYTES];
static uint32_t eng_lba[EV_TOKENS][X5E_LOOKUPS], eng_ent[EV_TOKENS][X5E_LOOKUPS];   /* LBAs/entries actually read in-window */
static int32_t eng_q6_pre[2 * X5E_D] __attribute__((aligned(16)));    /* prefill target (output discarded) */
static float eng_xtmp[X5E_D];
#endif
static volatile uint32_t sd_pending, sd_done, sd_failed;
static uint32_t sd_job_ticks, sd_pi_wait_ticks, sd_deadline_hits, sd_token_start_tick, sd_job_start_tick, sd_jobs, sd_forced;
static unsigned sd_last_job_reason;
static bool sd_ready, sd_init_done;
static uint8_t *sd_ids;                      /* prompt ids (big-endian u16) */
static unsigned sd_cur_token;                /* token index whose rows sd_buf holds */

#if X5V6_SD_BRAM
enum { X5B_CFG = 0x1FFF0000u, X5B_BUF = 0x1FFE0000u,
       X5B_BUSY = 0x80000000u, X5B_ERR = 0x40000000u };
typedef struct {
    bool active, reading;
    unsigned token, index, gap, issued, copied, busy_at_deadline;
    uint32_t lba[8], ent[8], read_ticks[8];
    uint32_t issue_ticks, copy_ticks, exposed_wait_ticks;
} x5b_job;
static x5b_job bram;
static uint8_t bram_buf[8][512] __attribute__((aligned(64)));
/* The 4096-aligned attention hotset moved onto lrintf's 16K direct-mapped I-cache
 * indices when this raw path increased .text. Keep a linked, non-executed 2048-B
 * text separation so the mandatory ELF alias audit stays clean without changing
 * model numerics or compiler optimization. See icache_alias_check.txt. */
static const uint8_t x5b_icache_separation[2048]
    __attribute__((used, aligned(32), section(".text.t64_x5b_icache_separation"))) = {0};
static uint8_t bram_snapshot[EV_TOKENS][8][512] __attribute__((aligned(64)));
static uint32_t bram_snap_lba[EV_TOKENS][8];
static uint32_t bram_reads_at_token[EV_TOKENS], bram_busy_at_token[EV_TOKENS];
static uint32_t bram_copy_at_token[EV_TOKENS], bram_wait_at_token[EV_TOKENS];
static uint32_t bram_issued_total, bram_copied_total, bram_integrity_ok, bram_integrity_fail;
static unsigned bram_prompt_len;
static bool bram_gap_service(void);
#endif


/* Keep compute-side cache work separate from the PI fence invalidation totals below. */
static inline void kernel_cache_wb(const void *p, size_t n) {
    x5t(EV_CACHE_BEG, 1);
    uint32_t t = TICKS_READ(); data_cache_hit_writeback((void *)p, n);
    stream.kernel_cache_ticks += (uint32_t)(TICKS_READ() - t);
    x5t(EV_CACHE_END, 1);
}
static inline void kernel_cache_inv(void *p, size_t n) {
    x5t(EV_CACHE_BEG, 2);
    uint32_t t = TICKS_READ(); data_cache_hit_invalidate(p, n);
    stream.kernel_cache_ticks += (uint32_t)(TICKS_READ() - t);
    x5t(EV_CACHE_END, 2);
}
static inline void kernel_cache_wbi(void *p, size_t n) {
    x5t(EV_CACHE_BEG, 3);
    uint32_t t = TICKS_READ(); data_cache_hit_writeback_invalidate(p, n);
    stream.kernel_cache_ticks += (uint32_t)(TICKS_READ() - t);
    x5t(EV_CACHE_END, 3);
}
#if X5V6_SD_STAGE_CHECK
/* Decoder stage callbacks are main-thread-only, but return void. A failed
 * service is sticky until a checked decoder boundary aborts the entire case. */
static volatile uint32_t sd_stage_failed;
static bool sd_service(bool force);
static void stage_hook(unsigned stage, unsigned begin) {
    E_PROBE_HOOK(stage, begin);
    x5t(begin ? EV_STAGE_BEG : EV_STAGE_END, (uint16_t)stage);
    if (x5v6_stage_can_service(begin, stream.policy == POL_SD_SCHED,
                               sd_pending, chain.sd_hold, chain.pending, sd_stage_failed) &&
        !sd_service(false))
        sd_stage_failed = 1;
}
#else
static void stage_hook(unsigned stage, unsigned begin) {
    E_PROBE_HOOK(stage, begin);
    x5t(begin ? EV_STAGE_BEG : EV_STAGE_END, (uint16_t)stage);
}
#endif
static inline uint16_t rsp_arg(unsigned kind) { return (uint16_t)((kind << 12) | (rsp_cnt[kind]++ & 0xfffu)); }

#if X5V6_CDB3
static uint32_t cdb3_rsp_wait;
static inline void profiled_rsp_wait(void) {
    uint32_t t = TICKS_READ();
    rspq_wait();
    cdb3_rsp_wait += TICKS_READ() - t;
}
#else
#define profiled_rsp_wait rspq_wait
#endif

static void x5_progress(const char *name, unsigned rep, unsigned pass) {
    debugf("X5P,case=%s,rep=%u,pass=%u,ticks=%u,pi_wait_ticks=%llu,pi_bytes=%llu\n", name, rep, pass,
           (unsigned)TICKS_READ(), (unsigned long long)stream.pi_wait_ticks, (unsigned long long)stream.pi_bytes);
}
static uint32_t clock_read(void) { return TICKS_READ(); }
static void sample_heap(void) {
    heap_stats_t s; sys_get_heap_stats(&s); heap_samples++;
    unsigned accounted = (unsigned)get_memory_size() - (unsigned)s.total + (unsigned)s.used;
    if ((unsigned)s.used > heap_peak) heap_peak = (unsigned)s.used;
    if (accounted > rdram_peak) rdram_peak = accounted;
    if (accounted > rdram_global_peak) rdram_global_peak = accounted;
    heap_total = (unsigned)s.total;
}
/* SOL10: only main-thread RSP completion may service a pending SD job. */
static bool sd_service(bool force);
static bool guards_ok(void) {
    const uint8_t *p = UncachedAddr(guard_mem);
    for (unsigned i = 0; i < GUARD_BYTES; i++)
        if (p[i] != 0xa5 || p[GUARD_BYTES + DOT_BYTES + i] != 0xa5) return false;
    return true;
}
/* X5V6_WCHECK_BLOCK_BEGIN */
#include "x5v6_wcheck.h"
/* X5V6_WCHECK_BLOCK_END */
static bool rsp_gemv(void *ctx, const e_mat *m, const e_quant *q, int32_t *out) {
    (void)ctx;
    if (m->rows % 32 || m->cols % 32 || m->rows * 4u > DOT_BYTES) return false;
/* X5V6_WCHECK_BLOCK_BEGIN */
    int wc_idx = wc_mat_index(m);
    unsigned wc_try = 0;
wc_retry:
    wc_inject_gemv(wc_idx);
    memset(UncachedAddr(wc_sig), 0xA5, WC_SIG_BYTES);   /* sentinel: a signature DMA that never lands cannot match */
/* X5V6_WCHECK_BLOCK_END */
    kernel_cache_wb(q->act, m->cols * sizeof(int16_t));
    kernel_cache_wb(q->sums, ((m->cols + 63) / 64) * sizeof(int32_t));
    rspq_write(scaled_overlay, 1, w7_phys24(m->codes), w7_phys24(q->act), w7_phys24(raw), m->rows,
               w7_phys24(m->scales), w7_phys24(q->sums), m->cols / 64, 0);
    uint16_t id = rsp_arg(rsp_kind_next); rsp_kind_next = 0;
    x5t(EV_RSP_SUBMIT, id);
    rspq_flush(); x5t(EV_RSP_WAIT_BEG, id); profiled_rsp_wait(); x5t(EV_RSP_WAIT_END, id);
/* X5V6_WCHECK_BLOCK_BEGIN */
    if (wc_idx >= 0) {
        if (!wc_try) wc_cnt.cmds++;
        kernel_cache_inv(wc_sig, WC_SIG_BYTES);
        if (!wc_sig_ok(wc_idx)) {
            if (!wc_try) wc_cnt.sig_mismatch++;
            if (wc_try++ || !wc_recover_idx(wc_idx)) {
                wc_cnt.fail++;
                X5_STEP_FAIL("wcheck_unrecoverable_cmd", "idx=%d,pass=%u,try=%u", wc_idx, stream.model_pass_index, wc_try);
                return false;
            }
            goto wc_retry;
        }
        if (wc_try) wc_cnt.recovered++;
    }
/* X5V6_WCHECK_BLOCK_END */
    /* Capture the earliest idle gap: hold prevents another PI issue after ISR
     * finishes the previous load. SD API executes on the main thread only. */
    if (stream.policy == POL_SD_SCHED && sd_pending &&
        w7_chain_sd_gap_ready(&chain) && !sd_service(false)) return false;
#if X5V6_SD_STAGE_CHECK
    if (sd_stage_failed) return false;
#endif
    kernel_cache_inv(raw, m->rows * 4u);
    unpack_dots(raw, m->rows, out);
    /* The cartridge stores a compact 8x32 tile, never 704 padded columns.
     * RSP evaluates the ten full tiles; the CPU accumulates the final 32-column
     * Q15 dot with identical per-tile signed floor rounding. */
    if (m->cols & 63u) {
        unsigned g = m->cols / 64;
        size_t code_off = (size_t)g * (m->rows / 8) * 256;
        size_t code_len = (size_t)(m->rows / 8) * ((m->cols & 63u) * 4);
        data_cache_hit_invalidate((void *)(m->codes + code_off), code_len);
        data_cache_hit_invalidate((void *)(m->scales + g * (m->rows / 8) * 2), (m->rows / 8) * 2);
        for (unsigned row = 0; row < m->rows; ++row) {
            int32_t dot = 0;
            for (unsigned j = 0; j < (m->cols & 63u); ++j)
                dot += e_code(m, row, g * 64 + j) * (int32_t)q->act[g * 64 + j];
            int64_t prod = (int64_t)dot * e_scale_q15(m, row, g);
            int64_t tail = prod >= 0 ? prod / 512 : -((-prod + 511) / 512);
            int64_t sum = (int64_t)out[row] + tail;
            if (sum > INT32_MAX || sum < INT32_MIN) return false;
            out[row] = (int32_t)sum;
        }
    }
    return true;
}
static bool rsp_key(void *ctx, unsigned l, const int16_t *qc, int32_t *dots) {
    (void)ctx;
    for (unsigned h = 0; h < E_NH; h++)
        rspq_write(kv_overlay, 0, w7_phys24(state.kc[l][h / 4]), w7_phys24(qc + h * E_HD),
                   w7_phys24(raw + h * E_CTX * 2), E_CTX);
    uint16_t id = rsp_arg(1); x5t(EV_RSP_SUBMIT, id);
    rspq_flush(); x5t(EV_RSP_WAIT_BEG, id); profiled_rsp_wait(); x5t(EV_RSP_WAIT_END, id);
    kernel_cache_inv(raw, E_NH * E_CTX * 4u);
    for (unsigned h = 0; h < E_NH; h++) unpack_dots(raw + h * E_CTX * 2, E_CTX, dots + h * E_CTX);
    return true;
}
static bool rsp_val(void *ctx, unsigned l, const int16_t *wc, int32_t *dots) {
    (void)ctx;
    for (unsigned h = 0; h < E_NH; h++)
        rspq_write(kv_overlay, 1, w7_phys24(state.vc[l][h / 4]), w7_phys24(wc + h * E_CTX),
                   w7_phys24(raw + h * E_HD * 2), E_CTX);
    uint16_t id = rsp_arg(2); x5t(EV_RSP_SUBMIT, id);
    rspq_flush(); x5t(EV_RSP_WAIT_BEG, id); profiled_rsp_wait(); x5t(EV_RSP_WAIT_END, id);
    kernel_cache_inv(raw, E_NH * E_HD * 4u);
    for (unsigned h = 0; h < E_NH; h++) unpack_dots(raw + h * E_HD * 2, E_HD, dots + h * E_HD);
    return true;
}
static void rsp_sync(void *ctx, const void *p, size_t n) { (void)ctx; kernel_cache_wb(p, n); }
/* X5V6_OVERLAP_BLOCK_BEGIN */
#if X5V6_OVERLAP
#include "x5v6_overlap.h"
#endif
/* X5V6_OVERLAP_BLOCK_END */
/* X5V6_CDB3_OVL_BLOCK_BEGIN */
#include "x5v6_cdb3_overlap.h"
/* X5V6_CDB3_OVL_BLOCK_END */

static bool file_info(const char *name, uint32_t *addr, uint32_t *size) {
    int n = dfs_rom_size(name); uint32_t a = dfs_rom_addr(name);
    if (n <= 0 || !a) return false;
    *addr = a; *size = (uint32_t)n; return true;
}
static bool load_core_directory(const char *name, core_image *image) {
    uint8_t hdr[64] __attribute__((aligned(16)));
    memset(image, 0, sizeof(*image));
    uint32_t rom_alias = dfs_rom_addr(name);
    int file_size = dfs_rom_size(name);
    if (!rom_alias || file_size < (int)sizeof(hdr)) {
        X5_STEP_FAIL("core_dir_lookup", "name=%s,rom_alias=%08x,file_size=%d", name, (unsigned)rom_alias, file_size);
        return false;
    }
    /* DragonFS returns a KSEG1 alias. Async PI DMA needs the physical ROM address. */
    image->rom_addr = rom_alias & 0x1fffffffu;
    image->file_bytes = (uint32_t)file_size;
    if (image->rom_addr < ROM_CART_BASE ||
        (uint64_t)image->rom_addr + image->file_bytes > ROM_CART_BASE + ROM_CART_SIZE ||
        (uint64_t)image->rom_addr + image->file_bytes > 0x20000000u) {
        X5_STEP_FAIL("core_dir_range", "name=%s,rom_addr=%08x,file_bytes=%u", name, (unsigned)image->rom_addr, (unsigned)image->file_bytes);
        return false;
    }
    /* dma_read does not maintain the D-cache: drop the stack lines before and after, or the CPU reads stale bytes. */
    kernel_cache_wbi(hdr, sizeof(hdr));
    dma_read(hdr, image->rom_addr, sizeof(hdr));
    kernel_cache_inv(hdr, sizeof(hdr));
#if X5V6_MOE_E
    if (memcmp(hdr, "T64MOE01", 8) || rd32be(hdr + 8) != LAYERS_PER_GROUP ||
        rd32be(hdr + 12) != X5V6_MOE_E) {
#else
    if (memcmp(hdr, "T64X5G02", 8) || rd32be(hdr + 8) != LAYERS_PER_GROUP) {
#endif
        X5_STEP_FAIL("core_dir_header", "name=%s,layers=%u", name, (unsigned)rd32be(hdr + 8));
        return false;
    }
    for (unsigned l = 0; l < LAYERS_PER_GROUP; ++l) {
#if X5V6_MOE_E
        image->layer_off[l] = rd32be(hdr + 16 + l * 16);
        image->layer_bytes[l] = rd32be(hdr + 20 + l * 16);
        image->expert_off[l] = rd32be(hdr + 24 + l * 16);
        image->expert_bytes[l] = rd32be(hdr + 28 + l * 16);
        if (!image->expert_bytes[l] || image->expert_off[l] != image->layer_off[l] + image->layer_bytes[l] ||
            ((image->expert_bytes[l] | image->expert_off[l]) & 63u) ||
            (uint64_t)image->expert_off[l] + X5V6_MOE_E * (uint64_t)image->expert_bytes[l] > image->file_bytes) {
            X5_STEP_FAIL("moe_dir_expert", "layer=%u,expert_off=%u,expert_bytes=%u", l,
                         (unsigned)image->expert_off[l], (unsigned)image->expert_bytes[l]);
            return false;
        }
#else
        image->layer_off[l] = rd32be(hdr + 16 + l * 8);
        image->layer_bytes[l] = rd32be(hdr + 20 + l * 8);
#endif
        if (!image->layer_bytes[l] || image->layer_off[l] + image->layer_bytes[l] > image->file_bytes ||
            (image->layer_off[l] & 63u) || (image->layer_bytes[l] & 63u)) {
            X5_STEP_FAIL("core_dir_layer", "name=%s,layer=%u,off=%u,bytes=%u,file_bytes=%u", name, l,
                         (unsigned)image->layer_off[l], (unsigned)image->layer_bytes[l], (unsigned)image->file_bytes);
            return false;
        }
    }
    return true;
}
static bool read_resident_x5(e_model *m, const uint8_t *b, size_t n) {
    if (n < 64 || memcmp(b, "T64X5R01", 8) || rd32be(b + 8) != 5) {
        X5_STEP_FAIL("resident_header", "n=%u,count=%u", (unsigned)n, n >= 12 ? (unsigned)rd32be(b + 8) : 0u);
        return false;
    }
    uint32_t off[5], sz[5];
    for (unsigned i = 0; i < 5; ++i) {
        off[i] = rd32be(b + 16 + i * 8); sz[i] = rd32be(b + 20 + i * 8);
        if ((uint64_t)off[i] + sz[i] > n || (off[i] & 63u)) {
            X5_STEP_FAIL("resident_section", "i=%u,off=%u,size=%u,n=%u", i, (unsigned)off[i], (unsigned)sz[i], (unsigned)n);
            return false;
        }
    }
    /* The export may carry a longer rope table (trained max_seq_len 512); the
     * runtime uses the first E_CTX rows. */
    if (sz[0] != E_VOCAB * E_D / 2 || sz[1] != E_VOCAB * E_D / 256 ||
        sz[2] != E_D * 4 || sz[3] < E_CTX * 32 * 4 || sz[4] < E_CTX * 32 * 4) {
        X5_STEP_FAIL("resident_sizes", "s0=%u,s1=%u,s2=%u,s3=%u,s4=%u", (unsigned)sz[0], (unsigned)sz[1],
                     (unsigned)sz[2], (unsigned)sz[3], (unsigned)sz[4]);
        return false;
    }
    m->n_layers = X5_GROUPS * LAYERS_PER_GROUP; m->n_groups = X5_GROUPS;
    for (unsigned g = 0; g < X5_GROUPS; ++g) m->loops_per_group[g] = LOOPS_PER_GROUP;
    m->is_streamed = true;
    m->emb.rows = E_VOCAB; m->emb.cols = E_D; m->emb.codes = b + off[0]; m->emb.scales = b + off[1];
    for (unsigned i = 0; i < E_D; ++i) m->final_norm[i] = rdf32be(b + off[2] + i * 4);
    for (unsigned i = 0; i < E_CTX * 32; ++i) {
        ((float *)m->rope_cos)[i] = rdf32be(b + off[3] + i * 4);
        ((float *)m->rope_sin)[i] = rdf32be(b + off[4] + i * 4);
    }
    return true;
}

static const unsigned MAT_ROWS[E_NMAT] = {E_QD, 128, 128, E_D, E_F, E_F, E_D};
static const unsigned MAT_COLS[E_NMAT] = {E_D, E_D, E_D, E_QD, E_D, E_D, E_F};
/* Offset of the first CPU-read byte in a layer record: the norms and step embeds follow the 7 matrices' codes+scales.
 * Everything before it is read only by the RSP (via e_mat codes/scales), never by the CPU. */
static size_t layer_cpu_off(void) {
    size_t o = 0;
    for (unsigned k = 0; k < E_NMAT; ++k) {
        if (k == 5 || k == 6) o += X5V6_FFN_DATA_PAD;
        o = align64(o + (size_t)MAT_ROWS[k] * MAT_COLS[k] / 2);
        o = align64(o + (MAT_ROWS[k] / 8) * ((MAT_COLS[k] + 63) / 64) * 2);
    }
    return o;
}
/* CPU reads of slot memory (audited): attn_norm, ffn_norm and the two step embeds, read here as big-endian floats.
 * Matrix codes/scales are only passed to the RSP; the embedding/head is resident, not in a slot. */
#if X5V6_MOE_E && X5V6_EXPERT_SLOTS < RING_SLOTS
#define MAP_EXPERT_PARAM , const uint8_t *expert_base
#define MAP_EXPERT_ARG(k, layer_bytes) , expert_ptr(k)
#define MAP_EXPERT_BASE expert_base
#else
#define MAP_EXPERT_PARAM
#define MAP_EXPERT_ARG(k, layer_bytes)
#define MAP_EXPERT_BASE (p + layer_bytes)
#endif
static bool map_stream_layer(e_model *m, unsigned group, unsigned local_layer, const uint8_t *p, size_t layer_bytes MAP_EXPERT_PARAM) {
    unsigned global_layer = group * LAYERS_PER_GROUP + local_layer;
    const uint8_t *q = p;
    for (unsigned k = 0; k < E_NMAT; ++k) {
        if (k == 5 || k == 6) q += X5V6_FFN_DATA_PAD;
        e_mat *w = &m->w[global_layer][k]; w->rows = MAT_ROWS[k]; w->cols = MAT_COLS[k];
        w->codes = q; q += MAT_ROWS[k] * MAT_COLS[k] / 2;
        q = p + align64((size_t)(q - p));
        w->scales = q; q += (MAT_ROWS[k] / 8) * ((MAT_COLS[k] + 63) / 64) * 2;
        q = p + align64((size_t)(q - p));
    }
    for (unsigned d = 0; d < E_D; ++d) m->attn_norm[global_layer][d] = rdf32be(q + 4 * d);
    q = p + align64((size_t)(q - p) + E_D * 4);
    for (unsigned d = 0; d < E_D; ++d) m->ffn_norm[global_layer][d] = rdf32be(q + 4 * d);
    q = p + align64((size_t)(q - p) + E_D * 4);
    unsigned step_base = group * LOOPS_PER_GROUP * LAYERS_PER_GROUP + local_layer;
    for (unsigned r = 0; r < LOOPS_PER_GROUP; ++r) {
        for (unsigned d = 0; d < E_D; ++d)
            m->step_embed[step_base + r * LAYERS_PER_GROUP][d] = rdf32be(q + 4 * d);
        q += E_D * 4;
        q = p + align64((size_t)(q - p));
    }
    size_t record_end = (size_t)(q - p);
    bool ok = record_end <= layer_bytes && (layer_bytes - record_end) < 64;
#if X5V6_MOE_E
    if (ok) {
        const uint8_t *expert = MAP_EXPERT_BASE, *e = expert;
        for (unsigned i = 0; i < 3; ++i) {
            e_mat *w = &m->moe_w[global_layer][i];
            w->rows = i < 2 ? E_F : E_D; w->cols = i < 2 ? E_D : E_F;
#if X5V6_A2
            w->rows = i < 2 ? X5V6_MOE_EXPERT : E_D;
            w->cols = i < 2 ? E_D : X5V6_MOE_EXPERT;
#endif
            e = expert + align64((size_t)(e - expert));
            w->codes = e; e += (size_t)w->rows * w->cols / 2;
            e = expert + align64((size_t)(e - expert));
            w->scales = e; e += (w->rows / 8) * ((w->cols + 63) / 64) * 2;
        }
        e = expert + align64((size_t)(e - expert));
        ok = (size_t)(e - expert) == stream.images[group].expert_bytes[local_layer];
    }
#endif
    if (!ok) X5_STEP_FAIL("map_layer_size", "group=%u,layer=%u,record_end=%u,expected_end=%u", group, local_layer,
                          (unsigned)record_end, (unsigned)layer_bytes);
    return ok;
}

/* ---- streaming: load k = step*2G + group*2 + layer, in first-use order across groups and tokens ---- */
static inline unsigned slot_of(uint64_t k) { return ring_slot(k); }
#if X5V6_MOE_E && X5V6_EXPERT_SLOTS < RING_SLOTS
static inline uint8_t *slot_ptr(uint64_t k) { return stream.buffer + (size_t)slot_of(k) * stream.shared_stride; }
static inline uint8_t *expert_ptr(uint64_t k) {
    return stream.buffer + RING_SLOTS * stream.shared_stride + (size_t)(k % X5V6_EXPERT_SLOTS) * stream.expert_stride;
}
#define RING_TOTAL_BYTES (RING_SLOTS * stream.shared_stride + X5V6_EXPERT_SLOTS * stream.expert_stride)
#define EXPERT_PTR(k, layer_bytes) expert_ptr(k)
#else
static inline uint8_t *slot_ptr(uint64_t k) { return stream.buffer + (size_t)slot_of(k) * stream.slot_bytes; }
#define RING_TOTAL_BYTES (RING_SLOTS * stream.slot_bytes)
#define EXPERT_PTR(k, layer_bytes) (slot_ptr(k) + (layer_bytes))
#endif
static inline unsigned load_group(uint64_t k) { return (unsigned)((k % LOADS_PER_STEP) / LAYERS_PER_GROUP); }
static inline unsigned load_layer(uint64_t k) { return (unsigned)(k % LAYERS_PER_GROUP); }

/* ---- RING control: X5 v3 code, unchanged (polls only, blocking dma_wait fence) ---- */
static void issue_load(uint64_t k) {
    const core_image *im = &stream.images[load_group(k)];
    unsigned l = load_layer(k);
    uint32_t bytes = im->layer_bytes[l];
    uint8_t *dst = slot_ptr(k);
    load_info *li = &stream.info[ring_slot(k)];
    memset(li, 0, sizeof(*li));
    stream.pending_k = k; stream.next_load = k + 1; stream.transfer_start = TICKS_READ();
    x5t(EV_PI_ISSUE, (uint16_t)k); x5t(EV_SLOT, (uint16_t)((1u << 12) | (ring_slot(k) << 10) | ((unsigned)k & 0x3ffu)));
#if X5V6_MOE_E
    unsigned tok = (unsigned)(k / LOADS_PER_STEP);
    stream.slot_route[ring_slot(k)] = stream.routes[tok][load_group(k) * 2 + l];
#endif
    dma_read_async(dst, im->rom_addr + im->layer_off[l], bytes);
    stream.pending = true; stream.pi_bytes += bytes; stream.transfers++;
    if (++stream.in_flight > stream.max_in_flight) stream.max_in_flight = stream.in_flight;
}
static void fence_pending(void) {
    uint64_t k = stream.pending_k;
    load_info *li = &stream.info[ring_slot(k)];
    uint32_t wait_start = TICKS_READ(); dma_wait();
#if X5V6_MOE_E
    const core_image *im = &stream.images[load_group(k)];
    unsigned layer = load_layer(k), expert = stream.slot_route[ring_slot(k)];
    if (expert < X5V6_MOE_E) {
        dma_read_async(EXPERT_PTR(k, im->layer_bytes[layer]),
                       im->rom_addr + im->expert_off[layer] + expert * im->expert_bytes[layer],
                       im->expert_bytes[layer]);
        stream.pi_bytes += im->expert_bytes[layer]; stream.transfers++;
        dma_wait();
    }
#endif
    uint32_t end = TICKS_READ();
    x5t(EV_PI_COMPLETE, (uint16_t)k); x5t(EV_SLOT, (uint16_t)((2u << 12) | (ring_slot(k) << 10) | ((unsigned)k & 0x3ffu)));
    li->wait_ticks = end - wait_start; li->transfer_ticks = end - stream.transfer_start;
    stream.pi_wait_ticks += li->wait_ticks; stream.pi_window_ticks += li->transfer_ticks;
    stream.pending = false; stream.in_flight--; stream.finalized = k + 1;
    uint32_t bytes = stream.images[load_group(k)].layer_bytes[load_layer(k)];
    uint8_t *dst = slot_ptr(k);
    uint32_t t = TICKS_READ();
    x5t(EV_CACHE_BEG, 4);
    data_cache_hit_invalidate(dst + stream.cpu_off, bytes - stream.cpu_off);
    li->post_ticks = TICKS_READ() - t; stream.post_ticks += li->post_ticks;
    x5t(EV_CACHE_END, 4); x5t(EV_SLOT, (uint16_t)((3u << 12) | (ring_slot(k) << 10) | ((unsigned)k & 0x3ffu)));
}
/* Ring poll: finish a DMA that has already completed (no wait), then issue the next queued load if its slot is free. */
static void ring_poll(void) {
    if (stream.pending && !(PI_REG_STATUS & PI_STATUS_BUSY)) fence_pending();
    if (ring_may_issue(&stream.ring, stream.next_load, stream.total_loads, stream.pending)
#if X5V6_MOE_E
#if X5V6_A2_ROUTER_DEFER
        && route_known((unsigned)(stream.next_load / LOADS_PER_STEP),
                       load_group(stream.next_load) * 2 + load_layer(stream.next_load))
#else
        && stream.route_ready[stream.next_load / LOADS_PER_STEP]
#endif
#endif
       ) {
        issue_load(stream.next_load); stream.polls_issued++;
    }
}

/* ---- P5: interrupt-chained ring ----
 * Same queue, slot rule (ring_may_issue), cpu_read_ranges maintenance and exactly-one-DMA rule as RING; the next DMA is
 * programmed from the PI-completion interrupt as soon as the previous one finished and its slot is free. The poll points
 * stay as the fallback. Interrupt context never calls libdragon dma functions (they nest disable_interrupts); it writes
 * the PI registers directly, the same three stores dma_read_raw_async performs. Main masks interrupts only around short
 * ring/chain transitions and one poll attempt. PI
 * completion marks a slot finalized in the ISR, while the main thread performs its cache invalidation before mapping it.
 * sc64aux's CART handler may reset PI after its bounded wait; a reset counter prevents that from looking like completion. */
static bool chain_hw_start(void *hw, uint64_t k) {
    (void)hw;
    const core_image *im = &stream.images[load_group(k)];
    unsigned l = load_layer(k);
    uint32_t bytes = im->layer_bytes[l];
    load_info *li = &stream.info[ring_slot(k)];
    memset(li, 0, sizeof(*li));
    if (PI_REG_STATUS & PI_STATUS_BUSY) return false; /* AUX IO or PI DMA raced the idle observation; retry at next poll */
#if X5V6_MOE_E
    unsigned tok = (unsigned)(k / LOADS_PER_STEP);
#if X5V6_A2_ROUTER_DEFER
    if (tok >= E_CTX || !route_known(tok, load_group(k) * 2 + l)) return false;
#else
    if (tok >= E_CTX || !stream.route_ready[tok]) return false;
#endif
    stream.slot_route[ring_slot(k)] = stream.routes[tok][load_group(k) * 2 + l];
    if (stream.slot_route[ring_slot(k)] >= X5V6_MOE_E) return false;
#endif
    stream.pi_reset_at_issue = sc64aux_pi_reset_count();
    stream.transfer_start = TICKS_READ();
    x5t(EV_PI_ISSUE, (uint16_t)k); x5t(EV_SLOT, (uint16_t)((1u << 12) | (ring_slot(k) << 10) | ((unsigned)k & 0x3ffu)));
    PI_REG_DRAM = w7_phys24(slot_ptr(k));
    PI_REG_CART = im->rom_addr + im->layer_off[l];
    PI_REG_WR_LEN = bytes - 1u;
    stream.pi_bytes += bytes; stream.transfers++;
    return true;
}
static bool chain_hw_busy(void *hw) {
    (void)hw;
    /* The SC64 CART handler can reset PI after its 50 ms wait. Treat that reset as a
       failed in-flight transfer, never as a successful idle completion. */
    return (PI_REG_STATUS & PI_STATUS_BUSY) != 0 ||
           (chain.pending && sc64aux_pi_reset_count() != stream.pi_reset_at_issue);
}
static void chain_hw_done(void *hw, uint64_t k) {
    (void)hw;
    load_info *li = &stream.info[ring_slot(k)];
    uint32_t end = TICKS_READ();
    li->transfer_ticks = end - stream.transfer_start; stream.pi_window_ticks += li->transfer_ticks;
    x5t(EV_PI_COMPLETE, (uint16_t)k); x5t(EV_SLOT, (uint16_t)((2u << 12) | (ring_slot(k) << 10) | ((unsigned)k & 0x3ffu)));
#if X5V6_SD_BRAM
    /* IRQ callback only marks the idle gap. No MCU command / BRAM PI DMA in ISR. */
    if (stream.policy == POL_SD_BRAM && bram.active) {
        bram.gap++;
        chain.sd_hold = 1;             /* suppress automatic next weight DMA */
    }
#endif
}
static void chain_cache_finalize(uint64_t k) {
    load_info *li = &stream.info[ring_slot(k)];
    uint32_t bytes = stream.images[load_group(k)].layer_bytes[load_layer(k)];
    x5t(EV_CACHE_BEG, 4);
    uint32_t t = TICKS_READ();
    data_cache_hit_invalidate(slot_ptr(k) + stream.cpu_off, bytes - stream.cpu_off);
    uint32_t post = TICKS_READ() - t;
    x5t(EV_CACHE_END, 4); x5t(EV_SLOT, (uint16_t)((3u << 12) | (ring_slot(k) << 10) | ((unsigned)k & 0x3ffu)));
    disable_interrupts(); li->post_ticks = post; stream.post_ticks += post; enable_interrupts();
}
#if X5V6_MOE_E
static bool chain_hw_second(void *hw, uint64_t k) {
    (void)hw;
    if (PI_REG_STATUS & PI_STATUS_BUSY) return false;
    const core_image *im = &stream.images[load_group(k)];
    unsigned l = load_layer(k), expert = stream.slot_route[ring_slot(k)];
    if (expert >= X5V6_MOE_E) return false;
    stream.pi_reset_at_issue = sc64aux_pi_reset_count();
    PI_REG_DRAM = w7_phys24(EXPERT_PTR(k, im->layer_bytes[l]));
    PI_REG_CART = im->rom_addr + im->expert_off[l] + expert * im->expert_bytes[l];
    PI_REG_WR_LEN = im->expert_bytes[l] - 1u;
    stream.pi_bytes += im->expert_bytes[l];
    stream.transfers++;
    return true;
}
static const w7_chain_hw chain_hw = {NULL, chain_hw_start, chain_hw_busy, chain_hw_done, chain_hw_second};
#else
static const w7_chain_hw chain_hw = {NULL, chain_hw_start, chain_hw_busy, chain_hw_done, NULL};
#endif
static void p5_pi_isr(void) {
    if (!p5_active) return;
    x5t_in_isr = 1; x5t(EV_ISR_ENTER, 0);
    w7_chain_isr(&chain, &chain_hw);
    x5t(EV_ISR_EXIT, 0); x5t_in_isr = 0;
}
static void chain_poll_guarded(void) {
    /* A pending transfer cannot finalize while PI is busy. Leave IRQs
     * enabled for the completion ISR instead of repeatedly masking them.
     * Recheck under the original lock as soon as PI becomes idle. */
    if (chain.pending && (PI_REG_STATUS & PI_STATUS_BUSY)) return;
    disable_interrupts();
    w7_chain_poll(&chain, &chain_hw);
    enable_interrupts();
#if X5V6_SD_BRAM
    if (stream.policy == POL_SD_BRAM && bram.active && chain.sd_hold && !chain.pending)
        (void)bram_gap_service();
#endif
}
static void chain_pass_start(unsigned step, unsigned group, unsigned loop, unsigned layer) {
    disable_interrupts();
    ring_pass_start(&chain.ring, step, group, loop, layer);
    w7_chain_poll(&chain, &chain_hw);
    enable_interrupts();
#if X5V6_SD_BRAM
    if (stream.policy == POL_SD_BRAM && bram.active && chain.sd_hold && !chain.pending)
        (void)bram_gap_service();
#endif
}
static void chain_token_end(void) {
    disable_interrupts();
    ring_token_end(&chain.ring);
    w7_chain_poll(&chain, &chain_hw);
    enable_interrupts();
}
/* Stop issuing and wait (bounded) for the in-flight DMA so the PI is idle before any USB/PI output. */
static bool chain_quiesce(void) {
    disable_interrupts(); chain.stopped = 1; enable_interrupts();
    uint32_t t0 = TICKS_READ();
    while (chain.pending) {
        chain_poll_guarded();
        if (w7_expired(t0, (uint32_t)TICKS_FROM_MS(500))) return false;
    }
    return true;
}
static void chain_resume(void) { disable_interrupts(); chain.stopped = 0; w7_chain_poll(&chain, &chain_hw); enable_interrupts(); }

#if X5V6_PI_FAST
#include "common/t64_pi_profile.h"
/* E3fix default in weight windows. PWD=4 selects the stock comparison.
 * The PI drops non-status register writes while a DMA or IO is busy (ares n64/pi/io.cpp:89-90, EMULATOR; MEASURED-PHYS
 * fast v1 2026-10-22: this write landed under the p5 chain's in-flight DMA and p5_steady stayed at 930.6 ms/token). So mask
 * the chain IRQ, wait for PI idle, write, and read back. */
static uint32_t x5_dom1_pwd = 5, x5_dom1_rls = 1;
static uint32_t x5_pf_spin_ticks, x5_pf_held;
static bool x5_dom1_is(uint32_t pwd, uint32_t rls) {
    return PI_REG_DOM1_LAT == 5 && PI_REG_DOM1_PWD == pwd && PI_REG_DOM1_PGS == 15 && PI_REG_DOM1_RLS == rls;
}
static bool x5_pi_fast_set(bool on) {
    x5_dom1_pwd = on ? T64_PI_PWD : 5u; x5_dom1_rls = on ? (T64_PI_WINDOW>>24) : 1u;
    disable_interrupts();
    uint32_t t0 = TICKS_READ();
    while ((PI_REG_STATUS & PI_STATUS_BUSY) && !w7_expired(t0, (uint32_t)TICKS_FROM_MS(500))) {}
    x5_pf_spin_ticks = TICKS_READ() - t0;
    if (PI_REG_STATUS & PI_STATUS_BUSY) { enable_interrupts(); return false; }
    PI_REG_DOM1_LAT = 5; PI_REG_DOM1_PWD = x5_dom1_pwd; PI_REG_DOM1_PGS = 15; PI_REG_DOM1_RLS = x5_dom1_rls;
    bool ok = x5_dom1_is(x5_dom1_pwd, x5_dom1_rls);
    enable_interrupts();
    return ok;
}
#endif
/* X5V6_WCHECK_BLOCK_BEGIN */
#include "x5v6_wcheck_recover.h"
/* X5V6_WCHECK_BLOCK_END */
/* ---- Engram SD jobs (8 x 512 B reads per token) ---- */
/* One-time SD bring-up in ROM A's order: default PI timing for cart_card_init and the sector-0 geometry guard, then the
 * fast DOM1 timing again. Lazy (first SD case) so the non-SD cases keep the accepted v3 PI state. */
static bool sd_bringup(void) {
    uint32_t lat = PI_REG_DOM1_LAT, pwd = PI_REG_DOM1_PWD, pgs = PI_REG_DOM1_PGS, rls = PI_REG_DOM1_RLS;
    PI_REG_DOM1_LAT = 0x40; PI_REG_DOM1_PWD = 0x12; PI_REG_DOM1_PGS = 7; PI_REG_DOM1_RLS = 3;  /* libdragon boot defaults */
    bool ok = false;
    int rc = cart_card_init();
    if (rc != 0) { X5_STEP_FAIL("sd_card_init", "rc=%d", rc); goto out; }
    if (cart_card_rd_dram(sd_buf2[0], 0u, 1u) != 0) { X5_STEP_FAIL("sd_geometry", "lba0_read=1"); goto out; }
    data_cache_hit_invalidate(sd_buf2[0], 512);
    t64_sd_geometry_t g;
    /* The card must cover the highest LBA this build reads: ROWS12 tables end at X5R_LAST_LBA (847055), past X5E_LBA_MAX + 256.
     * Default builds keep the old constant (X5R_LAST_LBA is smaller there), so their code is unchanged. */
    enum { X5V6_SD_GUARD_LAST = (X5R_LAST_LBA > X5E_LBA_MAX + 256u) ? X5R_LAST_LBA : X5E_LBA_MAX + 256u };
#if X5V6_CDB3
    if (!t64_sd_geometry_from_sector0(sd_buf2[0], CDB3_SD_BASE_LBA,
                                     CDB3_SD_BASE_LBA + CDB3_SD_SECTORS - 1, &g)) {
#else
    if (!t64_sd_geometry_from_sector0(sd_buf2[0], X5E_START_LBA, X5V6_SD_GUARD_LAST, &g)) {
#endif
        X5_STEP_FAIL("sd_geometry", "range_not_covered=1"); goto out;
    }
    w7_log("T64BENCH,SD_GEOMETRY,layout=%u,first_lba=%u,last_lba=%u,declared_sectors=%u,read_only=1\n", g.layout,
           g.partition_first_lba, g.partition_last_lba, g.declared_sectors);
    ok = true;
out:
    PI_REG_DOM1_LAT = lat; PI_REG_DOM1_PWD = pwd; PI_REG_DOM1_PGS = pgs; PI_REG_DOM1_RLS = rls;
    if (PI_REG_DOM1_LAT != 5 || PI_REG_DOM1_PWD != 5 || PI_REG_DOM1_PGS != 15 || PI_REG_DOM1_RLS != 1) {
        X5_STEP_FAIL("sd_dom1_restore", "lat=%u,pwd=%u", PI_REG_DOM1_LAT, PI_REG_DOM1_PWD); ok = false;
    }
    sd_ready = ok;
    return ok;
}
static void sd_stats_reset(void) {
    sd_job_ticks = sd_pi_wait_ticks = sd_deadline_hits = sd_job_start_tick = sd_jobs = sd_forced = sd_last_job_reason = 0;
    memset(sd_rd_ticks, 0, sizeof sd_rd_ticks);
}
static void sd_compute_lbas(unsigned tok) {
#if X5V6_ENGRAM_REAL
    for (unsigned j = 0; j < X5E_LOOKUPS; ++j) sd_lba[j] = x5r_lookup(sd_ids, tok, j, &sd_ent[j]);
#else
    for (unsigned j = 0; j < X5E_LOOKUPS; ++j) sd_lba[j] = x5e_lookup(sd_ids, tok, j, &sd_ent[j]);
#endif
    sd_cur_token = tok;
}
/* The 8 reads. Only cart_card_rd_dram is inside each timed read; the CRC checks run after the window. */
static bool sd_run_job(unsigned why) {
    sd_last_job_reason = why;
    x5t(EV_SD_JOB_BEG, (uint16_t)why);
    uint32_t j0 = TICKS_READ();
    if (!sd_job_start_tick) sd_job_start_tick = j0 - sd_token_start_tick + 1u;
    for (unsigned j = 0; j < X5E_LOOKUPS; ++j) {
        x5t(EV_SD_READ_BEG, (uint16_t)j);
        uint32_t t = TICKS_READ();
        int rc = cart_card_rd_dram(sd_buf[j], sd_lba[j], 1u);
        sd_rd_ticks[j] = TICKS_READ() - t;
        x5t(EV_SD_READ_END, (uint16_t)j);
        if (rc != 0) { sd_failed = 1; X5_STEP_FAIL("sd_read", "j=%u,lba=%u,rc=%d", j, (unsigned)sd_lba[j], rc); return false; }
    }
    x5t(EV_CACHE_BEG, 2);
    data_cache_hit_invalidate(sd_buf, sizeof sd_buf);   /* DMA wrote RDRAM behind the D-cache */
    x5t(EV_CACHE_END, 2);
    sd_job_ticks += TICKS_READ() - j0; sd_jobs++; sd_done = 1;
    x5t(EV_SD_JOB_END, (uint16_t)why);
    return true;
}

#if X5V6_SD_BRAM
/* Raw asynchronous protocol copied from sd_pi_overlap_probe/main.c:142-234.
 * PRECONDITION: interrupts masked, chain.sd_hold and no PI DMA in flight.
 * Only one BRAM slot is used; copy it before reissuing to avoid overwrite. */
static int bram_sc_status(uint32_t *out) {
    uint32_t t = TICKS_READ();
    uint32_t v;
    while ((v = io_read(X5B_CFG)) & X5B_BUSY) {
        if (w7_expired(t, (uint32_t)TICKS_FROM_MS(2000))) { *out=v; return -1; }
    }
    *out=v;
    return (v & X5B_ERR) ? -2 : 0;
}
static bool bram_issue(unsigned j) {
    if (!chain.sd_hold || chain.pending || (PI_REG_STATUS & PI_STATUS_BUSY) ||
        bram.reading || j != bram.index || bram.gap != x5b_issue_gap(j)) return false;
    uint32_t t=TICKS_READ(), st=0;
    /* SC64 register aperture requires libcart's ACS timing (5,12,15,2). */
    PI_REG_DOM1_LAT=5; PI_REG_DOM1_PWD=12; PI_REG_DOM1_PGS=15; PI_REG_DOM1_RLS=2;
    bool ok = !(io_read(X5B_CFG) & X5B_BUSY);
    if (ok) {
        io_write(X5B_CFG+4u, bram.lba[j]);
        io_write(X5B_CFG, 'I');
        ok = bram_sc_status(&st) == 0;
    }
    if (ok) {
        io_write(X5B_CFG+4u, X5B_BUF);
        io_write(X5B_CFG+8u, 1u);
        io_write(X5B_CFG, 's');     /* FPGA asserts BUSY on this write */
    }
#if X5V6_PI_FAST
    PI_REG_DOM1_LAT=5; PI_REG_DOM1_PWD=x5_dom1_pwd; PI_REG_DOM1_PGS=15; PI_REG_DOM1_RLS=x5_dom1_rls;
#else
    PI_REG_DOM1_LAT=5; PI_REG_DOM1_PWD=5; PI_REG_DOM1_PGS=15; PI_REG_DOM1_RLS=1;
#endif
    if (!ok) { X5_STEP_FAIL("bram_sc_issue", "j=%u,lba=%u,st=%08x", j, bram.lba[j], st); sd_failed=1; return false; }
    bram.reading=true; bram.issued++; bram_issued_total++;
    bram.issue_ticks += TICKS_READ()-t;
    x5t(EV_SD_READ_BEG, (uint16_t)j);
    return true;
}
static bool bram_copy(unsigned j) {
    if (!chain.sd_hold || chain.pending || (PI_REG_STATUS & PI_STATUS_BUSY) ||
        !bram.reading || j!=bram.index || bram.gap != x5b_copy_gap(j)) return false;
    uint32_t t=TICKS_READ(), st=0;
    PI_REG_DOM1_LAT=5; PI_REG_DOM1_PWD=12; PI_REG_DOM1_PGS=15; PI_REG_DOM1_RLS=2;
    bool busy = (io_read(X5B_CFG) & X5B_BUSY) != 0;
    int rc=bram_sc_status(&st);
#if X5V6_PI_FAST
    PI_REG_DOM1_LAT=5; PI_REG_DOM1_PWD=x5_dom1_pwd; PI_REG_DOM1_PGS=15; PI_REG_DOM1_RLS=x5_dom1_rls;
#else
    PI_REG_DOM1_LAT=5; PI_REG_DOM1_PWD=5; PI_REG_DOM1_PGS=15; PI_REG_DOM1_RLS=1;
#endif
    if (rc) { X5_STEP_FAIL("bram_sc_read", "j=%u,rc=%d,st=%08x", j, rc, st); sd_failed=1; return false; }
    if (busy) bram.exposed_wait_ticks += TICKS_READ()-t;
#if X5V6_PI_FAST
    if (PI_REG_DOM1_LAT!=5 || PI_REG_DOM1_PWD!=x5_dom1_pwd || PI_REG_DOM1_PGS!=15 || PI_REG_DOM1_RLS!=x5_dom1_rls) {
#else
    if (PI_REG_DOM1_LAT!=5 || PI_REG_DOM1_PWD!=5 || PI_REG_DOM1_PGS!=15 || PI_REG_DOM1_RLS!=1) {
#endif
        X5_STEP_FAIL("bram_dom1", "j=%u", j); sd_failed=1; return false;
    }
    uint32_t c=TICKS_READ();
    x5t(EV_BRAM_COPY_BEG, (uint16_t)j);
    dma_read_raw_async(bram_buf[j], X5B_BUF, 512u);
    dma_wait();
    PI_REG_STATUS = 2u;   /* acknowledge BRAM PI completion before restoring the IRQ chain */
    data_cache_hit_invalidate(bram_buf[j], 512u);
    bram.copy_ticks += TICKS_READ()-c;
    x5t(EV_BRAM_COPY_END, (uint16_t)j);
    bram.read_ticks[j] = TICKS_READ()-t;
    bram.reading=false; bram.index++; bram.copied++; bram_copied_total++;
    x5t(EV_SD_READ_END, (uint16_t)j);
    return true;
}
/* Run exactly at a chain gap; never service from the interrupt callback. */
static bool bram_gap_service(void) {
    if (!bram.active || !chain.sd_hold || chain.pending) return !sd_failed;
    disable_interrupts();
    uint32_t pi0 = PI_REG_STATUS;
    unsigned j0 = bram.index, g0 = bram.gap, r0 = bram.reading, why = 0;
    bool ok = !(pi0 & PI_STATUS_BUSY);
    if (!ok) why = 1;
    if (ok && bram.reading) { ok=bram_copy(bram.index); if (!ok) why = 2; }
    if (ok && bram.index < X5B_READS) { ok=bram_issue(bram.index); if (!ok) why = 3; }
    if (ok && bram.index == X5B_READS && !bram.reading) bram.active=false;
    if (ok) {
        chain.sd_hold=0;
        w7_chain_poll(&chain,&chain_hw);  /* launch the next weight DMA, if ready */
    }
    enable_interrupts();
    if (!ok) {
        /* why: 1 PI busy at entry, 2 copy refused/failed, 3 issue refused/failed (bram_copy/bram_issue log SC errors) */
        X5_STEP_FAIL("bram_gap", "why=%u,tok=%u,j=%u,gap=%u,reading=%u,pi=%08x,pi_now=%08x,next_load=%u,finalized=%u",
                     why, bram.token, j0, g0, r0, (unsigned)pi0, (unsigned)PI_REG_STATUS,
                     (unsigned)chain.next_load, (unsigned)chain.finalized);
        sd_failed=1;
    }
    return ok;
}
/* If the producer misses next-token handoff, expose the whole wait: no dropped row.
 * All fallback copies still happen at PI idle with the chain explicitly held. */
static bool bram_drain_at_deadline(void) {
    if (!bram.active) return true;
    sd_deadline_hits++; bram.busy_at_deadline++;
    x5t(EV_SD_DEADLINE_HIT, (uint16_t)bram.index);
    uint32_t t=TICKS_READ();
    disable_interrupts(); chain.sd_hold=1; chain.stopped=1; enable_interrupts();
    while (chain.pending) {
        chain_poll_guarded();
        if (w7_expired(t,(uint32_t)TICKS_FROM_MS(1500))) {
            X5_STEP_FAIL("bram_chain_deadline", "pending=%u", chain.pending); return false;
        }
    }
    while (bram.active) {
        /* Without another weight load, this is an exposed, serialized gap. */
        if (bram.reading && bram.gap == bram.index) bram.gap++;
        if (!bram_gap_service()) return false;
        if (bram.active) { disable_interrupts(); chain.sd_hold=1; enable_interrupts(); }
        if (w7_expired(t,(uint32_t)TICKS_FROM_MS(16000))) {
            X5_STEP_FAIL("bram_sd_deadline", "j=%u", bram.index); return false;
        }
    }
    sd_pi_wait_ticks += TICKS_READ()-t;
    disable_interrupts(); chain.stopped=0; chain.sd_hold=0; w7_chain_poll(&chain,&chain_hw); enable_interrupts();
    return true;
}
/* One libcart reread for every delivered sector. Outside timed windows only.
 * The timed 4x8 sector snapshots are verified after the steady window closes. */
static bool bram_verify_sector(const uint8_t *sector, uint32_t lba) {
    if (cart_card_rd_dram(sd_buf2[0], lba, 1u)) { bram_integrity_fail++; return false; }
    data_cache_hit_invalidate(sd_buf2[0], 512u);
    bool ok=!memcmp(sector,sd_buf2[0],512u);
    if (ok) bram_integrity_ok++; else bram_integrity_fail++;
    return ok;
}
static bool bram_token_start(unsigned tok) {
    __asm__ volatile("" : : "r"(x5b_icache_separation)); /* link-time I-cache separation */
    /* Entire next-token prefetch runs during the current token's 10 weight DMAs. */
    disable_interrupts(); chain.sd_hold=1; enable_interrupts();
    if (bram.active && !bram_drain_at_deadline()) return false;
    /* The drain releases the hold and restarts the chain; re-take it, or the gap-0 issue below is skipped
     * (bram_gap_service needs sd_hold) and the first completion moves gap to 1 before sector 0 is issued. */
    disable_interrupts(); chain.sd_hold=1; enable_interrupts();
    uint32_t t=TICKS_READ();
    while (chain.pending) {
        chain_poll_guarded();
        if (w7_expired(t,(uint32_t)TICKS_FROM_MS(1500))) { X5_STEP_FAIL("bram_prev_dma", "tok=%u",tok); return false; }
    }
    sd_compute_lbas(tok); sd_done=0; sd_failed=0; sd_pending=0;
    if (tok==0) {
        if (!sd_run_job(3u)) return false;  /* first prefill token bootstrap, never in measured steady interval */
    } else {
        if (bram.token!=tok || bram.index!=X5B_READS || bram.reading) {
            X5_STEP_FAIL("bram_missing_token", "tok=%u,prefetched=%u,index=%u",tok,bram.token,bram.index);
            return false;
        }
        for (unsigned j=0;j<X5B_READS;j++) {
            if (bram.lba[j]!=sd_lba[j] || bram.ent[j]!=sd_ent[j]) {
                X5_STEP_FAIL("bram_lookup", "tok=%u,j=%u",tok,j); return false;
            }
            sd_rd_ticks[j]=bram.read_ticks[j];
        }
        memcpy(sd_buf,bram_buf,sizeof sd_buf);
        sd_done=1; sd_jobs=1;
        sd_job_ticks=bram.issue_ticks + bram.copy_ticks + bram.exposed_wait_ticks;
        if (eng_timed) {
            memcpy(bram_snapshot[eng_tok_j],bram_buf,sizeof bram_buf);
            memcpy(bram_snap_lba[eng_tok_j],bram.lba,sizeof bram.lba);
            bram_reads_at_token[eng_tok_j]=bram.issued;
            bram_busy_at_token[eng_tok_j]=bram.busy_at_deadline;
            bram_copy_at_token[eng_tok_j]=bram.copy_ticks;
            bram_wait_at_token[eng_tok_j]=bram.exposed_wait_ticks + bram.issue_ticks;
        } else {
            /* Verify with libcart without racing outstanding raw SD commands. */
            for (unsigned j=0;j<X5B_READS;j++) if (!bram_verify_sector(bram_buf[j],bram.lba[j])) {
                X5_STEP_FAIL("bram_prefill_integrity","tok=%u,j=%u",tok,j); return false;
            }
        }
    }
    bram.active=false;
    if (tok+1 < bram_prompt_len) {
        memset(&bram,0,sizeof bram); bram.token=tok+1;
        for (unsigned j=0;j<X5B_READS;j++) {
#if X5V6_ENGRAM_REAL
            bram.lba[j]=x5r_lookup(sd_ids,tok+1,j,&bram.ent[j]);
#else
            bram.lba[j]=x5e_lookup(sd_ids,tok+1,j,&bram.ent[j]);
#endif
        }
        data_cache_hit_writeback_invalidate(bram_buf,sizeof bram_buf);
        bram.active=true; bram.gap=0;
        if (!bram_gap_service()) return false;
        if (!bram.reading) { X5_STEP_FAIL("bram_gap0_not_issued", "tok=%u,hold=%u,pending=%u", tok+1, (unsigned)chain.sd_hold, (unsigned)chain.pending); return false; }
    } else { disable_interrupts(); chain.sd_hold=0; w7_chain_poll(&chain,&chain_hw); enable_interrupts(); }
    return true;
}
#endif

/* sd8_deferred: run the pending job at a poll/fence point once no PI DMA is in flight. `force` (the layer-pass-1 deadline)
 * waits for the in-flight DMA like tokstart does. chain.sd_hold keeps the ISR and every poll from issuing meanwhile. */
static bool sd_service(bool force) {
    if (!sd_pending) return true;
    chain_poll_guarded();
    if (chain.pending) {
        if (!force) return true;
        x5t(EV_SD_PI_WAIT_BEG, 0);
        uint32_t w0 = TICKS_READ();
        while (chain.pending) {
            chain_poll_guarded();
            if (w7_expired(w0, (uint32_t)TICKS_FROM_MS(500))) { X5_STEP_FAIL("sd_pi_wait_timeout", "pending_k=%u", (unsigned)chain.pending_k); return false; }
        }
        sd_pi_wait_ticks += TICKS_READ() - w0;
        x5t(EV_SD_PI_WAIT_END, 0);
    }
    bool ok = sd_run_job(force ? 2u : 1u);
    disable_interrupts(); sd_pending = 0; chain.sd_hold = 0; w7_chain_poll(&chain, &chain_hw); enable_interrupts();
    return ok;
}
static bool sd_token_start(stream_context *s, unsigned tok) {
#if X5V6_SD_BRAM
    if (s->policy == POL_SD_BRAM) return bram_token_start(tok);
#endif
    sd_compute_lbas(tok); sd_done = 0; sd_failed = 0;
    sd_token_start_tick = TICKS_READ();
    if (s->policy == POL_SD_HOLD || s->policy == POL_SD_SCHED) {
        if (tok == 0) {
            disable_interrupts();
            chain.sd_hold = 1;
            enable_interrupts();
        }
        disable_interrupts();
        sd_pending = 1;
        enable_interrupts();
        chain_poll_guarded();
        if (!chain.pending) {
            bool ok = sd_run_job(3u); /* 3 = tokstart_idle */
            disable_interrupts();
            sd_pending = 0;
            chain.sd_hold = 0;
            w7_chain_poll(&chain, &chain_hw);
            enable_interrupts();
            return ok;
        }
        return true;
    }
    disable_interrupts(); sd_pending = 1; chain.sd_hold = 1; enable_interrupts();   /* sd8_deferred */
    return true;
}
#if !X5V6_ENGRAM_REAL
/* Engram stand-in after executed step 0: CPU dequantize of the 8 rows into a 512-vector, quantize, one 512x512 INT4 GEMV
 * on the RSP into scratch. The output never feeds the model. Sub-stage ticks are recorded for like-for-like comparison with
 * the real path (epilogue = 0). */
static bool engram_standin(stream_context *s) {
    x5t(EV_ENGRAM_BEG, 0);
    uint32_t t = TICKS_READ(), t1, t2, t3;
    for (unsigned j = 0; j < X5E_LOOKUPS; ++j) x5e_decode_row(sd_buf[j], sd_ent[j], eng_x + j * X5E_ROW_ELEMS);
    t1 = TICKS_READ();
    t64_quant tq = {eng_q.act, eng_q.sums, 0.0f, X5E_VEC};
    if (!t64_quantize_act(eng_x, X5E_VEC, &tq)) { X5_STEP_FAIL("engram_quantize", "tok=%u", sd_cur_token); return false; }
    eng_q.scale = tq.scale;
    t2 = TICKS_READ();
    rsp_kind_next = 3;
    if (!rsp_gemv(NULL, &engram_mat, &eng_q, eng_dots)) { X5_STEP_FAIL("engram_gemv", "tok=%u", sd_cur_token); return false; }
    t3 = TICKS_READ();
    s->engram_ticks += t3 - t;
    if (eng_timed && eng_tok_j < EV_TOKENS)
        eng_rec[eng_tok_j] = (eng_tok_rec){t1 - t, t2 - t1, t3 - t2, 0, t3 - t, 0, 0};
    x5t(EV_ENGRAM_END, 0);
    return true;
}
#else
/* SOL11 real Engram v2: 8 INT4 rows (sanitized scales) -> one t64_quantize_act -> ONE 1024x512 fused K/V GEMV -> CPU epilogue
 * (shared header x5v6_engram_real.h). Timed tokens apply the update to state.x (the model state pass 1 reads); prefill runs
 * everything but discards the update. Evidence copies (rows, x before/after) are timed separately (evidence). */
static bool engram_real(stream_context *s) {
    x5t(EV_ENGRAM_BEG, 0);
    unsigned j = eng_tok_j < EV_TOKENS ? eng_tok_j : 0, rewritten = 0;
    int32_t *q6 = eng_timed ? eng_q6[j] : eng_q6_pre;
    uint32_t t = TICKS_READ(), t1, t2, t3, t4;
    for (unsigned r = 0; r < X5E_LOOKUPS; ++r) x5r_decode_row(sd_buf[r] + sd_ent[r] * X5R_ENTRY_STRIDE, eng_x + r * X5E_ROW_ELEMS, &rewritten);
    t1 = TICKS_READ();
    t64_quant tq = {eng_q.act, eng_q.sums, 0.0f, X5E_VEC};
    if (!t64_quantize_act(eng_x, X5E_VEC, &tq)) { X5_STEP_FAIL("engram_quantize", "tok=%u", sd_cur_token); return false; }
    eng_q.scale = tq.scale;
    t2 = TICKS_READ();
    rsp_kind_next = 3;
    if (!rsp_gemv(NULL, &engram_mat, &eng_q, q6)) { X5_STEP_FAIL("engram_gemv", "tok=%u", sd_cur_token); return false; }
    t3 = TICKS_READ();
    uint32_t ev_snap = 0;
    if (eng_timed) {
        for (unsigned r = 0; r < X5E_LOOKUPS; ++r) memcpy(eng_rows[j][r], sd_buf[r] + sd_ent[r] * X5R_ENTRY_STRIDE, X5R_ROW_BYTES);
        memcpy(eng_xb[j], state.x, sizeof eng_xb[j]);
        memcpy(eng_lba[j], sd_lba, sizeof eng_lba[j]); memcpy(eng_ent[j], sd_ent, sizeof eng_ent[j]);
        ev_snap = TICKS_READ() - t3;
    }
    float *xo = eng_timed ? eng_xa[j] : eng_xtmp;
    uint32_t te = TICKS_READ();
    x5r_epilogue(state.x, q6, eng_q.scale, engram_norms, engram_norms + X5E_D, xo);
    t4 = TICKS_READ();
    if (eng_apply) { memcpy(state.x, xo, sizeof(float) * X5E_D); ev_snap += TICKS_READ() - t4; }
    uint32_t epi = t4 - te;
    s->engram_ticks += (t3 - t) + epi;
    if (eng_timed && eng_tok_j < EV_TOKENS)
        eng_rec[eng_tok_j] = (eng_tok_rec){t1 - t, t2 - t1, t3 - t2, epi, (t3 - t) + epi, ev_snap, rewritten};
    x5t(EV_ENGRAM_END, 0);
    return true;
}
#endif
/* Called when layer-pass 1 is about to start: the rows must be in RDRAM now. */
static bool sd_pass1_ready(stream_context *s) {
#if X5V6_SD_BRAM
    if (s->policy == POL_SD_BRAM && (!sd_done || sd_failed)) {
        X5_STEP_FAIL("bram_consumer_not_ready", "tok=%u,done=%u,failed=%u",sd_cur_token,sd_done,sd_failed);
        return false;
    }
#endif
    if (sd_pending) {
        x5t(EV_SD_DEADLINE_HIT, 0); sd_deadline_hits++; sd_forced++;
        if (!sd_service(true)) return false;
    }
    if (!sd_done || sd_failed) { X5_STEP_FAIL("engram_rows_not_ready", "tok=%u,done=%u,failed=%u", sd_cur_token, (unsigned)sd_done, (unsigned)sd_failed); return false; }
#if X5V6_ENGRAM_REAL
    return engram_real(s);
#else
    return engram_standin(s);
#endif
}

static void w7_window_begin(void) {
#ifdef W7_LATCH_IN_WINDOW_ERRORS
    w7_latched_error_count = 0; w7_latched_error[0] = 0;
#endif
    w7_in_window = 1;
}
static void w7_window_close_p5(void) {
    w7_in_window = 0;
#ifdef W7_LATCH_IN_WINDOW_ERRORS
    if (w7_latched_error_count) {
        t64_hwtelemetry_logf("%s", w7_latched_error);
        t64_hwtelemetry_logf("T64BENCH,P5_ERROR_STATE,next_load=%u,finalized=%u,pending=%u,pending_k=%u,in_flight=%u,isr_issued=%u,poll_issued=%u,isr_completed=%u,poll_completed=%u,isr_stale=%u,finished=%d:%d:%d,pi_status=%08x\n",
            (unsigned)chain.next_load, (unsigned)chain.finalized, (unsigned)chain.pending, (unsigned)chain.pending_k,
            (unsigned)chain.in_flight, chain.isr_issued, chain.poll_issued, chain.isr_completed, chain.poll_completed,
            chain.isr_stale, (int)chain.ring.finished[0], (int)chain.ring.finished[1], (int)chain.ring.finished[2],
            (unsigned)PI_REG_STATUS);
    }
#endif
}

static bool stream_prepare_layer(void *ctx, e_model *m, unsigned group, unsigned layer) {
#if X5V6_SD_STAGE_CHECK
    if (sd_stage_failed) {
        X5_STEP_FAIL("stage_sd_failed_prepare", "group=%u,layer=%u", group, layer);
        return false;
    }
#endif
    stream_context *s = ctx;
    if (group != stream.active_group || layer >= LAYERS_PER_GROUP) {
        X5_STEP_FAIL("prepare_group_layer", "group=%u,layer=%u,active_group=%u,prepare_visits=%u,pending=%u,pending_k=%u,pass=%u",
                     group, layer, stream.active_group, s->prepare_visits, (unsigned)s->pending, (unsigned)s->pending_k, s->model_pass_index);
        return false;
    }
    unsigned pass = s->prepare_visits / LAYERS_PER_GROUP;
    unsigned expected_layer = s->prepare_visits % LAYERS_PER_GROUP;
    if (layer != expected_layer || pass >= LOOPS_PER_GROUP) {
        X5_STEP_FAIL("prepare_order", "group=%u,layer=%u,expected_layer=%u,loop=%u,prepare_visits=%u,pass=%u",
                     group, layer, expected_layer, pass, s->prepare_visits, s->model_pass_index);
        return false;
    }
    s->prepare_visits++;
    unsigned pidx = s->tok_pass++;
    if (pidx > 0) x5t(EV_PASS_END, (uint16_t)(pidx - 1));
    if (s->sd_active && pidx == 1 && !sd_pass1_ready(s)) return false;
    if (sd_failed) {
        X5_STEP_FAIL("prepare_sd_failed", "group=%u,layer=%u,visit=%u,pass=%u", group, layer, s->prepare_visits, s->model_pass_index);
        return false;
    }
    uint64_t k = ring_load_id(s->model_pass_index, group, layer);
    bool irq = policy_irq(s->policy);
    if (irq) chain_pass_start(s->model_pass_index, group, pass, layer);
    else { ring_pass_start(&s->ring, s->model_pass_index, group, pass, layer); ring_poll(); }
    bool loaded = false;
    uint32_t map_ticks = 0;
    if (pass == 0) {
        x5t(EV_FENCE_BEG, (uint16_t)k);
        if (irq) {
            uint32_t w0 = TICKS_READ();
            while (chain.finalized <= k) {
                if (w7_chain_stalled(&chain, (uint32_t)k)) {
                    X5_STEP_FAIL("p5_deadlock", "group=%u,layer=%u,k=%u,next_load=%u,finalized=%u,pass=%u", group, layer,
                                 (unsigned)k, (unsigned)chain.next_load, (unsigned)chain.finalized, s->model_pass_index);
                    return false;
                }
                chain_poll_guarded();
                if (sd_pending && !sd_service(false)) return false;
#if X5V6_A2_ROUTER_DEFER
                if (router_job.active && chain.finalized <= k) { router_chunk(); router_stats.wait_chunks++; }
#endif
                if (w7_expired(w0, (uint32_t)TICKS_FROM_MS(1500))) {
                    X5_STEP_FAIL("p5_wait_timeout", "group=%u,layer=%u,k=%u,pending=%u,next_load=%u,finalized=%u,status=%08x",
                                 group, layer, (unsigned)k, (unsigned)chain.pending, (unsigned)chain.next_load,
                                 (unsigned)chain.finalized, (unsigned)PI_REG_STATUS);
                    return false;
                }
            }
            load_info *li = &s->info[ring_slot(k)];
            li->wait_ticks = TICKS_READ() - w0; s->pi_wait_ticks += li->wait_ticks;
        } else {
            while (s->finalized <= k) {
                if (!s->pending) {
                    ring_poll();
#if X5V6_A2_ROUTER_DEFER
                    if (!s->pending && router_job.active) { router_finish(); ring_poll(); }
#endif
                    if (!s->pending) {
                        X5_STEP_FAIL("ring_deadlock", "group=%u,layer=%u,k=%u,next_load=%u,finalized=%u,pass=%u", group, layer,
                                     (unsigned)k, (unsigned)s->next_load, (unsigned)s->finalized, s->model_pass_index);
                        return false;
                    }
                }
#if X5V6_A2_ROUTER_DEFER
                while (router_job.active && (PI_REG_STATUS & PI_STATUS_BUSY)) { router_chunk(); router_stats.wait_chunks++; }
#endif
                fence_pending();
                ring_poll();
            }
        }
        x5t(EV_FENCE_END, (uint16_t)k);
        if (irq) chain_cache_finalize(k);
/* X5V6_WCHECK_BLOCK_BEGIN */
        if (!wc_check_pack(k, group, layer)) return false;
/* X5V6_WCHECK_BLOCK_END */
        uint32_t t = TICKS_READ();
        bool mapped = map_stream_layer(m, group, layer, slot_ptr(k), s->images[group].layer_bytes[layer]
#if X5V6_MOE_E
                                      MAP_EXPERT_ARG(k, s->images[group].layer_bytes[layer])
#endif
                                      );
        map_ticks = TICKS_READ() - t; s->map_ticks += map_ticks;
        if (!mapped) {
            X5_STEP_FAIL("prepare_map", "group=%u,layer=%u,pass=%u", group, layer, s->model_pass_index);
            return false;
        }
        loaded = true;
    }
    if (s->trace_decode_boundaries && s->nbnd < PASSES_PER_STEP) {
        const load_info *li = &s->info[ring_slot(k)];
        boundary_rec *b = &s->bnd[s->nbnd++];
        b->group = (uint8_t)group; b->pass = (uint8_t)pass; b->layer = (uint8_t)layer;
        b->cold = (uint8_t)(pass == 0 && layer == 0); b->loaded = (uint8_t)loaded;
        b->transfer_ticks = loaded ? li->transfer_ticks : 0; b->wait_ticks = loaded ? li->wait_ticks : 0;
        b->pre_ticks = loaded ? li->pre_ticks : 0; b->post_ticks = loaded ? li->post_ticks : 0;
        b->map_ticks = map_ticks;
    }
    x5t(EV_PASS_BEG, (uint16_t)pidx);
    return true;
}
static bool stream_group(void *ctx, e_model *m, unsigned group) {
    stream_context *s = ctx; (void)m;
    if (s != &stream || group >= X5_GROUPS) {
        X5_STEP_FAIL("stream_group", "group=%u,ctx_ok=%u,pass=%u", group, (unsigned)(s == &stream), s->model_pass_index);
        return false;
    }
    s->active_group = group; s->prepare_visits = 0;
    return true;
}
/* After the last layer-pass of a step, before the final norm/head. */
static bool stream_token_end(void *ctx, e_model *m) {
#if X5V6_SD_STAGE_CHECK
    if (sd_stage_failed) {
        X5_STEP_FAIL("stage_sd_failed_token_end", "case=%s", stream.case_name);
        return false;
    }
#endif
    stream_context *s = ctx; (void)m;
    if (s->tok_pass) x5t(EV_PASS_END, (uint16_t)(s->tok_pass - 1));
#if X5V6_A2_ROUTER_DEFER
    router_finish();
#endif
    if (sd_pending && !sd_service(true)) return false;
#if X5V6_SD_BRAM
    if (s->policy == POL_SD_BRAM && bram.active && chain.sd_hold && !chain.pending && !bram_gap_service())
        return false;
#endif
    if (s->policy == POL_SD_HOLD || s->policy == POL_SD_SCHED) {
        disable_interrupts();
        chain.sd_hold = 1;
        enable_interrupts();
    }
    if (policy_irq(s->policy)) chain_token_end();
    else { ring_token_end(&s->ring); ring_poll(); }
    return true;
}
#if X5V6_MOE_E
static void moe_routes_ready(void *ctx, unsigned next_pos, const uint8_t *routes, unsigned n) {
    stream_context *s = ctx;
    if (next_pos >= E_CTX || n != X5_GROUPS * LAYERS_PER_GROUP) return;
    disable_interrupts();
    for (unsigned i = 0; i < n; ++i) s->routes[next_pos][i] = routes[i];
    s->route_ready[next_pos] = 1;
    enable_interrupts();
#if X5V6_A2 && X5V6_MOE_ROUTER_GEMV
    for (unsigned i=0; i<n; ++i)
        s->route_margin_units[next_pos][i] = x5v6_router_margin_units[i];
#endif
}
#endif
#if X5V6_A2_ROUTER_DEFER
static bool moe_route_defer(void *ctx, unsigned next_pos, const float *x, uint8_t *moe_next) {
    (void)ctx;
    router_finish(); /* token_end already did; never two jobs */
    router_pos = next_pos; router_core_next = moe_next; router_stats.tokens++;
    if (next_pos < E_CTX) route_count[next_pos] = 0;
    return x5v6_router_begin(&router_job, x, LOADS_PER_STEP);
}
#endif
static e_backend rsp_backend = {
    .ctx = &stream, .gemv = rsp_gemv, .key_dots = rsp_key, .value_dots = rsp_val,
    .sync_out = rsp_sync, .stream_group = stream_group,
/* X5V6_OVERLAP_BLOCK_BEGIN */
#if X5V6_OVERLAP
    .attention_core = x5o_attention, .ffn_gate_up = x5o_ffn,
#endif
/* X5V6_OVERLAP_BLOCK_END */
/* X5V6_CDB3_OVL_BLOCK_BEGIN */
#if X5V6_CDB3_OVL_ATTN
    .attention_core = c3o_attention,
#endif
#if X5V6_CDB3_OVL_FFN
    .ffn_gate_up = c3o_shared_gate_up, .moe_gate_up = c3o_expert_gate_up,
#endif
/* X5V6_CDB3_OVL_BLOCK_END */
    .prepare_layer = stream_prepare_layer, .token_end = stream_token_end,
#if X5V6_MOE_E
    .moe_routes_ready = moe_routes_ready,
#endif
#if X5V6_A2_ROUTER_DEFER
    .moe_route_defer = moe_route_defer,
#endif
};

static void log_stages(const char *case_name, unsigned rep, unsigned tokens, const uint64_t *ticks, uint64_t total) {
    char line[512]; int n = snprintf(line, sizeof line, "case=%s,rep=%u,scope=decode,tokens=%u", case_name, rep, tokens);
    for (unsigned i = 0; i < S_NSTAGE; ++i)
        n += snprintf(line + n, sizeof line - n, ",%s=%llu", e_stage_names[i], (unsigned long long)ticks[i]);
    w7_log("T64BENCH,E2E_STAGES,%s\n", line);
    uint64_t sum = 0; for (unsigned i = 0; i < S_NSTAGE; ++i) sum += ticks[i];
    w7_log("T64BENCH,SOL5_ACCOUNT,case=%s,rep=%u,tokens=%u,total_ticks=%llu,stage_ticks=%llu,unattributed_ticks=%llu\n",
        case_name, rep, tokens, (unsigned long long)total, (unsigned long long)sum, (unsigned long long)(total - sum));
}
/* USB only (guest_usb.log): 2GR lines x 2 cases would overflow the 31,936 B SRAM payload once the steady records
 * are added; nothing reads them from SRAM and the event trace carries the same per-layer timing. Called with the window
 * closed and the chain quiesced. */
static void log_boundaries(const char *case_name, unsigned rep, unsigned token) {
    for (unsigned i = 0; i < stream.nbnd; ++i) {
        const boundary_rec *b = &stream.bnd[i];
        debugf("T64BENCH,X5_LAYER_BOUNDARY,case=%s,rep=%u,token=%u,group=%u,pass=%u,layer=%u,cold_group_start=%u,loaded=%u,reused=%u,pi_transfer_ticks=%u,wait_ticks=%u,pre_cache_ticks=%u,post_cache_ticks=%u,map_ticks=%u\n",
            case_name, rep, token, b->group, b->pass, b->layer, b->cold, b->loaded, (unsigned)!b->loaded,
            (unsigned)b->transfer_ticks, (unsigned)b->wait_ticks, (unsigned)b->pre_ticks, (unsigned)b->post_ticks,
            (unsigned)b->map_ticks);
    }
}
static void free_case_memory(void **resident) {
    if (*resident) { free(*resident); *resident = NULL; }
    if (core_buffer) { free(core_buffer); core_buffer = NULL; stream.buffer = NULL; }
}
static void p5_stop(void) {
    if (!p5_active) return;
    chain_quiesce();
    disable_interrupts();
    set_PI_interrupt(0); p5_active = false; unregister_PI_handler(p5_pi_isr);
    enable_interrupts();
}

/* ---- trace dump: USB (debugf) hex lines, CRC and counts in the SRAM telemetry. Called with the PI idle, window closed. ---- */
static void ev_pack(const x5_ev *e, uint8_t *o) {
    o[0] = (uint8_t)(e->tick >> 24); o[1] = (uint8_t)(e->tick >> 16); o[2] = (uint8_t)(e->tick >> 8); o[3] = (uint8_t)e->tick;
    o[4] = e->type; o[5] = e->src; o[6] = (uint8_t)(e->arg >> 8); o[7] = (uint8_t)e->arg;
}
static uint32_t trace_crc(const x5_tbuf *b) {
    uint32_t crc = 0; uint8_t o[8];
    for (uint32_t i = 0; i < b->n; ++i) { ev_pack(&b->buf[i], o); crc = x5e_crc32(crc, o, 8); }
    return crc;
}
static void hex_line(char *dst, const uint8_t *src, unsigned n) {
    static const char H[] = "0123456789abcdef";
    for (unsigned i = 0; i < n; ++i) { dst[2 * i] = H[src[i] >> 4]; dst[2 * i + 1] = H[src[i] & 15u]; }
    dst[2 * n] = 0;
}
static void trace_dump(const char *name, const x5_tbuf *b, char tag) {
    enum { PER_LINE = 16 };
    uint8_t raw[PER_LINE * 8]; char line[PER_LINE * 16 + 1];
    for (uint32_t i = 0; i < b->n; i += PER_LINE) {
        unsigned c = b->n - i < PER_LINE ? b->n - i : PER_LINE;
        for (unsigned k = 0; k < c; ++k) ev_pack(&b->buf[i + k], raw + 8 * k);
        hex_line(line, raw, c * 8);
        debugf("X5TR,case=%s,buf=%c,i=%u,n=%u,hex=%s\n", name, tag, (unsigned)i, c, line);
    }
}
static void sector_dump(const char *name) {
    char line[513];   /* 256 B -> 512 hex chars + NUL */
    for (unsigned j = 0; j < X5E_LOOKUPS; ++j)
        for (unsigned h = 0; h < 2; ++h) {
            hex_line(line, sd_buf[j] + h * 256, 256);
            debugf("X5SEC,case=%s,j=%u,half=%u,lba=%u,entry=%u,hex=%s\n", name, j, h, (unsigned)sd_lba[j], (unsigned)sd_ent[j], line);
        }
}

typedef enum { CASE_OK = 0, CASE_FAIL = 1, CASE_STUB_FAILED = 2 } case_result;
#if X5V6_CDB3
/* The emulated sector provider is a sparse, read-only replay of original SD
 * sectors, keyed by guest-computed LBA. Ares does not emulate SummerCart SD.
 * Missing sectors fail closed. Physical builds use the same LBA/row decoder
 * but read exactly one sector at a time from the flashed table image. */
typedef struct { unsigned reads; uint32_t io_ticks; } cdb3_sd_stats;
#if defined(X5V6_EMU) && X5V6_EMU
#define cdb3_log(...) do { w7_log(__VA_ARGS__); debugf(__VA_ARGS__); } while (0)
static const uint8_t *cdb3_sector_index;
static unsigned cdb3_sector_count;
static uint32_t cdb3_sector_rom;

static bool cdb3_open_sectors(void) {
    void *index = NULL;
    size_t n = 0;
    if (!load_asset("cdb3_sd_index.bin", &index, &n) || !n || n % 4) return false;
    int slot = dfs_open("cdb3_sd_sectors.bin");
    cdb3_sector_rom = dfs_rom_addr("cdb3_sd_sectors.bin") & 0x1fffffffu;
    int size = slot >= 0 ? dfs_size(slot) : -1;
    if (slot >= 0) dfs_close(slot);
    if (!cdb3_sector_rom || size < 0 || (size_t)size != n * 128u) return false;
    cdb3_sector_index = index;
    cdb3_sector_count = n / 4;
    return true;
}
#else
/* SD build: the full per-token row goes over the USB debug stream, because 4x64 full rows
 * overflow the 32 KiB SRAM telemetry payload. SRAM keeps one compact parity row per token
 * (pos/in/id/logit CRC/Engram CRC/reads) plus per-prompt timing sums, which fit with room. */
#define cdb3_log(...) debugf(__VA_ARGS__)
#endif

static bool cdb3_guest_sector(void *opaque, uint32_t lba, uint8_t *dst) {
    cdb3_sd_stats *stat = opaque;
    if (lba >= CDB3_SD_SECTORS) return false;
#if defined(X5V6_EMU) && X5V6_EMU
    unsigned lo = 0, hi = cdb3_sector_count;
    while (lo < hi) {
        unsigned mid = lo + (hi - lo) / 2;
        if (rd32be(cdb3_sector_index + 4 * mid) < lba) lo = mid + 1;
        else hi = mid;
    }
    if (lo == cdb3_sector_count || rd32be(cdb3_sector_index + 4 * lo) != lba) return false;
#endif
    data_cache_hit_writeback_invalidate(dst, 512);
    uint32_t t = TICKS_READ();
#if defined(X5V6_EMU) && X5V6_EMU
    dma_read(dst, cdb3_sector_rom + 512 * lo, 512);
#else
    if (cart_card_rd_dram(dst, CDB3_SD_BASE_LBA + lba, 1) != 0) return false;
#endif
    stat->io_ticks += TICKS_READ() - t;
    stat->reads++;
    data_cache_hit_invalidate(dst, 512);
    return true;
}

typedef struct {
    unsigned pos, input, token, reads, bytes, transfers;
    uint32_t logit_crc, mem_crc, wall, pi_wait, sd_io, rsp_wait;
} cdb3_tok;

#if X5V6_PI_FAST
/* CDB3: DOM1 is fast only while e_step streams weights. Everything that writes the PI (SC64 registers, USB) sees slow
 * timing. A failure raised inside e_step is latched (w7_in_window) and printed after the switch back to slow. */
static unsigned cdb3_pf_fast, cdb3_pf_slow, cdb3_pf_held, cdb3_pf_bad;
static uint32_t cdb3_pf_spin;
static bool cdb3_pi(bool on) {
    bool ok = true;
    if (on) {
        w7_window_begin();
        ok = x5_pi_fast_set(true);
        if (x5_pf_spin_ticks > cdb3_pf_spin) cdb3_pf_spin = x5_pf_spin_ticks;
        if (ok) { cdb3_pf_fast++; return true; }
    }
    if (w7_in_window) {
        if (x5_dom1_is(T64_PI_PWD, T64_PI_WINDOW>>24)) cdb3_pf_held++;
        else ok = false;
    }
    bool slow = x5_pi_fast_set(false);
    if (slow) cdb3_pf_slow++;
    if (x5_pf_spin_ticks > cdb3_pf_spin) cdb3_pf_spin = x5_pf_spin_ticks;
    if (w7_in_window) w7_window_close_p5();
    if (ok && slow) return true;
    cdb3_pf_bad++;
    X5_STEP_FAIL("cdb3_pi_dom1", "on=%u,pwd=%u,rls=%u", (unsigned)on, (unsigned)PI_REG_DOM1_PWD, (unsigned)PI_REG_DOM1_RLS);
    return false;
}
#endif
static bool cdb3_generate(const uint8_t *ids, unsigned prefix, unsigned prompt_index) {
    cdb3_tok rec[CDB3_DECODE_TOKENS];
    x5v6_cdb3_history hist = {E_VOCAB, E_VOCAB};
    unsigned next = 0, n = 0;
#if X5V6_PI_FAST
    cdb3_pf_fast = cdb3_pf_slow = cdb3_pf_held = cdb3_pf_bad = 0; cdb3_pf_spin = x5_pf_spin_ticks = 0;
    unsigned cdb3_pf_prints = w7_window_prints;
#endif
    for (unsigned i = 0; i < prefix + CDB3_DECODE_TOKENS - 1; ++i) {
        unsigned input = i < prefix ? ((unsigned)ids[2*i] << 8) | ids[2*i+1] : next;
        unsigned bytes = (unsigned)stream.pi_bytes, transfers = (unsigned)stream.transfers;
        unsigned pi_wait = (unsigned)stream.pi_wait_ticks;
        cdb3_sd_stats sd = {0, 0};
        uint32_t t = TICKS_READ();
        if (!chain_quiesce()) return false;
        uint32_t pi_drain = TICKS_READ() - t;
#if X5V6_PI_FAST
        if (!cdb3_pi(false)) return false;   /* before the SD reads */
#endif
        set_PI_interrupt(0);
        bool ok = input < E_VOCAB &&
            x5v6_cdb3_read_rows(&hist, input, state.engram_mem, cdb3_guest_sector, &sd);
        PI_REG_STATUS = 2u;
        set_PI_interrupt(1);
        if (!ok || sd.reads != 8) {
            X5_STEP_FAIL("cdb3_rows", "pos=%u,input=%u,reads=%u", i, input, sd.reads);
            return false;
        }
#if X5V6_PI_FAST
        if (!cdb3_pi(true)) return false;
#endif
        chain_resume();
        stream.model_pass_index = i;
        stream.tok_pass = 0;
        cdb3_rsp_wait = 0;
        bool logits = i + 1 >= prefix;
#if X5V6_PROBE
        /* Prefill runs before the timed loop installs stage_hook, so point the
         * decoder straight at the probe for these steps. Disarmed, it returns. */
        e_probe_s = &state; e_probe_prompt = prompt_index;
        e_stage_hook = e_probe_hook;
        e_probe_on = (i == 0 || i + 1 == prefix);
        e_engram_off = prompt_index == X5V6_PROBE_ENGRAM_OFF_PROMPT;
#endif
        int token = e_step(&model, &state, &rsp_backend, input, logits);
#if X5V6_PROBE
        if (e_probe_on) { e_probe_on = 0; e_probe_done(); }
#endif
        uint32_t wall = TICKS_READ() - t;
        if (token < 0) {
#if X5V6_PI_FAST
            (void)chain_quiesce(); (void)cdb3_pi(false);   /* slow before any USB output */
#endif
            X5_STEP_FAIL("cdb3_step", "pos=%u,input=%u", i, input);
            return false;
        }
        next = (unsigned)token;
        if (logits) {
            cdb3_tok *r = &rec[n++];
            *r = (cdb3_tok){i, input, next, sd.reads, (unsigned)stream.pi_bytes - bytes,
                 (unsigned)stream.transfers - transfers,
                 e_crc32_be_floats(state.logits, E_VOCAB), e_crc32_be_floats(state.engram_mem, E_D),
                 wall, (unsigned)stream.pi_wait_ticks - pi_wait + pi_drain, sd.io_ticks, cdb3_rsp_wait};
        }
    }
#if X5V6_PI_FAST
    if (!chain_quiesce() || !cdb3_pi(false)) return false;   /* before any USB output */
#endif
    if (!chain_quiesce() || n != CDB3_DECODE_TOKENS || !guards_ok() ||
        stream.transfers != stream.total_loads * 2u) return false;
    sample_heap();
    if (rdram_peak > X5V6_RDRAM_LIMIT) return false;
    for (unsigned i = 0; i < n; ++i) {
        cdb3_tok *r = &rec[i];
        cdb3_log("T64BENCH,CDB3_TOK,prompt=%u,pos=%u,in=%u,id=%u,crc=%08x,mem=%08x,reads=%u,wall=%u,pi_wait=%u,sd_io=%u,rsp_wait=%u,pi_bytes=%u,pi_transfers=%u\n",
               prompt_index, r->pos, r->input, r->token, (unsigned)r->logit_crc, (unsigned)r->mem_crc, r->reads,
               (unsigned)r->wall, (unsigned)r->pi_wait, (unsigned)r->sd_io,
               (unsigned)r->rsp_wait, r->bytes, r->transfers);
    }
#if !(defined(X5V6_EMU) && X5V6_EMU)
    {
        unsigned long long wall_sum = 0, pi_sum = 0, sd_sum = 0, rsp_sum = 0;
        for (unsigned i = 0; i < n; ++i) {
            cdb3_tok *r = &rec[i];
            t64_hwtelemetry_logf("T64BENCH,CDB3_TOK,prompt=%u,pos=%u,in=%u,id=%u,crc=%08x,mem=%08x,reads=%u\n",
                   prompt_index, r->pos, r->input, r->token, (unsigned)r->logit_crc, (unsigned)r->mem_crc, r->reads);
            wall_sum += r->wall; pi_sum += r->pi_wait; sd_sum += r->sd_io; rsp_sum += r->rsp_wait;
        }
        t64_hwtelemetry_logf("T64BENCH,CDB3_TIME,prompt=%u,n=%u,wall=%llu,pi_wait=%llu,sd_io=%llu,rsp_wait=%llu\n",
               prompt_index, n, wall_sum, pi_sum, sd_sum, rsp_sum);
    }
#endif
#if X5V6_PI_FAST
    /* pass: fast_sets == held == tokens, slow_sets == tokens + 1, readback_fail == 0, prints == 0 */
    w7_log("T64BENCH,CDB3_PI_FAST,prompt=%u,pwd=%u,gateware_required=" T64_PI_REQUIRED ",tokens=%u,fast_sets=%u,slow_sets=%u,held=%u,readback_fail=%u,max_spin_ticks=%u,window_prints=%u\n",
           prompt_index, (unsigned)T64_PI_PWD, (unsigned)state.pos, cdb3_pf_fast, cdb3_pf_slow, cdb3_pf_held, cdb3_pf_bad,
           (unsigned)cdb3_pf_spin, w7_window_prints - cdb3_pf_prints);
    debugf("T64BENCH,CDB3_PI_FAST,prompt=%u,pwd=%u,gateware_required=" T64_PI_REQUIRED ",tokens=%u,fast_sets=%u,slow_sets=%u,held=%u,readback_fail=%u,max_spin_ticks=%u,window_prints=%u\n",
           prompt_index, (unsigned)T64_PI_PWD, (unsigned)state.pos, cdb3_pf_fast, cdb3_pf_slow, cdb3_pf_held, cdb3_pf_bad,
           (unsigned)cdb3_pf_spin, w7_window_prints - cdb3_pf_prints);
#endif
    cdb3_log("T64BENCH,CDB3_MAP,prompt=%u,peak=%u,ring=%u,kv=%u,state=%u,model=%u,heap=%u,transfers=%llu,pi_bytes=%llu,tokens=%u,hz=%u\n",
           prompt_index, (unsigned)rdram_peak, (unsigned)RING_TOTAL_BYTES, (unsigned)(sizeof(state.kc) + sizeof(state.vc) +
           sizeof(state.ks) + sizeof(state.vs)), (unsigned)sizeof(state), (unsigned)sizeof(model),
           (unsigned)heap_peak, (unsigned long long)stream.transfers, (unsigned long long)stream.pi_bytes,
           (unsigned)state.pos, (unsigned)TICKS_PER_SECOND);
#if !(defined(X5V6_EMU) && X5V6_EMU)
    t64_hwtelemetry_logf("T64BENCH,CDB3_MAP,prompt=%u,peak=%u,ring=%u,kv=%u,state=%u,model=%u,heap=%u,transfers=%llu,pi_bytes=%llu,tokens=%u,hz=%u\n",
           prompt_index, (unsigned)rdram_peak, (unsigned)RING_TOTAL_BYTES, (unsigned)(sizeof(state.kc) + sizeof(state.vc) +
           sizeof(state.ks) + sizeof(state.vs)), (unsigned)sizeof(state), (unsigned)sizeof(model),
           (unsigned)heap_peak, (unsigned long long)stream.transfers, (unsigned long long)stream.pi_bytes,
           (unsigned)state.pos, (unsigned)TICKS_PER_SECOND);
#endif
    return true;
}
#endif

static case_result run_case(const case_cfg *cfg, unsigned rep, const uint8_t *prompt_ids, unsigned prompt_len, unsigned prompt_index) {
    const char *name = cfg->name;
    bool irq = policy_irq(cfg->policy), sd = policy_sd(cfg->policy);
#if X5V6_VI_OFF
    uint32_t vi_restore = 0u;
    bool vi_blanked = false;
#endif
    void *resident = NULL; size_t resident_n = 0;
    float *steady_logits[3] = {NULL, NULL, NULL};   /* before the first goto fail: the fail path frees these */
    heap_peak = rdram_peak = heap_samples = 0; w7_window_prints = 0;
    memset(&stream, 0, sizeof(stream));
    stream.case_name = name; stream.token_rep = rep; stream.policy = cfg->policy; stream.sd_active = sd;
#if X5V6_SD_BRAM
    if (cfg->policy == POL_SD_BRAM && !x5b_schedule_valid(LOADS_PER_STEP)) {
        X5_STEP_FAIL("bram_shape", "loads_per_step=%u", (unsigned)LOADS_PER_STEP);
        return CASE_FAIL;
    }
#endif
#if X5V6_CDB3
    stream.total_loads = (uint64_t)LOADS_PER_STEP * (prompt_len + CDB3_DECODE_TOKENS - 1);
#else
    stream.total_loads = (uint64_t)LOADS_PER_STEP * prompt_len;
#endif
#if X5V6_MOE_E
    stream.route_ready[0] = 1; /* fixed default for position 0 */
#if X5V6_A2_ROUTER_DEFER
    memset(&router_job, 0, sizeof router_job); memset((void *)route_count, 0, sizeof route_count);
    memset(&router_stats, 0, sizeof router_stats); router_core_next = 0; router_pos = 0;
#endif
#if X5V6_A2
    x5v6_router_init(); /* before prefill/timed token; never lazy inside route */
#endif
#endif
    ring_init(&stream.ring);
    w7_chain_init(&chain, (uint32_t)stream.total_loads);
    sd_pending = 0; sd_done = 0; sd_failed = 0; sd_stats_reset(); memset(rsp_cnt, 0, sizeof rsp_cnt); rsp_kind_next = 0;
#if X5V6_SD_STAGE_CHECK
    sd_stage_failed = 0;
#endif
#if X5V6_SD_BRAM
    memset(&bram,0,sizeof bram); bram_prompt_len=prompt_len;
    bram_issued_total=bram_copied_total=bram_integrity_ok=bram_integrity_fail=0;
    memset(bram_reads_at_token,0,sizeof bram_reads_at_token);
#endif
    eng_timed = false; eng_apply = false; eng_tok_j = 0; memset(eng_rec, 0, sizeof eng_rec);
    x5t_on = 0; x5t_in_isr = 0; x5t_reset(); e_stage_hook = NULL;
/* X5V6_WCHECK_BLOCK_BEGIN */
    wc_case_reset();
/* X5V6_WCHECK_BLOCK_END */
    if (sd && !sd_init_done) {
        if (!sd_bringup()) goto fail;
        sd_init_done = true;
    }
    if (!load_asset("x5_resident.bin", &resident, &resident_n)) { X5_STEP_FAIL("load_resident", "case=%s,rep=%u", name, rep); goto fail; }
    if (!read_resident_x5(&model, resident, resident_n)) goto fail;
    size_t max_layer = 0;
    for (unsigned g = 0; g < X5_GROUPS; ++g) {
        char core_name[32]; snprintf(core_name, sizeof core_name, "x5v6_core_%u.bin", g);
        if (!load_core_directory(core_name, &stream.images[g])) goto fail;
/* X5V6_WCHECK_BLOCK_BEGIN */
        if (!wc_load_dir(g)) goto fail;
/* X5V6_WCHECK_BLOCK_END */
        for (unsigned l = 0; l < LAYERS_PER_GROUP; ++l)
            if (stream.images[g].layer_bytes[l]
#if X5V6_MOE_E
                + stream.images[g].expert_bytes[l]
#endif
                > max_layer) max_layer = stream.images[g].layer_bytes[l]
#if X5V6_MOE_E
                + stream.images[g].expert_bytes[l]
#endif
                ;
    }
    stream.slot_bytes = align64(max_layer); stream.cpu_off = layer_cpu_off();
#if X5V6_MOE_E && X5V6_EXPERT_SLOTS < RING_SLOTS
    {
        size_t max_sh = 0, max_ex = 0;
        for (unsigned g = 0; g < X5_GROUPS; ++g)
            for (unsigned l = 0; l < LAYERS_PER_GROUP; ++l) {
                if (stream.images[g].layer_bytes[l] > max_sh) max_sh = stream.images[g].layer_bytes[l];
                if (stream.images[g].expert_bytes[l] > max_ex) max_ex = stream.images[g].expert_bytes[l];
            }
        stream.shared_stride = align64(max_sh); stream.expert_stride = align64(max_ex);
    }
#endif
    if (stream.cpu_off % 64 || stream.cpu_off >= max_layer) {
        X5_STEP_FAIL("cpu_off", "cpu_off=%u,max_layer=%u", (unsigned)stream.cpu_off, (unsigned)max_layer);
        goto fail;
    }
    core_buffer = memalign(64, RING_TOTAL_BYTES);
    if (!core_buffer) { X5_STEP_FAIL("core_buffer_alloc", "case=%s,rep=%u,bytes=%u", name, rep, (unsigned)(RING_TOTAL_BYTES)); goto fail; }
    /* cpu_read_ranges: once, outside timing, so no dirty line can exist in slot memory; DMA then needs no pre-op. */
    kernel_cache_wbi(core_buffer, RING_TOTAL_BYTES);
    stream.buffer = core_buffer;
    if (sd) { memset(sd_buf, 0, sizeof sd_buf); kernel_cache_wbi(sd_buf, sizeof sd_buf); }
    sample_heap();
    if (model.n_groups != (unsigned)X5_GROUPS || model.loops_per_group[0] != (unsigned)LOOPS_PER_GROUP) {
        X5_STEP_FAIL("model_shape", "case=%s,rep=%u,n_groups=%u,loops0=%u", name, rep, (unsigned)model.n_groups,
                     (unsigned)model.loops_per_group[0]);
        goto fail;
    }
    if (irq) {
        register_PI_handler(p5_pi_isr);
        PI_REG_STATUS = 2u;   /* clear a stale PI interrupt before enabling it */
        disable_interrupts(); p5_active = true; set_PI_interrupt(1); enable_interrupts();
    }
    e_state_reset(&state); state.clock = clock_read;
#if X5V6_CDB3
    if (!x5v6_cdb3_default_routes(state.moe_next, state.moe_gate_next)) {
        X5_STEP_FAIL("cdb3_default_routes", "case=%s", name);
        goto fail;
    }
    memcpy(state.moe_current, state.moe_next, E_LAYERS);
    memcpy(state.moe_gate, state.moe_gate_next, E_LAYERS * sizeof(float));
    memcpy(stream.routes[0], state.moe_next, LOADS_PER_STEP);
    stream.route_ready[0] = 1;
#endif
    kernel_cache_wb(state.kc, sizeof(state.kc)); kernel_cache_wb(state.vc, sizeof(state.vc));
#if X5V6_CDB3
    x5_screen.phase = "DECODE";
    x5_screen.tokens = CDB3_DECODE_TOKENS;
    t64_status_update(&x5_screen);
    if (!cdb3_generate(prompt_ids, prompt_len, prompt_index)) goto fail;
    p5_stop();
    free_case_memory(&resident);
    return CASE_OK;
#endif
    x5_screen.phase="PREFILL"; x5_screen.token=0; x5_screen.tokens=prompt_len; t64_status_update(&x5_screen);
    unsigned traffic_steps = 0;
    unsigned prefill_limit = cfg->steady ? (prompt_len - 4) : (prompt_len - 1);
    for (unsigned i = 0; i < prefill_limit; ++i) {
        stream.model_pass_index = traffic_steps; stream.tok_pass = 0;
        if (sd && !sd_token_start(&stream, i)) { X5_STEP_FAIL("prefill_sd_start", "case=%s,rep=%u,i=%u", name, rep, i); goto fail; }
        int prefill_rc = e_step(&model, &state, &rsp_backend, ((unsigned)prompt_ids[2*i] << 8) | prompt_ids[2*i+1], false);
#if X5V6_SD_STAGE_CHECK
        if (sd_stage_failed) {
            X5_STEP_FAIL("stage_sd_failed_prefill", "case=%s,i=%u", name, i);
            goto fail;
        }
#endif
        if (prefill_rc < 0) {
            X5_STEP_FAIL("prefill_e_step", "case=%s,rep=%u,i=%u,rc=%d,pass=%u,active_group=%u,prepare_visits=%u",
                         name, rep, i, prefill_rc, traffic_steps, stream.active_group, stream.prepare_visits);
            goto fail;
        }
        if (sd && (sd_pending || !sd_done)) { X5_STEP_FAIL("prefill_sd_unfinished", "case=%s,rep=%u,i=%u,pending=%u", name, rep, i, (unsigned)sd_pending); goto fail; }
        traffic_steps++;
        if ((i + 1) % 16 == 0) {
            if (irq && !chain_quiesce()) { X5_STEP_FAIL("p5_quiesce", "case=%s,rep=%u,i=%u", name, rep, i); goto fail; }
            x5_progress(name, rep, i + 1);
            x5_screen.token=i+1; t64_status_update(&x5_screen);
            if (irq) chain_resume();
        }
        sample_heap(); sc64aux_poll();
        if (sc64aux_halted()) { X5_STEP_FAIL("prefill_aux_halted", "case=%s,rep=%u,i=%u", name, rep, i); goto fail; }
    }

    uint32_t tok_t0[4], tok_t1[4], tok_cstart[4], tok_cend[4];
    int tok_id[4];
    uint32_t tok_crc[4], tok_pos[4];
    uint64_t tok_stages[4][S_NSTAGE];
    uint32_t tok_sd_jobs[4], tok_sd_job_ticks[4], tok_sd_pi_wait_ticks[4];
    uint32_t tok_sd_forced[4], tok_sd_deadline_hits[4], tok_sd_job_reason[4];
    uint32_t tok_sd_job_start[4];
    if (cfg->steady) {
        for (unsigned k = 0; k < 3; ++k) {
            steady_logits[k] = memalign(64, sizeof(state.logits));
            if (!steady_logits[k]) { X5_STEP_FAIL("steady_logits_alloc", "k=%u", k); goto fail; }
        }
    }
    unsigned num_timed = cfg->steady ? 4 : 1;
    unsigned first_timed_pos = cfg->steady ? (prompt_len - 4) : (prompt_len - 1);

    uint64_t x5_pi_decode_start=stream.pi_bytes;
    x5_screen.phase="DECODE"; x5_screen.token=0; x5_screen.tokens=num_timed; t64_status_update(&x5_screen);
    memset(state.ticks, 0, sizeof(state.ticks));
    sd_stats_reset(); memset(rsp_cnt, 0, sizeof rsp_cnt); x5t_reset();
    stream.engram_ticks = 0;

#if X5V6_VI_OFF
    /* Keep prefill and the existing display live; isolate only the 4-token
       matched steady decode period. Do not allocate a second framebuffer. */
    vi_restore = *x5v6_vi_ctrl;
    vi_blanked = true;
    *x5v6_vi_ctrl = 0u;
#endif
#if X5V6_PI_FAST
    /* Before tracing starts: the idle wait can outlast a prefetch DMA, and the ISR that completes it runs untraced, like the
     * earlier prefetches (fv2_r1 traced it at t=-910 ticks and failed the window check). */
    if (!x5_pi_fast_set(true)) { X5_STEP_FAIL("pi_fast_set", "case=%s,rep=%u,pwd=%u", name, rep, PI_REG_DOM1_PWD); goto fail; }
    uint32_t pf_on_spin = x5_pf_spin_ticks;
#endif
    e_stage_hook = stage_hook;
    x5t_on = 1;
    eng_timed = sd; eng_apply = sd && X5V6_ENGRAM_REAL;     /* real path: only the timed tokens update state.x */

    for (unsigned j = 0; j < num_timed; ++j) {
        unsigned dec_idx = first_timed_pos + j;
        unsigned token = ((unsigned)prompt_ids[2*dec_idx] << 8) | prompt_ids[2*dec_idx+1];
        memset(state.ticks, 0, sizeof(state.ticks));
        sd_stats_reset();
        stream.model_pass_index = traffic_steps; stream.tok_pass = 0;
        stream.trace_decode_boundaries = true; stream.nbnd = 0;
        eng_tok_j = j;

        w7_window_begin();
        tok_t0[j] = TICKS_READ();
        x5t(EV_TOKEN_BEG, (uint16_t)j);
        bool sd_ok = !sd || sd_token_start(&stream, dec_idx);
        tok_cstart[j] = TICKS_READ();
        tok_id[j] = sd_ok ? e_step(&model, &state, &rsp_backend, token, true) : -1;
#if X5V6_SD_STAGE_CHECK
        if (sd_stage_failed) {
            X5_STEP_FAIL("stage_sd_failed_decode", "case=%s,j=%u,pos=%u", name, j, dec_idx);
            goto fail;
        }
#endif
        tok_cend[j] = TICKS_READ();
        tok_t1[j] = TICKS_READ();
        x5t(EV_TOKEN_END, (uint16_t)j);
        w7_window_close_p5();

        if (j < 3 && cfg->steady && steady_logits[j]) {
            memcpy(steady_logits[j], state.logits, sizeof(state.logits));
        }
        tok_pos[j] = state.pos;
        memcpy(tok_stages[j], state.ticks, sizeof(state.ticks));
        tok_sd_jobs[j] = sd_jobs;
        tok_sd_job_ticks[j] = sd_job_ticks;
        tok_sd_pi_wait_ticks[j] = sd_pi_wait_ticks;
        tok_sd_forced[j] = sd_forced;
        tok_sd_deadline_hits[j] = sd_deadline_hits;
        tok_sd_job_reason[j] = sd_last_job_reason;
        tok_sd_job_start[j] = sd_job_start_tick ? sd_job_start_tick - 1u : 0u;
        traffic_steps++;
    }

#if X5V6_VI_OFF
    *x5v6_vi_ctrl = vi_restore;
    vi_blanked = false;
    w7_log("T64BENCH,X5_VI,case=%s,rep=%u,mode=off_during_timed,restore=%08x\n",name,rep,(unsigned)*x5v6_vi_ctrl);
#endif
    x5t_on = 0; e_stage_hook = NULL;
    stream.trace_decode_boundaries = false;
    eng_timed = false; eng_apply = false;
#if X5V6_PI_FAST
    x5_pf_held = x5_dom1_is(T64_PI_PWD, T64_PI_WINDOW>>24);   /* still fast after the last timed token: no other writer reverted it */
    if (!x5_pi_fast_set(false)) { X5_STEP_FAIL("pi_fast_clear", "case=%s,rep=%u,pwd=%u", name, rep, PI_REG_DOM1_PWD); goto fail; }
    if (!x5_pf_held) { X5_STEP_FAIL("pi_fast_held", "case=%s,rep=%u", name, rep); goto fail; }
#endif

    if (irq && !chain_quiesce()) { X5_STEP_FAIL("p5_quiesce", "case=%s,rep=%u,decode", name, rep); goto fail; }
#if X5V6_SD_BRAM
    if (cfg->policy==POL_SD_BRAM) {
        if (bram.active || sd_failed) { X5_STEP_FAIL("bram_unfinished","tok=%u,index=%u",bram.token,bram.index); goto fail; }
        for (unsigned j=0;j<num_timed;j++) for (unsigned r=0;r<X5B_READS;r++)
            if (!bram_verify_sector(bram_snapshot[j][r],bram_snap_lba[j][r])) {
                X5_STEP_FAIL("bram_timed_integrity","j=%u,r=%u",j,r); goto fail;
            }
    }
#endif
    if (!irq && stream.pending) { dma_wait(); stream.pending = false; stream.in_flight--; }

    for (unsigned j = 0; j < num_timed; ++j) {
        const float *lptr = (j < 3 && cfg->steady) ? steady_logits[j] : state.logits;
        tok_crc[j] = e_crc32_be_floats(lptr, E_VOCAB);
    }

#if X5V6_A2 && X5V6_MOE_ROUTER_GEMV
    /* Guest USB evidence after all four timed windows, before the failure gate.
     * Even a decode_mismatch preserves its per-layer route and margin receipts. */
    for (unsigned j = 0; j < num_timed; ++j) {
        unsigned pos = first_timed_pos + j;
        char route_line[480];
        int n=snprintf(route_line,sizeof(route_line),
                       "T64BENCH,X5_A2_ROUTE,case=%s,rep=%u,j=%u,pos=%u,routes=",
                       name,rep,j,pos);
        for (unsigned layer=0; layer<LOADS_PER_STEP; ++layer)
            n+=snprintf(route_line+n,sizeof(route_line)-(size_t)n,
                        layer?",%u":"%u",(unsigned)stream.routes[pos][layer]);
        n+=snprintf(route_line+n,sizeof(route_line)-(size_t)n,",margin_units=");
        for (unsigned layer=0; layer<LOADS_PER_STEP; ++layer)
            n+=snprintf(route_line+n,sizeof(route_line)-(size_t)n,
                        layer?",%ld":"%ld",(long)stream.route_margin_units[pos][layer]);
        if (n>0 && (size_t)n+2<=sizeof(route_line))
            debugf("%s\n",route_line);
    }
#if X5V6_A2_ROUTER_DEFER
    debugf("T64BENCH,X5_A2_ROUTER_DEFER,case=%s,rep=%u,chunk=%u,chunks_per_token=%u,tokens=%lu,wait_chunks=%lu,"
           "forced_chunks=%lu,forced_ticks=%lu,ticks_per_sec=%u\n", name, rep, X5V6_ROUTER_CHUNK,
           X5V6_ROUTER_CHUNKS_PER_TOKEN, (unsigned long)router_stats.tokens, (unsigned long)router_stats.wait_chunks,
           (unsigned long)router_stats.forced_chunks, (unsigned long)router_stats.forced_ticks, (unsigned)TICKS_PER_SECOND);
#endif
#endif
    for (unsigned j = 0; j < num_timed; ++j) {
        unsigned exp_id = 0; uint32_t exp_crc = 0;
        if (X5V6_ENGRAM_REAL && sd) {   /* card-dependent: ids and logits CRCs go to the log (E2E_TOK); the host replay judges them */
            if (tok_id[j] < 0) { X5_STEP_FAIL("decode_failed", "case=%s,rep=%u,j=%u", name, rep, j); goto fail; }
            continue;
        }
        if (!x5v6_expected(name, rep, j, &exp_id, &exp_crc)) {
            X5_STEP_FAIL("expected_lookup", "case=%s,rep=%u,j=%u", name, rep, j); goto fail;
        }
        if (tok_id[j] < 0 || (unsigned)tok_id[j] != exp_id || tok_crc[j] != exp_crc) {
            X5_STEP_FAIL("decode_mismatch", "case=%s,rep=%u,j=%u,id=%d,expected_id=%u,crc=%08x,expected_crc=%08x,pass=%u",
                         name, rep, j, tok_id[j], exp_id, (unsigned)tok_crc[j], (unsigned)exp_crc, traffic_steps);
            goto fail;
        }
    }

    x5_screen.phase="VERIFY"; x5_screen.token=num_timed; x5_screen.measured_tokens=num_timed;
    x5_screen.total_ticks=0;
    for (unsigned j=0; j<num_timed; ++j) x5_screen.total_ticks += (uint32_t)(tok_t1[j]-tok_t0[j]);
    x5_screen.last_ticks=(uint32_t)(tok_t1[num_timed-1]-tok_t0[num_timed-1]);
    x5_screen.pi_bytes=stream.pi_bytes-x5_pi_decode_start;
    x5_screen.verification=(X5V6_ENGRAM_REAL && sd) ? "host pending" : "IDs CRC match";
    t64_status_update(&x5_screen);
    log_boundaries(name, rep, traffic_steps - 1);

    for (unsigned j = 0; j < num_timed; ++j) {
        uint32_t dt = tok_t1[j] - tok_t0[j];
        uint32_t compute_ticks = tok_cend[j] - tok_cstart[j];
        w7_log("T64BENCH,E2E_TOK,case=%s,rep=%u,i=%u,id=%d,crc=%08x,start=%u,end=%u,ticks=%u,compute_ticks=%u,ctx=%u\n",
               name, rep, j, tok_id[j], tok_crc[j], tok_t0[j], tok_t1[j], dt, compute_ticks, tok_pos[j]);
        log_stages(name, rep, 1, tok_stages[j], compute_ticks);
        if (sd)
            w7_log("T64BENCH,X5_ENGRAM_TOK,case=%s,rep=%u,j=%u,decode_ticks=%u,quant_ticks=%u,gemv_ticks=%u,epilogue_ticks=%u,engram_ticks=%u,scales_rewritten=%u,evidence_ticks=%u,engram=%s\n",
                   name, rep, j, (unsigned)eng_rec[j].decode, (unsigned)eng_rec[j].quant, (unsigned)eng_rec[j].gemv,
                   (unsigned)eng_rec[j].epilogue, (unsigned)eng_rec[j].total, (unsigned)eng_rec[j].rewritten,
                   (unsigned)eng_rec[j].evidence, X5V6_ENGRAM_REAL ? "real" : "standin");
    }

    if (cfg->steady) {
        double ms0 = (double)(tok_t1[0] - tok_t0[0]) * 1000.0 / (double)TICKS_PER_SECOND;
        double ms1 = (double)(tok_t1[1] - tok_t0[1]) * 1000.0 / (double)TICKS_PER_SECOND;
        double ms2 = (double)(tok_t1[2] - tok_t0[2]) * 1000.0 / (double)TICKS_PER_SECOND;
        double ms3 = (double)(tok_t1[3] - tok_t0[3]) * 1000.0 / (double)TICKS_PER_SECOND;
        double steady_ms = (ms1 + ms2) / 2.0;

        double period0_ms = (double)(tok_t0[1] - tok_t0[0]) * 1000.0 / (double)TICKS_PER_SECOND;
        double period1_ms = (double)(tok_t0[2] - tok_t0[1]) * 1000.0 / (double)TICKS_PER_SECOND;
        double period2_ms = (double)(tok_t0[3] - tok_t0[2]) * 1000.0 / (double)TICKS_PER_SECOND;

        double gap0_ms = period0_ms - ms0;
        double gap1_ms = period1_ms - ms1;
        double gap2_ms = period2_ms - ms2;
        double gap_max_ms = gap0_ms > gap1_ms ? gap0_ms : gap1_ms;
        if (gap2_ms > gap_max_ms) gap_max_ms = gap2_ms;

        w7_log("T64BENCH,STEADY,case=%s,rep=%u,tok0_ms=%.3f,tok1_ms=%.3f,tok2_ms=%.3f,tok3_ms=%.3f,steady_ms=%.3f,period0_ms=%.3f,period1_ms=%.3f,period2_ms=%.3f,gap_max_ms=%.3f\n",
               name, rep, ms0, ms1, ms2, ms3, steady_ms, period0_ms, period1_ms, period2_ms, gap_max_ms);
    }

    uint32_t trace_t0 = tok_t0[0];
    uint32_t trace_t1 = tok_t1[num_timed - 1];
    uint32_t cm = trace_crc(&x5t_main), ci = trace_crc(&x5t_isr);
    w7_log("T64BENCH,X5_TRACE,case=%s,rep=%u,main_events=%u,isr_events=%u,dropped=%u,crc_main=%08x,crc_isr=%08x,t0=%u,t1=%u,event_bytes=8,ticks_per_sec=%u\n",
           name, rep, x5t_main.n, x5t_isr.n, x5t_main.dropped + x5t_isr.dropped, cm, ci, trace_t0, trace_t1, (unsigned)TICKS_PER_SECOND);
#if X5V6_PI_FAST
    w7_log("T64BENCH,X5_PI_FAST_SET,case=%s,rep=%u,on_readback=1,on_spin_ticks=%u,held_at_end=%u,off_readback=1,off_spin_ticks=%u\n",
           name, rep, pf_on_spin, x5_pf_held, x5_pf_spin_ticks);
#endif
    x5_progress(name, rep, traffic_steps);
    trace_dump(name, &x5t_main, 'm'); trace_dump(name, &x5t_isr, 'i');

    if (sd) {
        for (unsigned j = 0; j < num_timed; ++j) {
            w7_log("T64BENCH,X5_SD_TOK,case=%s,rep=%u,j=%u,job_ticks=%u,sd_pi_wait_ticks=%u,deadline_hits=%u,forced_jobs=%u,job_reason=%u,job_start_after_token_start_ticks=%u\n",
                   name, rep, j, tok_sd_job_ticks[j], tok_sd_pi_wait_ticks[j], tok_sd_deadline_hits[j], tok_sd_forced[j],
                   tok_sd_job_reason[j], tok_sd_job_start[j]);
        }
        static float cpu_x[X5E_VEC] __attribute__((aligned(16)));
        static e_quant cpu_q __attribute__((aligned(16)));
        uint32_t sec_crc[X5E_LOOKUPS];
        for (unsigned j = 0; j < X5E_LOOKUPS; ++j) sec_crc[j] = x5e_crc32(0, sd_buf[j], 512);
#if X5V6_ENGRAM_REAL
        static int32_t cpu_dots[2 * X5E_D];
        const unsigned dots_n = 2 * X5E_D;
        const int32_t *dev_dots = eng_q6[EV_TOKENS - 1];     /* the last timed token's rows are still in sd_buf */
        unsigned unused_rw = 0;
        for (unsigned j = 0; j < X5E_LOOKUPS; ++j) x5r_decode_row(sd_buf[j] + sd_ent[j] * X5R_ENTRY_STRIDE, cpu_x + j * X5E_ROW_ELEMS, &unused_rw);
        t64_mat pm = {X5R_KV_ROWS, 512, engram_proj, engram_proj + X5R_KV_CODES};
#else
        static int32_t cpu_dots[X5E_VEC];
        const unsigned dots_n = X5E_VEC;
        const int32_t *dev_dots = eng_dots;
        for (unsigned j = 0; j < X5E_LOOKUPS; ++j) x5e_decode_row(sd_buf[j], sd_ent[j], cpu_x + j * X5E_ROW_ELEMS);
        t64_mat pm = {512, 512, engram_proj, engram_proj + ENGRAM_PROJ_CODES};
#endif
        uint32_t scratch_crc = x5e_crc32_i32be(dev_dots, dots_n);
        t64_quant ctq = {cpu_q.act, cpu_q.sums, 0.0f, X5E_VEC};
        bool cpu_ok = t64_quantize_act(cpu_x, X5E_VEC, &ctq) && t64_gemv_i4_q6(&pm, &ctq, cpu_dots);
        bool match = cpu_ok && !memcmp(cpu_dots, dev_dots, dots_n * sizeof(int32_t));
        uint32_t cpu_crc = cpu_ok ? x5e_crc32_i32be(cpu_dots, dots_n) : 0u;
        bool reread = true;
        for (unsigned j = 0; j < X5E_LOOKUPS && reread; ++j) {
            unsigned verify_slot = X5V6_SD_VERIFY_REUSE ? 0u : j;
            if (cart_card_rd_dram(sd_buf2[verify_slot], sd_lba[j], 1u) != 0) reread = false;
            else { data_cache_hit_invalidate(sd_buf2[verify_slot], 512); reread = !memcmp(sd_buf[j], sd_buf2[verify_slot], 512); }
        }
        char lbas[128], ents[32], rds[160], crcs[128]; int a = 0, b = 0, c = 0, d = 0;
        for (unsigned j = 0; j < X5E_LOOKUPS; ++j) {
            a += snprintf(lbas + a, sizeof lbas - a, j ? ":%u" : "%u", (unsigned)sd_lba[j]);
            b += snprintf(ents + b, sizeof ents - b, j ? ":%u" : "%u", (unsigned)sd_ent[j]);
            c += snprintf(rds + c, sizeof rds - c, j ? ":%u" : "%u", (unsigned)sd_rd_ticks[j]);
            d += snprintf(crcs + d, sizeof crcs - d, j ? ":%08x" : "%08x", (unsigned)sec_crc[j]);
        }
#if X5V6_ENGRAM_REAL
        for (unsigned j = 0; j < num_timed; ++j) {      /* post-hoc evidence; the host replay consumes these lines */
            unsigned pos = first_timed_pos + j;
            char lb[128], en[32], hx[X5E_LOOKUPS * X5R_ROW_BYTES * 2 + 1]; int la = 0, ea = 0;
            for (unsigned r = 0; r < X5E_LOOKUPS; ++r) {
                uint32_t e = eng_ent[j][r], l = eng_lba[j][r];   /* as read in the window; the verifier recomputes the hash */
                la += snprintf(lb + la, sizeof lb - la, r ? ":%u" : "%u", (unsigned)l);
                ea += snprintf(en + ea, sizeof en - ea, r ? ":%u" : "%u", (unsigned)e);
                hex_line(hx + r * X5R_ROW_BYTES * 2, eng_rows[j][r], X5R_ROW_BYTES);
            }
            uint32_t qk = 0, qv = 0;
            for (unsigned i = 0; i < X5E_D; ++i) {
                uint32_t uk = (uint32_t)eng_q6[j][i], uv = (uint32_t)eng_q6[j][X5E_D + i];
                uint8_t bk[4] = {(uint8_t)(uk >> 24), (uint8_t)(uk >> 16), (uint8_t)(uk >> 8), (uint8_t)uk};
                uint8_t bv[4] = {(uint8_t)(uv >> 24), (uint8_t)(uv >> 16), (uint8_t)(uv >> 8), (uint8_t)uv};
                qk = x5e_crc32(qk, bk, 4); qv = x5e_crc32(qv, bv, 4);
            }
            w7_log("T64BENCH,X5_ENGRAM_ROWS,case=%s,rep=%u,j=%u,pos=%u,token=%u,lba=%s,entry=%s,rows=%s,x_before_crc=%08x,k_q6_crc=%08x,v_q6_crc=%08x,x_after_crc=%08x\n",
                   name, rep, j, pos, (unsigned)(((unsigned)prompt_ids[2 * pos] << 8) | prompt_ids[2 * pos + 1]), lb, en, hx,
                   (unsigned)e_crc32_be_floats(eng_xb[j], X5E_D), (unsigned)qk, (unsigned)qv,
                   (unsigned)e_crc32_be_floats(eng_xa[j], X5E_D));
        }
#endif
        unsigned last_timed_pos = prompt_len - 1;
        w7_log("T64BENCH,X5_SD,case=%s,rep=%u,policy=%s,token_index=%u,reads=8,sector_bytes=512,lba=%s,entry=%s,read_ticks=%s,job_ticks=%u,jobs=%u,sd_pi_wait_ticks=%u,deadline_hits=%u,forced_jobs=%u,job_start_after_token_start_ticks=%u,engram_ticks=%llu,sector_crc=%s,scratch_crc=%08x,cpu_ref_crc=%08x,cpu_ref_match=%u,reread_match=%u,window_prints=%u,ticks_per_sec=%u\n",
               name, rep, cfg->policy_name, last_timed_pos, lbas, ents, rds, (unsigned)sd_job_ticks, (unsigned)sd_jobs, (unsigned)sd_pi_wait_ticks,
               (unsigned)sd_deadline_hits, (unsigned)sd_forced, (unsigned)(sd_job_start_tick ? sd_job_start_tick - 1u : 0u),
               (unsigned long long)stream.engram_ticks, crcs, scratch_crc, cpu_crc, (unsigned)match, (unsigned)reread,
               w7_window_prints, (unsigned)TICKS_PER_SECOND);
        sector_dump(name);
    }
#if X5V6_SD_BRAM
    if (cfg->policy==POL_SD_BRAM) {
        for (unsigned j=0;j<num_timed;j++)
            w7_log("T64BENCH,X5_SD_BRAM,case=%s,rep=%u,j=%u,issued=%u,deadline_busy=%u,copy_ticks=%u,exposed_wait_ticks=%u,integrity=1\n",
                name,rep,j,bram_reads_at_token[j],bram_busy_at_token[j],bram_copy_at_token[j],bram_wait_at_token[j]);
        w7_log("T64BENCH,X5_SD_BRAM_TOTAL,case=%s,rep=%u,issued=%u,copied=%u,reread_ok=%u,reread_fail=%u\n",
               name,rep,bram_issued_total,bram_copied_total,bram_integrity_ok,bram_integrity_fail);
    }
#endif
    sample_heap(); sc64aux_poll();
    if (sc64aux_halted()) { X5_STEP_FAIL("decode_aux_halted", "case=%s,rep=%u", name, rep); goto fail; }
    unsigned max_inflight = irq ? chain.max_in_flight : stream.max_in_flight;
    unsigned in_flight = irq ? chain.in_flight : stream.in_flight;
    unsigned long long transfers = (unsigned long long)stream.transfers;
    if (stream.transfers != stream.total_loads * (X5V6_MOE_E ? 2u : 1u) || max_inflight != 1 || in_flight != 0) {
        X5_STEP_FAIL("transfer_accounting", "case=%s,rep=%u,transfers=%llu,total_loads=%u,max_in_flight=%u,in_flight=%u", name, rep,
                     transfers, (unsigned)stream.total_loads, max_inflight, in_flight);
        goto fail;
    }
    if (rdram_peak > X5V6_RDRAM_LIMIT) {
        X5_STEP_FAIL("rdram_limit", "case=%s,rep=%u,peak=%u,limit=%u", name, rep, rdram_peak, (unsigned)X5V6_RDRAM_LIMIT);
        goto fail;
    }
    unsigned long long polls = irq ? chain.poll_issued : stream.polls_issued;
    w7_log("T64BENCH,X5_CASE_IO,case=%s,rep=%u,traffic_steps=%u,transfers=%llu,pi_bytes=%llu,pi_window_ticks=%llu,pi_wait_ticks=%llu,kernel_cache_ticks=%llu,pre_dma_cache_ticks=%llu,post_fence_cache_ticks=%llu,map_ticks=%llu,polls_issued=%llu,isr_issued=%u,poll_issued=%llu,isr_completed=%u,poll_completed=%u,isr_stale=%u,max_dma_in_flight=%u,rdram_highwater_bytes=%u,window_prints=%u,ticks_per_sec=%u\n",
        name, rep, traffic_steps, (unsigned long long)stream.transfers, (unsigned long long)stream.pi_bytes,
        (unsigned long long)stream.pi_window_ticks, (unsigned long long)stream.pi_wait_ticks,
        (unsigned long long)stream.kernel_cache_ticks,
        (unsigned long long)stream.pre_ticks, (unsigned long long)stream.post_ticks, (unsigned long long)stream.map_ticks,
        polls, irq ? chain.isr_issued : 0u, polls, irq ? chain.isr_completed : 0u, irq ? chain.poll_completed : 0u,
        irq ? chain.isr_stale : 0u, max_inflight, rdram_peak, w7_window_prints, (unsigned)TICKS_PER_SECOND);
/* X5V6_WCHECK_BLOCK_BEGIN */
    wc_log_case(name, rep);
/* X5V6_WCHECK_BLOCK_END */
    if (!guards_ok()) { X5_STEP_FAIL("case_guards", "case=%s,rep=%u", name, rep); goto fail; }
    if (irq) p5_stop();
    for (unsigned k = 0; k < 3; ++k) {
        if (steady_logits[k]) { free(steady_logits[k]); steady_logits[k] = NULL; }
    }
    free_case_memory(&resident);
    return CASE_OK;
fail:
#if X5V6_VI_OFF
    if (vi_blanked) *x5v6_vi_ctrl = vi_restore;
#endif
    w7_in_window = 0; x5t_on = 0; e_stage_hook = NULL;
#if X5V6_PI_FAST
    x5_pi_fast_set(false);
#endif
    if (irq) p5_stop();
    for (unsigned k = 0; k < 3; ++k) {
        if (steady_logits[k]) { free(steady_logits[k]); steady_logits[k] = NULL; }
    }
    if (stream.pending) { dma_wait(); stream.pending = false; }
    free_case_memory(&resident);
/* X5V6_WCHECK_BLOCK_BEGIN */
    wc_log_case(name, rep);
/* X5V6_WCHECK_BLOCK_END */
    w7_log("ERROR,X5_CASE,case=%s,rep=%u\n", name, rep);
    return CASE_FAIL;
}

int main(void) {
    t64_crash_recovery_install();
    t64_status_init("X5v6", T64_SOURCE_SHA);
    x5_screen.phase="LOAD"; t64_status_update(&x5_screen);
    debug_init_usblog(); sc64aux_init(NULL); t64_hwtelemetry_init();
#if X5V6_EMU
    debug_init_isviewer();   /* ares prints IS-Viewer output; no SC64 USB */
#endif
    w7_log("META,schema=heldout_x5_v6\n");
    w7_log("T64BENCH,W7_BUILD,id=%s\n", T64_ROM_BUILD_ID);
    w7_log("T64BENCH,SOL5_CONTRACT,norm=fused_rmsnorm_quant,quant=standalone_only,profile=complete_fused_call,context=128,embed=token_plus_step,act=swiglu_plus_both_residuals\n");
    w7_log("T64BENCH,X5_SOL5_PROFILE,library=video_cached_wait_build1,gemv_overlay=scaled_gemv_cached_wait,batch_linears=0,swiglu_execution=prepared_cpu,profile_core=1\n");
    w7_log("T64BENCH,X5_CONTRACT,context=128,prompt_tokens=128,generated_tokens=1,kv_cache_layers=%u,groups=%u,layers_per_group=%u,loops_per_group=%u,ffn=%u\n",
           (unsigned)(X5_GROUPS * LAYERS_PER_GROUP), (unsigned)X5_GROUPS, (unsigned)LAYERS_PER_GROUP, (unsigned)LOOPS_PER_GROUP, (unsigned)E_F);
    w7_log("T64BENCH,X5V6_CONTRACT,ffn=%u,cases=%u,sd_reads_per_token=8,sd_sector_bytes=512,engram_vector=512,%strace_event_bytes=8,trace_main_cap=%u,trace_isr_cap=%u,rdram_limit=%u\n",
           (unsigned)E_F, (unsigned)N_CASES, X5V6_ENGRAM_REAL ? "engram_gemv=1024x512_int4_fused_kv,engram=real," : "engram_gemv=512x512_int4,",
           (unsigned)TRACE_MAIN_CAP, (unsigned)TRACE_ISR_CAP, (unsigned)X5V6_RDRAM_LIMIT);
    if (get_memory_size() != 8388608 || dfs_init(DFS_DEFAULT_LOCATION) != DFS_ESUCCESS) goto failed;
    PI_REG_DOM1_LAT = 5; PI_REG_DOM1_PWD = 5; PI_REG_DOM1_PGS = 15; PI_REG_DOM1_RLS = 1;
    if (PI_REG_DOM1_LAT != 5 || PI_REG_DOM1_PWD != 5 || PI_REG_DOM1_PGS != 15 || PI_REG_DOM1_RLS != 1) goto failed;
    w7_log("T64BENCH,X5_PI,lat=%u,pwd=%u,pgs=%u,rls=%u\n", PI_REG_DOM1_LAT, PI_REG_DOM1_PWD, PI_REG_DOM1_PGS, PI_REG_DOM1_RLS);
#if X5V6_PI_FAST
    w7_log("T64BENCH,X5_PI_FAST,lat=5,pwd=%u,pgs=15,rls=0,gateware_required=" T64_PI_REQUIRED ",scope=timed_decode_tokens\n", (unsigned)T64_PI_PWD);
#endif
#if X5V6_EMU
    w7_log("T64BENCH,X5V6_EMU,cart_init=skipped,cases=p5_steady_rep0\n");
#else
    int cart_rc = cart_init();
    if (cart_rc != 0 || cart_type != CART_SC) {
        w7_log("ERROR,X5_CART_INIT,rc=%d,type=%d\n", cart_rc, cart_type);
        goto failed;
    }
#endif
    void *prompts = NULL; size_t prompts_n = 0;
    if (!load_asset("prompts.bin", &prompts, &prompts_n) || prompts_n < 24 || memcmp(prompts, "T64PRM01", 8) ||
        rd32be((uint8_t *)prompts + 8) == 0 || rd32be((uint8_t *)prompts + 12) != 1) goto failed;
    uint8_t *pb = prompts; unsigned prompt_len = rd32be(pb + 16);
    unsigned prompt_count = rd32be(pb + 8);
#if X5V6_CDB3
    if (prompt_count > 16 || !prompt_len || prompt_len > E_CTX - (CDB3_DECODE_TOKENS - 1) ||
        prompts_n != 20 + 2ull * prompt_count * prompt_len) goto failed;
#else
    if (prompt_count != 1 || prompt_len != 128 || prompts_n < 20 + 2 * prompt_len) goto failed;
#endif
    const uint8_t *ids = pb + 20;
    sd_ids = pb + 20;
#if X5V6_CDB3
    {
        void *cdb3_aux = NULL; size_t cdb3_n = 0;
        if (!load_asset("x5_aux.bin", &cdb3_aux, &cdb3_n) || !x5v6_cdb3_bind(cdb3_aux, cdb3_n)) {
            X5_STEP_FAIL("cdb3_aux", "bytes=%u", (unsigned)cdb3_n); goto failed;
        }
        w7_log("T64BENCH,X5V6_CDB3,aux_bytes=%u,routers=%u,default_h=%u,early_norm=%u,eps=1e-6,vocab=%u,ctx=%u,config_sha=%s\n",
               (unsigned)cdb3_n, (unsigned)(X5V6_CDB3_LAYERS * X5V6_CDB3_EXPERTS), 2048u, 2048u,
               (unsigned)E_VOCAB, (unsigned)E_CTX, X5V6_CDB3_CONFIG_SHA);
    }
#if defined(X5V6_EMU) && X5V6_EMU
    if (!cdb3_open_sectors()) { X5_STEP_FAIL("cdb3_sector_index", "invalid replay assets"); goto failed; }
    cdb3_log("T64BENCH,CDB3_SD,provider=rom_sector_replay\n");
#else
    if (!sd_bringup()) goto failed;
    sd_init_done = true;
    w7_log("T64BENCH,CDB3_SD,provider=summer_cart_sd\n");
#endif
#else
    size_t proj_n = 0;
#if X5V6_ENGRAM_REAL
    if (!load_asset("engram_kv_fused.bin", (void **)&engram_proj, &proj_n) || proj_n != X5R_KV_BYTES) {
        X5_STEP_FAIL("engram_kv", "bytes=%u,expected=%u", (unsigned)proj_n, (unsigned)X5R_KV_BYTES); goto failed;
    }
    engram_mat = (e_mat){X5R_KV_ROWS, 512, engram_proj, engram_proj + X5R_KV_CODES};
    void *norms_raw = NULL; size_t norms_n = 0;
    if (!load_asset("engram_norms.bin", &norms_raw, &norms_n) || norms_n != ENGRAM_NORMS_BYTES) {
        X5_STEP_FAIL("engram_norms", "bytes=%u,expected=%u", (unsigned)norms_n, (unsigned)ENGRAM_NORMS_BYTES); goto failed;
    }
    engram_norms = memalign(16, ENGRAM_NORMS_BYTES);
    if (!engram_norms) goto failed;
    for (unsigned i = 0; i < 2 * X5E_D; ++i) engram_norms[i] = rdf32be((const uint8_t *)norms_raw + 4 * i);
#else
    if (!load_asset("engram_proj.bin", (void **)&engram_proj, &proj_n) || proj_n != ENGRAM_PROJ_BYTES) {
        X5_STEP_FAIL("engram_proj", "bytes=%u,expected=%u", (unsigned)proj_n, (unsigned)ENGRAM_PROJ_BYTES); goto failed;
    }
    engram_mat = (e_mat){512, 512, engram_proj, engram_proj + ENGRAM_PROJ_CODES};
#endif
#endif
    trace_mem = memalign(64, (TRACE_MAIN_CAP + TRACE_ISR_CAP) * sizeof(x5_ev));
    if (!trace_mem) { X5_STEP_FAIL("trace_alloc", "bytes=%u", (unsigned)((TRACE_MAIN_CAP + TRACE_ISR_CAP) * sizeof(x5_ev))); goto failed; }
    memset(trace_mem, 0, (TRACE_MAIN_CAP + TRACE_ISR_CAP) * sizeof(x5_ev));
    x5t_main.buf = (x5_ev *)trace_mem; x5t_main.cap = TRACE_MAIN_CAP;
    x5t_isr.buf = (x5_ev *)trace_mem + TRACE_MAIN_CAP; x5t_isr.cap = TRACE_ISR_CAP;
    rspq_init(); scaled_overlay = rspq_overlay_register(&rsp_scaled_i4); kv_overlay = rspq_overlay_register(&rsp_attention_kv);
    guard_mem = memalign(64, DOT_BYTES + 2 * GUARD_BYTES);
    if (!guard_mem) goto failed;
    raw = (uint16_t *)(guard_mem + GUARD_BYTES);
    memset(guard_mem, 0xa5, DOT_BYTES + 2 * GUARD_BYTES);
    data_cache_hit_writeback_invalidate(guard_mem, DOT_BYTES + 2 * GUARD_BYTES);
    wait_ms(5000); sample_heap();
    for (unsigned rep = 0; rep < T64_X5V6_REPS; ++rep) for (unsigned c = 0; c < N_CASES; ++c) {
        const case_cfg *cfg = &CASES[c];
#if X5V6_CDB3
        if (cfg->policy != POL_P5 || rep) continue;   /* one greedy run */
#endif
#if X5V6_EMU
        if (cfg->policy != POL_P5 || rep) continue;   /* no SD card in ares */
#endif
        for (unsigned p = 0; p < prompt_count; ++p) {
            x5_screen.prompt=p+1; x5_screen.prompts=prompt_count; t64_status_update(&x5_screen);
            w7_log("T64BENCH,X5_CASE_START,case=%s,rep=%u,prompt=%u,prompts=%u,policy=%s,cache=cpu_read_ranges,trace=1,steady=%u\n",
                   cfg->name, rep, p, prompt_count, cfg->policy_name, (unsigned)cfg->steady);
            debugf("X5P,case=%s,rep=%u,prompt=%u,phase=start,ticks=%u\n", cfg->name, rep, p, (unsigned)TICKS_READ());
            case_result r = run_case(cfg, rep, ids + (size_t)p * 2 * prompt_len, prompt_len, p);
            if (r == CASE_FAIL) goto failed;
            debugf("X5P,case=%s,rep=%u,prompt=%u,phase=end,ticks=%u\n", cfg->name, rep, p, (unsigned)TICKS_READ());
            sc64aux_poll(); if (sc64aux_halted()) goto failed;
        }
    }
    sample_heap();
    x5_screen.phase="DONE"; t64_status_update(&x5_screen);
    w7_log("T64BENCH,X5_FINAL,rdram_highwater_bytes=%u,heap_peak_used_bytes=%u,heap_total_bytes=%u,samples=%u,guards=%u,stub_cases=0\n",
           rdram_global_peak, heap_peak, heap_total, heap_samples, guards_ok());
    t64_hwtelemetry_logf("STATUS,heldout_x5_v6,passed\n");
    debugf("STATUS,heldout_x5_v6,passed\n");
    w7_log("T64BENCH,X5V6_DONE,1\n");
    t64_hwtelemetry_flush(true); for (;;) { sc64aux_poll(); wait_ms(10); }
failed:
    x5_screen.phase="FAILED"; x5_screen.reason="RUNTIME"; t64_status_update(&x5_screen);
    t64_hwtelemetry_logf("ERROR,heldout_x5_v6,failure\nSTATUS,heldout_x5_v6,failed\n");
    debugf("ERROR,heldout_x5_v6,failure\nSTATUS,heldout_x5_v6,failed\n");
    t64_hwtelemetry_flush(false); for (;;) { sc64aux_poll(); wait_ms(10); }
    return 1;
}
