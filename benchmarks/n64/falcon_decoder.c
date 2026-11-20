#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef T64_NATIVE_FALCON
#define T64_NATIVE_SMOL 1
#include "host_smol/n64_math.h"
#endif
#ifdef T64_NATIVE_SMOL
#include "host_smol/shim.h"
#else
#include <libdragon.h>
#include <libcart/cart.h>
#include <malloc.h>
#include "common/t64_status.h"
#include "rsp/gemv_i4.h"
#ifndef T64_FALCON_W8_RSP
#define T64_FALCON_W8_RSP 0
#endif
#if T64_FALCON_W8_RSP
#include "rsp/gemv_w8.h"
#endif
#include "rsp/mamba_scan.h"
#include "model_trace.h"
#endif
#include "falcon_decoder.h"
#ifndef T64_FALCON_W8
#define T64_FALCON_W8 0
#endif
#if T64_FALCON_W8
#include "falcon_w8_matrix.h"
#define T64_FALCON_STATE_F32 1
#endif
#ifndef T64_MODEL_HARDWARE_TELEMETRY
#define T64_MODEL_HARDWARE_TELEMETRY 0
#endif
#ifndef T64_FALCON_STALL_DIAGNOSTICS
#define T64_FALCON_STALL_DIAGNOSTICS 0
#endif
#ifndef T64_FALCON_DEV_RELAUNCH
#define T64_FALCON_DEV_RELAUNCH 0
#endif
#ifndef T64_FALCON_PI_QUALIFY
#define T64_FALCON_PI_QUALIFY 0
#endif
#ifndef T64_FALCON_HARDWARE_VERIFY
#define T64_FALCON_HARDWARE_VERIFY 0
#endif
#if T64_MODEL_HARDWARE_TELEMETRY
#include "hardware_telemetry.h"
#endif
#if !defined(T64_NATIVE_SMOL) && T64_FALCON_DEV_RELAUNCH
#include "sc64aux.h"
#endif
#if T64_FALCON_RSP_EPILOGUE
#include "rsp/rsp_epilogue_ref.h"
#endif

#ifndef T64_FALCON_EPI_OPT
#define T64_FALCON_EPI_OPT 0
#endif

#ifndef T64_FALCON_RSP_EPI_B1
#define T64_FALCON_RSP_EPI_B1 0
#endif
#if T64_FALCON_RSP_EPI_B1
#include "rsp/epilogue_b1.h"
#endif

#ifndef T64_FALCON_ATTN_OPT
#define T64_FALCON_ATTN_OPT 0
#endif

#ifndef T64_EVAL_HOOKS
#define T64_EVAL_HOOKS 0
#endif
#if T64_EVAL_HOOKS
#include "falcon_eval.h"
sd_eval_ctx_t *s_eval_ctx = NULL;
int s_active_epilogue_mode = 0;
static void sd_eval_dispatch_epilogue(const uint32_t *meta, const uint16_t *dg_base,
    const int32_t *gs, float ascale, uint32_t S, uint32_t groups, float *out);
#endif

#ifndef T64_FALCON_FAST_EXP
#define T64_FALCON_FAST_EXP 0
#endif

#ifndef T64_FALCON_FAST_SILU
#define T64_FALCON_FAST_SILU 0
#endif

#ifndef T64_FALCON_FINE_PROFILE
#define T64_FALCON_FINE_PROFILE 0
#endif

#ifndef T64_FALCON_MAMBA_OPT
#define T64_FALCON_MAMBA_OPT 0
#endif

#ifndef T64_FALCON_RING
#define T64_FALCON_RING 1
#endif
#ifndef T64_FALCON_SD_BANK
#define T64_FALCON_SD_BANK 0
#endif
#ifndef T64_FALCON_SD_BASE_LBA
#define T64_FALCON_SD_BASE_LBA 9400000u
#endif
#ifndef T64_FALCON_SD_PACK_BYTES
#define T64_FALCON_SD_PACK_BYTES 0u
#endif
#ifndef T64_FALCON_SD_TEST_FS
#define T64_FALCON_SD_TEST_FS 0
#endif
#ifndef T64_FALCON_CADENCE
#define T64_FALCON_CADENCE 0
#endif
#ifndef T64_FALCON_W8_RUNTIME_PROMPT
#define T64_FALCON_W8_RUNTIME_PROMPT 0
#endif
#if T64_FALCON_W8_RUNTIME_PROMPT
#if !T64_FALCON_W8 || !T64_FALCON_SD_BANK || defined(T64_NATIVE_SMOL)
#error "runtime text control requires a standalone W8 SD-bank candidate"
#endif
#include "falcon_w8/runtime_prompt_pi.h"
#endif

#if T64_FALCON_SD_TEST_FS && !T64_FALCON_SD_BANK
#error T64_FALCON_SD_TEST_FS requires T64_FALCON_SD_BANK
#endif
#ifndef T64_FALCON_TOKEN_CRC
#define T64_FALCON_TOKEN_CRC 0
#endif
#ifndef T64_FALCON_LAYER_CRC
#define T64_FALCON_LAYER_CRC 0
#endif
#ifdef T64_NATIVE_FALCON
#define T64_FALCON_EXPF(x) t64_n64_expf(x)
#define T64_FALCON_LOG1PF(x) t64_n64_log1pf(x)
#else
#define T64_FALCON_EXPF(x) expf(x)
#define T64_FALCON_LOG1PF(x) log1pf(x)
#endif

#ifndef T64_FALCON_CACHED_ACT
#define T64_FALCON_CACHED_ACT 0
#endif

#if T64_FALCON_FAST_EXP || T64_FALCON_FAST_SILU
#include "falcon_luts.h"
#endif


#if T64_FALCON_W8_RSP && !defined(T64_NATIVE_SMOL)
/* Kernel-level exactness: RSP 256*dot (int32 wrap) vs the int64 C reference, incl. extremes. */
static void sd_w8_rsp_selftest(void)
{
    enum { ROWS = 128, CASES = 6 };
    uint8_t *w = malloc_uncached(ROWS * 32);
    int16_t *a = malloc_uncached(32 * sizeof(int16_t));
    int32_t *o = malloc_uncached(ROWS * sizeof(int32_t));
    if (!w || !a || !o) { debugf("T64BENCH,W8RSP_SELFTEST,alloc_failed\n"); return; }
    uint32_t seed = 12345u, bad = 0, first_bad = 0xFFFFFFFFu;
    for (uint32_t c = 0; c < CASES; ++c) {
        for (uint32_t i = 0; i < ROWS * 32u; ++i) {
            seed = seed * 1664525u + 1013904223u;
            w[i] = c == 0 ? (uint8_t)(seed >> 24) : c == 1 ? 0x80u : c == 2 ? 0x7Fu :
                   c == 3 ? ((i & 1u) ? 0x80u : 0x7Fu) : c == 4 ? 0u : (uint8_t)(seed >> 20);
        }
        for (uint32_t i = 0; i < 32u; ++i) {
            seed = seed * 1664525u + 1013904223u;
            a[i] = c == 0 ? (int16_t)(seed >> 16) : (c == 1 || c == 2) ? (int16_t)-32768 :
                   c == 3 ? (int16_t)((i & 1u) ? 32767 : -32768) : c == 4 ? 1234 : (int16_t)(seed >> 18);
        }
        data_cache_hit_writeback_invalidate(w, ROWS * 32);
        data_cache_hit_writeback_invalidate(a, 32 * sizeof(int16_t));
        memset(o, 0xA5, ROWS * sizeof(int32_t));
        data_cache_hit_writeback_invalidate(o, ROWS * sizeof(int32_t));
        gemv_w8_submit(w, a, o, ROWS);
        rspq_wait();
        data_cache_hit_invalidate(o, ROWS * sizeof(int32_t));
        for (uint32_t r = 0; r < ROWS; ++r) {
            int64_t dot = 0;
            for (uint32_t k = 0; k < 32u; ++k) dot += (int64_t)a[k] * (int8_t)w[r * 32u + k];
            int32_t want = (int32_t)(uint32_t)((uint64_t)dot * 256u);
            if (o[r] != want) {
                if (first_bad == 0xFFFFFFFFu) {
                    first_bad = c * ROWS + r;
                    debugf("T64BENCH,W8RSP_SELFTEST_BAD,case=%u,row=%u,got=%d,want=%d\n", (unsigned)c, (unsigned)r, (int)o[r], (int)want);
                }
                ++bad;
            }
        }
    }
    debugf("T64BENCH,W8RSP_SELFTEST,cases=%u,rows=%u,bad=%u\n", (unsigned)CASES, (unsigned)ROWS, (unsigned)bad);
    free_uncached(w); free_uncached(a); free_uncached(o);
}
#endif

#ifndef T64_NATIVE_SMOL
static void sd_gemv_init(void)
{
    rspq_init();
    rdpq_init();
    gemv_i4v_init();
#if T64_FALCON_W8_RSP
    gemv_w8_init();
    sd_w8_rsp_selftest();
#endif
#if T64_FALCON_INT16_MAMBA
    mamba_scan_init();
#endif
#if T64_FALCON_RSP_EPI_B1
    epilogue_b1_init();
#endif
}

#ifndef T64_NATIVE_SMOL
static void sd_gemv_submit(const uint8_t *weights, const int16_t *act,
    uint16_t *out, uint32_t rows)
{
    gemv_i4v_submit(weights, act, out, rows);
}

static void sd_gemv_submit_batch2(const uint8_t *weights,
    const int16_t *act0, const int16_t *act1,
    uint16_t *out0, uint32_t rows)
{
    gemv_i4v_submit_batch2(weights, act0, act1, out0, rows);
}
#endif

static void sd_gemv_wait(void)
{
    rspq_wait();
}


static void sd_invalidate(void *p, size_t n)
{
    data_cache_hit_invalidate(p, n);
}

static void sd_writeback(void *p, size_t n)
{
    data_cache_hit_writeback(p, n);
}

/* Asynchronous ROM->RDRAM streaming; len must be a multiple of 16. */
static uint32_t sd_pi_base;
#if !defined(T64_NATIVE_SMOL)
static uint32_t sd_pi_boot_lat;
static uint32_t sd_pi_boot_pwd;
static uint32_t sd_pi_boot_pgs;
static uint32_t sd_pi_boot_rls;
#endif
static void sd_stream_begin(void *dst, uint32_t rom_offset, uint32_t len)
{
    data_cache_hit_invalidate(dst, len);
    dma_read_async(dst, sd_pi_base + rom_offset, len);
}

static void sd_stream_wait(void)
{
    dma_wait();
}

/* ROMs over ~64 MB lose the ISViewer debug channel in emulators, so every log
 * line is also kept in a 32 KB buffer and DMA'd to cartridge SRAM; the emulator's
 * save file then carries the log out. Layout: "T64LOG01", u32 length, pad, text. */
#include "falcon_sram_log.h"
#define SD_LOG_BYTES 32768u
#define SD_LOG_HEADER 16u
static char sd_log_buf[SD_LOG_BYTES] __attribute__((aligned(16)));
static char sd_log_mirror[1024];
static falcon_sram_log_t sd_sram_log;

static void sd_log_flush(void)
{
    uint32_t sd_log_len = (uint32_t)sd_sram_log.length;
    memcpy(sd_log_buf, "T64LOG01", 8);
    sd_log_buf[8] = (char)(sd_log_len >> 24);
    sd_log_buf[9] = (char)(sd_log_len >> 16);
    sd_log_buf[10] = (char)(sd_log_len >> 8);
    sd_log_buf[11] = (char)sd_log_len;
    uint32_t n = (SD_LOG_HEADER + sd_log_len + 15u) & ~15u;
    data_cache_hit_writeback(sd_log_buf, n);
    dma_write_raw_async(sd_log_buf, 0x08000000u, n);
    dma_wait();
}

static void sd_logf(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
#if T64_MODEL_HARDWARE_TELEMETRY
    va_list mirror_args;
    va_copy(mirror_args, ap);
    int mirror_n = vsnprintf(sd_log_mirror, sizeof(sd_log_mirror), fmt, mirror_args);
    va_end(mirror_args);
#endif
    vfprintf(stderr, fmt, ap);
    va_end(ap);
#if T64_MODEL_HARDWARE_TELEMETRY
    if (mirror_n > 0)
        t64_hwtelemetry_logf("%s", sd_log_mirror);
#endif
    va_start(ap, fmt);
    bool truncated = falcon_sram_log_append(&sd_sram_log, sd_log_buf + SD_LOG_HEADER,
        SD_LOG_BYTES - SD_LOG_HEADER, fmt, ap);
    va_end(ap);
    if (truncated || strstr(fmt, "STEP,") || strstr(fmt, "DONE") ||
        strstr(fmt, "ERROR") || strstr(fmt, "PREFILL,") || strstr(fmt, "INIT")) {
        sd_log_flush();
#if T64_MODEL_HARDWARE_TELEMETRY
        t64_hwtelemetry_flush(false);
#endif
    }
}
#undef debugf
#define debugf sd_logf
#endif

#ifndef T64_NATIVE_SMOL
typedef rspq_syncpoint_t sd_syncpoint_t;
static inline sd_syncpoint_t sd_gemv_sync_create(void)
{
    return rspq_syncpoint_new();
}
static inline void sd_gemv_sync_wait(sd_syncpoint_t sync)
{
    rspq_syncpoint_wait(sync);
}
#else
typedef int sd_syncpoint_t;
static inline sd_syncpoint_t sd_gemv_sync_create(void)
{
    return 0;
}
static inline void sd_gemv_sync_wait(sd_syncpoint_t sync)
{
    (void)sync;
}
#endif

#define SD_FILE "model_weights.bin"
#define SD_EPI_TILE 32u /* rows per epilogue tile; divides every slab_rows */
#define SD_HID 512u
#define SD_FFN 768u
#define SD_LAYERS 24u
#define SD_QH 8u
#define SD_KVH 2u
#define SD_HD 64u
#define SD_KVW (SD_KVH * SD_HD)
#define SD_VOCAB 32768u
#define SD_SLAB_ROWS 1696u          /* largest slab (in_proj padded to 1696 rows) */
#if T64_FALCON_W8
#define SD_GROUP 32u
#define SD_MAX_GROUPS 24u
#define SD_SLAB_BYTES (SD_SLAB_ROWS * 16u * 36u)
#define SD_DOTS (SD_SLAB_ROWS * 24u)
#else
#define SD_GROUP 64u
#define SD_MAX_GROUPS 12u
#define SD_SLAB_BYTES (SD_SLAB_ROWS * 8u * 36u)
#define SD_DOTS (SD_SLAB_ROWS * 8u)
#endif
#define SD_PER_LAYER 9u             /* in_proj, q, k, v, o, out_proj, gate, up, down */
#define SD_TENSORS (1u + SD_LAYERS * SD_PER_LAYER)
#define SD_PROMPT_RECORD (48u + 4u + 4u * 64u)
/* Mamba2 mixer */
#define SD_SSM_DIM 768u             /* d_ssm = 24 heads x 32 */
#define SD_SSM_HEADS 24u
#define SD_SSM_HD 32u
#define SD_SSM_N 64u                /* state size, one group */
#define SD_CONV_DIM 896u            /* d_ssm + 2 * state */
#define SD_CONV_K 4u
#define SD_PROJ 1696u               /* in_proj rows after padding (1688 real) */
/* per-layer FP32 params: ln_in[512] ln_ff[512] conv_w[896*4] conv_b[896] dt_bias[24] A[24] D[24] */
#define SD_LP_LN_IN 0u
#define SD_LP_LN_FF 512u
#define SD_LP_CONV_W 1024u
#define SD_LP_CONV_B (SD_LP_CONV_W + SD_CONV_DIM * SD_CONV_K)
#define SD_LP_DT_BIAS (SD_LP_CONV_B + SD_CONV_DIM)
#define SD_LP_A (SD_LP_DT_BIAS + SD_SSM_HEADS)
#define SD_LP_D (SD_LP_A + SD_SSM_HEADS)
#define SD_LP_SIZE (SD_LP_D + SD_SSM_HEADS)
#if T64_FALCON_W8
#define SD_FILE_MAGIC "T64FHW01"
#else
#define SD_FILE_MAGIC "T64FHM01"
#endif
#ifndef T64_SMOL_MAX_CTX
#define T64_SMOL_MAX_CTX 160u
#endif
#ifndef T64_SMOL_MAX_NEW
#define T64_SMOL_MAX_NEW 100u
#endif
#ifndef T64_FALCON_PROFILE_ALL_STEPS
#if T64_MODEL_HARDWARE_TELEMETRY && T64_SMOL_MAX_NEW <= 32u
#define T64_FALCON_PROFILE_ALL_STEPS 1
#else
#define T64_FALCON_PROFILE_ALL_STEPS 0
#endif
#endif
#ifndef T64_SMOL_PROMPT
#define T64_SMOL_PROMPT 1u
#endif
#ifndef T64_SMOL_INTERACTIVE
#define T64_SMOL_INTERACTIVE 0
#endif
#ifndef T64_SMOL_PI_LAT
#define T64_SMOL_PI_LAT -1 /* -1 = leave IPL3/header-programmed value */
#endif
#ifndef T64_SMOL_PI_PWD
#define T64_SMOL_PI_PWD -1
#endif
#ifndef T64_SMOL_PI_PGS
#define T64_SMOL_PI_PGS -1
#endif
#ifndef T64_SMOL_PI_RLS
#define T64_SMOL_PI_RLS -1
#endif
#ifndef T64_SMOL_PROMPT_TRUNC
#define T64_SMOL_PROMPT_TRUNC 64u /* benchmark aid: cap prompt length (1 = single-token prefill) */
#endif
#define SD_TEXT_BYTES 1024u

typedef struct {
    uint32_t rows, cols, slab_rows, slab_count, offset, slab_bytes, code_bytes, true_rows;
} sd_tensor_t;

typedef struct {
    uint32_t desc_issued;
    uint32_t bytes_issued;
    uint32_t desc_completed;
    uint32_t bytes_completed;
    uint32_t desc_consumed;
    uint32_t bytes_consumed;
    uint32_t desc_discarded;
    uint32_t bytes_discarded;
    uint32_t reset_count;
    uint64_t pi_idle_ticks;
    uint64_t dma_init_to_irq_ticks;
} sd_pi_roofline_t;

typedef struct {
    uint64_t dma, rsp, epi, quant, attn, norm, bytes;
#if T64_FALCON_SD_BANK
    uint64_t sd_raw_ticks;
    uint64_t sd_raw_bytes;
    uint64_t sdram_ticks;
    uint64_t sdram_bytes;
    uint64_t pia_ticks;     /* async PI pieces: start to completion (hidden + exposed) */
    uint64_t q_ticks, q_n, w_ticks, w_n;  /* exposed SD split: quiesce waits vs sd_pa_wait idle-PI waits */
#endif
#if T64_FALCON_FINE_PROFILE
    uint64_t epi_inval, epi_meta, epi_dots, epi_fma, epi_store;
    uint64_t mamba_prep, mamba_scan, mamba_gate;
    uint64_t attn_rope, attn_dots, attn_softmax, attn_reduce;
    uint64_t pi_wait, pi_dma_raw;
#endif
#if !defined(T64_NATIVE_SMOL) && T64_FALCON_RING
    sd_pi_roofline_t rf;
#endif
} sd_prof_t;

/* 32-bit COP0 count wraps every ~91 s at 46.875 MHz; extend to 64 bits. Must be
 * called more often than once per wrap (every ROM read and layer does). */
static uint64_t sd_now64(void)
{
    static uint32_t last;
    static uint64_t hi;
    uint32_t now = TICKS_READ();
    if (now < last) hi += 1ull << 32;
    last = now;
    return hi | now;
}

/* Head slabs [0, T64_FALCON_PIN_SLABS) stay resident in RDRAM (read from ROM once at init)
 * and are skipped by the streaming pipeline. Behavior-neutral; trades RDRAM for PI bytes. */
#ifndef T64_FALCON_PIN_SLABS
#define T64_FALCON_PIN_SLABS 6u
#endif
#ifndef T64_FALCON_STATUS_INDICATOR
#define T64_FALCON_STATUS_INDICATOR 1
#endif
#ifndef T64_FALCON_VOCAB_SHORTLIST
#define T64_FALCON_VOCAB_SHORTLIST 0
#endif
#ifndef T64_FALCON_VOCAB_K
#define T64_FALCON_VOCAB_K 4u
#endif
#ifndef T64_FALCON_LOOKAHEAD
#define T64_FALCON_LOOKAHEAD 0
#endif

#ifndef T64_LOOKAHEAD_QKV
#define T64_LOOKAHEAD_QKV T64_FALCON_LOOKAHEAD
#endif
#ifndef T64_LOOKAHEAD_MAMBA_OVERLAP
#define T64_LOOKAHEAD_MAMBA_OVERLAP T64_FALCON_LOOKAHEAD
#endif
#ifndef T64_LOOKAHEAD_FFN
#define T64_LOOKAHEAD_FFN T64_FALCON_LOOKAHEAD
#endif
#ifndef T64_LOOKAHEAD_HEAD
#define T64_LOOKAHEAD_HEAD T64_FALCON_LOOKAHEAD
#endif
#ifndef T64_LOOKAHEAD_PROJECT
#define T64_LOOKAHEAD_PROJECT T64_FALCON_LOOKAHEAD
#endif

#define T64_ANY_LOOKAHEAD (T64_LOOKAHEAD_QKV || T64_LOOKAHEAD_MAMBA_OVERLAP || \
                           T64_LOOKAHEAD_FFN || T64_LOOKAHEAD_HEAD || T64_LOOKAHEAD_PROJECT)

typedef struct {
    uint32_t t, slab;
} sd_cursor_t;

typedef struct {
    uint32_t rom;
    sd_tensor_t tensors[SD_TENSORS];
    float rope_theta, eps;
    uint32_t tok_off, prompt_off, prompt_count, max_prompt, vocab;
    uint8_t *slab[2];       /* double-buffered weight slabs */
    uint8_t *pin;           /* resident head slabs */
    uint32_t pin_slabs;
    sd_cursor_t fetch;      /* next slab the streaming pipeline will request */
    uint32_t ready;         /* buffer holding the slab requested next */
    bool streaming;         /* a prefetch is in flight */
    int16_t *act;
    int32_t *gsum;
#if T64_FALCON_EPI_OPT
    float *gsum_f32;
#endif
    float *ascale;
    uint16_t *dots; /* planar lo/hi halves per 8-row block per group */
#if T64_ANY_LOOKAHEAD
    uint32_t *meta_hold;
#endif
    float *h, *q, *kb, *vb, *t, *gate, *up, *xn, *proj, *ybuf, *logits;
    float *params;          /* FP32 params region (per-layer blocks, then final norm) */
    float *conv;            /* [layer][channel][3] causal-conv history */
    void *ssm;              /* [layer][head][32][64] SSM state (bf16 or int16) */
    float *ssm_scale;       /* [layer][head][32] per-row scale for int16 state */
#ifndef T64_NATIVE_SMOL
    int16_t *mamba_bc;
    int16_t *mamba_rc;
    int32_t *mamba_dots;
#if T64_FALCON_RSP_EPILOGUE
    int16_t *meta_planar;
#endif
#endif
    uint32_t eos0, eos1;
    int8_t *kv;             /* int8 K/V codes [layer][k|v][pos][KVW] */
    float *kvs;             /* per-(layer,k|v,pos,kv head) scale */
    float *rope_cos, *rope_sin;
#if T64_FALCON_VOCAB_SHORTLIST
    float *centroids;       /* [slab_count * cols] block-mean centroids */
    uint16_t *perm;         /* [vocab] permuted slot -> original token ID */
    uint16_t *inv_perm;     /* [vocab] original token ID -> permuted slot */
#endif
    sd_prof_t prof;
    float last_best_logit, last_second_logit, last_margin;
    uint32_t last_second_token;
    uint32_t last_logits_crc;
    bool io_failed;
#if T64_EVAL_HOOKS
    float *down_group_norms; /* [SD_LAYERS * 12] Frobenius norms of DOWN groups */
#endif
#if T64_FALCON_RSP_EPI_B1
    const uint32_t *tile_exp;
    uint32_t *tensor_tile_offsets;
    uint8_t *epi_b1_out;
#endif
} sd_t;

/* ---- portability helpers ------------------------------------------------ */

static uint32_t sd_be32(const uint8_t *b)
{
    return ((uint32_t)b[0] << 24) | ((uint32_t)b[1] << 16) |
        ((uint32_t)b[2] << 8) | b[3];
}

static float sd_bits_f32(uint32_t bits)
{
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static float sd_bf16_f32(uint16_t v)
{
    return sd_bits_f32((uint32_t)v << 16);
}

static uint16_t sd_f32_bf16(float f)
{
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    bits += 0x7FFFu + ((bits >> 16) & 1u);
    return (uint16_t)(bits >> 16);
}

#ifdef T64_NATIVE_SMOL
#define SD_META(word) __builtin_bswap32(word)
#else
#define SD_META(word) (word)
#endif

static void sd_log_err(const char *what, uint32_t detail)
{
    debugf("T64BENCH,SMOL_ERROR,%s,%" PRIu32 "\n", what, detail);
}

static void *sd_alloc(size_t bytes)
{
    return memalign(16, (bytes + 15u) & ~(size_t)15u);
}

#if T64_FALCON_SD_BANK && !defined(T64_NATIVE_SMOL)
#if T64_FALCON_SD_PACK_BYTES == 0
#error T64_FALCON_SD_BANK requires T64_FALCON_SD_PACK_BYTES
#endif
#include "falcon_sd_read_plan.h"
#define FALCON_SD_PACK_SECTORS \
    (((uint64_t)T64_FALCON_SD_PACK_BYTES + SD_CARD_SECTOR_BYTES - 1u) / SD_CARD_SECTOR_BYTES)
#if !T64_FALCON_SD_TEST_FS
_Static_assert(T64_FALCON_SD_BASE_LBA > 0u &&
    (uint64_t)T64_FALCON_SD_BASE_LBA + FALCON_SD_PACK_SECTORS <= UINT64_C(0x100000000),
    "Falcon raw SD extent must not wrap an LBA");
#endif
static uint8_t sd_card_bounce[SD_CARD_SECTOR_BYTES * SD_CARD_READ_MAX_SECTORS] __attribute__((aligned(16)));
static uint8_t sd_card_geom[SD_CARD_SECTOR_BYTES] __attribute__((aligned(16)));
static bool sd_card_ready;

#ifndef T64_FALCON_RESIDENT_BYTES
#define T64_FALCON_RESIDENT_BYTES 0
#endif
#ifndef T64_FALCON_RESIDENT_VERIFY
#define T64_FALCON_RESIDENT_VERIFY 0
#endif
#ifndef T64_FALCON_SD_STAGE
#define T64_FALCON_SD_STAGE 0
#endif
#if T64_FALCON_SD_STAGE && !T64_FALCON_SD_TEST_FS
#define SD_STAGE_ACTIVE 1
#define SD_STAGE_CART 0x13900000u
#define SD_STAGE_SLOT_BYTES 262144u
#define SD_STAGE_SLOT_SECTORS (SD_STAGE_SLOT_BYTES / 512u)
#define SD_STAGE_MIN_BYTES 8192u
#define SD_STAGE_RING_SLOTS 27u
#define SD_STAGE_RING_SECTORS (SD_STAGE_RING_SLOTS * SD_STAGE_SLOT_SECTORS)
#ifndef SD_STAGE_LOOK_SECTORS
#define SD_STAGE_LOOK_SECTORS 1536u
#endif
#ifndef SD_STAGE_PREFETCH
#define SD_STAGE_PREFETCH 1
#endif
static bool sd_stage_quiesce(void);
static void sd_stage_pump(void);
static bool sd_stage_leave(void);
static void sd_stage_arm(void);
#ifndef T64_FALCON_SD_ASYNC
#define T64_FALCON_SD_ASYNC 0
#endif
#if T64_FALCON_SD_ASYNC && T64_FALCON_W8 && T64_FALCON_W8_RSP
#define SD_ASYNC_ACTIVE 1
#else
#define SD_ASYNC_ACTIVE 0
#endif
#else
#define SD_STAGE_ACTIVE 0
#define SD_ASYNC_ACTIVE 0
#endif
#ifndef T64_PI_ACCT
#define T64_PI_ACCT 1
#endif
#ifndef T64_FALCON_SCHED_TRACE
#define T64_FALCON_SCHED_TRACE 0
#endif
#define SD_SCHED_TRACE_ACTIVE (SD_ASYNC_ACTIVE && T64_PI_ACCT && T64_FALCON_SCHED_TRACE)
#ifndef T64_FALCON_SCHED_EARLY_K
#define T64_FALCON_SCHED_EARLY_K 0
#endif
#define SD_EARLY_K_ACTIVE (SD_ASYNC_ACTIVE && T64_FALCON_W8_RSP && T64_FALCON_STATE_LOAD && T64_FALCON_SCHED_EARLY_K)
#if !(SD_ASYNC_ACTIVE && T64_PI_ACCT)
#define sd_acct_tick() ((void)0)
#define sd_acct_set(ph) ((uint8_t)0)
#define sd_acct_head_set(h) ((void)0)
#define sd_acct_dump(n) ((void)0)
#define SD_PH_CALL(ph, call) call
enum { PH_OTHER, PH_ATTN, PH_MAMBA, PH_RSP, PH_EPI, PH_SDW, PH_N };
#endif
static bool sd_card_sd_read(sd_t *s, uint32_t offset, uint8_t *out, uint32_t bytes);
#if T64_FALCON_RESIDENT_BYTES
/* Bank prefix [0, T64_FALCON_RESIDENT_BYTES) lives in the ROM image (cart SDRAM on the SC64) as a
 * DragonFS file and is read by PI DMA; the rest of the bank stays on raw SD. Every DMA is at most
 * 256 KiB (13.7 ms at 19.2 MB/s) so the SC64 AUX handler's wait for an in-flight PI DMA stays
 * well under its 50 ms bound. */
#define SD_RESIDENT_FILE "zz_falcon_resident.bin"
#define SD_RESIDENT_DMA_MAX 262144u
static uint32_t sd_resident_cart;

static bool sd_resident_attach(void)
{
    if (benchmark_dfs_init() != DFS_ESUCCESS) { sd_log_err("resident_dfs_init", 0u); return false; }
    int bytes = dfs_rom_size(SD_RESIDENT_FILE);
    uint32_t addr = dfs_rom_addr(SD_RESIDENT_FILE);
    if (bytes != (int)T64_FALCON_RESIDENT_BYTES || !addr) {
        sd_log_err("resident_pack", (uint32_t)bytes);
        return false;
    }
    sd_resident_cart = (addr & 0x1FFFFFFFu) | 0x10000000u;
    debugf("T64BENCH,FALCON_RESIDENT,bytes=%" PRIu32 ",cart=0x%08" PRIx32 "\n",
        (uint32_t)T64_FALCON_RESIDENT_BYTES, sd_resident_cart);
    return true;
}

static bool sd_cart_dma(void *dst, uint32_t cart, uint32_t bytes)
{
    volatile uint32_t *pi = (volatile uint32_t *)0xA4600000u;
#if SD_STAGE_ACTIVE
    if (!sd_stage_quiesce()) return false; /* SC64 gates SD->SDRAM while the PI is active */
#endif
    /* Wait for idle and program DRAM/cart/length with interrupts masked: an IRQ handler that
     * touches the PI between these writes would redirect the transfer. The completion wait runs
     * with interrupts on (the SC64 AUX handler waits for an in-flight DMA itself). */
    disable_interrupts();
    uint32_t t0 = TICKS_READ();
    while (pi[4] & 3u) {
        if ((uint32_t)(TICKS_READ() - t0) > (uint32_t)TICKS_PER_SECOND / 2u) {
            pi[4] = 3u;
            enable_interrupts();
            return false;
        }
    }
    pi[0] = (uint32_t)(uintptr_t)dst & 0x1FFFFFFFu;
    pi[1] = cart & 0x1FFFFFFFu;
    pi[3] = bytes - 1u;
    enable_interrupts();
    t0 = TICKS_READ();
    while (pi[4] & 3u) {
        if ((uint32_t)(TICKS_READ() - t0) > (uint32_t)TICKS_PER_SECOND) {
            pi[4] = 3u;
            return false;
        }
    }
    return true;
}

#if T64_FALCON_RESIDENT_VERIFY
/* Diagnostic: re-read the same bytes from raw SD and compare. */
static uint8_t sd_resident_vbuf[8192] __attribute__((aligned(16)));
static uint32_t sd_resident_vlogged;
static void sd_resident_verify(sd_t *s, uint32_t offset, const uint8_t *got, uint32_t bytes)
{
    for (uint32_t i = 0; i < bytes; i += sizeof sd_resident_vbuf) {
        uint32_t m = bytes - i < sizeof sd_resident_vbuf ? bytes - i : (uint32_t)sizeof sd_resident_vbuf;
        if (!sd_card_sd_read(s, offset + i, sd_resident_vbuf, m)) { sd_log_err("resident_verify_sd", offset + i); return; }
        if (memcmp(got + i, sd_resident_vbuf, m) != 0) {
            uint32_t first = 0, diff = 0;
            for (uint32_t k = 0; k < m; ++k) if (got[i + k] != sd_resident_vbuf[k]) { if (!diff) first = k; ++diff; }
            if (sd_resident_vlogged++ < 40u)
                debugf("T64BENCH,RESIDENT_MISMATCH,offset=%" PRIu32 ",len=%" PRIu32 ",first=%" PRIu32
                    ",diff_bytes=%" PRIu32 ",got=%02x,exp=%02x,dst=%p\n", offset + i, m, first, diff,
                    got[i + first], sd_resident_vbuf[first], (const void *)got);
        }
    }
}
#endif

static bool sd_resident_read(sd_t *s, uint32_t offset, uint8_t *out, uint32_t bytes)
{
    uint32_t t0 = TICKS_READ();
    s->prof.sdram_bytes += bytes;
#if SD_STAGE_ACTIVE
    if (!sd_stage_leave()) return false;
#endif
    while (bytes) {
        uint32_t cart = sd_resident_cart + offset;
        uint32_t n = bytes < SD_RESIDENT_DMA_MAX ? bytes : SD_RESIDENT_DMA_MAX;
        bool direct = ((uintptr_t)out & 15u) == 0 && (n & 15u) == 0 && (cart & 7u) == 0;
        if (direct) {
            data_cache_hit_writeback_invalidate(out, n);
            if (!sd_cart_dma(out, cart, n)) { s->prof.sdram_ticks += TICKS_READ() - t0; return false; }
            data_cache_hit_invalidate(out, n);
        } else {
            /* Bounce: the PI ignores cart address bit 0 and wants 8-byte alignment, so read from the
             * enclosing 8-byte boundary in whole 16-byte lines and copy out the wanted bytes. */
            uint32_t skew = cart & 7u;
            if (n > sizeof sd_card_bounce - 16u - 8u) n = sizeof sd_card_bounce - 16u - 8u;
            uint32_t rd = (skew + n + 15u) & ~15u;
            data_cache_hit_writeback_invalidate(sd_card_bounce, rd);
            if (!sd_cart_dma(sd_card_bounce, cart - skew, rd)) { s->prof.sdram_ticks += TICKS_READ() - t0; return false; }
            data_cache_hit_invalidate(sd_card_bounce, rd);
            memcpy(out, sd_card_bounce + skew, n);
        }
#if T64_FALCON_RESIDENT_VERIFY
        sd_resident_verify(s, offset, out, n);
#endif
        offset += n; out += n; bytes -= n;
    }
    s->prof.sdram_ticks += TICKS_READ() - t0;
    return true;
}
#endif

static bool sd_card_bringup(sd_t *s)
{
#if T64_FALCON_RESIDENT_BYTES
    if (!sd_resident_attach()) return false;
#endif
#if T64_FALCON_SD_TEST_FS
    if (benchmark_dfs_init() != DFS_ESUCCESS) {
        sd_log_err("sd_test_fs_init", 0u);
        return false;
    }
    int rom_bytes = dfs_rom_size(SD_FILE);
    int handle = dfs_open(SD_FILE);
    uint32_t expected_bytes =
        ((T64_FALCON_SD_PACK_BYTES + SD_CARD_SECTOR_BYTES - 1u) /
            SD_CARD_SECTOR_BYTES) * SD_CARD_SECTOR_BYTES;
    if (rom_bytes != (int)expected_bytes || handle < 0) {
        sd_log_err("sd_test_fs_pack", (uint32_t)rom_bytes);
        return false;
    }
    s->rom = (uint32_t)handle;
    sd_card_ready = true;
    debugf("T64BENCH,FALCON_SD_TEST_FS,active=1,bytes=%" PRIu32 "\n",
        T64_FALCON_SD_PACK_BYTES);
    return true;
#else
    volatile uint32_t *pi = (volatile uint32_t *)0xA4600000u;
    uint32_t start;
    pi[5] = 0x40u; pi[6] = 0x12u; pi[7] = 7u; pi[8] = 3u;
    if (cart_card_init() != 0 || cart_card_rd_dram(sd_card_geom, 0u, 1u) != 0) {
        sd_log_err("sd_card_init", 1u);
        return false;
    }
    data_cache_hit_invalidate(sd_card_geom, SD_CARD_SECTOR_BYTES);
    pi[5] = 5u; pi[6] = 5u; pi[7] = 15u; pi[8] = 1u;
    disable_interrupts();
    start = TICKS_READ();
    while (pi[4] & 3u) {
        if ((uint32_t)(TICKS_READ() - start) > (uint32_t)TICKS_PER_SECOND / 2u) {
            enable_interrupts();
            sd_log_err("sd_pi_busy", pi[4]);
            return false;
        }
    }
    pi[5] = 5u; pi[6] = 4u; pi[7] = 15u; pi[8] = 0u;
    if (pi[5] != 5u || pi[6] != 4u || pi[7] != 15u || pi[8] != 0u) {
        enable_interrupts();
        sd_log_err("sd_fast_timing", pi[6]);
        return false;
    }
    enable_interrupts();
    sd_card_ready = true;
    s->prof.sd_raw_ticks = 0;
#if SD_ASYNC_ACTIVE
    sd_stage_arm();
    debugf("T64BENCH,FALCON_SD_ASYNC,look_sectors=%u\n", (unsigned)SD_STAGE_LOOK_SECTORS);
#endif
#if SD_STAGE_ACTIVE
    debugf("T64BENCH,FALCON_SD_STAGE,cart=0x%08" PRIx32 ",slot_bytes=%u,min_bytes=%u\n",
        (uint32_t)SD_STAGE_CART, SD_STAGE_SLOT_BYTES, SD_STAGE_MIN_BYTES);
#endif
#if T64_FALCON_W8
    /* Transport marker, not a bank integrity check. */
    debugf("T64BENCH,FALCON_SD_RAW_READY,lba=%" PRIu32 ",sectors=%" PRIu32
        ",logical_bytes=%" PRIu32 ",max_read_sectors=%u\n",
        (uint32_t)T64_FALCON_SD_BASE_LBA, (uint32_t)FALCON_SD_PACK_SECTORS,
        (uint32_t)T64_FALCON_SD_PACK_BYTES, SD_CARD_READ_MAX_SECTORS);
#endif
    return true;
#endif
}

#if SD_STAGE_ACTIVE
/* Big SD_READ commands into a cart-SDRAM staging ring (b-5fbif.21; sd_stage_probe measured 21.7 MB/s
 * at 512 sectors vs 3.8 MB/s for libcart's 16-sector BRAM reads). The SC64 reads the card straight
 * into SDRAM; PI DMA then moves the bytes to RDRAM. SECTOR_SET + SD_READ only, never SD_WRITE; SC64
 * registers are touched with the PI idle and IRQs masked under the libcart ACS timing, and the saved
 * DOM1 timing is restored.
 *
 * The ring (27 x 256 KiB at 0x3900000) is indexed by bank sector: sector n lives at
 * ring[(n % SD_STAGE_RING_SECTORS) * 512]. [lo, hi) is the landed range. Prefetch (sd_stage_pump)
 * keeps up to SD_STAGE_LOOK_SECTORS beyond the last consumed sector in flight, one <=256 KiB command at
 * a time, polled from compute windows. SC64 arbitration blocks SD->SDRAM while the PI touches SDRAM
 * (C6), so every PI DMA, libcart call and resident read first waits out an SD_READ in flight; that
 * wait is the "exposed" SD time and is charged to prof.sd_raw_ticks with the demand reads. */
#if !T64_FALCON_RESIDENT_BYTES
#error T64_FALCON_SD_STAGE requires T64_FALCON_RESIDENT_BYTES (shares sd_cart_dma)
#endif
#define SD_SC_STATUS 0x1FFF0000u
#define SD_SC_DATA0 0x1FFF0004u
#define SD_SC_DATA1 0x1FFF0008u
#define SD_SC_BUSY 0x80000000u
#define SD_SC_ERR 0x40000000u

static struct {
    sd_t *s;
    bool valid;      /* [lo, hi) describes ring contents */
    bool armed;      /* pump may prefetch */
    bool inflight;
    uint32_t lo, hi, n, end_sec, last_poll;
} sd_pf;

static void sd_stage_arm(void) { sd_pf.armed = SD_STAGE_PREFETCH != 0; }

static void sd_stage_note_extent(uint64_t end_bytes)
{
    uint32_t e = (uint32_t)((end_bytes + SD_CARD_SECTOR_BYTES - 1u) / SD_CARD_SECTOR_BYTES);
    if (e > sd_pf.end_sec) sd_pf.end_sec = e;
}

static bool sd_stage_acs_get(uint32_t sv[4])
{
    volatile uint32_t *pi = (volatile uint32_t *)0xA4600000u;
    uint32_t t0 = TICKS_READ();
    while (pi[4] & 3u)
        if ((uint32_t)(TICKS_READ() - t0) > (uint32_t)TICKS_PER_SECOND / 2u) return false;
    sv[0] = pi[5]; sv[1] = pi[6]; sv[2] = pi[7]; sv[3] = pi[8];
    pi[5] = 5u; pi[6] = 0x0Cu; pi[7] = 15u; pi[8] = 2u;
    return true;
}

static bool sd_stage_acs_rel(const uint32_t sv[4])
{
    volatile uint32_t *pi = (volatile uint32_t *)0xA4600000u;
    uint32_t t0 = TICKS_READ();
    while (pi[4] & 3u)
        if ((uint32_t)(TICKS_READ() - t0) > (uint32_t)TICKS_PER_SECOND / 2u) return false;
    pi[5] = sv[0]; pi[6] = sv[1]; pi[7] = sv[2]; pi[8] = sv[3];
    return pi[5] == sv[0] && pi[6] == sv[1] && pi[7] == sv[2] && pi[8] == sv[3];
}

/* SECTOR_SET then SD_READ of `sectors` to cart address `dst`; returns without waiting. */
static bool sd_stage_issue(uint32_t lba, uint32_t sectors, uint32_t dst)
{
    uint32_t sv[4], st;
    bool ok = false;
    disable_interrupts();
    if (!sd_stage_acs_get(sv)) { enable_interrupts(); return false; }
    uint32_t t0 = TICKS_READ();
    if (io_read(SD_SC_STATUS) & SD_SC_BUSY) goto out;
    io_write(SD_SC_DATA0, lba);
    io_write(SD_SC_STATUS, 'I');
    while ((st = io_read(SD_SC_STATUS)) & SD_SC_BUSY)
        if ((uint32_t)(TICKS_READ() - t0) > (uint32_t)TICKS_PER_SECOND) goto out;
    if (st & SD_SC_ERR) goto out;
    io_write(SD_SC_DATA0, dst);
    io_write(SD_SC_DATA1, sectors);
    io_write(SD_SC_STATUS, 's');
    ok = true;
out:
    ok = sd_stage_acs_rel(sv) && ok;
    enable_interrupts();
    return ok;
}

/* 0 busy, 1 done, -1 error/hang. */
static int sd_stage_poll(void)
{
    uint32_t sv[4], st;
    disable_interrupts();
    if (!sd_stage_acs_get(sv)) { enable_interrupts(); return -1; }
    st = io_read(SD_SC_STATUS);
    bool rel = sd_stage_acs_rel(sv);
    enable_interrupts();
    if (!rel) return -1;
    if (st & SD_SC_BUSY) return 0;
    return (st & SD_SC_ERR) ? -1 : 1;
}

#if SD_ASYNC_ACTIVE
#define SD_PA_PI_STATUS (*(volatile uint32_t *)0xA4600010u)
/* Asynchronous SDRAM->RDRAM request (b-5fbif.24): one slab, copied by PI DMA pieces of <=256 KiB
 * that the compute windows chain from sd_stage_pump(). Pieces only start on landed ring bytes. */
static struct {
    bool active, dma, ready, failed;
    uint8_t *out;
    uint32_t off, bytes, done, piece, t_start, buf;
} sd_pa;
static uint32_t sd_pa_cur;          /* buffer index of the slab last handed out */
static uint32_t sd_pa_cap;          /* bytes in buffer 1 (0: no spare heap, async off); buffer 0 is the full slab */
static uint32_t sd_pa_look;         /* sector just past the newest request */
static uint8_t *sd_pa_buf[2];
#if SD_EARLY_K_ACTIVE
/* A completed Q slab can be kept in its half-slot while the now-free
 * in_proj slot receives K during CPU-only Mamba. Never issue a third PI
 * descriptor or overwrite either Q/RSP consumer slot. */
static struct {
    bool window, held;
    uint32_t qoff, qbytes, qbuf, koff, kbytes;
    uint32_t starts, hits, fallback;
} sd_early_k;
static void sd_early_k_maybe_start(void);
static void sd_early_k_mamba_begin(const sd_t *s, uint32_t layer);
static void sd_early_k_mamba_end(void);
#define SD_EARLY_MAMBA_BEGIN(s,l) sd_early_k_mamba_begin(s,l)
#define SD_EARLY_MAMBA_END() sd_early_k_mamba_end()
#else
#define SD_EARLY_MAMBA_BEGIN(s,l) ((void)0)
#define SD_EARLY_MAMBA_END() ((void)0)
#endif
static void sd_pa_cancel(void);
#endif

#if SD_ASYNC_ACTIVE && T64_PI_ACCT
/* PI-idle accounting (b-5fbif.26): wall ticks per (head?, phase, copy state). States: 0 PI DMA running,
 * 1 DMA flagged but PI already idle (late poll, upper bound), 2 request waiting for SD sectors,
 * 3 slab staged, waiting to be consumed, 4 no request queued. Sampled when the pump/phase changes. */
enum { PH_OTHER, PH_ATTN, PH_MAMBA, PH_RSP, PH_EPI, PH_SDW, PH_N };
static uint8_t sd_acct_ph, sd_acct_head;
static uint32_t sd_acct_last, sd_acct_pi_busy;
static uint64_t sd_acct_b[2][PH_N][5];
static void sd_acct_tick(void)
{
    uint32_t now = TICKS_READ();
    sd_acct_pi_busy = sd_pa.dma ? (SD_PA_PI_STATUS & 3u) : 0u;
    uint32_t st = sd_pa.dma ? (sd_acct_pi_busy ? 0u : 1u)
                : !sd_pa.active ? 4u : sd_pa.ready ? 3u : 2u;
    sd_acct_b[sd_acct_head][sd_acct_ph][st] += (uint32_t)(now - sd_acct_last);
    sd_acct_last = now;
}
static uint8_t sd_acct_set(uint8_t ph)
{
    sd_acct_tick();
    uint8_t old = sd_acct_ph;
    sd_acct_ph = ph;
    return old;
}
static void sd_acct_head_set(uint8_t h) { sd_acct_tick(); sd_acct_head = h; }
static void sd_acct_dump(uint32_t n)
{
    static const char *const nm[PH_N] = { "other", "attn", "mamba", "rsp", "epi", "sdw" };
    sd_acct_tick();
    for (uint32_t h = 0; h < 2; ++h)
        for (uint32_t p = 0; p < PH_N; ++p) {
            uint64_t *b = sd_acct_b[h][p];
            if (b[0] | b[1] | b[2] | b[3] | b[4])
                debugf("T64BENCH,PI_ACCT,n=%" PRIu32 ",head=%u,ph=%s,dma=%llu,late=%llu,sdwait=%llu,held=%llu,none=%llu\n",
                    n, (unsigned)h, nm[p], (unsigned long long)b[0], (unsigned long long)b[1],
                    (unsigned long long)b[2], (unsigned long long)b[3], (unsigned long long)b[4]);
            b[0] = b[1] = b[2] = b[3] = b[4] = 0;
        }
}
#define SD_PH_CALL(ph, call) do { uint8_t ph_old_ = sd_acct_set(ph); call; sd_acct_set(ph_old_); } while (0)
#endif

/* sched1 is diagnostic only. It records a bounded 24-layer Mamba/next-slab
 * timeline in memory, then emits it after the timed forward+head step.
 * Each record: signed 4-ms ready-before/after-Mamba-start (12 bits),
 * Mamba phase held time (12 bits), consumer-start-after-Mamba-end (12 bits),
 * ready phase and consumer phase (4 bits each). 0xfff means no event.
 * Phase IDs come from the PI accounting enum above; no console I/O on path. */
#if SD_SCHED_TRACE_ACTIVE
typedef struct {
    uint32_t off, start, end, ready, consume;
    uint32_t held_ticks;
    uint64_t held_before;
    uint8_t phase_ready, phase_consume;
    bool valid;
} sd_sched_mamba_rec_t;
static sd_sched_mamba_rec_t sd_sched_m[SD_LAYERS];
static uint32_t sd_sched_ready_off, sd_sched_ready_time;
static uint8_t sd_sched_ready_phase;
static uint32_t sd_sched_pending = SD_LAYERS;
static bool sd_sched_live;

static void sd_sched_token_begin(uint32_t n)
{
    (void)n;
    memset(sd_sched_m, 0, sizeof(sd_sched_m));
    sd_sched_pending = SD_LAYERS;
    sd_sched_live = true;
}
static void sd_sched_ready(void)
{
    if (!sd_sched_live) return;
    sd_sched_ready_off = sd_pa.off;
    sd_sched_ready_time = TICKS_READ();
    sd_sched_ready_phase = sd_acct_ph;
    if (sd_sched_pending < SD_LAYERS) {
        sd_sched_mamba_rec_t *m = &sd_sched_m[sd_sched_pending];
        if (m->valid && m->off == sd_pa.off) {
            m->ready = sd_sched_ready_time;
            m->phase_ready = sd_sched_ready_phase;
        }
    }
}
static void sd_sched_mamba_begin(uint32_t layer)
{
    if (!sd_sched_live || layer >= SD_LAYERS) return;
    sd_sched_mamba_rec_t *m = &sd_sched_m[layer];
    m->valid = sd_pa.active;
    m->off = sd_pa.off;
    m->start = TICKS_READ();
    m->held_before = sd_acct_b[0][PH_MAMBA][3];
    m->phase_ready = m->phase_consume = 15u;
    if (m->valid && sd_pa.ready && sd_sched_ready_off == m->off) {
        m->ready = sd_sched_ready_time;
        m->phase_ready = sd_sched_ready_phase;
    }
}
static void sd_sched_mamba_end(uint32_t layer)
{
    if (!sd_sched_live || layer >= SD_LAYERS) return;
    sd_acct_tick(); /* capture the held PI period of this CPU Mamba window */
    sd_sched_mamba_rec_t *m = &sd_sched_m[layer];
    m->end = TICKS_READ();
    m->held_ticks = (uint32_t)(sd_acct_b[0][PH_MAMBA][3] - m->held_before);
    if (m->valid && sd_pa.active && sd_pa.ready && sd_pa.off == m->off &&
        sd_sched_ready_off == m->off) {
        m->ready = sd_sched_ready_time;
        m->phase_ready = sd_sched_ready_phase;
    }
    sd_sched_pending = layer;
}
static void sd_sched_consume(uint32_t off)
{
    if (!sd_sched_live || sd_sched_pending >= SD_LAYERS) return;
    sd_sched_mamba_rec_t *m = &sd_sched_m[sd_sched_pending];
    if (m->valid && m->off == off) {
        m->consume = TICKS_READ(); /* before waiting, not when DMA completes */
        m->phase_consume = sd_acct_ph;
        if (sd_pa.ready && sd_sched_ready_off == off) {
            m->ready = sd_sched_ready_time;
            m->phase_ready = sd_sched_ready_phase;
        }
    }
    sd_sched_pending = SD_LAYERS;
}
static uint32_t sd_sched_clamp12(int32_t v)
{
    if (v < -2048) v = -2048;
    if (v > 2046) v = 2046; /* 0xfff is the missing-event sentinel */
    return (uint32_t)v & 0xfffu;
}
static void sd_sched_token_emit(uint32_t n)
{
    if (!sd_sched_live) return;
    sd_sched_live = false;
    debugf("T64BENCH,SCHED1,n=%" PRIu32 ",unit_ms=4,record=readyRel3-held3-consRel3-readyPh1-consPh1,hex=", n);
    for (uint32_t i = 0; i < SD_LAYERS; ++i) {
        const sd_sched_mamba_rec_t *m = &sd_sched_m[i];
        uint32_t ready = m->valid && m->ready ?
            sd_sched_clamp12((int32_t)(m->ready - m->start) / 187500) : 0xfffu;
        uint32_t consume = m->valid && m->consume ?
            sd_sched_clamp12((int32_t)(m->consume - m->end) / 187500) : 0xfffu;
        uint32_t held = m->held_ticks / 187500u;
        if (held > 0xffeu) held = 0xffeu;
        debugf("%03x%03x%03x%x%x", (unsigned)ready, (unsigned)held,
            (unsigned)consume, (unsigned)(m->ready ? m->phase_ready : 15u),
            (unsigned)(m->consume ? m->phase_consume : 15u));
    }
    debugf("\n");
}
#define SD_SCHED_TOKEN_BEGIN(n) sd_sched_token_begin(n)
#define SD_SCHED_READY() sd_sched_ready()
#define SD_SCHED_MAMBA_BEGIN(l) sd_sched_mamba_begin(l)
#define SD_SCHED_MAMBA_END(l) sd_sched_mamba_end(l)
#define SD_SCHED_CONSUME(off) sd_sched_consume(off)
#define SD_SCHED_TOKEN_EMIT(n) sd_sched_token_emit(n)
#else
#define SD_SCHED_TOKEN_BEGIN(n) ((void)0)
#define SD_SCHED_READY() ((void)0)
#define SD_SCHED_MAMBA_BEGIN(l) ((void)0)
#define SD_SCHED_MAMBA_END(l) ((void)0)
#define SD_SCHED_CONSUME(off) ((void)0)
#define SD_SCHED_TOKEN_EMIT(n) ((void)0)
#endif

/* Wait for the command in flight (if any) and account its sectors; ticks go to prof.sd_raw_ticks. */
static bool sd_stage_quiesce(void)
{
#if SD_ASYNC_ACTIVE
    sd_pa_cancel(); /* an async PI piece must not overlap SC64 register access or a sync read */
#endif
    if (!sd_pf.inflight) return true;
    uint32_t t0 = TICKS_READ();
    int r;
    while ((r = sd_stage_poll()) == 0)
        if ((uint32_t)(TICKS_READ() - t0) > 2u * (uint32_t)TICKS_PER_SECOND) { r = -1; break; }
    sd_pf.inflight = false;
    sd_pf.s->prof.sd_raw_ticks += TICKS_READ() - t0;
    sd_pf.s->prof.q_ticks += TICKS_READ() - t0;
    ++sd_pf.s->prof.q_n;
    if (r != 1) { sd_pf.valid = false; sd_pf.armed = false; return false; }
    sd_pf.hi += sd_pf.n;
    sd_pf.s->prof.sd_raw_bytes += sd_pf.n * SD_CARD_SECTOR_BYTES;
    return true;
}

/* Issue the next chunk at the ring position of sector `hi`; at most 512 sectors, no ring wrap. */
static bool sd_stage_issue_next(uint32_t want_end)
{
    uint32_t n = want_end - sd_pf.hi;
    uint32_t to_end = SD_STAGE_RING_SECTORS - sd_pf.hi % SD_STAGE_RING_SECTORS;
    if (n > SD_STAGE_SLOT_SECTORS) n = SD_STAGE_SLOT_SECTORS;
    if (n > to_end) n = to_end;
    if (!sd_stage_issue(T64_FALCON_SD_BASE_LBA + sd_pf.hi, n,
            SD_STAGE_CART + (sd_pf.hi % SD_STAGE_RING_SECTORS) * SD_CARD_SECTOR_BYTES)) return false;
    sd_pf.inflight = true;
    sd_pf.n = n;
    return true;
}

/* Compute-window hook: poll the command in flight (rate limited) and chain the next prefetch chunk. */
#if SD_ASYNC_ACTIVE
static void sd_pa_finish_piece(void)
{
    uint32_t n = sd_pa.piece;
    uint8_t *dst = sd_pa.out + sd_pa.done;
    data_cache_hit_invalidate(dst, n);
    sd_pf.s->prof.pia_ticks += TICKS_READ() - sd_pa.t_start;
    sd_pf.s->prof.sdram_bytes += n;
    sd_pa.done += n;
    sd_pa.dma = false;
    if (sd_pa.done == sd_pa.bytes) {
        sd_pa.ready = true;
        SD_SCHED_READY();
    }
}

/* PI is idle. Start the next piece if its bytes have landed: 1 started, 0 not yet. Sets *need to the
 * sector the SD stream must reach for the pieces still to come. */
static uint32_t sd_pa_try_piece(uint32_t *need)
{
    uint32_t cur = sd_pa.off + sd_pa.done;
    uint32_t src, n = sd_pa.bytes - sd_pa.done;
    uint32_t req_end = (uint32_t)(((uint64_t)sd_pa.off + sd_pa.bytes + SD_CARD_SECTOR_BYTES - 1u) / SD_CARD_SECTOR_BYTES);
    *need = req_end;
    if (n > SD_STAGE_SLOT_BYTES) n = SD_STAGE_SLOT_BYTES;
    if (cur < T64_FALCON_RESIDENT_BYTES) {
        /* cart-image prefix: always present, no SD involved */
        if (n > T64_FALCON_RESIDENT_BYTES - cur) n = T64_FALCON_RESIDENT_BYTES - cur;
        src = sd_resident_cart + cur;
        if (src & 7u) { sd_pa.failed = true; return 0; }
    } else {
        uint32_t sec = cur / SD_CARD_SECTOR_BYTES;
        if (!sd_pf.armed) { sd_pa.failed = true; return 0; }
        if (!sd_pf.valid || sec < sd_pf.lo || sec > sd_pf.hi) {
            if (sd_pf.inflight) return 0;   /* poll it out first (the SD half of the pump) */
            sd_pf.lo = sd_pf.hi = sec;
            sd_pf.valid = true;
        }
        uint32_t landed = sd_pf.hi * SD_CARD_SECTOR_BYTES - cur;
        if (sec >= sd_pf.hi) return 0;
        uint32_t ring_off = (sec % SD_STAGE_RING_SECTORS) * SD_CARD_SECTOR_BYTES + cur % SD_CARD_SECTOR_BYTES;
        if (n > landed) n = landed;
        if (n > SD_STAGE_RING_SECTORS * SD_CARD_SECTOR_BYTES - ring_off) n = SD_STAGE_RING_SECTORS * SD_CARD_SECTOR_BYTES - ring_off;
        src = SD_STAGE_CART + ring_off;
    }
    n &= ~15u;
    if (!n) return 0;
    uint8_t *dst = sd_pa.out + sd_pa.done;
    data_cache_hit_writeback_invalidate(dst, n);
    volatile uint32_t *pi = (volatile uint32_t *)0xA4600000u;
    disable_interrupts();
    if (pi[4] & 3u) { enable_interrupts(); return 0; }
    pi[0] = (uint32_t)(uintptr_t)dst & 0x1FFFFFFFu;
    pi[1] = src & 0x1FFFFFFFu;
    pi[3] = n - 1u;
    sd_pa.t_start = TICKS_READ();
    enable_interrupts();
    sd_pa.piece = n;
    sd_pa.dma = true;
    if (cur >= T64_FALCON_RESIDENT_BYTES) sd_pf.lo = (cur + n) / SD_CARD_SECTOR_BYTES;
    return 1;
}

static void sd_pa_cancel(void)
{
    sd_acct_tick();
    if (sd_pa.dma) {
        uint32_t t0 = TICKS_READ();
        while (SD_PA_PI_STATUS & 3u)
            if ((uint32_t)(TICKS_READ() - t0) > (uint32_t)TICKS_PER_SECOND) { SD_PA_PI_STATUS = 3u; break; }
        sd_pa_finish_piece();
    }
    sd_pa.active = sd_pa.dma = sd_pa.ready = sd_pa.failed = false;
#if SD_EARLY_K_ACTIVE
    if (sd_early_k.held) { sd_early_k.held = false; ++sd_early_k.fallback; }
    sd_early_k.window = false;
#endif
}
#endif

static void sd_stage_pump(void)
{
    uint32_t need = 0;
    sd_acct_tick();
#if SD_ASYNC_ACTIVE
    if (sd_pa.dma) {
#if T64_PI_ACCT
        if (sd_acct_pi_busy) return; /* reused status sample: one PI MMIO read per idle pump */
#else
        if (SD_PA_PI_STATUS & 3u) return;
#endif
        sd_pa_finish_piece();
    }
#if SD_EARLY_K_ACTIVE
    if (sd_pa.ready) sd_early_k_maybe_start();
#endif
    if (sd_pa.active && !sd_pa.ready && !sd_pa.failed && sd_pa_try_piece(&need)) return;
#endif
    if (!sd_pf.armed) return;
#if SD_ASYNC_ACTIVE
    {
        /* Open the SD stream at the first non-resident sector before the weight sequence reaches it. */
        const uint32_t res_sec = T64_FALCON_RESIDENT_BYTES / SD_CARD_SECTOR_BYTES;
        if (!sd_pf.inflight && sd_pa_look < res_sec && sd_pa_look + SD_STAGE_LOOK_SECTORS > res_sec &&
            (!sd_pf.valid || sd_pf.lo > res_sec || sd_pf.hi < res_sec)) {
            sd_pf.lo = sd_pf.hi = res_sec;
            sd_pf.valid = true;
        }
    }
    if (!sd_pf.valid) return;
#else
    if (!sd_pf.valid) return;
#endif
    if (sd_pf.inflight) {
        uint32_t now = TICKS_READ();
        if ((uint32_t)(now - sd_pf.last_poll) < 2000u) return;
        sd_pf.last_poll = now;
        int r = sd_stage_poll();
        if (r == 0) return;
        sd_pf.inflight = false;
        if (r < 0) { sd_pf.valid = false; sd_pf.armed = false; return; }
        sd_pf.hi += sd_pf.n;
        sd_pf.s->prof.sd_raw_bytes += sd_pf.n * SD_CARD_SECTOR_BYTES;
#if SD_ASYNC_ACTIVE
        if (sd_pa.active && !sd_pa.ready && !sd_pa.failed && sd_pa_try_piece(&need)) return;
#endif
    }
    uint32_t want = sd_pf.lo + SD_STAGE_LOOK_SECTORS;
    if (want < need) want = need;
    if (want > sd_pf.end_sec) want = sd_pf.end_sec;
    if (sd_pf.hi >= want || !sd_pf.valid) return;
    if (!sd_stage_issue_next(want)) { sd_pf.valid = false; sd_pf.armed = false; }
    sd_pf.last_poll = TICKS_READ();
}

/* A resident (cart-image) read follows: drop the staged window; nothing to prefetch ahead of it. */
static bool sd_stage_leave(void)
{
    bool ok = sd_stage_quiesce();
#if SD_ASYNC_ACTIVE
    return ok;  /* the SD stream keeps running ahead of the resident prefix */
#endif
    sd_pf.valid = false;
    sd_pf.armed = false;
    return ok;
}

/* offset, out and bytes 16-aligned. Bytes land in the ring (fetching what the prefetch did not),
 * then leave it by PI DMA in pieces of <=256 KiB that do not cross the ring end. */
static bool sd_stage_read(sd_t *s, uint32_t offset, uint8_t *out, uint32_t bytes)
{
    uint32_t a = offset / SD_CARD_SECTOR_BYTES;
    uint32_t b = (uint32_t)(((uint64_t)offset + bytes + SD_CARD_SECTOR_BYTES - 1u) / SD_CARD_SECTOR_BYTES);
    if (!sd_stage_quiesce()) { sd_log_err("sd_stage_prefetch", offset); return false; }
    if (!sd_pf.valid || a < sd_pf.lo || a > sd_pf.hi) { sd_pf.lo = sd_pf.hi = a; sd_pf.valid = true; }
    while (sd_pf.hi < b) {
        bool ok = sd_stage_issue_next(b) && sd_stage_quiesce();
        if (!ok) { sd_pf.valid = false; sd_pf.armed = false; sd_log_err("sd_stage_read", offset); return false; }
    }
    uint32_t cur = offset;
    while (bytes) {
        uint32_t ring_off = ((cur / SD_CARD_SECTOR_BYTES) % SD_STAGE_RING_SECTORS) * SD_CARD_SECTOR_BYTES +
            cur % SD_CARD_SECTOR_BYTES;
        uint32_t n = bytes < SD_STAGE_SLOT_BYTES ? bytes : SD_STAGE_SLOT_BYTES;
        if (n > SD_STAGE_RING_SECTORS * SD_CARD_SECTOR_BYTES - ring_off) n = SD_STAGE_RING_SECTORS * SD_CARD_SECTOR_BYTES - ring_off;
        uint32_t t1 = TICKS_READ();
        data_cache_hit_writeback_invalidate(out, n);
        bool ok = sd_cart_dma(out, SD_STAGE_CART + ring_off, n);
        data_cache_hit_invalidate(out, n);
        s->prof.sdram_ticks += TICKS_READ() - t1;
        s->prof.sdram_bytes += n;
        if (!ok) { sd_log_err("sd_stage_dma", offset); return false; }
        cur += n; out += n; bytes -= n;
    }
    sd_pf.lo = cur / SD_CARD_SECTOR_BYTES;
    sd_pf.armed = SD_STAGE_PREFETCH != 0;
    sd_stage_pump();
    return true;
}
#endif

static bool sd_card_sd_read(sd_t *s, uint32_t offset, uint8_t *out, uint32_t bytes)
{
    uint64_t raw_ticks = 0;
#if SD_STAGE_ACTIVE
    if ((offset & 15u) == 0 && ((uintptr_t)out & 15u) == 0 && bytes >= SD_STAGE_MIN_BYTES) {
        uint32_t whole = bytes & ~15u;
        if (!sd_stage_read(s, offset, out, whole)) return false;
        offset += whole; out += whole; bytes -= whole;
        if (!bytes) return true;
    }
    if (!sd_stage_quiesce()) return false; /* libcart BRAM reads must not overlap a staged SD_READ */
#endif
    while (bytes) {
        falcon_sd_read_chunk_t chunk = falcon_sd_read_chunk(
            offset, bytes, (uintptr_t)out, !T64_FALCON_SD_TEST_FS);
        uint32_t read_bytes = chunk.sectors * SD_CARD_SECTOR_BYTES;
        uint8_t *read_dst = sd_card_bounce;
        uint32_t read_start = TICKS_READ();
#if T64_FALCON_SD_TEST_FS
        uint32_t sector_start = offset - chunk.sector_offset;
        int rc = dfs_seek(s->rom, (int)sector_start, SEEK_SET) == DFS_ESUCCESS &&
            dfs_read(sd_card_bounce, 1, (int)read_bytes, s->rom) == (int)read_bytes ? 0 : -1;
#else
        uint32_t lba = T64_FALCON_SD_BASE_LBA + offset / SD_CARD_SECTOR_BYTES;
        read_dst = chunk.direct ? out : sd_card_bounce;
        if (chunk.direct) data_cache_hit_writeback_invalidate(read_dst, read_bytes);
        int rc = cart_card_rd_dram(read_dst, lba, chunk.sectors);
#endif
        raw_ticks += TICKS_READ() - read_start;
        if (rc != 0) {
            s->prof.sd_raw_ticks += raw_ticks;
            s->prof.sd_raw_bytes += read_bytes;
            return false;
        }
        data_cache_hit_invalidate(read_dst, read_bytes);
        s->prof.sd_raw_bytes += read_bytes;
        if (!chunk.direct) memcpy(out, sd_card_bounce + chunk.sector_offset, chunk.copy_bytes);
        offset += chunk.copy_bytes;
        out += chunk.copy_bytes;
        bytes -= chunk.copy_bytes;
    }
    s->prof.sd_raw_ticks += raw_ticks;
    return true;
}

static bool sd_card_read_bytes(sd_t *s, uint32_t offset, void *dst, uint32_t bytes)
{
    uint8_t *out = dst;
    uint64_t end = (uint64_t)offset + bytes;
    if (!sd_card_ready || !bytes || end > T64_FALCON_SD_PACK_BYTES) return false;
#if T64_FALCON_RESIDENT_BYTES
    if (offset < T64_FALCON_RESIDENT_BYTES) {
        uint32_t n = T64_FALCON_RESIDENT_BYTES - offset;
        if (n > bytes) n = bytes;
        if (!sd_resident_read(s, offset, out, n)) return false;
        offset += n; out += n; bytes -= n;
        if (!bytes) return true;
    }
#endif
    return sd_card_sd_read(s, offset, out, bytes);
}
#endif

#if !defined(T64_NATIVE_SMOL) && T64_FALCON_RING
static void sd_ring_pause(void);
static void sd_ring_resume(void);
static void sd_ring_publish_forward(sd_t *s);
static void sd_ring_publish_head(const uint32_t *chosen, uint32_t K);
#else
#define sd_ring_pause() ((void)0)
#define sd_ring_resume() ((void)0)
#define sd_ring_publish_forward(s) ((void)0)
#define sd_ring_publish_head(chosen, K) ((void)0)
#endif
#if T64_MODEL_HARDWARE_TELEMETRY && !defined(T64_NATIVE_SMOL)
static uint32_t sd_persist_checkpoint(t64_hw_stage_t stage, uint32_t current,
    uint32_t total, uint32_t detail);
#if T64_FALCON_STALL_DIAGNOSTICS
static uint32_t sd_diag_head_step;
#endif
#endif

static bool sd_rom_read(sd_t *s, uint32_t offset, void *dst, uint32_t bytes)
{
    sd_now64();
    uint32_t t0 = TICKS_READ();
    sd_ring_pause();
#if T64_FALCON_SD_BANK && !defined(T64_NATIVE_SMOL)
    bool ok = sd_card_read_bytes(s, offset, dst, bytes);
#else
    bool ok = dfs_seek(s->rom, (int)offset, SEEK_SET) == DFS_ESUCCESS &&
        dfs_read(dst, 1, (int)bytes, s->rom) == (int)bytes;
#endif
    sd_ring_resume();
    s->prof.dma += TICKS_READ() - t0;
    s->prof.bytes += bytes;
    return ok;
}

/* ---- weight streaming ----------------------------------------------------- */

/* Slabs are consumed in a fixed cyclic order: layer 0..29 (q,k,v,o,gate,up,down), then
 * the vocabulary head (tensor 0), then layer 0 again for the next token. The slab after
 * the one being computed is fetched in the background into the other buffer. */
static void sd_cursor_advance(const sd_t *s, sd_cursor_t *c)
{
    if (++c->slab < s->tensors[c->t].slab_count) return;
    c->slab = 0;
    c->t = c->t == 0 ? 1u : (c->t == SD_TENSORS - 1u ? 0u : c->t + 1u);
    if (c->t == 0) {
#if T64_FALCON_VOCAB_SHORTLIST
        /* Do not advance into tensor 0; sd_head_greedy handles its own shortlisting */
        return;
#else
        if (s->pin_slabs >= s->tensors[0].slab_count) c->t = 1u;
        else c->slab = s->pin_slabs;
#endif
    }
}

/* ---- interrupt-chained PI ring streamer (N64 only) ------------------------
 * The PI runs one DMA at a time; with a single prefetch in flight the cartridge bus idles whenever
 * the CPU is late issuing the next slab. Here the PI-completion interrupt itself issues the next
 * slab of the cyclic weight sequence into a byte ring, so the bus stays saturated while CPU and RSP
 * compute. The CPU only releases slabs (implicitly, on the next acquire). */
#if !defined(T64_NATIVE_SMOL) && T64_FALCON_RING
#define SD_RQ 64u
#define SD_DESC_QUEUE_CAP 512u
#define SD_PI_REG(o) (*(volatile uint32_t *)(0xA4600000u + (o)))

typedef struct {
    uint16_t t;
    uint16_t slab;
} sd_desc_t;

typedef enum {
    SD_SLOT_EMPTY = 0,
    SD_SLOT_ISSUED,
    SD_SLOT_COMPLETED,
    SD_SLOT_ACQUIRED,
    SD_SLOT_RELEASED
} sd_slot_state_t;

static struct {
    sd_t *s;
    uint8_t *base;
    uint32_t size, prod_off, used;
    uint32_t off[SD_RQ], len[SD_RQ], alloc[SD_RQ], t[SD_RQ], slab[SD_RQ];
    sd_slot_state_t slot_state[SD_RQ];
    volatile uint32_t issued, done, cons;
    volatile bool inflight, paused;
    bool held;
    sd_cursor_t cur;

    /* Bounded Descriptor Queue & Publication Barrier */
    sd_desc_t desc_q[SD_DESC_QUEUE_CAP];
    volatile uint32_t pub_head;
    volatile uint32_t pump_tail;

    /* PI Roofline Ledger */
    sd_pi_roofline_t total_roofline;
    uint32_t last_irq_tick;
    uint32_t dma_start_tick;
} sd_ring;

static void sd_ring_pump_one(void)
{
    if (sd_ring.paused || sd_ring.inflight) return;
#if !T64_FALCON_SD_BANK
    if (SD_PI_REG(0x10) & 3u) return;
#endif
    if (sd_ring.pump_tail == sd_ring.pub_head) return; /* publication barrier: no descriptors published */

    sd_t *s = sd_ring.s;
    sd_desc_t desc = sd_ring.desc_q[sd_ring.pump_tail % SD_DESC_QUEUE_CAP];
    const sd_tensor_t *T = &s->tensors[desc.t];
    uint32_t len = T->slab_bytes, waste = 0, off = sd_ring.prod_off;
    if (off + len > sd_ring.size) { waste = sd_ring.size - off; off = 0; }
    if (sd_ring.used + waste + len > sd_ring.size) return;

    uint32_t i = sd_ring.issued % SD_RQ;
    if (sd_ring.slot_state[i] != SD_SLOT_EMPTY && sd_ring.slot_state[i] != SD_SLOT_RELEASED) {
        return; /* ring slot not yet released */
    }

    sd_ring.off[i] = off; sd_ring.len[i] = len; sd_ring.alloc[i] = waste + len;
    sd_ring.t[i] = desc.t; sd_ring.slab[i] = desc.slab;
    sd_ring.slot_state[i] = SD_SLOT_ISSUED;
    sd_ring.used += waste + len;
    sd_ring.prod_off = off + len == sd_ring.size ? 0u : off + len;

    uint8_t *dst = sd_ring.base + off;
    data_cache_hit_invalidate(dst, len);
#if T64_FALCON_SD_BANK
    uint32_t read_start = TICKS_READ();
    bool ok = sd_card_read_bytes(s, T->offset + (uint32_t)desc.slab * T->slab_bytes,
        dst, len);
    if (!ok) {
        memset(dst, 0, len);
        s->io_failed = true;
        sd_log_err("sd_ring_read", ((uint32_t)desc.t << 16) | desc.slab);
    }
    uint32_t read_ticks = TICKS_READ() - read_start;
    ++sd_ring.pump_tail;
    ++sd_ring.issued;
    ++sd_ring.done;
    sd_ring.slot_state[i] = SD_SLOT_COMPLETED;
    sd_ring.total_roofline.desc_issued++;
    sd_ring.total_roofline.bytes_issued += len;
    sd_ring.total_roofline.desc_completed++;
    sd_ring.total_roofline.bytes_completed += len;
    sd_ring.total_roofline.dma_init_to_irq_ticks += read_ticks;
    s->prof.bytes += len;
#else
    SD_PI_REG(0x00) = (uint32_t)dst & 0x1FFFFFFFu;
    SD_PI_REG(0x04) = (sd_pi_base + T->offset + (uint32_t)desc.slab * T->slab_bytes) & 0x1FFFFFFFu;

    ++sd_ring.pump_tail;
    ++sd_ring.issued;
    sd_ring.inflight = true;

    uint32_t now = TICKS_READ();
    if (sd_ring.last_irq_tick != 0) {
        uint32_t idle = now - sd_ring.last_irq_tick;
        sd_ring.total_roofline.pi_idle_ticks += idle;
    }
    sd_ring.dma_start_tick = now;

    sd_ring.total_roofline.desc_issued++;
    sd_ring.total_roofline.bytes_issued += len;
    s->prof.bytes += len;

    SD_PI_REG(0x0C) = len - 1u; /* ROM -> RDRAM, starts the DMA */
#endif
}

static void sd_ring_pump(void)
{
#if T64_FALCON_SD_BANK
    while (!sd_ring.paused && !sd_ring.inflight) {
        uint32_t before = sd_ring.pump_tail;
        sd_ring_pump_one();
        if (sd_ring.pump_tail == before) break;
    }
#else
    sd_ring_pump_one();
#endif
}

static void sd_ring_irq(void)
{
    SD_PI_REG(0x10) = 2u; /* clear PI interrupt */
    if (sd_ring.inflight) {
        sd_ring.inflight = false;
        uint32_t i = sd_ring.done % SD_RQ;
        sd_ring.slot_state[i] = SD_SLOT_COMPLETED;
        uint32_t len = sd_ring.len[i];
        ++sd_ring.done;

        uint32_t now = TICKS_READ();
        uint32_t dma_dur = now - sd_ring.dma_start_tick;
        sd_ring.last_irq_tick = now;

        sd_ring.total_roofline.desc_completed++;
        sd_ring.total_roofline.bytes_completed += len;
        sd_ring.total_roofline.dma_init_to_irq_ticks += dma_dur;
#if T64_FALCON_FINE_PROFILE
        if (sd_ring.s) {
            sd_ring.s->prof.pi_dma_raw += dma_dur;
        }
#endif
    }
    sd_ring_pump();
}

static void sd_ring_init(sd_t *s, void *base, uint32_t size)
{
    sd_ring.s = s;
    sd_ring.base = base;
    sd_ring.size = size;
#if !T64_FALCON_SD_BANK
    register_PI_handler(sd_ring_irq);
    set_PI_interrupt(1);
#endif
}

static void sd_ring_pause(void)
{
    if (!sd_ring.s) return;
    disable_interrupts();
    sd_ring.paused = true;
    enable_interrupts();
    while (sd_ring.inflight) { }
    while (SD_PI_REG(0x10) & 3u) { }
}

static void sd_ring_resume(void)
{
    if (!sd_ring.s) return;
    disable_interrupts();
    sd_ring.paused = false;
#if !T64_FALCON_SD_BANK
    sd_ring_pump();
    enable_interrupts();
#else
    enable_interrupts();
    sd_ring_pump();
#endif
}

static void sd_ring_publish_forward(sd_t *s)
{
    disable_interrupts();
    for (uint32_t t = 1; t < SD_TENSORS; ++t) {
        uint32_t idx = sd_ring.pub_head % SD_DESC_QUEUE_CAP;
        sd_ring.desc_q[idx].t = (uint16_t)t;
        sd_ring.desc_q[idx].slab = 0;
        ++sd_ring.pub_head;
    }
#if !T64_FALCON_VOCAB_SHORTLIST
    for (uint32_t slab = s->pin_slabs; slab < s->tensors[0].slab_count; ++slab) {
        uint32_t idx = sd_ring.pub_head % SD_DESC_QUEUE_CAP;
        sd_ring.desc_q[idx].t = 0;
        sd_ring.desc_q[idx].slab = (uint16_t)slab;
        ++sd_ring.pub_head;
    }
#endif
    enable_interrupts();
    sd_ring_pump();
}

static void sd_ring_publish_head(const uint32_t *chosen, uint32_t K)
{
    disable_interrupts();
    for (uint32_t k = 0; k < K; ++k) {
        uint32_t idx = sd_ring.pub_head % SD_DESC_QUEUE_CAP;
        sd_ring.desc_q[idx].t = 0;
        sd_ring.desc_q[idx].slab = (uint16_t)chosen[k];
        ++sd_ring.pub_head;
    }
    enable_interrupts();
    sd_ring_pump();
}

static void sd_ring_reset(uint32_t tensor, uint32_t slab)
{
    sd_ring_pause();
    disable_interrupts();
    sd_ring.issued = sd_ring.done = sd_ring.cons = 0;
    sd_ring.prod_off = sd_ring.used = 0;
    sd_ring.pub_head = sd_ring.pump_tail = 0;
    for (uint32_t i = 0; i < SD_RQ; ++i) sd_ring.slot_state[i] = SD_SLOT_EMPTY;
    sd_ring.held = false;
    sd_ring.cur.t = tensor;
    sd_ring.cur.slab = slab;
    if (tensor != 0 || slab != 0) {
        sd_ring.desc_q[0].t = (uint16_t)tensor;
        sd_ring.desc_q[0].slab = (uint16_t)slab;
        sd_ring.pub_head = 1;
    }
    sd_ring.paused = false;
    enable_interrupts();
}

static const uint8_t *sd_slab_acquire(sd_t *s, uint32_t tensor, uint32_t slab)
{
    if (tensor == 0 && slab < s->pin_slabs)
        return s->pin + (size_t)slab * s->tensors[0].slab_bytes;
    sd_now64(); /* keeps the 64-bit tick extension from missing a 32-bit wrap */
    uint32_t t0 = TICKS_READ();
    disable_interrupts();
    if (sd_ring.held) {
        uint32_t prev = sd_ring.cons % SD_RQ;
        sd_ring.slot_state[prev] = SD_SLOT_RELEASED;
        sd_ring.used -= sd_ring.alloc[prev];
        ++sd_ring.cons;
        sd_ring.held = false;
    }
    bool match = sd_ring.cons < sd_ring.issued
        ? (sd_ring.t[sd_ring.cons % SD_RQ] == tensor && sd_ring.slab[sd_ring.cons % SD_RQ] == slab)
        : (sd_ring.pump_tail < sd_ring.pub_head &&
           sd_ring.desc_q[sd_ring.pump_tail % SD_DESC_QUEUE_CAP].t == tensor &&
           sd_ring.desc_q[sd_ring.pump_tail % SD_DESC_QUEUE_CAP].slab == slab);
    enable_interrupts();
    if (!match) {
        disable_interrupts();
        uint32_t disc_desc = sd_ring.issued - sd_ring.cons;
        uint32_t disc_bytes = 0;
        for (uint32_t d = sd_ring.cons; d < sd_ring.issued; ++d) {
            disc_bytes += sd_ring.len[d % SD_RQ];
        }
        sd_ring.total_roofline.desc_discarded += disc_desc;
        sd_ring.total_roofline.bytes_discarded += disc_bytes;
        sd_ring.total_roofline.reset_count++;
        enable_interrupts();
        sd_ring_reset(tensor, slab);
    }
    disable_interrupts();
#if !T64_FALCON_SD_BANK
    sd_ring_pump();
    enable_interrupts();
#else
    enable_interrupts();
    sd_ring_pump();
#endif
    while (sd_ring.done <= sd_ring.cons) { }
    uint32_t curr = sd_ring.cons % SD_RQ;
    sd_ring.slot_state[curr] = SD_SLOT_ACQUIRED;
    sd_ring.held = true;

    sd_ring.total_roofline.desc_consumed++;
    sd_ring.total_roofline.bytes_consumed += sd_ring.len[curr];

    uint32_t wait_ticks = TICKS_READ() - t0;
    s->prof.dma += wait_ticks;
#if T64_FALCON_FINE_PROFILE
    s->prof.pi_wait += wait_ticks;
#endif
    return sd_ring.base + sd_ring.off[curr];
}
#else
static void sd_fetch_start(sd_t *s, uint32_t buf)
{
    const sd_tensor_t *T = &s->tensors[s->fetch.t];
#if T64_FALCON_SD_BANK && !defined(T64_NATIVE_SMOL)
    if (!sd_rom_read(s, T->offset + s->fetch.slab * T->slab_bytes,
            s->slab[buf], T->slab_bytes)) {
        memset(s->slab[buf], 0, T->slab_bytes);
        s->io_failed = true;
    }
#else
    sd_stream_begin(s->slab[buf], T->offset + s->fetch.slab * T->slab_bytes, T->slab_bytes);
    s->prof.bytes += T->slab_bytes;
#endif
    s->ready = buf;
    s->streaming = true;
}

#if T64_FALCON_VOCAB_SHORTLIST
static void sd_fetch_start_explicit(sd_t *s, uint32_t tensor, uint32_t slab, uint32_t buf)
{
    const sd_tensor_t *T = &s->tensors[tensor];
#if T64_FALCON_SD_BANK && !defined(T64_NATIVE_SMOL)
    if (!sd_rom_read(s, T->offset + slab * T->slab_bytes, s->slab[buf], T->slab_bytes)) {
        memset(s->slab[buf], 0, T->slab_bytes);
        s->io_failed = true;
    }
#else
    sd_stream_begin(s->slab[buf], T->offset + slab * T->slab_bytes, T->slab_bytes);
    s->prof.bytes += T->slab_bytes;
#endif
    s->ready = buf;
    s->streaming = true;
    s->fetch.t = tensor;
    s->fetch.slab = slab;
}
#endif

#if SD_ASYNC_ACTIVE
static bool sd_pa_wait(sd_t *s)
{
    uint32_t t0 = TICKS_READ();
    uint32_t last = t0;
    uint8_t ph_old = sd_acct_set(PH_SDW);
    while (!sd_pa.ready && !sd_pa.failed) {
        bool pi = sd_pa.dma;
        sd_stage_pump();
        uint32_t now = TICKS_READ();
        if (pi) s->prof.sdram_ticks += now - last; else { s->prof.sd_raw_ticks += now - last; s->prof.w_ticks += now - last; }
        last = now;
        if ((uint32_t)(now - t0) > 4u * (uint32_t)TICKS_PER_SECOND) sd_pa.failed = true;
    }
    sd_acct_set(ph_old);
    return sd_pa.ready;
}

/* Split an oversized W8 slab along whole groups. Code and metadata are
 * separate contiguous regions on disk; each part must fit a half-slab. */
static uint32_t sd_w8_split_groups(const sd_tensor_t *T)
{
    uint32_t groups = T->cols / SD_GROUP, first = groups / 2u;
    uint32_t group_bytes = T->slab_rows * 32u;
    if (T->slab_bytes <= sd_pa_cap || !first ||
        first * group_bytes > sd_pa_cap || (groups - first) * group_bytes > sd_pa_cap ||
        groups * T->slab_rows * 4u > sd_pa_cap) return 0;
    return first;
}

static void sd_pa_begin(uint32_t off, uint32_t bytes, uint32_t bi)
{
    sd_acct_tick();
    sd_pa.off = off;
    sd_pa.bytes = bytes;
    sd_pa.out = sd_pa_buf[bi];
    sd_pa.buf = bi;
    sd_pa.done = 0;
    sd_pa.ready = sd_pa.failed = sd_pa.dma = false;
    sd_pa.active = sd_pf.armed && bytes <= sd_pa_cap &&
        (off & 15u) == 0 && (bytes & 15u) == 0 && ((uintptr_t)sd_pa.out & 15u) == 0;
    sd_pa_look = (off + bytes) / SD_CARD_SECTOR_BYTES;
    if (sd_pa.active) sd_stage_pump();
}

static uint32_t sd_pa_take(sd_t *s, uint32_t off, uint32_t bytes, uint32_t fallback)
{
    SD_SCHED_CONSUME(off);
    sd_acct_tick();
    if (sd_pa.active && sd_pa.off == off && sd_pa.bytes == bytes && sd_pa_wait(s)) {
        uint32_t bi = sd_pa.buf;
        sd_pa.active = sd_pa.ready = false;
        return bi;
    }
    sd_pa_cancel();
    if (!sd_rom_read(s, off, sd_pa_buf[fallback], bytes)) {
        memset(sd_pa_buf[fallback], 0, bytes);
        s->io_failed = true;
    }
    return fallback;
}

static void sd_w8_prefetch_next(sd_t *s, uint32_t tensor, uint32_t slab, uint32_t bi)
{
    sd_cursor_t c = { tensor, slab };
    sd_cursor_advance(s, &c);
    const sd_tensor_t *N = &s->tensors[c.t];
    uint32_t split = sd_w8_split_groups(N);
    /* Only the full, unpinned head below consumes split head slabs. */
    if (c.t == 0 && split && (T64_FALCON_VOCAB_SHORTLIST || T64_LOOKAHEAD_HEAD || s->pin_slabs)) return;
    uint32_t bytes = split ? split * N->slab_rows * 32u : N->slab_bytes;
    if (!(c.t == 0 && c.slab < s->pin_slabs) && bytes <= sd_pa_cap)
        sd_pa_begin(N->offset + c.slab * N->slab_bytes, bytes, bi);
}

#if SD_EARLY_K_ACTIVE
/* The in_proj RSP and CPU epilogue have both returned before Mamba begins,
 * releasing its half-slot. Q is prefetched into the OTHER half-slot already.
 * Move only the immediately known K request to that freed slot, with Q held
 * immutably until its consumer begins. Never reuse the held Q buffer for PI. */
static void sd_early_k_maybe_start(void)
{
    if (!sd_early_k.window || sd_early_k.held ||
        !sd_pa.active || !sd_pa.ready || sd_pa.failed ||
        sd_pa.off != sd_early_k.qoff || sd_pa.bytes != sd_early_k.qbytes ||
        sd_pa.buf >= 2u) return;
    const uint32_t qbuf = sd_pa.buf;
    sd_early_k.held = true;
    sd_early_k.qbuf = qbuf;
    sd_early_k.window = false; /* disarm before sd_pa_begin pumps recursively */
    sd_pa.active = sd_pa.dma = sd_pa.ready = false;
    sd_pa_begin(sd_early_k.koff, sd_early_k.kbytes, qbuf ^ 1u);
    if (sd_pa.active) ++sd_early_k.starts;
    else ++sd_early_k.fallback; /* Q is held; K will use the standard prefetch */
}
static void sd_early_k_mamba_begin(const sd_t *s, uint32_t layer)
{
    sd_early_k.window = false;
    if (layer >= SD_LAYERS || sd_early_k.held || !sd_pa.active) return;
    /* Tensor enum/function appear later in this translation unit:
     * by bank layout, in_proj=1+9*L, Q=2+9*L, K=3+9*L. */
    const uint32_t base = 1u + layer * SD_PER_LAYER;
    const sd_tensor_t *q = &s->tensors[base + 1u];
    const sd_tensor_t *k = &s->tensors[base + 2u];
    if (q->slab_count != 1u || k->slab_count != 1u ||
        q->slab_bytes > sd_pa_cap || k->slab_bytes > sd_pa_cap ||
        sd_pa.off != q->offset || sd_pa.bytes != q->slab_bytes ||
        (q->offset & 15u) || (k->offset & 15u)) return;
    sd_early_k.qoff = q->offset;
    sd_early_k.qbytes = q->slab_bytes;
    sd_early_k.koff = k->offset;
    sd_early_k.kbytes = k->slab_bytes;
    sd_early_k.window = true;
    if (sd_pa.ready) sd_early_k_maybe_start();
}
static void sd_early_k_mamba_end(void) { sd_early_k.window = false; }
#endif

/* W8 slabs in cyclic bank order; the slab after this one is already copying into the other buffer
 * while the caller computes on this one. A wrong guess just drops the request. */
static const uint8_t *sd_w8_acquire_async(sd_t *s, uint32_t tensor, uint32_t slab)
{
    const sd_tensor_t *T = &s->tensors[tensor];
    uint32_t off = T->offset + slab * T->slab_bytes, bi;
    SD_SCHED_CONSUME(off);
    sd_acct_tick();
#if SD_EARLY_K_ACTIVE
    if (sd_early_k.held && sd_early_k.qoff == off &&
        sd_early_k.qbytes == T->slab_bytes) {
        bi = sd_early_k.qbuf;
        sd_early_k.held = false;
        sd_pa_cur = bi;
        ++sd_early_k.hits;
        /* The old in_proj slot now holds K, so do NOT issue a duplicate K. */
        if (!(sd_pa.active && sd_pa.off == sd_early_k.koff &&
              sd_pa.bytes == sd_early_k.kbytes))
            sd_w8_prefetch_next(s, tensor, slab, bi ^ 1u);
        return sd_pa_buf[bi];
    }
    if (sd_early_k.held) {
        /* Unexpected cursor: release both and take the existing sync path. */
        sd_pa_cancel();
        sd_early_k.held = false;
        ++sd_early_k.fallback;
    }
#endif
    if (sd_pa.active && sd_pa.off == off && sd_pa.bytes == T->slab_bytes && sd_pa_wait(s)) {
        bi = sd_pa.buf;
        sd_pa.active = sd_pa.ready = false;
    } else {
        bool was = sd_pa.active, f = sd_pa.failed;
        uint32_t po = sd_pa.off;
        sd_pa_cancel();
        bi = 0u;
        if (was) debugf("T64BENCH,PA_MISS,t=%" PRIu32 ",slab=%" PRIu32 ",off=%" PRIu32 ",pa_off=%" PRIu32 ",failed=%d\n", tensor, slab, off, po, (int)f);
        if (!sd_rom_read(s, off, sd_pa_buf[bi], T->slab_bytes)) {
            debugf("T64BENCH,PA_SYNC_FAIL,t=%" PRIu32 ",slab=%" PRIu32 ",off=%" PRIu32 ",bytes=%" PRIu32 "\n", tensor, slab, off, T->slab_bytes);
            memset(sd_pa_buf[bi], 0, T->slab_bytes);
            s->io_failed = true;
        }
    }
    sd_pa_cur = bi;
    if (T->slab_bytes <= sd_pa_cap) sd_w8_prefetch_next(s, tensor, slab, bi ^ 1u);
    return sd_pa_buf[bi];
}
#endif

static const uint8_t *sd_slab_acquire(sd_t *s, uint32_t tensor, uint32_t slab)
{
    if (tensor == 0 && slab < s->pin_slabs)
        return s->pin + (size_t)slab * s->tensors[0].slab_bytes;
#if SD_ASYNC_ACTIVE
    return sd_w8_acquire_async(s, tensor, slab);
#elif T64_FALCON_W8
    const sd_tensor_t *T = &s->tensors[tensor];
    if (!sd_rom_read(s, T->offset + slab * T->slab_bytes, s->slab[0], T->slab_bytes)) {
        memset(s->slab[0], 0, T->slab_bytes);
        s->io_failed = true;
    }
    return s->slab[0];
#elif T64_FALCON_SD_BANK && !defined(T64_NATIVE_SMOL)
    /* SD-bank reads are synchronous; never wait on or start the ROM PI DMA path. */
    const sd_tensor_t *T = &s->tensors[tensor];
    if (!sd_rom_read(s, T->offset + slab * T->slab_bytes, s->slab[0], T->slab_bytes)) {
        memset(s->slab[0], 0, T->slab_bytes);
        s->io_failed = true;
    }
    return s->slab[0];
#else
    sd_now64(); /* keeps the 64-bit tick extension from missing a 32-bit wrap */
    uint32_t t0 = TICKS_READ();
    if (s->streaming && (s->fetch.t != tensor || s->fetch.slab != slab)) {
        sd_stream_wait();       /* out-of-order request: drop the prefetch */
        s->streaming = false;
    }
    if (!s->streaming) {
        s->fetch.t = tensor;
        s->fetch.slab = slab;
        sd_fetch_start(s, 0);
    }
    uint32_t cur = s->ready;
    sd_stream_wait();
    s->prof.dma += TICKS_READ() - t0;
    sd_cursor_advance(s, &s->fetch);
#if T64_FALCON_VOCAB_SHORTLIST
    if (s->fetch.t == 0) {
        s->streaming = false;
    } else {
        sd_fetch_start(s, cur ^ 1u);
    }
#else
    sd_fetch_start(s, cur ^ 1u);
#endif
    return s->slab[cur];
#endif
}

#endif

/* ---- tensors ------------------------------------------------------------ */

static const sd_tensor_t *sd_tensor(const sd_t *s, uint32_t layer, uint32_t which)
{
    return &s->tensors[1u + layer * SD_PER_LAYER + which];
}

enum { SD_IN = 0, SD_Q, SD_K, SD_V, SD_O, SD_OUT, SD_GATE, SD_UP, SD_DOWN };

/* Correctly rounded binary32 division, independent of host/MIPS FPU divide. */
static float sd_div_rne(float a, float b)
{
    uint32_t ab, bb;
    memcpy(&ab, &a, sizeof(ab));
    memcpy(&bb, &b, sizeof(bb));
    uint32_t ae = (ab >> 23) & 0xffu, be = (bb >> 23) & 0xffu;
    if (ae == 0u || ae == 0xffu || be == 0u || be == 0xffu) {
        return a / b;
    }

    uint32_t numerator_sig = 0x800000u | (ab & 0x7fffffu);
    uint32_t denominator_sig = 0x800000u | (bb & 0x7fffffu);
    int32_t result_exponent = (int32_t)ae - (int32_t)be;
    uint32_t shift = 23u;
    if (numerator_sig < denominator_sig) {
        --result_exponent;
        shift = 24u;
    }

    uint32_t quotient = 0, remainder = 0;
    for (int32_t bit = 47; bit >= 0; --bit) {
        uint32_t numerator_bit = bit >= (int32_t)shift
            ? (numerator_sig >> (bit - (int32_t)shift)) & 1u : 0u;
        remainder = (remainder << 1) | numerator_bit;
        quotient <<= 1;
        if (remainder >= denominator_sig) {
            remainder -= denominator_sig;
            quotient |= 1u;
        }
    }
    uint32_t twice_remainder = remainder << 1;
    if (twice_remainder > denominator_sig ||
        (twice_remainder == denominator_sig && (quotient & 1u) != 0u)) {
        ++quotient;
    }
    if (quotient == (1u << 24)) {
        quotient >>= 1;
        ++result_exponent;
    }
    if (result_exponent < -126 || result_exponent > 127) return a / b;
    uint32_t result = ((ab ^ bb) & 0x80000000u) |
        ((uint32_t)(result_exponent + 127) << 23) |
        (quotient & 0x7fffffu);
    float result_float;
    memcpy(&result_float, &result, sizeof(result_float));
    return result_float;
}

static void sd_quantize(sd_t *s, const float *x, uint32_t cols, uint32_t p)
{
    uint32_t t0 = TICKS_READ();
    float max_abs = 0.0f;
    for (uint32_t c = 0; c < cols; ++c) {
        if ((c & 127u) == 0u) sd_stage_pump(); /* retire PI in the CPU quantization scan */
        float a = fabsf(x[c]);
        if (a > max_abs) max_abs = a;
    }
    /* W8 LPV shifts codes by 8; leave four headroom bits so the tied
     * 512-column head and g32 body do not routinely wrap the 32-bit readout. */
    const int32_t qmax = T64_FALCON_W8 ? 2047 : 32767;
    float scale = max_abs == 0.0f ? 1.0f : sd_div_rne(max_abs, (float)qmax);
    float inverse = sd_div_rne(1.0f, scale);
    int16_t *a = s->act + (size_t)p * cols;
    uint32_t groups = cols / SD_GROUP;
    for (uint32_t g = 0; g < groups; ++g) {
        if ((g & 3u) == 0u) sd_stage_pump(); /* once per four 32-wide groups */
        int32_t sum = 0;
        for (uint32_t c = 0; c < SD_GROUP; ++c) {
            long r = lrintf(x[g * SD_GROUP + c] * inverse);
            if (r > qmax) r = qmax;
            if (r < -qmax) r = -qmax;
            a[g * SD_GROUP + c] = (int16_t)r;
            sum += (int32_t)r;
        }
        s->gsum[(size_t)p * SD_MAX_GROUPS + g] = sum;
#if T64_FALCON_EPI_OPT
        s->gsum_f32[(size_t)p * SD_MAX_GROUPS + g] = (float)sum;
#endif
    }
#if T64_FALCON_CACHED_ACT
    sd_writeback(a, cols * sizeof(int16_t));
#endif
    s->ascale[p] = scale;
    s->prof.quant += TICKS_READ() - t0;
}

#if T64_FALCON_EPI_OPT
static void sd_gemv_epilogue_core(sd_t *s, const sd_tensor_t *T, uint32_t slab_idx,
    const uint32_t * restrict meta,
    const uint16_t * restrict dg_base,
    const float * restrict gs,
    const int32_t * restrict gsum_i32,
    float ascale, uint32_t S, uint32_t groups,
    float * restrict out)
{
#if T64_EVAL_HOOKS
    if (s_active_epilogue_mode > 0) {
        sd_eval_dispatch_epilogue(meta, dg_base, s ? s->gsum : NULL, ascale, S, groups, out);
        return;
    }
#endif
#if T64_FALCON_RSP_EPI_B1
    if (s && s->epi_b1_out && s->tile_exp && s->tensor_tile_offsets) {
        uint32_t t_idx = T ? (uint32_t)(T - s->tensors) : 0;
        uint32_t tile_start = s->tensor_tile_offsets[t_idx] + slab_idx * (S / 8u);

#if defined(N64) || defined(__N64__)
        if (gsum_i32) {
            sd_writeback((void *)gsum_i32, groups * sizeof(int32_t));
        }
        epilogue_b1_submit(dg_base, meta, gsum_i32, s->epi_b1_out, S, groups);
        rspq_wait();
        sd_invalidate(s->epi_b1_out, (S / 8u) * 96u);
#else
        for (uint32_t tile = 0; tile < S / 8u; ++tile) {
            uint16_t *tile_out_u16 = (uint16_t *)(s->epi_b1_out + tile * 96u);
            int16_t  *tile_out_s16 = (int16_t  *)(s->epi_b1_out + tile * 96u);

            for (uint32_t i = 0; i < 8u; ++i) {
                uint32_t r = tile * 8u + i;
                int64_t sum_dot = 0;
                int64_t sum_bias = 0;
                const uint32_t *mg = meta + r;
                const uint16_t *dg = dg_base + (size_t)(r >> 3) * 16u + i;

                for (uint32_t g = 0; g < groups; ++g) {
                    uint32_t mw = SD_META(mg[0]);
                    int16_t q_sc = (int16_t)(mw >> 16);
                    int16_t q_bi = (int16_t)(mw & 0xFFFFu);
                    int32_t dot = (int32_t)(((uint32_t)dg[8] << 16) | dg[0]);
                    int32_t gs_val = gsum_i32 ? gsum_i32[g] : 0;

                    sum_dot += (int64_t)dot * (int64_t)q_sc;
                    sum_bias += (int64_t)gs_val * (int64_t)q_bi;

                    mg += S;
                    dg += (size_t)S * 2u;
                }

                tile_out_u16[0 + i]  = (uint16_t)(sum_dot & 0xFFFF);
                tile_out_u16[8 + i]  = (uint16_t)((sum_dot >> 16) & 0xFFFF);
                tile_out_s16[16 + i] = (int16_t)(sum_dot >> 32);

                tile_out_u16[24 + i] = (uint16_t)(sum_bias & 0xFFFF);
                tile_out_u16[32 + i] = (uint16_t)((sum_bias >> 16) & 0xFFFF);
                tile_out_s16[40 + i] = (int16_t)(sum_bias >> 32);
            }
        }
#endif

        for (uint32_t tile = 0; tile < S / 8u; ++tile) {
            uint32_t exp_word = SD_META(s->tile_exp[tile_start + tile]);
            int16_t e_sc = (int16_t)(exp_word >> 16);
            int16_t e_bi = (int16_t)(exp_word & 0xFFFF);
            float f_sc = ldexpf(ascale, (int)e_sc - 14);
            float f_bi = ldexpf(ascale, (int)e_bi - 14);

            const uint16_t *out_u16 = (const uint16_t *)(s->epi_b1_out + tile * 96u);
            const int16_t  *out_s16 = (const int16_t  *)(s->epi_b1_out + tile * 96u);

            for (uint32_t i = 0; i < 8u; ++i) {
                uint16_t dlo = out_u16[0 + i];
                uint16_t dmd = out_u16[8 + i];
                int16_t  dhi = out_s16[16 + i];
                int64_t acc_dot = ((int64_t)dhi << 32) | ((uint64_t)dmd << 16) | (uint64_t)dlo;

                uint16_t blo = out_u16[24 + i];
                uint16_t bmd = out_u16[32 + i];
                int16_t  bhi = out_s16[40 + i];
                int64_t acc_bias = ((int64_t)bhi << 32) | ((uint64_t)bmd << 16) | (uint64_t)blo;
                out[tile * 8u + i] = (float)acc_dot * f_sc + (float)acc_bias * f_bi;
            }
        }
        return;
    }
#endif
    const size_t dg_stride = (size_t)S * 2u;
    for (uint32_t r0 = 0; r0 < S; r0 += 8) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

        const size_t r_blk = (size_t)(r0 >> 3) * 16u;
        const uint32_t * restrict mg = meta + r0;
        const uint16_t * restrict dg = dg_base + r_blk;

        for (uint32_t g = 0; g < groups; ++g) {
            const float gsum = gs[g];

            int32_t dot0 = (int32_t)(((uint32_t)dg[8 + 0] << 16) | dg[0]);
            int32_t dot1 = (int32_t)(((uint32_t)dg[8 + 1] << 16) | dg[1]);
            int32_t dot2 = (int32_t)(((uint32_t)dg[8 + 2] << 16) | dg[2]);
            int32_t dot3 = (int32_t)(((uint32_t)dg[8 + 3] << 16) | dg[3]);
            int32_t dot4 = (int32_t)(((uint32_t)dg[8 + 4] << 16) | dg[4]);
            int32_t dot5 = (int32_t)(((uint32_t)dg[8 + 5] << 16) | dg[5]);
            int32_t dot6 = (int32_t)(((uint32_t)dg[8 + 6] << 16) | dg[6]);
            int32_t dot7 = (int32_t)(((uint32_t)dg[8 + 7] << 16) | dg[7]);

            uint32_t m0 = SD_META(mg[0]);
            uint32_t m1 = SD_META(mg[1]);
            uint32_t m2 = SD_META(mg[2]);
            uint32_t m3 = SD_META(mg[3]);
            uint32_t m4 = SD_META(mg[4]);
            uint32_t m5 = SD_META(mg[5]);
            uint32_t m6 = SD_META(mg[6]);
            uint32_t m7 = SD_META(mg[7]);

            float s0 = sd_bits_f32(m0 & 0xFFFF0000u), b0 = sd_bits_f32(m0 << 16);
            float s1 = sd_bits_f32(m1 & 0xFFFF0000u), b1 = sd_bits_f32(m1 << 16);
            float s2 = sd_bits_f32(m2 & 0xFFFF0000u), b2 = sd_bits_f32(m2 << 16);
            float s3 = sd_bits_f32(m3 & 0xFFFF0000u), b3 = sd_bits_f32(m3 << 16);
            float s4 = sd_bits_f32(m4 & 0xFFFF0000u), b4 = sd_bits_f32(m4 << 16);
            float s5 = sd_bits_f32(m5 & 0xFFFF0000u), b5 = sd_bits_f32(m5 << 16);
            float s6 = sd_bits_f32(m6 & 0xFFFF0000u), b6 = sd_bits_f32(m6 << 16);
            float s7 = sd_bits_f32(m7 & 0xFFFF0000u), b7 = sd_bits_f32(m7 << 16);

            acc0 += s0 * (float)dot0 + b0 * gsum;
            acc1 += s1 * (float)dot1 + b1 * gsum;
            acc2 += s2 * (float)dot2 + b2 * gsum;
            acc3 += s3 * (float)dot3 + b3 * gsum;
            acc4 += s4 * (float)dot4 + b4 * gsum;
            acc5 += s5 * (float)dot5 + b5 * gsum;
            acc6 += s6 * (float)dot6 + b6 * gsum;
            acc7 += s7 * (float)dot7 + b7 * gsum;

            mg += S;
            dg += dg_stride;
        }

        out[r0 + 0] = acc0 * ascale;
        out[r0 + 1] = acc1 * ascale;
        out[r0 + 2] = acc2 * ascale;
        out[r0 + 3] = acc3 * ascale;
        out[r0 + 4] = acc4 * ascale;
        out[r0 + 5] = acc5 * ascale;
        out[r0 + 6] = acc6 * ascale;
        out[r0 + 7] = acc7 * ascale;
    }
}
#else
static void sd_gemv_epilogue_core(sd_t *s, const sd_tensor_t *T, uint32_t slab_idx,
    const uint32_t *meta, const uint16_t *dg_base,
    const float *gs_f32,
    const int32_t *gsum_i32,
    float ascale, uint32_t S, uint32_t groups,
    float *out)
{
    (void)T; (void)slab_idx; (void)gs_f32;
#if T64_EVAL_HOOKS
    if (s_active_epilogue_mode > 0) {
        sd_eval_dispatch_epilogue(meta, dg_base, gsum_i32, ascale, S, groups, out);
        return;
    }
#endif
    for (uint32_t r0 = 0; r0 < S; r0 += SD_EPI_TILE) {
        float acc[SD_EPI_TILE];
        for (uint32_t i = 0; i < SD_EPI_TILE; ++i) acc[i] = 0.0f;
        for (uint32_t g = 0; g < groups; ++g) {
            const uint32_t *mg = meta + (size_t)g * S + r0;
            const uint16_t *dg = dg_base + (size_t)g * S * 2u + (size_t)(r0 >> 3) * 16u;
            const float gsum = (float)gsum_i32[g];
            for (uint32_t i = 0; i < SD_EPI_TILE; i += 8) {
                int32_t dot0 = (int32_t)(((uint32_t)dg[8 + 0] << 16) | dg[0]);
                int32_t dot1 = (int32_t)(((uint32_t)dg[8 + 1] << 16) | dg[1]);
                int32_t dot2 = (int32_t)(((uint32_t)dg[8 + 2] << 16) | dg[2]);
                int32_t dot3 = (int32_t)(((uint32_t)dg[8 + 3] << 16) | dg[3]);
                int32_t dot4 = (int32_t)(((uint32_t)dg[8 + 4] << 16) | dg[4]);
                int32_t dot5 = (int32_t)(((uint32_t)dg[8 + 5] << 16) | dg[5]);
                int32_t dot6 = (int32_t)(((uint32_t)dg[8 + 6] << 16) | dg[6]);
                int32_t dot7 = (int32_t)(((uint32_t)dg[8 + 7] << 16) | dg[7]);

                uint32_t m0 = SD_META(mg[i + 0]);
                uint32_t m1 = SD_META(mg[i + 1]);
                uint32_t m2 = SD_META(mg[i + 2]);
                uint32_t m3 = SD_META(mg[i + 3]);
                uint32_t m4 = SD_META(mg[i + 4]);
                uint32_t m5 = SD_META(mg[i + 5]);
                uint32_t m6 = SD_META(mg[i + 6]);
                uint32_t m7 = SD_META(mg[i + 7]);

                float s0 = sd_bits_f32(m0 & 0xFFFF0000u), b0 = sd_bits_f32(m0 << 16);
                float s1 = sd_bits_f32(m1 & 0xFFFF0000u), b1 = sd_bits_f32(m1 << 16);
                float s2 = sd_bits_f32(m2 & 0xFFFF0000u), b2 = sd_bits_f32(m2 << 16);
                float s3 = sd_bits_f32(m3 & 0xFFFF0000u), b3 = sd_bits_f32(m3 << 16);
                float s4 = sd_bits_f32(m4 & 0xFFFF0000u), b4 = sd_bits_f32(m4 << 16);
                float s5 = sd_bits_f32(m5 & 0xFFFF0000u), b5 = sd_bits_f32(m5 << 16);
                float s6 = sd_bits_f32(m6 & 0xFFFF0000u), b6 = sd_bits_f32(m6 << 16);
                float s7 = sd_bits_f32(m7 & 0xFFFF0000u), b7 = sd_bits_f32(m7 << 16);

                acc[i + 0] += s0 * (float)dot0 + b0 * gsum;
                acc[i + 1] += s1 * (float)dot1 + b1 * gsum;
                acc[i + 2] += s2 * (float)dot2 + b2 * gsum;
                acc[i + 3] += s3 * (float)dot3 + b3 * gsum;
                acc[i + 4] += s4 * (float)dot4 + b4 * gsum;
                acc[i + 5] += s5 * (float)dot5 + b5 * gsum;
                acc[i + 6] += s6 * (float)dot6 + b6 * gsum;
                acc[i + 7] += s7 * (float)dot7 + b7 * gsum;

                dg += 16;
            }
        }
        for (uint32_t i = 0; i < SD_EPI_TILE; ++i) out[r0 + i] = acc[i] * ascale;
    }
}
#endif

#if T64_ANY_LOOKAHEAD
static sd_syncpoint_t sd_gemv_slab_submit_async(sd_t *s, const sd_tensor_t *T,
    const uint8_t *slab, uint32_t p, uint32_t buf_idx)
{
    const uint32_t S = T->slab_rows, groups = T->cols / SD_GROUP;
    const int16_t *a = s->act + (size_t)p * T->cols;
    uint16_t *dots_dst = s->dots + (size_t)buf_idx * SD_DOTS * 2u;
    uint32_t t0 = TICKS_READ();
    for (uint32_t g = 0; g < groups; ++g)
        sd_gemv_submit(slab + (size_t)g * S * 32u, a + g * SD_GROUP,
            dots_dst + (size_t)g * S * 2u, S);
    sd_syncpoint_t sync = sd_gemv_sync_create();
    s->prof.rsp += TICKS_READ() - t0;
    return sync;
}

static void sd_gemv_slab_finish_async(sd_t *s, const sd_tensor_t *T, uint32_t slab_idx,
    const uint32_t *meta, uint32_t p, uint32_t buf_idx, sd_syncpoint_t sync, float *out)
{
    const uint32_t S = T->slab_rows, groups = T->cols / SD_GROUP;
    uint16_t *dots_dst = s->dots + (size_t)buf_idx * SD_DOTS * 2u;
    uint32_t t0 = TICKS_READ();
    sd_gemv_sync_wait(sync);
#if T64_FALCON_FINE_PROFILE
    uint32_t t_inv = TICKS_READ();
    sd_invalidate(dots_dst, (size_t)groups * S * 4u);
    s->prof.epi_inval += TICKS_READ() - t_inv;
#else
    sd_invalidate(dots_dst, (size_t)groups * S * 4u);
#endif
    s->prof.rsp += TICKS_READ() - t0;

    uint32_t t1 = TICKS_READ();
#if T64_FALCON_EPI_OPT
    const float *gs = s->gsum_f32 + (size_t)p * SD_MAX_GROUPS;
#else
    const float *gs = NULL;
#endif
    const int32_t *gsum_i32 = s->gsum + (size_t)p * SD_MAX_GROUPS;
    const float ascale = s->ascale[p];
    sd_gemv_epilogue_core(s, T, slab_idx, meta, dots_dst, gs, gsum_i32, ascale, S, groups, out);
    s->prof.epi += TICKS_READ() - t1;
}
#endif

/* One quantized activation vector times one resident slab -> out[slab_rows]. The RSP
 * returns exact int32 dots of unsigned 4-bit codes against the activation, split into
 * lo/hi 16-bit planes per 8-row block; weight = scale * code + bias per group. */
static void sd_gemv_slab(sd_t *s, const sd_tensor_t *T, const uint8_t *slab,
    uint32_t slab_idx, uint32_t p, float *out)
{
#if T64_FALCON_W8
    (void)slab_idx;
    bool head = T == &s->tensors[0];
#if T64_FALCON_W8_RSP
    {
        const uint32_t S = T->slab_rows, groups = T->cols / SD_GROUP;
        const int16_t *a = s->act + (size_t)p * T->cols;
        int32_t *dots = (int32_t *)s->dots;
        uint32_t t0 = TICKS_READ();
        /* The slab may carry CPU-written (bounce) bytes: make RDRAM current for the RSP DMA. */
        data_cache_hit_writeback((void *)slab, T->code_bytes);
        for (uint32_t g = 0; g < groups; ++g)
            gemv_w8_submit(slab + (size_t)g * S * 32u, a + g * SD_GROUP, dots + (size_t)g * S, S);
#if SD_STAGE_ACTIVE
        {
            rspq_syncpoint_t sp = rspq_syncpoint_new();
            rspq_flush(); /* check() never flushes: without this the RSP may not see the queued commands */
            uint8_t ph_old = sd_acct_set(PH_RSP);
            sd_stage_pump();
            while (!rspq_syncpoint_check(sp)) sd_stage_pump();
            sd_acct_set(PH_EPI);
            (void)ph_old;
        }
#else
        rspq_wait();
#endif
        data_cache_hit_invalidate(dots, (size_t)groups * S * sizeof(int32_t));
        uint32_t t1 = TICKS_READ();
        s->prof.rsp += t1 - t0;
#if SD_STAGE_ACTIVE
        sd_stage_pump();
#endif
        if (!falcon_w8_gemv_dots(slab, S, T->cols, dots, s->ascale[p], head, out)) {
            s->io_failed = true;
            return;
        }
#if SD_STAGE_ACTIVE
        sd_stage_pump();
#endif
        s->prof.epi += TICKS_READ() - t1;
        sd_acct_set(PH_OTHER);
        if (head) for (uint32_t r = 0; r < S; ++r) out[r] *= 0.078125f;
        return;
    }
#endif
    if (!falcon_w8_gemv(slab, T->slab_rows, T->cols,
                        s->act + (size_t)p * T->cols, s->ascale[p], head, out)) {
        s->io_failed = true;
        return;
    }
    if (head) for (uint32_t r = 0; r < T->slab_rows; ++r) out[r] *= 0.078125f;
    return;
#endif
    const uint32_t S = T->slab_rows, groups = T->cols / SD_GROUP;
    const int16_t *a = s->act + (size_t)p * T->cols;
#if T64_FALCON_RSP_EPILOGUE
#ifndef T64_NATIVE_SMOL
    const uint32_t *meta = (const uint32_t *)(slab + T->code_bytes);
    const int32_t *gs = s->gsum + (size_t)p * SD_MAX_GROUPS;
    int16_t *epi_out = (int16_t *)s->dots;

    for (uint32_t g = 0; g < groups; ++g) {
        const uint32_t *mg = meta + (size_t)g * S;
        int16_t *mpg = s->meta_planar + (size_t)g * (2u * S);
        for (uint32_t blk = 0; blk < S / 8u; ++blk) {
            for (uint32_t i = 0; i < 8u; ++i) {
                uint32_t m = SD_META(mg[blk * 8u + i]);
                rsp_epilogue_meta_to_fixed(m, &mpg[blk * 16u + i], &mpg[blk * 16u + 8u + i]);
            }
        }
    }

    uint32_t t0 = TICKS_READ();
    for (uint32_t g = 0; g < groups; ++g) {
        gemv_i4v_submit_epilogue(slab + (size_t)g * S * 32u, a + g * SD_GROUP,
            epi_out + (size_t)g * S, S,
            s->meta_planar + (size_t)g * (2u * S),
            gs[g]);
    }
    sd_gemv_wait();
    sd_invalidate(epi_out, (size_t)groups * S * sizeof(int16_t));
    uint32_t t1 = TICKS_READ();
    s->prof.rsp += t1 - t0;

    const float ascale = s->ascale[p];
    for (uint32_t r0 = 0; r0 < S; r0 += SD_EPI_TILE) {
        float acc[SD_EPI_TILE];
        for (uint32_t i = 0; i < SD_EPI_TILE; ++i) acc[i] = 0.0f;
        for (uint32_t g = 0; g < groups; ++g) {
            const int16_t *eg = epi_out + (size_t)g * S + r0;
            for (uint32_t i = 0; i < SD_EPI_TILE; ++i) {
                acc[i] += rsp_epilogue_fixed_to_unscaled(eg[i]);
            }
        }
        for (uint32_t i = 0; i < SD_EPI_TILE; ++i) out[r0 + i] = acc[i] * ascale;
    }
    s->prof.epi += TICKS_READ() - t1;
#else /* T64_NATIVE_SMOL */
    uint32_t t0 = TICKS_READ();
    for (uint32_t g = 0; g < groups; ++g)
        sd_gemv_submit(slab + (size_t)g * S * 32u, a + g * SD_GROUP,
            s->dots + (size_t)g * S * 2u, S);
    sd_gemv_wait();
    sd_invalidate(s->dots, (size_t)groups * S * 4u);
    uint32_t t1 = TICKS_READ();
    s->prof.rsp += t1 - t0;

    const uint32_t *meta = (const uint32_t *)(slab + T->code_bytes);
    const int32_t *gs = s->gsum + (size_t)p * SD_MAX_GROUPS;
    const float ascale = s->ascale[p];
    for (uint32_t r0 = 0; r0 < S; r0 += SD_EPI_TILE) {
        float acc[SD_EPI_TILE];
        for (uint32_t i = 0; i < SD_EPI_TILE; ++i) acc[i] = 0.0f;
        for (uint32_t g = 0; g < groups; ++g) {
            const uint32_t *mg = meta + (size_t)g * S + r0;
            const uint16_t *dg = s->dots + (size_t)g * S * 2u + (size_t)(r0 >> 3) * 16u;
            const int32_t gsum = gs[g];
            for (uint32_t i = 0; i < SD_EPI_TILE; i += 8) {
                int32_t dots[8];
                int16_t sq[8], zq[8], out_fix[8];
                for (int j = 0; j < 8; ++j) {
                    dots[j] = (int32_t)(((uint32_t)dg[8 + j] << 16) | dg[j]);
                    uint32_t m = SD_META(mg[i + j]);
                    rsp_epilogue_meta_to_fixed(m, &sq[j], &zq[j]);
                }
                rsp_epilogue_ref_block8(dots, gsum, sq, zq, out_fix);
                for (int j = 0; j < 8; ++j) {
                    acc[i + j] += rsp_epilogue_fixed_to_unscaled(out_fix[j]);
                }
                dg += 16;
            }
        }
        for (uint32_t i = 0; i < SD_EPI_TILE; ++i) out[r0 + i] = acc[i] * ascale;
    }
    s->prof.epi += TICKS_READ() - t1;
#endif
#else /* !T64_FALCON_RSP_EPILOGUE */
    uint32_t t0 = TICKS_READ();
    for (uint32_t g = 0; g < groups; ++g)
        sd_gemv_submit(slab + (size_t)g * S * 32u, a + g * SD_GROUP,
            s->dots + (size_t)g * S * 2u, S);
    sd_gemv_wait();
#if T64_FALCON_FINE_PROFILE
    uint32_t t_inv = TICKS_READ();
    sd_invalidate(s->dots, (size_t)groups * S * 4u);
    s->prof.epi_inval += TICKS_READ() - t_inv;
#else
    sd_invalidate(s->dots, (size_t)groups * S * 4u);
#endif
    uint32_t t1 = TICKS_READ();
    s->prof.rsp += t1 - t0;

    /* Epilogue: out[r] = ascale * sum_g (scale*dot + bias*gsum). Row tiles keep the
     * accumulators, metadata and dot streams small enough for the 8 KB D-cache. */
    const uint32_t *meta = (const uint32_t *)(slab + T->code_bytes);
#if T64_FALCON_EPI_OPT
    const float *gs = s->gsum_f32 + (size_t)p * SD_MAX_GROUPS;
#else
    const float *gs = NULL;
#endif
    const int32_t *gsum_i32 = s->gsum + (size_t)p * SD_MAX_GROUPS;
    const float ascale = s->ascale[p];
    sd_gemv_epilogue_core(s, T, slab_idx, meta, s->dots, gs, gsum_i32, ascale, S, groups, out);
    s->prof.epi += TICKS_READ() - t1;
#endif

}

#if T64_FALCON_BATCH_EPILOGUE
static void sd_gemv_slab_batched(sd_t *s, const sd_tensor_t *T, const uint8_t *slab,
    uint32_t slab_idx, uint32_t p_base, uint32_t B, float *out_slab)
{
    const uint32_t S = T->slab_rows, groups = T->cols / SD_GROUP;
#if T64_FALCON_RSP_EPI_B1
    uint32_t t_idx = T ? (uint32_t)(T - s->tensors) : 0;
    uint32_t tile_start = (s->tensor_tile_offsets && s->tile_exp) ?
        (s->tensor_tile_offsets[t_idx] + slab_idx * (S / 8u)) : 0;
#endif
    uint32_t t0 = TICKS_READ();
    for (uint32_t g = 0; g < groups; ++g) {
        const uint8_t *gw = slab + (size_t)g * S * 32u;
        uint32_t bp = 0;
        for (; bp + 1 < B; bp += 2) {
            const int16_t *a0 = s->act + (size_t)(p_base + bp) * T->cols;
            const int16_t *a1 = s->act + (size_t)(p_base + bp + 1) * T->cols;
            uint16_t *d0 = s->dots + (size_t)bp * SD_DOTS * 2u;
            sd_gemv_submit_batch2(gw, a0 + g * SD_GROUP,
                a1 + g * SD_GROUP,
                d0 + (size_t)g * S * 2u, S);
        }
        for (; bp < B; ++bp) {
            uint32_t p = p_base + bp;
            const int16_t *a = s->act + (size_t)p * T->cols;
            uint16_t *dots = s->dots + (size_t)bp * SD_DOTS * 2u;
            sd_gemv_submit(gw, a + g * SD_GROUP,
                dots + (size_t)g * S * 2u, S);
        }
    }
    sd_gemv_wait();
    for (uint32_t bp = 0; bp < B; ++bp)
        sd_invalidate(s->dots + (size_t)bp * SD_DOTS * 2u, (size_t)groups * S * 4u);
    uint32_t t1 = TICKS_READ();
    s->prof.rsp += t1 - t0;

#if T64_FALCON_EPI_OPT
    const uint32_t *meta = (const uint32_t *)(slab + T->code_bytes);
    if (B == 4) {
        for (uint32_t r0 = 0; r0 < S; r0 += 4) {
            float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            const size_t blk_off = (size_t)(r0 >> 3) * 16u + (size_t)(r0 & 4u);
            for (uint32_t g = 0; g < groups; ++g) {
                const uint32_t * restrict mg = meta + (size_t)g * S + r0;
                const uint16_t * restrict dg_base = s->dots + (size_t)g * S * 2u + blk_off;

                uint32_t m0 = SD_META(mg[0]);
                uint32_t m1 = SD_META(mg[1]);
                uint32_t m2 = SD_META(mg[2]);
                uint32_t m3 = SD_META(mg[3]);

#if T64_FALCON_RSP_EPI_B1
                float s0, b0, s1, b1, s2, b2, s3, b3;
                if (s->tile_exp) {
                    uint32_t exp_word = SD_META(s->tile_exp[tile_start + (r0 / 8u)]);
                    int16_t e_sc = (int16_t)(exp_word >> 16);
                    int16_t e_bi = (int16_t)(exp_word & 0xFFFF);
                    float f_sc = ldexpf(1.0f, (int)e_sc - 14);
                    float f_bi = ldexpf(1.0f, (int)e_bi - 14);
                    s0 = (float)(int16_t)(m0 >> 16) * f_sc; b0 = (float)(int16_t)(m0 & 0xFFFF) * f_bi;
                    s1 = (float)(int16_t)(m1 >> 16) * f_sc; b1 = (float)(int16_t)(m1 & 0xFFFF) * f_bi;
                    s2 = (float)(int16_t)(m2 >> 16) * f_sc; b2 = (float)(int16_t)(m2 & 0xFFFF) * f_bi;
                    s3 = (float)(int16_t)(m3 >> 16) * f_sc; b3 = (float)(int16_t)(m3 & 0xFFFF) * f_bi;
                } else {
                    s0 = sd_bits_f32(m0 & 0xFFFF0000u); b0 = sd_bits_f32(m0 << 16);
                    s1 = sd_bits_f32(m1 & 0xFFFF0000u); b1 = sd_bits_f32(m1 << 16);
                    s2 = sd_bits_f32(m2 & 0xFFFF0000u); b2 = sd_bits_f32(m2 << 16);
                    s3 = sd_bits_f32(m3 & 0xFFFF0000u); b3 = sd_bits_f32(m3 << 16);
                }
#else
                float s0 = sd_bits_f32(m0 & 0xFFFF0000u), b0 = sd_bits_f32(m0 << 16);
                float s1 = sd_bits_f32(m1 & 0xFFFF0000u), b1 = sd_bits_f32(m1 << 16);
                float s2 = sd_bits_f32(m2 & 0xFFFF0000u), b2 = sd_bits_f32(m2 << 16);
                float s3 = sd_bits_f32(m3 & 0xFFFF0000u), b3 = sd_bits_f32(m3 << 16);
#endif

                for (uint32_t bp = 0; bp < 4; ++bp) {
                    const uint16_t * restrict dg = dg_base + (size_t)bp * SD_DOTS * 2u;
                    float gs = s->gsum_f32[(size_t)(p_base + bp) * SD_MAX_GROUPS + g];

                    int32_t d0 = (int32_t)(((uint32_t)dg[8 + 0] << 16) | dg[0]);
                    int32_t d1 = (int32_t)(((uint32_t)dg[8 + 1] << 16) | dg[1]);
                    int32_t d2 = (int32_t)(((uint32_t)dg[8 + 2] << 16) | dg[2]);
                    int32_t d3 = (int32_t)(((uint32_t)dg[8 + 3] << 16) | dg[3]);

                    acc0[bp] += s0 * (float)d0 + b0 * gs;
                    acc1[bp] += s1 * (float)d1 + b1 * gs;
                    acc2[bp] += s2 * (float)d2 + b2 * gs;
                    acc3[bp] += s3 * (float)d3 + b3 * gs;
                }
            }

            for (uint32_t bp = 0; bp < 4; ++bp) {
                uint32_t p = p_base + bp;
                float ascale = s->ascale[p];
                float * restrict out = out_slab + (size_t)p * T->rows + r0;
                out[0] = acc0[bp] * ascale;
                out[1] = acc1[bp] * ascale;
                out[2] = acc2[bp] * ascale;
                out[3] = acc3[bp] * ascale;
            }
        }
    } else {
        /* B == 2 or generic */
        for (uint32_t r0 = 0; r0 < S; r0 += 8) {
            float acc[4][8];
            for (uint32_t bp = 0; bp < B; ++bp)
                for (uint32_t j = 0; j < 8; ++j) acc[bp][j] = 0.0f;

            const size_t blk_off = (size_t)(r0 >> 3) * 16u;
            for (uint32_t g = 0; g < groups; ++g) {
                const uint32_t * restrict mg = meta + (size_t)g * S + r0;
                const uint16_t * restrict dg_base = s->dots + (size_t)g * S * 2u + blk_off;

                float s_arr[8], b_arr[8];
#if T64_FALCON_RSP_EPI_B1
                if (s->tile_exp) {
                    uint32_t exp_word = SD_META(s->tile_exp[tile_start + (r0 / 8u)]);
                    int16_t e_sc = (int16_t)(exp_word >> 16);
                    int16_t e_bi = (int16_t)(exp_word & 0xFFFF);
                    float f_sc = ldexpf(1.0f, (int)e_sc - 14);
                    float f_bi = ldexpf(1.0f, (int)e_bi - 14);
                    for (uint32_t j = 0; j < 8u; ++j) {
                        uint32_t m = SD_META(mg[j]);
                        s_arr[j] = (float)(int16_t)(m >> 16) * f_sc;
                        b_arr[j] = (float)(int16_t)(m & 0xFFFF) * f_bi;
                    }
                } else {
                    for (uint32_t j = 0; j < 8u; ++j) {
                        uint32_t m = SD_META(mg[j]);
                        s_arr[j] = sd_bits_f32(m & 0xFFFF0000u);
                        b_arr[j] = sd_bits_f32(m << 16);
                    }
                }
#else
                for (uint32_t j = 0; j < 8u; ++j) {
                    uint32_t m = SD_META(mg[j]);
                    s_arr[j] = sd_bits_f32(m & 0xFFFF0000u);
                    b_arr[j] = sd_bits_f32(m << 16);
                }
#endif

                for (uint32_t bp = 0; bp < B; ++bp) {
                    const uint16_t * restrict dg = dg_base + (size_t)bp * SD_DOTS * 2u;
                    float gs = s->gsum_f32[(size_t)(p_base + bp) * SD_MAX_GROUPS + g];
                    for (uint32_t j = 0; j < 8; ++j) {
                        int32_t d = (int32_t)(((uint32_t)dg[8 + j] << 16) | dg[j]);
                        acc[bp][j] += s_arr[j] * (float)d + b_arr[j] * gs;
                    }
                }
            }

            for (uint32_t bp = 0; bp < B; ++bp) {
                uint32_t p = p_base + bp;
                float ascale = s->ascale[p];
                float * restrict out = out_slab + (size_t)p * T->rows + r0;
                for (uint32_t j = 0; j < 8; ++j)
                    out[j] = acc[bp][j] * ascale;
            }
        }
    }
#else
    const uint32_t *meta = (const uint32_t *)(slab + T->code_bytes);
    for (uint32_t r0 = 0; r0 < S; r0 += SD_EPI_TILE) {
        float acc[4][SD_EPI_TILE];
        for (uint32_t bp = 0; bp < B; ++bp)
            for (uint32_t i = 0; i < SD_EPI_TILE; ++i) acc[bp][i] = 0.0f;

        for (uint32_t g = 0; g < groups; ++g) {
            const uint32_t *mg = meta + (size_t)g * S + r0;
            float gsum[4];
            for (uint32_t bp = 0; bp < B; ++bp)
                gsum[bp] = (float)s->gsum[(size_t)(p_base + bp) * SD_MAX_GROUPS + g];

            for (uint32_t i = 0; i < SD_EPI_TILE; i += 8) {
                const uint16_t *dg_base = s->dots + (size_t)g * S * 2u + (size_t)(r0 >> 3) * 16u + (size_t)(i >> 3) * 16u;
                const uint16_t *dg_ptrs[4];
                for (uint32_t bp = 0; bp < B; ++bp)
                    dg_ptrs[bp] = dg_base + (size_t)bp * SD_DOTS * 2u;

#if T64_FALCON_RSP_EPILOGUE
                int16_t sq[8], zq[8];
                for (uint32_t j = 0; j < 8; ++j) {
                    uint32_t m = SD_META(mg[i + j]);
                    rsp_epilogue_meta_to_fixed(m, &sq[j], &zq[j]);
                }
                for (uint32_t bp = 0; bp < B; ++bp) {
                    const uint16_t *dg = dg_ptrs[bp];
                    int32_t dots[8];
                    int16_t out_fix[8];
                    for (uint32_t j = 0; j < 8; ++j) {
                        dots[j] = (int32_t)(((uint32_t)dg[8 + j] << 16) | dg[j]);
                    }
                    int32_t gs_bp = s->gsum[(size_t)(p_base + bp) * SD_MAX_GROUPS + g];
                    rsp_epilogue_ref_block8(dots, gs_bp, sq, zq, out_fix);
                    for (uint32_t j = 0; j < 8; ++j) {
                        acc[bp][i + j] += rsp_epilogue_fixed_to_unscaled(out_fix[j]);
                    }
                }
#else
                for (uint32_t j = 0; j < 8; ++j) {
                    uint32_t m = SD_META(mg[i + j]);
                    float scale = sd_bits_f32(m & 0xFFFF0000u);
                    float bias = sd_bits_f32(m << 16);
                    for (uint32_t bp = 0; bp < B; ++bp) {
                        const uint16_t *dg = dg_ptrs[bp];
                        int32_t dot = (int32_t)(((uint32_t)dg[8 + j] << 16) | dg[j]);
                        acc[bp][i + j] += scale * (float)dot + bias * gsum[bp];
                    }
                }
#endif
            }
        }
        for (uint32_t bp = 0; bp < B; ++bp) {
            uint32_t p = p_base + bp;
            float ascale = s->ascale[p];
            float *out = out_slab + (size_t)p * T->rows;
            for (uint32_t i = 0; i < SD_EPI_TILE; ++i)
                out[r0 + i] = acc[bp][i] * ascale;
        }
    }
#endif
    s->prof.epi += TICKS_READ() - t1;
}
#endif

#if SD_ASYNC_ACTIVE && T64_FALCON_W8_RSP
/* The 977 KiB in_proj does not fit a half-slab. Pipeline two whole-group
 * code regions and then metadata; never reuse a half until its RSP reads
 * have completed. Dots remain group-major and the epilogue sees all groups. */
static bool sd_w8_project_split(sd_t *s, const sd_tensor_t *T, uint32_t tensor,
                                uint32_t slab, uint32_t first, float *out)
{
    uint32_t rows = T->slab_rows, groups = T->cols / SD_GROUP;
    uint32_t off = T->offset + slab * T->slab_bytes;
    uint32_t group_bytes = rows * 32u, first_bytes = first * group_bytes;
    uint32_t rest_bytes = (groups - first) * group_bytes;
    uint32_t meta_bytes = groups * rows * 4u;
    int32_t *dots = (int32_t *)s->dots;
    const int16_t *act = s->act;
    uint32_t bi = sd_pa_take(s, off, first_bytes, 0);
    if (s->io_failed) return false;
    sd_pa_begin(off + first_bytes, rest_bytes, bi ^ 1u);
    uint32_t t0 = TICKS_READ();
    data_cache_hit_writeback(sd_pa_buf[bi], first_bytes);
    for (uint32_t g = 0; g < first; ++g) {
        if ((g & 7u) == 0u) sd_stage_pump(); /* chain SD and PI during RSP submission */
        gemv_w8_submit(sd_pa_buf[bi] + (size_t)g * group_bytes,
                       act + g * SD_GROUP, dots + (size_t)g * rows, rows);
    }
    rspq_syncpoint_t sp = rspq_syncpoint_new();
    rspq_flush();
    sd_acct_set(PH_RSP);
    while (!rspq_syncpoint_check(sp)) sd_stage_pump();
    sd_acct_set(PH_OTHER);
    s->prof.rsp += TICKS_READ() - t0;

    bi = sd_pa_take(s, off + first_bytes, rest_bytes, bi ^ 1u);
    if (s->io_failed) return false;
    sd_pa_begin(off + T->code_bytes, meta_bytes, bi ^ 1u);
    t0 = TICKS_READ();
    data_cache_hit_writeback(sd_pa_buf[bi], rest_bytes);
    for (uint32_t g = first; g < groups; ++g) {
        if ((g & 7u) == 0u) sd_stage_pump(); /* chain SD and PI during RSP submission */
        gemv_w8_submit(sd_pa_buf[bi] + (size_t)(g - first) * group_bytes,
                       act + g * SD_GROUP, dots + (size_t)g * rows, rows);
    }
    sp = rspq_syncpoint_new();
    rspq_flush();
    sd_acct_set(PH_RSP);
    while (!rspq_syncpoint_check(sp)) sd_stage_pump();
    sd_acct_set(PH_OTHER);
    data_cache_hit_invalidate(dots, (size_t)groups * rows * sizeof(*dots));
    s->prof.rsp += TICKS_READ() - t0;

    uint32_t mi = sd_pa_take(s, off + T->code_bytes, meta_bytes, bi ^ 1u);
    if (s->io_failed) return false;
    sd_w8_prefetch_next(s, tensor, slab, mi ^ 1u);
    t0 = TICKS_READ();
    bool head = tensor == 0;
    sd_acct_set(PH_EPI);
    bool ok = falcon_w8_gemv_dots_meta(sd_pa_buf[mi], rows, T->cols, dots,
                                        s->ascale[0], head, out);
    sd_acct_set(PH_OTHER);
    if (head && ok) for (uint32_t r = 0; r < rows; ++r) out[r] *= 0.078125f;
    s->prof.epi += TICKS_READ() - t0;
    if (!ok) s->io_failed = true;
    return ok;
}
#endif

/* out[P][rows] = W * act[0..P-1]; streams the matrix once for all P vectors. */
static bool sd_project(sd_t *s, const sd_tensor_t *T, uint32_t P, float *out)
{
    const uint32_t tensor = (uint32_t)(T - s->tensors);
#if SD_ASYNC_ACTIVE && T64_FALCON_W8_RSP
    uint32_t split = P == 1 ? sd_w8_split_groups(T) : 0;
    if (split) {
        for (uint32_t slab = 0; slab < T->slab_count; ++slab)
            if (!sd_w8_project_split(s, T, tensor, slab, split,
                                     out + (size_t)slab * T->slab_rows)) return false;
        return true;
    }
#endif
#if T64_LOOKAHEAD_PROJECT
    if (P == 1 && T->slab_count > 1) {
        uint32_t buf = 0;
        const uint8_t *w_cur = sd_slab_acquire(s, tensor, 0);
        uint32_t meta_bytes = (T->cols / SD_GROUP) * T->slab_rows * 4u;
        memcpy(s->meta_hold, w_cur + T->code_bytes, meta_bytes);
        sd_syncpoint_t sync_cur = sd_gemv_slab_submit_async(s, T, w_cur, 0, buf);

        for (uint32_t slab = 0; slab < T->slab_count; ++slab) {
            uint32_t next_slab = slab + 1;
            uint32_t next_buf = buf ^ 1u;
            const uint8_t *w_next = NULL;
            sd_syncpoint_t sync_next = 0;
            if (next_slab < T->slab_count) {
                w_next = sd_slab_acquire(s, tensor, next_slab);
                sync_next = sd_gemv_slab_submit_async(s, T, w_next, 0, next_buf);
            }
            sd_gemv_slab_finish_async(s, T, slab, s->meta_hold, 0, buf, sync_cur,
                out + (size_t)slab * T->slab_rows);
            if (next_slab < T->slab_count) {
                memcpy(s->meta_hold, w_next + T->code_bytes, meta_bytes);
            }
            sync_cur = sync_next;
            buf = next_buf;
        }
        return true;
    }
#endif
    for (uint32_t slab = 0; slab < T->slab_count; ++slab) {
        sd_stage_pump(); /* advance stream before CPU-side slab bookkeeping */
        const uint8_t *w = sd_slab_acquire(s, tensor, slab);
        uint32_t p = 0;
#if T64_FALCON_BATCH_EPILOGUE
#if !T64_FALCON_RSP_EPILOGUE || defined(T64_NATIVE_SMOL)
        for (; p + 3 < P; p += 4) {
            sd_gemv_slab_batched(s, T, w, slab, p, 4u, out + (size_t)slab * T->slab_rows);
        }
        for (; p + 1 < P; p += 2) {
            sd_gemv_slab_batched(s, T, w, slab, p, 2u, out + (size_t)slab * T->slab_rows);
        }
#endif
#endif
        for (; p < P; ++p)
            sd_gemv_slab(s, T, w, slab, p,
                out + (size_t)p * T->rows + (size_t)slab * T->slab_rows);
    }
    return true;
}

/* ---- math --------------------------------------------------------------- */

static void sd_rms_norm(const float *x, float *y, const float *w, float eps)
{
    double sum = 0.0;
    for (uint32_t i = 0; i < SD_HID; ++i) {
        if ((i & 127u) == 0u) sd_stage_pump(); /* CPU norm reduction */
        sum += (double)x[i] * x[i];
    }
    float inv = sd_div_rne(1.0f, sqrtf((float)(sum / SD_HID) + eps));
    for (uint32_t i = 0; i < SD_HID; ++i) {
        if ((i & 127u) == 0u) sd_stage_pump(); /* CPU norm scaling */
        y[i] = (x[i] * inv) * w[i];
    }
}

#if T64_FALCON_ATTN_OPT
static void sd_rope(const sd_t *s, float *v, uint32_t pos, uint32_t heads)
{
    const uint32_t half = SD_HD / 2u;
    const float *c = s->rope_cos + (size_t)pos * half;
    const float *sn = s->rope_sin + (size_t)pos * half;
    for (uint32_t h = 0; h < heads; ++h) {
        sd_stage_pump(); /* poll PI during CPU RoPE head transform */
        float *x = v + h * SD_HD;
        for (uint32_t i = 0; i < half; i += 4) {
            float a0 = x[i + 0], b0 = x[i + half + 0];
            float a1 = x[i + 1], b1 = x[i + half + 1];
            float a2 = x[i + 2], b2 = x[i + half + 2];
            float a3 = x[i + 3], b3 = x[i + half + 3];

            float c0 = c[i + 0], s0 = sn[i + 0];
            float c1 = c[i + 1], s1 = sn[i + 1];
            float c2 = c[i + 2], s2 = sn[i + 2];
            float c3 = c[i + 3], s3 = sn[i + 3];

            x[i + 0] = a0 * c0 - b0 * s0;
            x[i + half + 0] = a0 * s0 + b0 * c0;

            x[i + 1] = a1 * c1 - b1 * s1;
            x[i + half + 1] = a1 * s1 + b1 * c1;

            x[i + 2] = a2 * c2 - b2 * s2;
            x[i + half + 2] = a2 * s2 + b2 * c2;

            x[i + 3] = a3 * c3 - b3 * s3;
            x[i + half + 3] = a3 * s3 + b3 * c3;
        }
    }
}
#else
static void sd_rope(const sd_t *s, float *v, uint32_t pos, uint32_t heads)
{
    const uint32_t half = SD_HD / 2u;
    const float *c = s->rope_cos + (size_t)pos * half;
    const float *sn = s->rope_sin + (size_t)pos * half;
    for (uint32_t h = 0; h < heads; ++h) {
        sd_stage_pump(); /* poll PI during CPU RoPE head transform */
        float *x = v + h * SD_HD;
        for (uint32_t i = 0; i < half; ++i) {
            float a = x[i], b = x[i + half];
            x[i] = a * c[i] - b * sn[i];
            x[i + half] = a * sn[i] + b * c[i];
        }
    }
}
#endif

static size_t sd_kv_idx(uint32_t layer, uint32_t which, uint32_t pos)
{
    return ((size_t)layer * 2u + which) * T64_SMOL_MAX_CTX + pos;
}

#if T64_FALCON_W8
#include "falcon_w8_kv.inc"
#else
static int8_t *sd_kv(const sd_t *s, uint32_t layer, uint32_t which, uint32_t pos)
{
    return s->kv + sd_kv_idx(layer, which, pos) * SD_KVW;
}

static float *sd_kvs(const sd_t *s, uint32_t layer, uint32_t which, uint32_t pos)
{
    return s->kvs + sd_kv_idx(layer, which, pos) * SD_KVH;
}

/* Symmetric per-(position, kv head) int8 quantization of one K or V vector. */
static void sd_kv_store(const sd_t *s, uint32_t layer, uint32_t which, uint32_t pos, const float *x)
{
    int8_t *d = sd_kv(s, layer, which, pos);
    float *sc = sd_kvs(s, layer, which, pos);
    for (uint32_t h = 0; h < SD_KVH; ++h) {
        const float *v = x + h * SD_HD;
        float m = 0.0f;
        for (uint32_t i = 0; i < SD_HD; ++i) { float a = v[i] < 0 ? -v[i] : v[i]; if (a > m) m = a; }
        float inv = m > 0.0f ? sd_div_rne(127.0f, m) : 0.0f;
        sc[h] = sd_div_rne(m, 127.0f);
        for (uint32_t i = 0; i < SD_HD; ++i) {
            float r = v[i] * inv;
            d[h * SD_HD + i] = (int8_t)(int32_t)(r >= 0.0f ? r + 0.5f : r - 0.5f);
        }
    }
}

#if T64_FALCON_ATTN_OPT
static void sd_attention_fn(sd_t *s, uint32_t layer, uint32_t P, uint32_t pos0)
{
    uint32_t t0 = TICKS_READ();
    float scores[T64_SMOL_MAX_CTX];
    const float scale = sd_div_rne(1.0f, sqrtf((float)SD_HD));
    for (uint32_t p = 0; p < P; ++p) {
        uint32_t n = pos0 + p + 1u;
        float k_scale[SD_KVH][T64_SMOL_MAX_CTX];
        for (uint32_t kvh = 0; kvh < SD_KVH; ++kvh) {
            for (uint32_t j = 0; j < n; ++j) {
                k_scale[kvh][j] = scale * sd_kvs(s, layer, 0, j)[kvh];
            }
        }
        for (uint32_t head = 0; head < SD_QH; ++head) {
            uint32_t kvh = head / (SD_QH / SD_KVH);
            float *q = s->q + (size_t)p * SD_HID + head * SD_HD;
            float maximum = -INFINITY;
            for (uint32_t j = 0; j < n; ++j) {
                const int8_t *k = sd_kv(s, layer, 0, j) + kvh * SD_HD;
                float dot = 0.0f;
                for (uint32_t i = 0; i < SD_HD; i += 4) {
                    dot = (((dot + q[i + 0] * (float)k[i + 0]) + q[i + 1] * (float)k[i + 1]) + q[i + 2] * (float)k[i + 2]) + q[i + 3] * (float)k[i + 3];
                }
                scores[j] = dot * (scale * sd_kvs(s, layer, 0, j)[kvh]);
                if (scores[j] > maximum) maximum = scores[j];
            }
            float denom = 0.0f;
            for (uint32_t j = 0; j < n; ++j) {
                scores[j] = T64_FALCON_EXPF(scores[j] - maximum);
                denom += scores[j];
            }
            float inv = sd_div_rne(1.0f, denom);
            float ctx[SD_HD];
            for (uint32_t i = 0; i < SD_HD; i += 8) {
                ctx[i + 0] = 0.0f;
                ctx[i + 1] = 0.0f;
                ctx[i + 2] = 0.0f;
                ctx[i + 3] = 0.0f;
                ctx[i + 4] = 0.0f;
                ctx[i + 5] = 0.0f;
                ctx[i + 6] = 0.0f;
                ctx[i + 7] = 0.0f;
            }
            for (uint32_t j = 0; j < n; ++j) {
                const int8_t *v = sd_kv(s, layer, 1, j) + kvh * SD_HD;
                float w = scores[j] * inv * sd_kvs(s, layer, 1, j)[kvh];
                for (uint32_t i = 0; i < SD_HD; i += 8) {
                    ctx[i + 0] += w * (float)v[i + 0];
                    ctx[i + 1] += w * (float)v[i + 1];
                    ctx[i + 2] += w * (float)v[i + 2];
                    ctx[i + 3] += w * (float)v[i + 3];
                    ctx[i + 4] += w * (float)v[i + 4];
                    ctx[i + 5] += w * (float)v[i + 5];
                    ctx[i + 6] += w * (float)v[i + 6];
                    ctx[i + 7] += w * (float)v[i + 7];
                }
            }
            for (uint32_t i = 0; i < SD_HD; i += 8) {
                q[i + 0] = ctx[i + 0];
                q[i + 1] = ctx[i + 1];
                q[i + 2] = ctx[i + 2];
                q[i + 3] = ctx[i + 3];
                q[i + 4] = ctx[i + 4];
                q[i + 5] = ctx[i + 5];
                q[i + 6] = ctx[i + 6];
                q[i + 7] = ctx[i + 7];
            }
        }
    }
    s->prof.attn += TICKS_READ() - t0;
}
#else
static void sd_attention_fn(sd_t *s, uint32_t layer, uint32_t P, uint32_t pos0)
{
    uint32_t t0 = TICKS_READ();
    float scores[T64_SMOL_MAX_CTX];
    const float scale = sd_div_rne(1.0f, sqrtf((float)SD_HD));
    for (uint32_t p = 0; p < P; ++p) {
        uint32_t n = pos0 + p + 1u;
        for (uint32_t head = 0; head < SD_QH; ++head) {
            uint32_t kvh = head / (SD_QH / SD_KVH);
            float *q = s->q + (size_t)p * SD_HID + head * SD_HD;
            float maximum = -INFINITY;
#if T64_FALCON_FINE_PROFILE
            uint32_t t_at0 = TICKS_READ();
#endif
            for (uint32_t j = 0; j < n; ++j) {
                const int8_t *k = sd_kv(s, layer, 0, j) + kvh * SD_HD;
                float dot = 0.0f;
                for (uint32_t i = 0; i < SD_HD; ++i) dot += q[i] * (float)k[i];
                scores[j] = dot * (scale * sd_kvs(s, layer, 0, j)[kvh]);
                if (scores[j] > maximum) maximum = scores[j];
            }
#if T64_FALCON_FINE_PROFILE
            uint32_t t_at1 = TICKS_READ();
            s->prof.attn_dots += t_at1 - t_at0;
#endif
            float denom = 0.0f;
            for (uint32_t j = 0; j < n; ++j) {
                float sc = scores[j] - maximum;
#if T64_FALCON_FAST_EXP
                scores[j] = t64_fast_exp_lut128(sc);
#elif T64_EVAL_HOOKS
                if (s_eval_ctx && s_eval_ctx->exp_approx_mode == 1)
                    scores[j] = sd_eval_exp_lut(sc);
                else if (s_eval_ctx && s_eval_ctx->exp_approx_mode == 2)
                    scores[j] = sd_eval_exp_poly(sc);
                else
                    scores[j] = T64_FALCON_EXPF(sc);
#else
                scores[j] = T64_FALCON_EXPF(sc);
#endif
                denom += scores[j];
            }
            float inv = sd_div_rne(1.0f, denom);
#if T64_FALCON_FINE_PROFILE
            uint32_t t_at2 = TICKS_READ();
            s->prof.attn_softmax += t_at2 - t_at1;
#endif
            float ctx[SD_HD];
            for (uint32_t i = 0; i < SD_HD; ++i) ctx[i] = 0.0f;
            for (uint32_t j = 0; j < n; ++j) {
                const int8_t *v = sd_kv(s, layer, 1, j) + kvh * SD_HD;
                float w = scores[j] * inv * sd_kvs(s, layer, 1, j)[kvh];
                for (uint32_t i = 0; i < SD_HD; ++i) ctx[i] += w * (float)v[i];
            }
            for (uint32_t i = 0; i < SD_HD; ++i) q[i] = ctx[i];
#if T64_FALCON_FINE_PROFILE
            uint32_t t_at3 = TICKS_READ();
            s->prof.attn_reduce += t_at3 - t_at2;
#endif
        }
    }
    s->prof.attn += TICKS_READ() - t0;
}
#endif
#endif /* !T64_FALCON_W8 */

static float sd_silu(float x)
{
#if T64_FALCON_FAST_SILU
    return t64_fast_silu_lut256(x);
#elif T64_EVAL_HOOKS
    if (s_eval_ctx) {
        if (s_eval_ctx->silu_approx_mode == 1) return sd_eval_silu_lut(x);
        if (s_eval_ctx->silu_approx_mode == 2) return sd_eval_silu_poly(x);
    }
#endif
    return x >= 0.0f ? sd_div_rne(x, 1.0f + T64_FALCON_EXPF(-x))
        : sd_div_rne(x * T64_FALCON_EXPF(x), 1.0f + T64_FALCON_EXPF(x));
}

static const float *sd_lp(const sd_t *s, uint32_t layer)
{
    return s->params + (size_t)layer * SD_LP_SIZE;
}

#if T64_FALCON_INT16_MAMBA
typedef int16_t sd_state_t;
#elif defined(T64_FALCON_STATE_F32) /* native-only precision experiment: does not fit 8 MiB RDRAM */
typedef float sd_state_t;
#define SD_ST_LOAD(v) (v)
#define SD_ST_STORE(f) (f)
#else
typedef uint16_t sd_state_t;
#define SD_ST_LOAD(v) sd_bf16_f32(v)
#define SD_ST_STORE(f) sd_f32_bf16(f)
#endif

/* One Mamba2 step for one position: causal conv (width 4, SiLU), selective-state update
 * with bf16 state, y = (C.h + D*x) * silu(z). proj = in_proj output [z | x B C | dt]. */
static void sd_mamba_step_fn(sd_t *s, uint32_t L, const float *proj, float *y)
{
    SD_EARLY_MAMBA_BEGIN(s,L);
    SD_SCHED_MAMBA_BEGIN(L);
    uint32_t t0 = TICKS_READ();
    sd_stage_pump(); /* fill PI-idle during the recurrence (b-5fbif.26) */
    const float *lp = sd_lp(s, L);
    const float *conv_w = lp + SD_LP_CONV_W, *conv_b = lp + SD_LP_CONV_B;
    const float *dt_bias = lp + SD_LP_DT_BIAS, *A = lp + SD_LP_A, *D = lp + SD_LP_D;
    const float *z = proj, *xbc = proj + SD_SSM_DIM, *dt = proj + SD_SSM_DIM + SD_CONV_DIM;
    float *cs = s->conv + (size_t)L * SD_CONV_DIM * (SD_CONV_K - 1u);
    float xc[SD_CONV_DIM];
    for (uint32_t c = 0; c < SD_CONV_DIM; ++c) {
        if ((c & 63u) == 0u) sd_stage_pump(); /* CPU-only conv window */
        const float *w = conv_w + c * SD_CONV_K;
        float *h = cs + c * (SD_CONV_K - 1u);
        float in = xbc[c];
        float acc = conv_b[c] + w[0] * h[0] + w[1] * h[1] + w[2] * h[2] + w[3] * in;
        h[0] = h[1]; h[1] = h[2]; h[2] = in;
        xc[c] = sd_silu(acc);
    }
    const float *x = xc, *B = xc + SD_SSM_DIM, *C = xc + SD_SSM_DIM + SD_SSM_N;
#if T64_FALCON_INT16_MAMBA
    float maxB = 0.0f;
    for (uint32_t n = 0; n < SD_SSM_N; ++n) {
        float ab = fabsf(B[n]);
        if (ab > maxB) maxB = ab;
    }
    int16_t B_q15[SD_SSM_N];
    if (maxB > 0.0f) {
        float invB = sd_div_rne(32767.0f, maxB);
        for (uint32_t n = 0; n < SD_SSM_N; ++n) {
            B_q15[n] = (int16_t)lrintf(B[n] * invB);
        }
    } else {
        memset(B_q15, 0, sizeof(B_q15));
    }

    float maxC = 0.0f;
    for (uint32_t n = 0; n < SD_SSM_N; ++n) {
        float ac = fabsf(C[n]);
        if (ac > maxC) maxC = ac;
    }
    int16_t C_q15[SD_SSM_N];
    if (maxC > 0.0f) {
        float invC = sd_div_rne(16383.0f, maxC);
        for (uint32_t n = 0; n < SD_SSM_N; ++n) {
            C_q15[n] = (int16_t)lrintf(C[n] * invC);
        }
    } else {
        memset(C_q15, 0, sizeof(C_q15));
    }

    int16_t *st = (int16_t *)s->ssm + (size_t)L * SD_SSM_HEADS * SD_SSM_HD * SD_SSM_N;
    float *scales = s->ssm_scale + (size_t)L * SD_SSM_HEADS * SD_SSM_HD;

#ifndef T64_NATIVE_SMOL
    /* Copy B_q15 and C_q15 into uncached DMA buffer */
    memcpy(s->mamba_bc, B_q15, SD_SSM_N * sizeof(int16_t));
    memcpy(s->mamba_bc + SD_SSM_N, C_q15, SD_SSM_N * sizeof(int16_t));

    /* Precompute r and c parameters for all 768 rows */
    for (uint32_t hd = 0; hd < SD_SSM_HEADS; ++hd) {
        sd_stage_pump(); /* each scan head is an independent CPU window */
        float d = dt[hd] + dt_bias[hd];
        float dth = d > 20.0f ? d : T64_FALCON_LOG1PF(T64_FALCON_EXPF(d));
        float dA = T64_FALCON_EXPF(A[hd] * dth);
        for (uint32_t p = 0; p < SD_SSM_HD; ++p) {
            uint32_t row = hd * SD_SSM_HD + p;
            float xv = x[row], dtx = dth * xv;
            float m_prev = scales[row];
            float m_next = dA * m_prev + fabsf(dtx) * maxB;
            int16_t r_q15 = 0, c_q15 = 0;
            if (m_next > 1e-12f) {
                float r = sd_div_rne(dA * m_prev, m_next);
                float c = (maxB > 0.0f) ? sd_div_rne(dtx * maxB, m_next) : 0.0f;
                r_q15 = (int16_t)lrintf(r * 32767.0f);
                c_q15 = (int16_t)lrintf(c * 32767.0f);
                scales[row] = m_next;
            } else {
                scales[row] = 0.0f;
            }
#if T64_FALCON_MAMBA_OPT
            uint32_t rc_word = ((uint32_t)(uint16_t)r_q15 << 16) | (uint16_t)c_q15;
            ((uint32_t *)s->mamba_rc)[row] = rc_word;
#else
            s->mamba_rc[row * 2u + 0u] = r_q15;
            s->mamba_rc[row * 2u + 1u] = c_q15;
#endif
        }
    }
#if T64_FALCON_MAMBA_OPT
    data_cache_hit_writeback(s->mamba_rc, SD_SSM_HEADS * SD_SSM_HD * 2u * sizeof(int16_t));
#endif
#if T64_FALCON_FINE_PROFILE
    uint32_t t_scan0 = TICKS_READ();
    s->prof.mamba_prep += t_scan0 - t0;
#endif

    /* Submit layer Mamba scan to RSP; pump the SD stream while the RSP scans (b-5fbif.26). */
    mamba_scan_submit(st, s->mamba_bc, s->mamba_rc, s->mamba_dots, SD_SSM_HEADS * SD_SSM_HD);
    {
        rspq_syncpoint_t sp = rspq_syncpoint_new();
        rspq_flush();
        while (!rspq_syncpoint_check(sp)) sd_stage_pump();
    }

#if T64_FALCON_MAMBA_OPT
    data_cache_hit_invalidate(s->mamba_dots, SD_SSM_HEADS * SD_SSM_HD * sizeof(int32_t));
#endif

#if T64_FALCON_FINE_PROFILE
    uint32_t t_gate0 = TICKS_READ();
    s->prof.mamba_scan += t_gate0 - t_scan0;
#endif

    /* Apply dot scaling, residual skip, and silu gate on CPU */
    for (uint32_t hd = 0; hd < SD_SSM_HEADS; ++hd) {
        sd_stage_pump(); /* retire completed transfers while applying the CPU gate */
        for (uint32_t p = 0; p < SD_SSM_HD; ++p) {
            uint32_t row = hd * SD_SSM_HD + p;
            float xv = x[row];
            float m_next = scales[row];
            float acc = 0.0f;
            if (m_next > 1e-12f) {
                acc = (float)s->mamba_dots[row] * sd_div_rne(m_next * maxC, 32767.0f * 16383.0f);
            }
            y[row] = (acc + D[hd] * xv) * sd_silu(z[row]);
        }
    }
#if T64_FALCON_FINE_PROFILE
    s->prof.mamba_gate += TICKS_READ() - t_gate0;
#endif
#else
    for (uint32_t hd = 0; hd < SD_SSM_HEADS; ++hd) {
        sd_stage_pump(); /* scalar Mamba fallback */
        float d = dt[hd] + dt_bias[hd];
#if T64_EVAL_HOOKS
        float dth = (s_eval_ctx && s_eval_ctx->softplus_approx_mode == 1)
            ? sd_eval_softplus_poly(d)
            : (d > 20.0f ? d : T64_FALCON_LOG1PF(T64_FALCON_EXPF(d)));
#else
        float dth = d > 20.0f ? d : T64_FALCON_LOG1PF(T64_FALCON_EXPF(d));
#endif
        float dA = T64_FALCON_EXPF(A[hd] * dth);
        for (uint32_t p = 0; p < SD_SSM_HD; ++p) {
            uint32_t row = hd * SD_SSM_HD + p;
            float xv = x[row], dtx = dth * xv;
            float m_prev = scales[row];
            float m_next = dA * m_prev + fabsf(dtx) * maxB;
            float acc = 0.0f;

            if (m_next > 1e-12f) {
                float r = sd_div_rne(dA * m_prev, m_next);
                float c = (maxB > 0.0f) ? sd_div_rne(dtx * maxB, m_next) : 0.0f;
                int32_t r_q15 = (int32_t)lrintf(r * 32767.0f);
                int32_t c_q15 = (int32_t)lrintf(c * 32767.0f);

                int32_t dot_int = 0;
                for (uint32_t n = 0; n < SD_SSM_N; ++n) {
                    int32_t val = ((int32_t)st[n] * r_q15 + (int32_t)B_q15[n] * c_q15 + 0x4000) >> 15;
                    if (val > 32767) val = 32767;
                    else if (val < -32768) val = -32768;
                    st[n] = (int16_t)val;
                    dot_int += (int32_t)st[n] * (int32_t)C_q15[n];
                }
                scales[row] = m_next;
                acc = (float)dot_int * sd_div_rne(m_next * maxC, 32767.0f * 16383.0f);
            } else {
                for (uint32_t n = 0; n < SD_SSM_N; ++n) st[n] = 0;
                scales[row] = 0.0f;
            }

            st += SD_SSM_N;
            y[row] = (acc + D[hd] * xv) * sd_silu(z[row]);
        }
    }
#endif
#else
    sd_state_t *st = (sd_state_t *)s->ssm + (size_t)L * SD_SSM_HEADS * SD_SSM_HD * SD_SSM_N;
    for (uint32_t hd = 0; hd < SD_SSM_HEADS; ++hd) {
        sd_stage_pump(); /* bf16 Mamba recurrence fallback */
        float d = dt[hd] + dt_bias[hd];
        float dth = d > 20.0f ? d : T64_FALCON_LOG1PF(T64_FALCON_EXPF(d));
        float dA = T64_FALCON_EXPF(A[hd] * dth);
        for (uint32_t p = 0; p < SD_SSM_HD; ++p) {
            float xv = x[hd * SD_SSM_HD + p], dtx = dth * xv, acc = 0.0f;
            for (uint32_t n = 0; n < SD_SSM_N; ++n) {
                float sv = SD_ST_LOAD(st[n]) * dA + dtx * B[n];
                st[n] = SD_ST_STORE(sv);
                acc += sv * C[n];
            }
            st += SD_SSM_N;
            y[hd * SD_SSM_HD + p] = (acc + D[hd] * xv) * sd_silu(z[hd * SD_SSM_HD + p]);
        }
    }
#endif
    s->prof.attn += TICKS_READ() - t0;
    SD_SCHED_MAMBA_END(L);
    SD_EARLY_MAMBA_END();
}

static void sd_norm_quant(sd_t *s, const float *w, uint32_t P)
{
    uint32_t t0 = TICKS_READ();
    for (uint32_t p = 0; p < P; ++p) {
        sd_rms_norm(s->h + (size_t)p * SD_HID, s->xn, w, s->eps);
        s->prof.norm += TICKS_READ() - t0;
        sd_quantize(s, s->xn, SD_HID, p);
        t0 = TICKS_READ();
    }
}

#if T64_EVAL_HOOKS
static void sd_apply_ffn_sparsity(sd_t *s, uint32_t L, sd_eval_ctx_t *ctx)
{
    if (!ctx || ctx->ffn_zero_groups <= 0) return;
    int M = ctx->ffn_zero_groups;
    if (M > 11) M = 11;

    typedef struct {
        float score;
        int group;
    } group_score_t;
    group_score_t scores[12];

    if (ctx->ffn_mode == 1) {
        /* Oracle energy: sum of |silu(gate) * up| in each 64-channel group */
        for (int g = 0; g < 12; ++g) {
            float sum = 0.0f;
            const float *g_ptr = s->gate + g * 64;
            for (int i = 0; i < 64; ++i) {
                sum += fabsf(g_ptr[i]);
            }
            scores[g].score = sum;
            scores[g].group = g;
        }
    } else if (ctx->ffn_mode == 2) {
        /* Deployable score: sum(|silu(gate)|) * ||W_down,g||_F */
        for (int g = 0; g < 12; ++g) {
            float sum = 0.0f;
            const float *g_ptr = s->gate + g * 64;
            for (int i = 0; i < 64; ++i) {
                sum += fabsf(g_ptr[i]);
            }
            float norm_down = 1.0f;
            if (s->down_group_norms) {
                norm_down = s->down_group_norms[L * 12 + g];
            }
            scores[g].score = sum * norm_down;
            scores[g].group = g;
        }
    } else {
        return;
    }

    /* Sort ascending by score so lowest-energy groups are first */
    for (int i = 0; i < 12; ++i) {
        for (int j = i + 1; j < 12; ++j) {
            if (scores[j].score < scores[i].score) {
                group_score_t tmp = scores[i];
                scores[i] = scores[j];
                scores[j] = tmp;
            }
        }
    }

    /* Zero out lowest M groups */
    for (int i = 0; i < M; ++i) {
        int g = scores[i].group;
        memset(s->gate + g * 64, 0, 64 * sizeof(float));
    }

    /* Track active groups in evaluation histogram */
    for (int i = M; i < 12; ++i) {
        int g = scores[i].group;
        ctx->ffn_group_hist[g]++;
        ctx->ffn_total_group_evals++;
    }
}
#endif

#if T64_FALCON_LAYER_CRC
static uint32_t sd_trace_token;
static void sd_trace_hidden(uint32_t layer, const char *op, const float *h);
#define SD_TRACE(L, OP, H) do { if (sd_trace_token < 3u) sd_trace_hidden((L), (OP), (H)); } while (0)
#else
#define SD_TRACE(L, OP, H) ((void)0)
#endif

#define sd_attention(...) SD_PH_CALL(PH_ATTN, sd_attention_fn(__VA_ARGS__))
#define sd_mamba_step(...) SD_PH_CALL(PH_MAMBA, sd_mamba_step_fn(__VA_ARGS__))
static bool sd_run_layer(sd_t *s, uint32_t L, uint32_t P, uint32_t pos0)
{
    const float *lp = sd_lp(s, L);
    SD_TRACE(L, "input", s->h + (size_t)(P - 1u) * SD_HID);
#if T64_LOOKAHEAD_QKV || T64_LOOKAHEAD_MAMBA_OVERLAP || T64_LOOKAHEAD_FFN
    if (P == 1) {
        sd_norm_quant(s, lp + SD_LP_LN_IN, 1);
        if (!sd_project(s, sd_tensor(s, L, SD_IN), 1, s->proj)) return false;

#if T64_LOOKAHEAD_MAMBA_OVERLAP && T64_LOOKAHEAD_QKV
        /* Lookahead: Submit SD_Q to RSP into dots buffer 0 */
        const sd_tensor_t *T_q = sd_tensor(s, L, SD_Q);
        const uint8_t *w_q = sd_slab_acquire(s, (uint32_t)(T_q - s->tensors), 0);
        uint32_t meta_q_bytes = (T_q->cols / SD_GROUP) * T_q->slab_rows * 4u;
        memcpy(s->meta_hold, w_q + T_q->code_bytes, meta_q_bytes);
        sd_syncpoint_t sync_q = sd_gemv_slab_submit_async(s, T_q, w_q, 0, 0);

        /* Concurrently evaluate Mamba causal conv and bounding scale parameters on CPU */
        sd_mamba_step(s, L, s->proj, s->proj + SD_SSM_DIM);

        /* Submit SD_K to RSP into dots buffer 1 */
        const sd_tensor_t *T_k = sd_tensor(s, L, SD_K);
        const uint8_t *w_k = sd_slab_acquire(s, (uint32_t)(T_k - s->tensors), 0);
        sd_syncpoint_t sync_k = sd_gemv_slab_submit_async(s, T_k, w_k, 0, 1);

        /* While RSP computes SD_K in dots buf 1, CPU finishes SD_Q epilogue from dots buf 0 */
        sd_gemv_slab_finish_async(s, T_q, s->meta_hold, 0, 0, sync_q, s->q);

        /* Now copy SD_K metadata to meta_hold (w_k in slab[1] is intact) */
        uint32_t meta_k_bytes = (T_k->cols / SD_GROUP) * T_k->slab_rows * 4u;
        memcpy(s->meta_hold, w_k + T_k->code_bytes, meta_k_bytes);

        /* Submit SD_V to RSP into dots buffer 0 */
        const sd_tensor_t *T_v = sd_tensor(s, L, SD_V);
        const uint8_t *w_v = sd_slab_acquire(s, (uint32_t)(T_v - s->tensors), 0);
        sd_syncpoint_t sync_v = sd_gemv_slab_submit_async(s, T_v, w_v, 0, 0);

        /* While RSP computes SD_V in dots buf 0, CPU finishes SD_K epilogue from dots buf 1 */
        sd_gemv_slab_finish_async(s, T_k, s->meta_hold, 0, 1, sync_k, s->kb);

        /* CPU finishes SD_V epilogue from dots buf 0 */
        const uint32_t *meta_v = (const uint32_t *)(w_v + T_v->code_bytes);
        sd_gemv_slab_finish_async(s, T_v, meta_v, 0, 0, sync_v, s->vb);
#elif T64_LOOKAHEAD_MAMBA_OVERLAP
        /* Overlap SD_Q with Mamba, sequential K and V */
        const sd_tensor_t *T_q = sd_tensor(s, L, SD_Q);
        const uint8_t *w_q = sd_slab_acquire(s, (uint32_t)(T_q - s->tensors), 0);
        uint32_t meta_q_bytes = (T_q->cols / SD_GROUP) * T_q->slab_rows * 4u;
        memcpy(s->meta_hold, w_q + T_q->code_bytes, meta_q_bytes);
        sd_syncpoint_t sync_q = sd_gemv_slab_submit_async(s, T_q, w_q, 0, 0);

        sd_mamba_step(s, L, s->proj, s->proj + SD_SSM_DIM);
        sd_gemv_slab_finish_async(s, T_q, s->meta_hold, 0, 0, sync_q, s->q);

        if (!sd_project(s, sd_tensor(s, L, SD_K), 1, s->kb) ||
            !sd_project(s, sd_tensor(s, L, SD_V), 1, s->vb)) return false;
#elif T64_LOOKAHEAD_QKV
        /* Sequential Mamba, lookahead Q, K, V */
        sd_mamba_step(s, L, s->proj, s->proj + SD_SSM_DIM);

        const sd_tensor_t *T_q = sd_tensor(s, L, SD_Q);
        const uint8_t *w_q = sd_slab_acquire(s, (uint32_t)(T_q - s->tensors), 0);
        uint32_t meta_q_bytes = (T_q->cols / SD_GROUP) * T_q->slab_rows * 4u;
        memcpy(s->meta_hold, w_q + T_q->code_bytes, meta_q_bytes);
        sd_syncpoint_t sync_q = sd_gemv_slab_submit_async(s, T_q, w_q, 0, 0);

        const sd_tensor_t *T_k = sd_tensor(s, L, SD_K);
        const uint8_t *w_k = sd_slab_acquire(s, (uint32_t)(T_k - s->tensors), 0);
        sd_syncpoint_t sync_k = sd_gemv_slab_submit_async(s, T_k, w_k, 0, 1);

        sd_gemv_slab_finish_async(s, T_q, s->meta_hold, 0, 0, sync_q, s->q);

        uint32_t meta_k_bytes = (T_k->cols / SD_GROUP) * T_k->slab_rows * 4u;
        memcpy(s->meta_hold, w_k + T_k->code_bytes, meta_k_bytes);

        const sd_tensor_t *T_v = sd_tensor(s, L, SD_V);
        const uint8_t *w_v = sd_slab_acquire(s, (uint32_t)(T_v - s->tensors), 0);
        sd_syncpoint_t sync_v = sd_gemv_slab_submit_async(s, T_v, w_v, 0, 0);

        sd_gemv_slab_finish_async(s, T_k, s->meta_hold, 0, 1, sync_k, s->kb);

        const uint32_t *meta_v = (const uint32_t *)(w_v + T_v->code_bytes);
        sd_gemv_slab_finish_async(s, T_v, meta_v, 0, 0, sync_v, s->vb);
#else
        /* Neither MAMBA_OVERLAP nor QKV */
        sd_mamba_step(s, L, s->proj, s->proj + SD_SSM_DIM);
        if (!sd_project(s, sd_tensor(s, L, SD_Q), 1, s->q) ||
            !sd_project(s, sd_tensor(s, L, SD_K), 1, s->kb) ||
            !sd_project(s, sd_tensor(s, L, SD_V), 1, s->vb)) return false;
#endif

        /* GQA attention: RoPE, KV cache update, causal attention */
        uint32_t t0 = TICKS_READ();
        uint32_t pos = pos0;
#if T64_FALCON_FINE_PROFILE
        uint32_t t_rope0 = TICKS_READ();
#endif
        sd_rope(s, s->q, pos, SD_QH);
        sd_rope(s, s->kb, pos, SD_KVH);
#if T64_FALCON_FINE_PROFILE
        s->prof.attn_rope += TICKS_READ() - t_rope0;
#endif
        sd_kv_store(s, L, 0, pos, s->kb);
        sd_kv_store(s, L, 1, pos, s->vb);
        s->prof.attn += TICKS_READ() - t0;
        sd_attention(s, L, 1, pos0);

        sd_quantize(s, s->q, SD_HID, 0);
        if (!sd_project(s, sd_tensor(s, L, SD_O), 1, s->q)) return false;
        for (size_t i = 0; i < SD_HID; ++i) s->h[i] += s->q[i];
        SD_TRACE(L, "attention_residual", s->h);

        sd_quantize(s, s->proj + SD_SSM_DIM, SD_SSM_DIM, 0);
        if (!sd_project(s, sd_tensor(s, L, SD_OUT), 1, s->q)) return false;
        for (size_t i = 0; i < SD_HID; ++i) s->h[i] += s->q[i];
        SD_TRACE(L, "mamba_residual", s->h);

        sd_norm_quant(s, lp + SD_LP_LN_FF, 1);

#if T64_LOOKAHEAD_FFN
        /* Lookahead: Submit SD_GATE into dots buf 0, SD_UP into dots buf 1 */
        const sd_tensor_t *T_gate = sd_tensor(s, L, SD_GATE);
        const uint8_t *w_gate = sd_slab_acquire(s, (uint32_t)(T_gate - s->tensors), 0);
        uint32_t meta_gate_bytes = (T_gate->cols / SD_GROUP) * T_gate->slab_rows * 4u;
        memcpy(s->meta_hold, w_gate + T_gate->code_bytes, meta_gate_bytes);
        sd_syncpoint_t sync_gate = sd_gemv_slab_submit_async(s, T_gate, w_gate, 0, 0);

        const sd_tensor_t *T_up = sd_tensor(s, L, SD_UP);
        const uint8_t *w_up = sd_slab_acquire(s, (uint32_t)(T_up - s->tensors), 0);
        sd_syncpoint_t sync_up = sd_gemv_slab_submit_async(s, T_up, w_up, 0, 1);

        /* While RSP computes SD_UP in dots buf 1, CPU finishes SD_GATE epilogue from dots buf 0 */
        sd_gemv_slab_finish_async(s, T_gate, s->meta_hold, 0, 0, sync_gate, s->gate);

        /* CPU finishes SD_UP epilogue from dots buf 1 */
        const uint32_t *meta_up = (const uint32_t *)(w_up + T_up->code_bytes);
        sd_gemv_slab_finish_async(s, T_up, meta_up, 0, 1, sync_up, s->up);
#else
        if (!sd_project(s, sd_tensor(s, L, SD_GATE), 1, s->gate) ||
            !sd_project(s, sd_tensor(s, L, SD_UP), 1, s->up)) return false;
#endif

        t0 = TICKS_READ();
        for (size_t i = 0; i < SD_FFN; ++i)
            s->gate[i] = sd_silu(s->gate[i]) * s->up[i];
        s->prof.norm += TICKS_READ() - t0;

        sd_quantize(s, s->gate, SD_FFN, 0);
        if (!sd_project(s, sd_tensor(s, L, SD_DOWN), 1, s->q)) return false;
        for (size_t i = 0; i < SD_HID; ++i) s->h[i] += s->q[i];
        SD_TRACE(L, "ffn_residual", s->h);
        return true;
    }
#endif
    sd_norm_quant(s, lp + SD_LP_LN_IN, P);
    if (!sd_project(s, sd_tensor(s, L, SD_IN), P, s->proj)) return false;

    /* Mamba2 mixer: sequential over positions (state recurrence).
     * Executed immediately while s->proj is hot in VR4300 D-cache.
     * Output y is written into the upper half of s->proj (offset SD_SSM_DIM),
     * safe because xbc was already consumed into local conv history/buffer. */
    for (uint32_t p = 0; p < P; ++p) {
        sd_stage_pump(); /* fill PI-idle between recurrence steps */
        sd_mamba_step(s, L, s->proj + (size_t)p * SD_PROJ,
            s->proj + (size_t)p * SD_PROJ + SD_SSM_DIM);
    }

    if (!sd_project(s, sd_tensor(s, L, SD_Q), P, s->q) ||
        !sd_project(s, sd_tensor(s, L, SD_K), P, s->kb) ||
        !sd_project(s, sd_tensor(s, L, SD_V), P, s->vb))
        return false;

    /* GQA attention: RoPE, KV cache update, causal attention (result replaces q). */
    uint32_t t0 = TICKS_READ();
    for (uint32_t p = 0; p < P; ++p) {
        uint32_t pos = pos0 + p;
#if T64_FALCON_FINE_PROFILE
        uint32_t t_rope0 = TICKS_READ();
#endif
        sd_rope(s, s->q + (size_t)p * SD_HID, pos, SD_QH);
        sd_rope(s, s->kb + (size_t)p * SD_KVW, pos, SD_KVH);
#if T64_FALCON_FINE_PROFILE
        s->prof.attn_rope += TICKS_READ() - t_rope0;
#endif
        sd_kv_store(s, L, 0, pos, s->kb + (size_t)p * SD_KVW);
        sd_kv_store(s, L, 1, pos, s->vb + (size_t)p * SD_KVW);
    }
    s->prof.attn += TICKS_READ() - t0;
    sd_attention(s, L, P, pos0);

    for (uint32_t p = 0; p < P; ++p)
        sd_quantize(s, s->q + (size_t)p * SD_HID, SD_HID, p);
    if (!sd_project(s, sd_tensor(s, L, SD_O), P, s->q)) return false;
    for (size_t i = 0; i < (size_t)P * SD_HID; ++i) {
        if ((i & 127u) == 0u) sd_stage_pump(); /* CPU residual accumulation */
        s->h[i] += s->q[i];
    }
    SD_TRACE(L, "attention_residual", s->h + (size_t)(P - 1u) * SD_HID);
    for (uint32_t p = 0; p < P; ++p)
        sd_quantize(s, s->proj + (size_t)p * SD_PROJ + SD_SSM_DIM, SD_SSM_DIM, p);
    if (!sd_project(s, sd_tensor(s, L, SD_OUT), P, s->q)) return false;
    for (size_t i = 0; i < (size_t)P * SD_HID; ++i) {
        if ((i & 127u) == 0u) sd_stage_pump(); /* CPU residual accumulation */
        s->h[i] += s->q[i];
    }
    SD_TRACE(L, "mamba_residual", s->h + (size_t)(P - 1u) * SD_HID);

    sd_norm_quant(s, lp + SD_LP_LN_FF, P);
    if (!sd_project(s, sd_tensor(s, L, SD_GATE), P, s->gate) ||
        !sd_project(s, sd_tensor(s, L, SD_UP), P, s->up))
        return false;
    t0 = TICKS_READ();
    for (size_t i = 0; i < (size_t)P * SD_FFN; ++i) {
        if ((i & 63u) == 0u) sd_stage_pump(); /* CPU FFN elementwise window */
        s->gate[i] = sd_silu(s->gate[i]) * s->up[i];
    }
    s->prof.norm += TICKS_READ() - t0;
#if T64_EVAL_HOOKS
    if (s_eval_ctx && s_eval_ctx->ffn_zero_groups > 0 && P == 1) {
        sd_apply_ffn_sparsity(s, L, s_eval_ctx);
    }
#endif
    for (uint32_t p = 0; p < P; ++p)
        sd_quantize(s, s->gate + (size_t)p * SD_FFN, SD_FFN, p);
    if (!sd_project(s, sd_tensor(s, L, SD_DOWN), P, s->q)) return false;
    for (size_t i = 0; i < (size_t)P * SD_HID; ++i) {
        if ((i & 127u) == 0u) sd_stage_pump(); /* CPU residual accumulation */
        s->h[i] += s->q[i];
    }
    SD_TRACE(L, "ffn_residual", s->h + (size_t)(P - 1u) * SD_HID);
    return !s->io_failed;
}

/* h[p] = embedding row of token (dequantized g64 affine INT4). Codes live in the
 * rows-in-lanes block layout: the 8-row block holds 16 vectors of 8 u16 lanes. */
static bool sd_embed(sd_t *s, uint32_t token, float *out)
{
    const sd_tensor_t *T = &s->tensors[0];
    if (token >= SD_VOCAB) return false;
#if T64_FALCON_W8
    uint32_t slab = token / T->slab_rows, row = token % T->slab_rows;
#if defined(T64_FALCON_W8_EMBED_GATHER) && T64_FALCON_W8_EMBED_GATHER
    // Prediction and tied head still use their full original slabs. Only
    // the single input row is fetched here, with identical group arithmetic.
    if (slab >= T->slab_count || T->cols != SD_HID) return false;
    uint32_t base = T->offset + slab * T->slab_bytes;
    uint8_t codes[32] __attribute__((aligned(16)));
    uint8_t meta[4] __attribute__((aligned(16)));
    for (uint32_t g = 0; g < T->cols / 32u; ++g) {
        uint32_t group_row = g * T->slab_rows + row;
        if (!sd_rom_read(s, base + group_row * 32u, codes, sizeof(codes)) ||
            !sd_rom_read(s, base + T->code_bytes + group_row * 4u, meta, sizeof(meta)) ||
            !falcon_w8_embedding_group(codes, meta, out + g * 32u)) return false;
    }
#else
    const uint8_t *data = sd_slab_acquire(s, 0, slab);
    if (s->io_failed || !falcon_w8_embedding(data, T->slab_rows, T->cols, row, out)) return false;
#endif
    for (uint32_t i = 0; i < T->cols; ++i) {
        if ((i & 127u) == 0u) sd_stage_pump(); /* CPU embedding rescale */
        out[i] *= 0.11083984375f;
    }
    return true;
#else
#if T64_FALCON_VOCAB_SHORTLIST
    if (s->inv_perm) token = (uint32_t)s->inv_perm[token];
#endif
    uint32_t slab = token / T->slab_rows, row = token % T->slab_rows;
    uint32_t groups = T->cols / SD_GROUP;
    uint32_t base = T->offset + slab * T->slab_bytes;
    uint32_t meta[16] __attribute__((aligned(16)));
    uint8_t blk[256] __attribute__((aligned(16)));
    for (uint32_t g = 0; g < groups; ++g)
        if (!sd_rom_read(s, base + T->code_bytes + (g * T->slab_rows + row) * 4u, &meta[g], 4u))
            return false;
    for (uint32_t g = 0; g < groups; ++g) {
        if (!sd_rom_read(s, base + g * T->slab_rows * 32u + (row >> 3) * 256u, blk, 256u))
            return false;
        uint32_t m = SD_META(meta[g]);
#if T64_FALCON_RSP_EPI_B1
        float scale, bias;
        if (s->tile_exp) {
            uint32_t tile = slab * (T->slab_rows / 8u) + (row / 8u);
            uint32_t exp_word = SD_META(s->tile_exp[tile]);
            int16_t e_sc = (int16_t)(exp_word >> 16);
            int16_t e_bi = (int16_t)(exp_word & 0xFFFF);
            float f_sc = ldexpf(1.0f, (int)e_sc - 14);
            float f_bi = ldexpf(1.0f, (int)e_bi - 14);
            scale = (float)(int16_t)(m >> 16) * f_sc;
            bias = (float)(int16_t)(m & 0xFFFF) * f_bi;
        } else {
            scale = sd_bits_f32(m & 0xFFFF0000u);
            bias = sd_bits_f32(m << 16);
        }
#else
        float scale = sd_bits_f32(m & 0xFFFF0000u), bias = sd_bits_f32(m << 16);
#endif
        for (uint32_t j = 0; j < 16u; ++j) {
            const uint8_t *lane = blk + j * 16u + (row & 7u) * 2u;
            uint32_t word = ((uint32_t)lane[0] << 8) | lane[1];
            for (uint32_t k = 0; k < 4u; ++k)
                out[g * SD_GROUP + 4u * j + k] = scale * (float)((word >> (4u * k)) & 0xFu) + bias;
        }
    }
    return true;
#endif /* T64_FALCON_W8 */
}

/* Final norm + tied vocabulary projection of h[last]; greedy token choice. */
#if T64_FALCON_VOCAB_SHORTLIST
static bool sd_init_centroids(sd_t *s)
{
    const sd_tensor_t *T = &s->tensors[0];
    const uint32_t S = T->slab_rows, groups = T->cols / SD_GROUP;
    const uint32_t total_floats = T->slab_count * T->cols;

    /* Load permutation tables if available */
    s->perm = NULL;
    s->inv_perm = NULL;
    const char *perm_paths[] = {
        "falcon_vocab_permutation.bin",
        "data/falcon_vocab_permutation.bin",
        "../../data/falcon_vocab_permutation.bin",
        NULL
    };
    for (int i = 0; perm_paths[i]; ++i) {
        FILE *f_perm = fopen(perm_paths[i], "rb");
        if (f_perm) {
            s->perm = sd_alloc((size_t)SD_VOCAB * sizeof(uint16_t));
            s->inv_perm = sd_alloc((size_t)SD_VOCAB * sizeof(uint16_t));
            if (s->perm && s->inv_perm) {
                fread(s->perm, sizeof(uint16_t), SD_VOCAB, f_perm);
                fread(s->inv_perm, sizeof(uint16_t), SD_VOCAB, f_perm);
            }
            fclose(f_perm);
            break;
        }
    }
    if (!s->inv_perm) {
        const char *inv_paths[] = {
            "falcon_vocab_inv_perm.bin",
            "data/falcon_vocab_inv_perm.bin",
            "../../data/falcon_vocab_inv_perm.bin",
            NULL
        };
        for (int i = 0; inv_paths[i]; ++i) {
            FILE *f_inv = fopen(inv_paths[i], "rb");
            if (f_inv) {
                s->inv_perm = sd_alloc((size_t)SD_VOCAB * sizeof(uint16_t));
                s->perm = sd_alloc((size_t)SD_VOCAB * sizeof(uint16_t));
                if (s->inv_perm && s->perm) {
                    fread(s->inv_perm, sizeof(uint16_t), SD_VOCAB, f_inv);
                    for (uint32_t t = 0; t < SD_VOCAB; ++t) {
                        s->perm[s->inv_perm[t]] = (uint16_t)t;
                    }
                }
                fclose(f_inv);
                break;
            }
        }
#ifndef T64_NATIVE_SMOL
        if (!s->inv_perm) {
            int h_inv = dfs_open("falcon_vocab_inv_perm.bin");
            if (h_inv >= 0) {
                s->inv_perm = sd_alloc((size_t)SD_VOCAB * sizeof(uint16_t));
                s->perm = sd_alloc((size_t)SD_VOCAB * sizeof(uint16_t));
                if (s->inv_perm && s->perm) {
                    dfs_read(s->inv_perm, 1, SD_VOCAB * sizeof(uint16_t), h_inv);
                    for (uint32_t t = 0; t < SD_VOCAB; ++t) {
                        s->perm[s->inv_perm[t]] = (uint16_t)t;
                    }
                }
                dfs_close(h_inv);
            }
        }
#endif
    }

    /* 1. Try sidecar file if available */
    const char *sidecar_paths[] = {
        "falcon_vocab_centroids.bin",
        "data/falcon_vocab_centroids.bin",
        "../../data/falcon_vocab_centroids.bin",
        NULL
    };
    for (int i = 0; sidecar_paths[i]; ++i) {
        FILE *f_sidecar = fopen(sidecar_paths[i], "rb");
        if (f_sidecar) {
            size_t n = fread(s->centroids, sizeof(float), total_floats, f_sidecar);
            fclose(f_sidecar);
            if (n == total_floats) return true;
        }
    }

    /* 2. Compute block-mean centroids from pack at load time */
    uint8_t *slab = s->slab[0];
    for (uint32_t slab_idx = 0; slab_idx < T->slab_count; ++slab_idx) {
        if (!sd_rom_read(s, T->offset + slab_idx * T->slab_bytes, slab, T->slab_bytes))
            return false;
        float *c = s->centroids + (size_t)slab_idx * T->cols;
        for (uint32_t i = 0; i < T->cols; ++i) c[i] = 0.0f;
        const uint32_t *meta = (const uint32_t *)(slab + T->code_bytes);
        for (uint32_t r = 0; r < S; ++r) {
#if T64_FALCON_RSP_EPI_B1
            float f_sc = 1.0f, f_bi = 1.0f;
            if (s->tile_exp) {
                uint32_t tile = slab_idx * (S / 8u) + (r / 8u);
                uint32_t exp_word = SD_META(s->tile_exp[tile]);
                int16_t e_sc = (int16_t)(exp_word >> 16);
                int16_t e_bi = (int16_t)(exp_word & 0xFFFF);
                f_sc = ldexpf(1.0f, (int)e_sc - 14);
                f_bi = ldexpf(1.0f, (int)e_bi - 14);
            }
#endif
            for (uint32_t g = 0; g < groups; ++g) {
                uint32_t m = SD_META(meta[g * S + r]);
#if T64_FALCON_RSP_EPI_B1
                float scale, bias;
                if (s->tile_exp) {
                    scale = (float)(int16_t)(m >> 16) * f_sc;
                    bias = (float)(int16_t)(m & 0xFFFF) * f_bi;
                } else {
                    scale = sd_bits_f32(m & 0xFFFF0000u);
                    bias = sd_bits_f32(m << 16);
                }
#else
                float scale = sd_bits_f32(m & 0xFFFF0000u);
                float bias = sd_bits_f32(m << 16);
#endif
                const uint8_t *blk = slab + (size_t)g * S * 32u + (size_t)(r >> 3) * 256u;
                uint32_t row_rem = r & 7u;
                for (uint32_t j = 0; j < 16u; ++j) {
                    const uint8_t *lane = blk + j * 16u + row_rem * 2u;
                    uint32_t word = ((uint32_t)lane[0] << 8) | lane[1];
                    for (uint32_t k = 0; k < 4u; ++k) {
                        uint32_t code = (word >> (4u * k)) & 0xFu;
                        c[g * SD_GROUP + 4u * j + k] += scale * (float)code + bias;
                    }
                }
            }
        }
        float inv_rows = sd_div_rne(1.0f, (float)S);
        for (uint32_t i = 0; i < T->cols; ++i) c[i] *= inv_rows;
    }
    s->prof.bytes = 0;
    return true;
}
#endif

#if T64_FALCON_TOKEN_CRC || T64_FALCON_LAYER_CRC
static uint32_t sd_crc32_float(uint32_t crc, float value)
{
    static uint32_t table[256];
    static bool ready;
    if (!ready) {
        for (uint32_t i = 0; i < 256u; ++i) {
            uint32_t c = i;
            for (uint32_t k = 0; k < 8u; ++k)
                c = (c >> 1) ^ (0xEDB88320u & (uint32_t)-(int32_t)(c & 1u));
            table[i] = c;
        }
        ready = true;
    }
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    uint32_t c = ~crc;
    c = (c >> 8) ^ table[(c ^ (bits >> 24)) & 0xffu];
    c = (c >> 8) ^ table[(c ^ (bits >> 16)) & 0xffu];
    c = (c >> 8) ^ table[(c ^ (bits >> 8)) & 0xffu];
    c = (c >> 8) ^ table[(c ^ bits) & 0xffu];
    return ~c;
}
#endif

#if T64_FALCON_LAYER_CRC
static void sd_trace_hidden(uint32_t layer, const char *op, const float *h)
{
    uint32_t crc = 0;
    for (uint32_t i = 0; i < SD_HID; ++i) crc = sd_crc32_float(crc, h[i]);
    debugf("T64BENCH,FALCON_LAYER_CRC,token=%" PRIu32 ",layer=%" PRIu32 ",op=%s,crc=%08" PRIx32 "\n",
           sd_trace_token, layer, op, crc);
}
#endif

static bool sd_head_greedy_fn(sd_t *s, const float *hlast, uint32_t *token, float *logit)
{
    const sd_tensor_t *T = &s->tensors[0];
    sd_rms_norm(hlast, s->xn, s->params + (size_t)SD_LAYERS * SD_LP_SIZE, s->eps);
    sd_quantize(s, s->xn, SD_HID, 0);
    float *out = s->logits; /* scratch: one slab of logits */
    float best = -INFINITY;
    uint32_t best_id = 0;
    float second_best = -INFINITY;
    uint32_t second_best_id = 0;
#if T64_FALCON_TOKEN_CRC
    s->last_logits_crc = 0;
#endif

#if !T64_FALCON_VOCAB_SHORTLIST
#if T64_LOOKAHEAD_HEAD
    uint32_t pin = s->pin_slabs;
    if (pin > T->slab_count) pin = T->slab_count;

    if (pin > 0) {
        uint32_t buf = 0;
        const uint8_t *w_cur = s->pin;
        uint32_t meta_bytes = (T->cols / SD_GROUP) * T->slab_rows * 4u;
        memcpy(s->meta_hold, w_cur + T->code_bytes, meta_bytes);
        sd_syncpoint_t sync_cur = sd_gemv_slab_submit_async(s, T, w_cur, 0, buf);

        for (uint32_t slab = 0; slab < pin; ++slab) {
            uint32_t next_slab = slab + 1;
            uint32_t next_buf = buf ^ 1u;
            const uint8_t *w_next = NULL;
            sd_syncpoint_t sync_next = 0;
            if (next_slab < pin) {
                w_next = s->pin + (size_t)next_slab * T->slab_bytes;
                sync_next = sd_gemv_slab_submit_async(s, T, w_next, 0, next_buf);
            }
            sd_gemv_slab_finish_async(s, T, slab, s->meta_hold, 0, buf, sync_cur, out);
            for (uint32_t r = 0; r < T->slab_rows; ++r) {
                float v = out[r];
                if (!(v == v)) return false; /* NaN */
                uint32_t id = slab * T->slab_rows + r;
#if T64_FALCON_TOKEN_CRC
                if (id < s->vocab) s->last_logits_crc = sd_crc32_float(s->last_logits_crc, v);
#endif
                if (v > best) {
                    second_best = best;
                    second_best_id = best_id;
                    best = v;
                    best_id = id;
                } else if (v > second_best) {
                    second_best = v;
                    second_best_id = id;
                }
            }
            if (next_slab < pin) {
                memcpy(s->meta_hold, w_next + T->code_bytes, meta_bytes);
            }
            sync_cur = sync_next;
            buf = next_buf;
        }
    }

    for (uint32_t slab = pin; slab < T->slab_count; ++slab) {
        const uint8_t *w = sd_slab_acquire(s, 0, slab);
        sd_gemv_slab(s, T, w, slab, 0, out);
        for (uint32_t r = 0; r < T->slab_rows; ++r) {
            float v = out[r];
            if (!(v == v)) return false; /* NaN */
            uint32_t id = slab * T->slab_rows + r;
#if T64_FALCON_TOKEN_CRC
            if (id < s->vocab) s->last_logits_crc = sd_crc32_float(s->last_logits_crc, v);
#endif
            if (v > best) {
                second_best = best;
                second_best_id = best_id;
                best = v;
                best_id = id;
            } else if (v > second_best) {
                second_best = v;
                second_best_id = id;
            }
        }
    }
#else
#if T64_FALCON_W8
    uint64_t head_acquire = 0, head_gemv = 0, head_sample = 0;
    uint64_t head_rsp0 = s->prof.rsp, head_epi0 = s->prof.epi;
#endif
    for (uint32_t slab = 0; slab < T->slab_count; ++slab) {
#if T64_MODEL_HARDWARE_TELEMETRY && !defined(T64_NATIVE_SMOL) && T64_FALCON_STALL_DIAGNOSTICS
        if (sd_diag_head_step == 1u) {
            (void)sd_persist_checkpoint(T64_HW_STAGE_DECODE_HEAD, slab,
                T->slab_count, 1u);
            debugf("T64BENCH,HEAD_PROGRESS,step=%" PRIu32 ",slab=%" PRIu32
                ",slabs=%" PRIu32 ",phase=before_acquire\n",
                sd_diag_head_step, slab, T->slab_count);
        }
#endif
#if T64_FALCON_W8
        uint32_t head_t = TICKS_READ();
#endif
#if SD_ASYNC_ACTIVE && T64_FALCON_W8_RSP
        uint32_t split = !s->pin_slabs ? sd_w8_split_groups(T) : 0;
        const uint8_t *w = split ? NULL : sd_slab_acquire(s, 0, slab);
#else
        const uint8_t *w = sd_slab_acquire(s, 0, slab);
#endif
#if T64_FALCON_W8
        head_acquire += (uint32_t)(TICKS_READ() - head_t);
        head_t = TICKS_READ();
#endif
#if T64_MODEL_HARDWARE_TELEMETRY && !defined(T64_NATIVE_SMOL) && T64_FALCON_STALL_DIAGNOSTICS
        if (sd_diag_head_step == 1u) {
            (void)sd_persist_checkpoint(T64_HW_STAGE_DECODE_HEAD, slab,
                T->slab_count, 2u);
            debugf("T64BENCH,HEAD_PROGRESS,step=%" PRIu32 ",slab=%" PRIu32
                ",slabs=%" PRIu32 ",phase=after_acquire\n",
                sd_diag_head_step, slab, T->slab_count);
        }
#endif
#if SD_ASYNC_ACTIVE && T64_FALCON_W8_RSP
        if (split) {
            if (!sd_w8_project_split(s, T, 0, slab, split, out)) return false;
        } else
#endif
        sd_gemv_slab(s, T, w, slab, 0, out);
#if T64_FALCON_W8
        head_gemv += (uint32_t)(TICKS_READ() - head_t);
        head_t = TICKS_READ();
#endif
#if T64_MODEL_HARDWARE_TELEMETRY && !defined(T64_NATIVE_SMOL) && T64_FALCON_STALL_DIAGNOSTICS
        if (sd_diag_head_step == 1u) {
            (void)sd_persist_checkpoint(T64_HW_STAGE_DECODE_HEAD, slab,
                T->slab_count, 3u);
            debugf("T64BENCH,HEAD_PROGRESS,step=%" PRIu32 ",slab=%" PRIu32
                ",slabs=%" PRIu32 ",phase=after_gemv\n",
                sd_diag_head_step, slab, T->slab_count);
        }
#endif
        for (uint32_t r = 0; r < T->slab_rows; ++r) {
            if ((r & 63u) == 0u) sd_stage_pump(); /* head logit scan/sampling */
            float v = out[r];
            if (!(v == v)) return false; /* NaN */
            uint32_t id = slab * T->slab_rows + r;
#if T64_FALCON_TOKEN_CRC
            if (id < s->vocab) s->last_logits_crc = sd_crc32_float(s->last_logits_crc, v);
#endif
            if (v > best) {
                second_best = best;
                second_best_id = best_id;
                best = v;
                best_id = id;
            } else if (v > second_best) {
                second_best = v;
                second_best_id = id;
            }
        }
#if T64_FALCON_W8
        head_sample += (uint32_t)(TICKS_READ() - head_t);
#endif
    }
#if T64_FALCON_W8
    debugf("T64BENCH,W8_HEAD_PROFILE,acquire=%llu,gemv=%llu,sample=%llu,rsp=%llu,epi=%llu\n",
        (unsigned long long)head_acquire, (unsigned long long)head_gemv,
        (unsigned long long)head_sample, (unsigned long long)(s->prof.rsp - head_rsp0),
        (unsigned long long)(s->prof.epi - head_epi0));
#endif
#endif
    /*
     * Publish the next complete forward+head cycle after consuming the full
     * vocabulary head. Without this, only the initialization cycle is queued;
     * later tokens fall back to one-descriptor ring resets and can deadlock on
     * the first head slab after the incremental forward pass.
     */
    sd_ring_publish_forward(s);
#else
    /* 1. Evaluate resident pinned slabs from RDRAM (0 ROM DMA bytes) */
    for (uint32_t slab = 0; slab < s->pin_slabs; ++slab) {
        const uint8_t *w = s->pin + (size_t)slab * T->slab_bytes;
        sd_gemv_slab(s, T, w, slab, 0, out);
        for (uint32_t r = 0; r < T->slab_rows; ++r) {
            float v = out[r];
            if (!(v == v)) return false; /* NaN */
            uint32_t id = slab * T->slab_rows + r;
#if T64_FALCON_TOKEN_CRC
            if (id < s->vocab) s->last_logits_crc = sd_crc32_float(s->last_logits_crc, v);
#endif
            if (v > best) {
                second_best = best;
                second_best_id = best_id;
                best = v;
                best_id = id;
            } else if (v > second_best) {
                second_best = v;
                second_best_id = id;
            }
        }
    }

    /* 2. Cheaply score centroid blocks for unpinned slabs */
    uint32_t unpinned_count = T->slab_count > s->pin_slabs ? T->slab_count - s->pin_slabs : 0u;
    uint32_t K = T64_FALCON_VOCAB_K;
#if defined(T64_NATIVE_SMOL) || defined(T64_NATIVE_FALCON)
    const char *k_env = getenv("T64_VOCAB_K");
    if (k_env) K = (uint32_t)atoi(k_env);
#endif
    if (K > unpinned_count) K = unpinned_count;

    if (K > 0) {
        typedef struct {
            float score;
            uint32_t slab;
        } sd_slab_score_t;
        sd_slab_score_t scores[32];
        for (uint32_t i = 0; i < unpinned_count; ++i) {
            uint32_t slab = s->pin_slabs + i;
            const float *c = s->centroids + (size_t)slab * T->cols;
            float dot = 0.0f;
            for (uint32_t j = 0; j < T->cols; ++j) {
                dot += c[j] * s->xn[j];
            }
            scores[i].score = dot;
            scores[i].slab = slab;
        }

        /* Sort unpinned slabs by centroid score descending */
        for (uint32_t i = 1; i < unpinned_count; ++i) {
            sd_slab_score_t tmp = scores[i];
            uint32_t j = i;
            while (j > 0 && scores[j - 1].score < tmp.score) {
                scores[j] = scores[j - 1];
                --j;
            }
            scores[j] = tmp;
        }

        /* Sort top-K selected slabs by slab index ascending for sequential ROM streaming */
        uint32_t chosen[32];
        for (uint32_t i = 0; i < K; ++i) chosen[i] = scores[i].slab;
        for (uint32_t i = 1; i < K; ++i) {
            uint32_t tmp = chosen[i];
            uint32_t j = i;
            while (j > 0 && chosen[j - 1] > tmp) {
                chosen[j] = chosen[j - 1];
                --j;
            }
            chosen[j] = tmp;
        }

        sd_ring_publish_head(chosen, K);

        for (uint32_t k = 0; k < K; ++k) {
            uint32_t slab = chosen[k];
            const uint8_t *w = sd_slab_acquire(s, 0, slab);
            sd_gemv_slab(s, T, w, slab, 0, out);
            for (uint32_t r = 0; r < T->slab_rows; ++r) {
                float v = out[r];
                if (!(v == v)) return false; /* NaN */
                uint32_t id = slab * T->slab_rows + r;
#if T64_FALCON_TOKEN_CRC
                if (id < s->vocab) s->last_logits_crc = sd_crc32_float(s->last_logits_crc, v);
#endif
                if (v > best) {
                    second_best = best;
                    second_best_id = best_id;
                    best = v;
                    best_id = id;
                } else if (v > second_best) {
                    second_best = v;
                    second_best_id = id;
                }
            }
        }
        sd_ring_publish_forward(s);
    }
#endif

#if T64_FALCON_VOCAB_SHORTLIST
    if (s->perm && best_id < SD_VOCAB) best_id = (uint32_t)s->perm[best_id];
    if (s->perm && second_best_id < SD_VOCAB) second_best_id = (uint32_t)s->perm[second_best_id];
#endif

    s->last_best_logit = best;
    s->last_second_logit = second_best;
    s->last_margin = best - second_best;
    s->last_second_token = second_best_id;

    if (s->io_failed) return false;
    *token = best_id;
    *logit = best;
    return true;
}

static bool sd_head_greedy(sd_t *s, const float *hlast, uint32_t *token, float *logit)
{
    sd_acct_head_set(1);
    bool ok = sd_head_greedy_fn(s, hlast, token, logit);
    sd_acct_set(PH_OTHER);
    sd_acct_head_set(0);
    return ok;
}

/* ---- model load --------------------------------------------------------- */

static bool sd_load(sd_t *s)
{
#if T64_FALCON_SD_BANK && !defined(T64_NATIVE_SMOL)
    if (!sd_card_bringup(s)) return false;
#if SD_STAGE_ACTIVE
    sd_pf.s = s;
#endif
    int rom_bytes = (int)T64_FALCON_SD_PACK_BYTES;
#if !T64_FALCON_SD_TEST_FS
    s->rom = 0;
#endif
    sd_pi_base = 0;
#else
    int fs = benchmark_dfs_init();
    int rom_bytes = dfs_rom_size(SD_FILE);
    if (fs != DFS_ESUCCESS || rom_bytes < 256) {
        sd_log_err("missing_pack", (uint32_t)rom_bytes);
        return false;
    }
    int handle = dfs_open(SD_FILE);
    if (handle < 0) { sd_log_err("open_failed", (uint32_t)handle); return false; }
    s->rom = (uint32_t)handle;
#endif
#if !defined(T64_NATIVE_SMOL)
#if !T64_FALCON_SD_BANK
    sd_pi_boot_lat = *(volatile uint32_t *)0xA4600014u & 0xFFu;
    sd_pi_boot_pwd = *(volatile uint32_t *)0xA4600018u & 0xFFu;
    sd_pi_boot_pgs = *(volatile uint32_t *)0xA460001Cu & 0x0Fu;
    sd_pi_boot_rls = *(volatile uint32_t *)0xA4600020u & 0x03u;
#endif
#endif
#if !defined(T64_NATIVE_SMOL)
#if !T64_FALCON_SD_BANK
    /*
     * Keep model header/directory loading at the IPL3/header-programmed timing.
     * Requested faster timings are qualified only after all model metadata and
     * working buffers have been loaded safely.
     */
    debugf("T64BENCH,PI_TIMING_REQUEST,requested_lat=%d,requested_pwd=%d,"
        "requested_pgs=%d,requested_rls=%d,boot_lat=%" PRIu32
        ",boot_pwd=%" PRIu32 ",boot_pgs=%" PRIu32 ",boot_rls=%" PRIu32 "\n",
        T64_SMOL_PI_LAT, T64_SMOL_PI_PWD, T64_SMOL_PI_PGS, T64_SMOL_PI_RLS,
        sd_pi_boot_lat, sd_pi_boot_pwd, sd_pi_boot_pgs, sd_pi_boot_rls);
#endif
#endif
#if !T64_FALCON_SD_BANK
    sd_pi_base = (dfs_rom_addr(SD_FILE) | 0x10000000u) & 0x1FFFFFFFu;
#endif
    uint8_t *hdr = sd_alloc(256);
    if (!hdr || !sd_rom_read(s, 0, hdr, 256) ||
        memcmp(hdr, SD_FILE_MAGIC, 8) != 0 || sd_be32(hdr + 8) != 1u) {
        sd_log_err("bad_header", 0);
        return false;
    }
    uint32_t total = sd_be32(hdr + 12), vocab = sd_be32(hdr + 16);
    uint32_t hidden = sd_be32(hdr + 20), layers = sd_be32(hdr + 24);
    uint32_t ffn = sd_be32(hdr + 28), qh = sd_be32(hdr + 32), kvh = sd_be32(hdr + 36);
    uint32_t hd = sd_be32(hdr + 40), group = sd_be32(hdr + 44), slab_rows = sd_be32(hdr + 48);
    uint32_t dir_off = sd_be32(hdr + 52), tcount = sd_be32(hdr + 56);
    uint32_t params_off = sd_be32(hdr + 60);
    s->tok_off = sd_be32(hdr + 64);
    s->prompt_off = sd_be32(hdr + 72);
    s->prompt_count = sd_be32(hdr + 76);
    s->eos0 = sd_be32(hdr + 80);
    s->eos1 = sd_be32(hdr + 84);
    uint32_t d_ssm = sd_be32(hdr + 92), heads = sd_be32(hdr + 96);
    uint32_t hd_ssm = sd_be32(hdr + 100), d_state = sd_be32(hdr + 104), conv_k = sd_be32(hdr + 108);
    s->rope_theta = sd_bits_f32(sd_be32(hdr + 112));
    s->eps = sd_bits_f32(sd_be32(hdr + 116));
    s->vocab = vocab;
    if (((int)total != rom_bytes && !(T64_FALCON_W8 && (int)((total + 511u) & ~511u) == rom_bytes)) || vocab != SD_VOCAB || hidden != SD_HID ||
        layers != SD_LAYERS || ffn != SD_FFN || qh != SD_QH || kvh != SD_KVH ||
        hd != SD_HD || group != SD_GROUP || slab_rows != SD_SLAB_ROWS ||
        tcount != SD_TENSORS || s->prompt_count == 0 || s->prompt_count > 16u ||
        d_ssm != SD_SSM_DIM || heads != SD_SSM_HEADS || hd_ssm != SD_SSM_HD ||
        d_state != SD_SSM_N || conv_k != SD_CONV_K) {
        sd_log_err("unexpected_dimensions", total);
        return false;
    }
    uint8_t *dir = sd_alloc(SD_TENSORS * 32u);
    if (!dir || !sd_rom_read(s, dir_off, dir, SD_TENSORS * 32u)) return false;
    for (uint32_t i = 0; i < SD_TENSORS; ++i) {
        const uint8_t *r = dir + i * 32u;
        sd_tensor_t *T = &s->tensors[i];
        T->rows = sd_be32(r); T->cols = sd_be32(r + 4); T->slab_rows = sd_be32(r + 8);
        T->slab_count = sd_be32(r + 12); T->offset = sd_be32(r + 16);
        T->slab_bytes = sd_be32(r + 20); T->code_bytes = sd_be32(r + 24);
        T->true_rows = sd_be32(r + 28);
        uint32_t groups = T->cols / SD_GROUP;
        if (T->slab_rows == 0 || T->slab_rows > SD_SLAB_ROWS || T->slab_rows % 32u ||
            T->rows != T->slab_rows * T->slab_count || T->cols % SD_GROUP ||
            groups > SD_MAX_GROUPS || groups * T->slab_rows > SD_DOTS ||
            T->slab_bytes > SD_SLAB_BYTES || SD_EPI_TILE == 0 || T->slab_rows % SD_EPI_TILE ||
            T->code_bytes != groups * T->slab_rows * 32u ||
            T->slab_bytes != T->code_bytes + groups * T->slab_rows * 4u ||
            (uint64_t)T->offset + (uint64_t)T->slab_bytes * T->slab_count > total) {
            sd_log_err("bad_tensor_entry", i);
            return false;
        }
#if SD_STAGE_ACTIVE
        sd_stage_note_extent((uint64_t)T->offset + (uint64_t)T->slab_bytes * T->slab_count);
#endif
    }
    free(dir);
    uint32_t param_count = SD_LAYERS * SD_LP_SIZE + SD_HID;
    uint8_t *raw = sd_alloc(param_count * 4u);
    s->params = sd_alloc(param_count * sizeof(float));
    if (!raw || !s->params || !sd_rom_read(s, params_off, raw, param_count * 4u))
        return false;
    for (uint32_t i = 0; i < param_count; ++i) s->params[i] = sd_bits_f32(sd_be32(raw + i * 4u));
    free(raw);
    free(hdr);

    /* longest prompt determines the prefill batch size */
    uint8_t rec[SD_PROMPT_RECORD] __attribute__((aligned(16)));
    for (uint32_t i = 0; i < s->prompt_count; ++i) {
        if (!sd_rom_read(s, s->prompt_off + i * SD_PROMPT_RECORD, rec, SD_PROMPT_RECORD))
            return false;
        uint32_t n = sd_be32(rec + 48);
        if (n == 0 || n > 64u || n >= T64_SMOL_MAX_CTX) { sd_log_err("bad_prompt", i); return false; }
        if (n > T64_SMOL_PROMPT_TRUNC) n = T64_SMOL_PROMPT_TRUNC;
        if (n > s->max_prompt) s->max_prompt = n;
    }
    if (s->max_prompt < 24u && T64_SMOL_PROMPT_TRUNC >= 24u) s->max_prompt = 24u;
#if T64_FALCON_RSP_EPI_B1
    s->tile_exp = NULL;
    const char *exp_paths[] = {
        "falcon_b1_q14_exp.bin",
#if T64_FALCON_VOCAB_SHORTLIST
        "falcon-h1-tiny-90m-g64-perm-b1-q14-exp.bin",
        "data/falcon-h1-tiny-90m-g64-perm-b1-q14-exp.bin",
        "../../data/falcon-h1-tiny-90m-g64-perm-b1-q14-exp.bin",
        "falcon-h1-tiny-90m-g64-b1-q14-exp.bin",
        "data/falcon-h1-tiny-90m-g64-b1-q14-exp.bin",
        "../../data/falcon-h1-tiny-90m-g64-b1-q14-exp.bin",
#else
        "falcon-h1-tiny-90m-g64-b1-q14-exp.bin",
        "data/falcon-h1-tiny-90m-g64-b1-q14-exp.bin",
        "../../data/falcon-h1-tiny-90m-g64-b1-q14-exp.bin",
        "falcon-h1-tiny-90m-g64-perm-b1-q14-exp.bin",
        "data/falcon-h1-tiny-90m-g64-perm-b1-q14-exp.bin",
        "../../data/falcon-h1-tiny-90m-g64-perm-b1-q14-exp.bin",
#endif
        NULL
    };
    for (int i = 0; exp_paths[i]; ++i) {
        FILE *f = fopen(exp_paths[i], "rb");
        if (f) {
            fseek(f, 0, SEEK_END);
            long sz = ftell(f);
            fseek(f, 0, SEEK_SET);
            if (sz > 0) {
                uint32_t *exp_buf = sd_alloc((size_t)sz);
                if (exp_buf && fread(exp_buf, 1, (size_t)sz, f) == (size_t)sz) {
                    s->tile_exp = exp_buf;
                }
            }
            fclose(f);
            if (s->tile_exp) break;
        }
    }
#if !defined(T64_NATIVE_SMOL)
    if (!s->tile_exp) {
        int h = dfs_open("falcon_b1_q14_exp.bin");
        if (h >= 0) {
            int sz = dfs_size(h);
            if (sz > 0) {
                uint32_t *exp_buf = sd_alloc((size_t)sz);
                if (exp_buf && dfs_read(exp_buf, 1, sz, h) == sz) {
                    s->tile_exp = exp_buf;
                }
            }
            dfs_close(h);
        }
    }
#endif
    if (!s->tile_exp) {
        sd_log_err("missing_tile_exp", 0);
        return false;
    }
#endif
    return true;
}

static uint32_t sd_heap_used(void);
static bool sd_allocate(sd_t *s)
{
    const size_t P = s->max_prompt;
#if T64_FALCON_W8
    /* Single blocking staging slab. Heap ownership prevents both the
     * inherited top-of-RDRAM stack and later allocations from aliasing it. */
    s->slab[0] = sd_alloc(SD_SLAB_BYTES);
    if (!s->slab[0]) {
        sd_log_err("w8_slab_allocation_failed", SD_SLAB_BYTES);
        return false;
    }
#if SD_ASYNC_ACTIVE
    sd_pa_buf[0] = s->slab[0];
#endif
#elif !defined(T64_NATIVE_SMOL) && (T64_FALCON_RING || T64_FALCON_SD_BANK)
    /* Keep both ROM-ring and SD-bank staging slabs in Expansion Pak Device 1;
     * the SD backend also needs these buffers outside the constrained heap. */
    if (get_memory_size() >= 8u * 1024u * 1024u) {
        s->slab[0] = (uint8_t *)(0x80000000u + get_memory_size() - 2u * SD_SLAB_BYTES);
    } else {
        s->slab[0] = sd_alloc(2u * SD_SLAB_BYTES);
    }
#else
    s->slab[0] = sd_alloc(2u * SD_SLAB_BYTES); /* double buffer, or the PI ring */
#endif
#if T64_FALCON_W8
    s->slab[1] = s->slab[0];
#else
    s->slab[1] = s->slab[0] + SD_SLAB_BYTES;
#endif
#if T64_FALCON_CACHED_ACT
    s->act = sd_alloc(P * SD_SSM_DIM * sizeof(int16_t));
#else
    s->act = malloc_uncached(P * SD_SSM_DIM * sizeof(int16_t));
#endif
#if T64_FALCON_W8_RSP
    s->dots = sd_alloc(SD_DOTS * sizeof(int32_t));
    if (!s->dots) { sd_log_err("w8_dots_allocation_failed", SD_DOTS); return false; }
#elif T64_FALCON_W8
    s->dots = sd_alloc(sizeof(int32_t));
#elif T64_FALCON_BATCH_EPILOGUE
    s->dots = sd_alloc(4u * SD_DOTS * sizeof(int32_t));
#elif T64_ANY_LOOKAHEAD
    s->dots = sd_alloc(2u * SD_DOTS * sizeof(int32_t));
#else
    s->dots = sd_alloc(SD_DOTS * sizeof(int32_t));
#endif
#if T64_ANY_LOOKAHEAD
    s->meta_hold = sd_alloc(SD_DOTS * sizeof(uint32_t));
    if (!s->meta_hold) { sd_log_err("allocation_failed", (uint32_t)P); return false; }
#endif
    s->gsum = sd_alloc(P * SD_MAX_GROUPS * sizeof(int32_t));
#if T64_FALCON_EPI_OPT
    s->gsum_f32 = sd_alloc(P * SD_MAX_GROUPS * sizeof(float));
#endif
    s->ascale = sd_alloc(P * sizeof(float));
    s->h = sd_alloc(P * SD_HID * sizeof(float));
    s->q = sd_alloc(P * SD_HID * sizeof(float));
    s->t = s->q;
    s->kb = sd_alloc(P * SD_KVW * sizeof(float));
    s->vb = sd_alloc(P * SD_KVW * sizeof(float));
    s->proj = sd_alloc(P * SD_PROJ * sizeof(float));
    s->gate = s->proj;
    s->up = s->proj + P * SD_FFN;
    s->ybuf = NULL;
    s->logits = sd_alloc(1024u * sizeof(float));
    s->xn = sd_alloc(SD_HID * sizeof(float));
    s->conv = sd_alloc((size_t)SD_LAYERS * SD_CONV_DIM * (SD_CONV_K - 1u) * sizeof(float));
    s->ssm = sd_alloc((size_t)SD_LAYERS * SD_SSM_HEADS * SD_SSM_HD * SD_SSM_N * sizeof(sd_state_t));
    s->kv = sd_alloc((size_t)SD_LAYERS * 2u * T64_SMOL_MAX_CTX * SD_KVW * (T64_FALCON_W8 ? 2u : 1u));
    s->kvs = sd_alloc((size_t)SD_LAYERS * 2u * T64_SMOL_MAX_CTX * SD_KVH * sizeof(float));
    s->rope_cos = sd_alloc((size_t)T64_SMOL_MAX_CTX * (SD_HD / 2u) * sizeof(float));
    s->rope_sin = sd_alloc((size_t)T64_SMOL_MAX_CTX * (SD_HD / 2u) * sizeof(float));
#if T64_FALCON_INT16_MAMBA
    s->ssm_scale = sd_alloc((size_t)SD_LAYERS * SD_SSM_HEADS * SD_SSM_HD * sizeof(float));
    if (!s->ssm_scale) { sd_log_err("allocation_failed", (uint32_t)P); return false; }
#ifndef T64_NATIVE_SMOL
    s->mamba_bc = malloc_uncached(2u * SD_SSM_N * sizeof(int16_t));
#if T64_FALCON_MAMBA_OPT
    s->mamba_rc = sd_alloc(SD_SSM_HEADS * SD_SSM_HD * 2u * sizeof(int16_t));
    s->mamba_dots = sd_alloc(SD_SSM_HEADS * SD_SSM_HD * sizeof(int32_t));
#else
    s->mamba_rc = malloc_uncached(SD_SSM_HEADS * SD_SSM_HD * 2u * sizeof(int16_t));
    s->mamba_dots = malloc_uncached(SD_SSM_HEADS * SD_SSM_HD * sizeof(int32_t));
#endif
    if (!s->mamba_bc || !s->mamba_rc || !s->mamba_dots) {
        sd_log_err("allocation_failed", (uint32_t)P);
        return false;
    }
#endif
#endif
#if T64_FALCON_RSP_EPILOGUE
#ifndef T64_NATIVE_SMOL
    s->meta_planar = malloc_uncached(SD_DOTS * 2u * sizeof(int16_t));
    if (!s->meta_planar) { sd_log_err("allocation_failed", (uint32_t)P); return false; }
#endif
#endif
#if T64_FALCON_VOCAB_SHORTLIST
    s->centroids = sd_alloc((size_t)s->tensors[0].slab_count * s->tensors[0].cols * sizeof(float));
    if (!s->centroids) { sd_log_err("allocation_failed", (uint32_t)P); return false; }
#endif
#if T64_FALCON_RSP_EPI_B1
    s->tensor_tile_offsets = sd_alloc(SD_TENSORS * sizeof(uint32_t));
    uint32_t total_tiles = 0;
    for (uint32_t t = 0; t < SD_TENSORS; ++t) {
        s->tensor_tile_offsets[t] = total_tiles;
        total_tiles += s->tensors[t].slab_count * (s->tensors[t].slab_rows / 8u);
    }
    s->epi_b1_out = sd_alloc((SD_SLAB_ROWS / 8u) * 96u);
    if (!s->tensor_tile_offsets || !s->epi_b1_out) {
        sd_log_err("allocation_failed", (uint32_t)P);
        return false;
    }
#endif
    if (!s->slab[0] || !s->slab[1] || !s->act || !s->dots || !s->gsum ||
#if T64_FALCON_EPI_OPT
        !s->gsum_f32 ||
#endif
        !s->ascale || !s->h ||
        !s->q || !s->kb || !s->vb || !s->proj ||
        !s->logits || !s->xn || !s->conv || !s->ssm || !s->kv || !s->kvs || !s->rope_cos || !s->rope_sin) {
        sd_log_err("allocation_failed", (uint32_t)P);
        return false;
    }
#if T64_EVAL_HOOKS
    s->down_group_norms = sd_alloc((size_t)SD_LAYERS * 12u * sizeof(float));
#endif
    for (uint32_t i = 0; i < SD_HD / 2u; ++i) {
#ifndef T64_NATIVE_FALCON
        float inv = powf(s->rope_theta, -2.0f * (float)i / (float)SD_HD);
#endif
        for (uint32_t pos = 0; pos < T64_SMOL_MAX_CTX; ++pos) {
#ifdef T64_NATIVE_FALCON
            float cos_value, sin_value;
            if (!t64_n64_falcon_rope(s->rope_theta, i, pos, &cos_value, &sin_value)) {
                float inv = powf(s->rope_theta, -2.0f * (float)i / (float)SD_HD);
                float angle = (float)pos * inv;
                cos_value = cosf(angle);
                sin_value = sinf(angle);
            }
            s->rope_cos[(size_t)pos * (SD_HD / 2u) + i] = cos_value;
            s->rope_sin[(size_t)pos * (SD_HD / 2u) + i] = sin_value;
#else
            float angle = (float)pos * inv;
            s->rope_cos[(size_t)pos * (SD_HD / 2u) + i] = cosf(angle);
            s->rope_sin[(size_t)pos * (SD_HD / 2u) + i] = sinf(angle);
#endif
        }
    }
#if SD_ASYNC_ACTIVE
    /* No heap is left for a second slab: the slab buffer holds two half-size slabs instead
     * (almost every slab is <= 442368 B); the 977 KB in_proj slabs use the whole buffer, synchronously. */
    sd_pa_cap = (SD_SLAB_BYTES / 2u) & ~15u;
    sd_pa_buf[1] = s->slab[0] + sd_pa_cap;
    debugf("T64BENCH,FALCON_SD_ASYNC_BUF,cap=%" PRIu32 ",heap_used=%" PRIu32 "\n", sd_pa_cap, sd_heap_used());
    if (sd_pa_cap) falcon_w8_row_hook = sd_stage_pump;
#endif
    return true;
}

#if T64_EVAL_HOOKS
static void sd_eval_compute_down_norms(sd_t *s)
{
    if (!s->down_group_norms) return;
    uint8_t *slab = s->slab[0];
    for (uint32_t L = 0; L < SD_LAYERS; ++L) {
        const sd_tensor_t *T = sd_tensor(s, L, SD_DOWN);
        if (!sd_rom_read(s, T->offset, slab, T->slab_bytes)) return;
        const uint32_t S = T->slab_rows;
        const uint32_t groups = T->cols / SD_GROUP; /* 12 */
        const uint32_t *meta = (const uint32_t *)(slab + T->code_bytes);
        for (uint32_t g = 0; g < groups; ++g) {
            float sum_sq = 0.0f;
            for (uint32_t r = 0; r < S; ++r) {
                uint32_t m = SD_META(meta[g * S + r]);
                float scale = sd_bits_f32(m & 0xFFFF0000u);
                float bias = sd_bits_f32(m << 16);
                const uint8_t *blk = slab + (size_t)g * S * 32u + (size_t)(r >> 3) * 256u;
                uint32_t row_rem = r & 7u;
                for (uint32_t j = 0; j < 16u; ++j) {
                    const uint8_t *lane = blk + j * 16u + row_rem * 2u;
                    uint32_t word = ((uint32_t)lane[0] << 8) | lane[1];
                    for (uint32_t k = 0; k < 4u; ++k) {
                        float code = (float)((word >> (4u * k)) & 0xFu);
                        float val = scale * code + bias;
                        sum_sq += val * val;
                    }
                }
            }
            s->down_group_norms[L * 12 + g] = sqrtf(sum_sq);
        }
    }
}
#endif

/* ---- text / UI ---------------------------------------------------------- */

#if T64_MODEL_HARDWARE_TELEMETRY && !defined(T64_NATIVE_SMOL)
static uint64_t sd_ui_live_render_ticks;
static uint32_t sd_ui_live_render_count;
#endif

static uint32_t sd_token_bytes(sd_t *s, uint32_t id, uint8_t *dst, uint32_t cap)
{
    uint8_t off[16] __attribute__((aligned(16)));
    if (id >= s->vocab || !sd_rom_read(s, s->tok_off + 8u + id * 4u, off, 8u)) return 0;
    uint32_t a = sd_be32(off), b = sd_be32(off + 4);
    if (b < a || b - a > cap) return 0;
    if (b == a) return 0;
    uint8_t tmp[64] __attribute__((aligned(16)));
    uint32_t n = b - a, pool = s->tok_off + 8u + (s->vocab + 1u) * 4u;
    uint32_t aligned_n = (n + 15u) & ~15u;
    if (aligned_n > sizeof(tmp) || !sd_rom_read(s, pool + a, tmp, aligned_n)) return 0;
    memcpy(dst, tmp, n);
    return n;
}

#if T64_FALCON_HARDWARE_VERIFY
static bool sd_hwverify_golden_match;
#endif

#if T64_FALCON_SD_BANK && !defined(T64_NATIVE_SMOL)
/* Prefill is layer-major (every prompt token per layer, weights streamed once), so progress
 * is layers done. Caller keeps this outside timed windows. */
static void sd_render_prefill(const char *label, uint32_t layer, uint32_t prompt_tokens)
{
    char line[48];
    snprintf(line, sizeof line, "%u tok layer %u/%u %.20s", (unsigned)prompt_tokens,
        (unsigned)layer, (unsigned)SD_LAYERS, label);
    t64_status_data status = {
        .phase = "PREFILL", .token = layer, .tokens = SD_LAYERS, .prompt = prompt_tokens,
        .text = line,
    };
    t64_status_update(&status);
}
#endif

static void sd_render(const char *label, const char *text, uint32_t tokens,
    uint32_t last_ticks, float logit_margin, bool done)
{
#ifndef T64_NATIVE_SMOL
#if T64_FALCON_SD_BANK
    char tail[200];
    size_t tlen = strlen(text), tstart = tlen > sizeof(tail) - 1u ? tlen - (sizeof(tail) - 1u) : 0u;
    for (size_t i = tstart; i <= tlen; ++i) {
        char c = text[i];
        tail[i - tstart] = c == '\n' ? ' ' : c;
    }
    t64_status_data status = {
        .phase = done ? "DONE" : (tokens ? "DECODE" : "PREFILL"),
        .token = tokens, .tokens = T64_SMOL_MAX_NEW, .last_ticks = last_ticks,
        .text = tokens ? tail : NULL,
    };
    t64_status_update(&status);
    (void)label; (void)logit_margin;
#else
#if T64_MODEL_HARDWARE_TELEMETRY
    uint32_t render_start = TICKS_READ();
#endif
    console_clear();
    printf("FALCON-H1-TINY-90M g64\n%s\n\n", label);
    uint32_t len = (uint32_t)strlen(text), start = len > 700u ? len - 700u : 0u;
    uint32_t col = 0;
    for (uint32_t i = start; i < len; ++i) {
        char c = text[i];
        if (c == '\n' || col >= 38u) { putchar('\n'); col = 0; if (c == '\n') continue; }
        putchar(c);
        ++col;
    }
    printf("\n\n[%s] tokens=%" PRIu32 " last=%.1fs\n", done ? "done" : "run", tokens,
        (double)last_ticks / 46875000.0);
#if T64_FALCON_HARDWARE_VERIFY
    if (done)
        printf("24/24 hardware verification: %s\n",
            sd_hwverify_golden_match ? "PASS" : "FAIL");
#endif
    if (!done) {
        /* The top-1/top-2 logit gap is real decoder state, not a synthetic meter. */
        uint32_t bars = logit_margin >= 6.0f ? 12u :
            (logit_margin > 0.0f ? (uint32_t)(logit_margin * 2.0f) : 0u);
        printf("margin=%0.2f", (double)logit_margin);
#if T64_FALCON_STATUS_INDICATOR
        printf(" [");
        for (uint32_t i = 0; i < 12u; ++i) putchar(i < bars ? '#' : '.');
        printf("]");
#endif
        printf("\n");
    }
    console_render();
#if T64_MODEL_HARDWARE_TELEMETRY
    uint32_t render_ticks = TICKS_READ() - render_start;
    bool live_update = !done && tokens != 0u;
    if (live_update) {
        sd_ui_live_render_ticks += render_ticks;
        ++sd_ui_live_render_count;
    }
    t64_hwtelemetry_logf("UI_STATUS,kind=%s,token=%" PRIu32 ",margin_milli=%ld,indicator=%u"
        ",render_ticks=%" PRIu32 ",cadence_tokens=4\n",
        done ? "done" : (tokens ? "update" : "prefill"), tokens,
        (long)lrintf(logit_margin * 1000.0f), (unsigned)T64_FALCON_STATUS_INDICATOR,
        render_ticks);
#endif
#endif /* T64_FALCON_SD_BANK */
#else
    (void)label; (void)text; (void)tokens; (void)last_ticks; (void)logit_margin; (void)done;
#endif
}

#ifndef T64_NATIVE_SMOL
/* A short RDP-only supernova burst. It runs after decode has ended, so its
 * framebuffer traffic and RDPQ commands cannot delay an inference step. */
static void sd_completion_effect(uint32_t tokens, uint32_t last_token, float margin)
{
    static const float dir_x[8] = { 1.0f, .707f, 0.0f, -.707f, -1.0f, -.707f, 0.0f, .707f };
    static const float dir_y[8] = { 0.0f, .707f, 1.0f, .707f, 0.0f, -.707f, -1.0f, -.707f };
    static const color_t colors[4] = {
        RGBA32(42, 226, 255, 255), RGBA32(255, 76, 205, 255),
        RGBA32(255, 211, 62, 255), RGBA32(111, 111, 255, 255)
    };
    uint32_t width = display_get_width(), height = display_get_height();
    if (!width || !height) return;
    float cx = (float)width * 0.5f, cy = (float)height * 0.5f;
    float max_radius = (float)(width < height ? width : height) * 0.46f;
    uint32_t seed = tokens * 2654435761u ^ last_token * 2246822519u;
    if (margin > 0.0f && margin < 100000.0f) seed ^= (uint32_t)(margin * 4096.0f);

    for (uint32_t frame = 0; frame < 10u; ++frame) {
        surface_t *fb = display_get();
        if (!fb) break;
        float radius = max_radius * (float)(frame + 1u) / 10.0f;
        float half_width = 3.0f + (float)(frame % 3u) * 1.5f;
        rdpq_attach_clear(fb, NULL);
        rdpq_set_mode_standard();
        rdpq_mode_combiner(RDPQ_COMBINER_FLAT);
        for (uint32_t ray = 0; ray < 8u; ++ray) {
            float px = -dir_y[ray] * half_width;
            float py = dir_x[ray] * half_width;
            float tip_x = cx + dir_x[ray] * radius;
            float tip_y = cy + dir_y[ray] * radius;
            float v1[2] = { cx + px, cy + py };
            float v2[2] = { tip_x + px, tip_y + py };
            float v3[2] = { tip_x - px, tip_y - py };
            rdpq_set_prim_color(colors[(ray + frame / 2u) & 3u]);
            rdpq_triangle(&TRIFMT_FILL, v1, v2, v3);
        }
        /* Tiny deterministic sparks make each pass feel like a burst, while
         * keeping all animation work outside the live decode loop. */
        rdpq_set_mode_fill(RGBA32(255, 255, 255, 255));
        for (uint32_t i = 0; i < 18u; ++i) {
            seed = seed * 1664525u + 1013904223u;
            uint32_t x = seed % width;
            seed = seed * 1664525u + 1013904223u;
            uint32_t y = seed % height;
            uint32_t size = 2u + ((seed >> 24) & 3u);
            rdpq_fill_rectangle(x, y, x + size, y + size);
        }
        rdpq_detach_show();
        wait_ms(35);
    }
}
#endif

#define SD_U64(v) ((unsigned long long)(v))
static void sd_prof_log(const char *kind, uint32_t n, const sd_prof_t *a,
    const sd_prof_t *b, uint64_t total, uint32_t heap)
{
    debugf("T64BENCH,%s,n=%" PRIu32 ",total_ticks=%llu,dma_ticks=%llu"
        ",rsp_ticks=%llu,epilogue_ticks=%llu,quant_ticks=%llu"
        ",attn_ticks=%llu,norm_act_ticks=%llu,rom_bytes=%llu"
        ",heap_used=%" PRIu32 "\n", kind, n, SD_U64(total), SD_U64(b->dma - a->dma),
        SD_U64(b->rsp - a->rsp), SD_U64(b->epi - a->epi), SD_U64(b->quant - a->quant),
        SD_U64(b->attn - a->attn), SD_U64(b->norm - a->norm),
        SD_U64(b->bytes - a->bytes), heap);
#if T64_FALCON_SD_BANK
    uint64_t raw_ticks = b->sd_raw_ticks - a->sd_raw_ticks;
    debugf("T64BENCH,SD_PI_RAW,n=%" PRIu32 ",bytes=%llu,raw_ticks=%llu,raw_ms=%llu"
        ",sdram_bytes=%llu,sdram_ticks=%llu\n",
        n, SD_U64(b->sd_raw_bytes - a->sd_raw_bytes), SD_U64(raw_ticks),
        SD_U64(raw_ticks * 1000u / TICKS_PER_SECOND),
        SD_U64(b->sdram_bytes - a->sdram_bytes), SD_U64(b->sdram_ticks - a->sdram_ticks));
    sd_acct_dump(n);
    debugf("T64BENCH,SD_EXPOSE,n=%" PRIu32 ",q_ticks=%llu,q_n=%llu,w_ticks=%llu\n", n,
        SD_U64(b->q_ticks - a->q_ticks), SD_U64(b->q_n - a->q_n), SD_U64(b->w_ticks - a->w_ticks));
#endif
#if T64_FALCON_FINE_PROFILE
    debugf("T64BENCH,FINE_EPI,n=%" PRIu32 ",inval=%llu,dots=%llu,meta=%llu,fma=%llu,store=%llu\n",
        n, SD_U64(b->epi_inval - a->epi_inval), SD_U64(b->epi_dots - a->epi_dots),
        SD_U64(b->epi_meta - a->epi_meta), SD_U64(b->epi_fma - a->epi_fma),
        SD_U64(b->epi_store - a->epi_store));
    debugf("T64BENCH,FINE_MAMBA,n=%" PRIu32 ",prep=%llu,scan=%llu,gate=%llu\n",
        n, SD_U64(b->mamba_prep - a->mamba_prep), SD_U64(b->mamba_scan - a->mamba_scan),
        SD_U64(b->mamba_gate - a->mamba_gate));
    debugf("T64BENCH,FINE_ATTN,n=%" PRIu32 ",rope=%llu,dots=%llu,softmax=%llu,reduce=%llu\n",
        n, SD_U64(b->attn_rope - a->attn_rope), SD_U64(b->attn_dots - a->attn_dots),
        SD_U64(b->attn_softmax - a->attn_softmax), SD_U64(b->attn_reduce - a->attn_reduce));
    debugf("T64BENCH,FINE_PI,n=%" PRIu32 ",wait=%llu,dma_raw=%llu\n",
        n, SD_U64(b->pi_wait - a->pi_wait), SD_U64(b->pi_dma_raw - a->pi_dma_raw));
#endif
#if !defined(T64_NATIVE_SMOL) && T64_FALCON_RING
    uint32_t desc_issued = b->rf.desc_issued - a->rf.desc_issued;
    uint32_t bytes_issued = b->rf.bytes_issued - a->rf.bytes_issued;
    uint32_t desc_completed = b->rf.desc_completed - a->rf.desc_completed;
    uint32_t bytes_completed = b->rf.bytes_completed - a->rf.bytes_completed;
    uint32_t desc_consumed = b->rf.desc_consumed - a->rf.desc_consumed;
    uint32_t bytes_consumed = b->rf.bytes_consumed - a->rf.bytes_consumed;
    uint32_t desc_discarded = b->rf.desc_discarded - a->rf.desc_discarded;
    uint32_t bytes_discarded = b->rf.bytes_discarded - a->rf.bytes_discarded;
    uint32_t resets = b->rf.reset_count - a->rf.reset_count;
    uint64_t idle_ticks = b->rf.pi_idle_ticks - a->rf.pi_idle_ticks;
    uint64_t dma_ticks = b->rf.dma_init_to_irq_ticks - a->rf.dma_init_to_irq_ticks;

    debugf("T64BENCH,PI_ROOFLINE_STEP,n=%" PRIu32 ",desc_issued=%" PRIu32 ",bytes_issued=%" PRIu32
        ",desc_completed=%" PRIu32 ",bytes_completed=%" PRIu32 ",desc_consumed=%" PRIu32 ",bytes_consumed=%" PRIu32
        ",desc_discarded=%" PRIu32 ",bytes_discarded=%" PRIu32 ",resets=%" PRIu32
        ",idle_ticks=%llu,dma_ticks=%llu\n",
        n, desc_issued, bytes_issued, desc_completed, bytes_completed,
        desc_consumed, bytes_consumed, desc_discarded, bytes_discarded, resets,
        SD_U64(idle_ticks), SD_U64(dma_ticks));

    debugf("T64BENCH,PI_ROOFLINE,n=%" PRIu32 ",desc_issued=%" PRIu32 ",bytes_issued=%" PRIu32
        ",desc_completed=%" PRIu32 ",bytes_completed=%" PRIu32 ",desc_consumed=%" PRIu32 ",bytes_consumed=%" PRIu32
        ",desc_discarded=%" PRIu32 ",bytes_discarded=%" PRIu32 ",resets=%" PRIu32
        ",idle_ticks=%llu,dma_ticks=%llu\n",
        n, desc_issued, bytes_issued, desc_completed, bytes_completed,
        desc_consumed, bytes_consumed, desc_discarded, bytes_discarded, resets,
        SD_U64(idle_ticks), SD_U64(dma_ticks));

    debugf("T64BENCH,PI_ROOFLINE_TOTAL,n=%" PRIu32 ",desc_issued=%" PRIu32 ",bytes_issued=%" PRIu32
        ",desc_completed=%" PRIu32 ",bytes_completed=%" PRIu32 ",desc_consumed=%" PRIu32 ",bytes_consumed=%" PRIu32
        ",desc_discarded=%" PRIu32 ",bytes_discarded=%" PRIu32 ",resets=%" PRIu32
        ",idle_ticks=%llu,dma_ticks=%llu\n",
        n, b->rf.desc_issued, b->rf.bytes_issued, b->rf.desc_completed, b->rf.bytes_completed,
        b->rf.desc_consumed, b->rf.bytes_consumed, b->rf.desc_discarded, b->rf.bytes_discarded, b->rf.reset_count,
        SD_U64(b->rf.pi_idle_ticks), SD_U64(b->rf.dma_init_to_irq_ticks));
#endif
}

static uint32_t sd_heap_used(void)
{
    heap_stats_t st;
    sys_get_heap_stats(&st);
    return (uint32_t)st.used;
}

#if T64_MODEL_HARDWARE_TELEMETRY && !defined(T64_NATIVE_SMOL)
static uint32_t sd_persist_checkpoint(t64_hw_stage_t stage, uint32_t current,
    uint32_t total, uint32_t detail)
{
    uint32_t t0 = TICKS_READ();
#if T64_FALCON_RING
    sd_ring_pause();
#endif
    t64_hwtelemetry_checkpoint(stage, current, total, detail);
#if T64_FALCON_RING
    sd_ring_resume();
#endif
    return TICKS_READ() - t0;
}
#endif

#if !defined(T64_NATIVE_SMOL) && T64_FALCON_PI_QUALIFY
#define SD_PI_DRAM_ADDR (*(volatile uint32_t *)0xA4600000u)
#define SD_PI_CART_ADDR (*(volatile uint32_t *)0xA4600004u)
#define SD_PI_WR_LEN    (*(volatile uint32_t *)0xA460000Cu)
#define SD_PI_STATUS_Q  (*(volatile uint32_t *)0xA4600010u)

static bool sd_pi_set_timing(uint32_t lat, uint32_t pwd, uint32_t pgs, uint32_t rls)
{
    uint32_t start = TICKS_READ();
    uint32_t timeout = (uint32_t)TICKS_PER_SECOND / 10u;
    while (SD_PI_STATUS_Q & 3u) {
        if ((uint32_t)(TICKS_READ() - start) > timeout) {
            SD_PI_STATUS_Q = 3u;
            for (uint32_t spin = 0; spin < 100000u && (SD_PI_STATUS_Q & 3u); ++spin) { }
            if (SD_PI_STATUS_Q & 3u)
                return false;
            break;
        }
    }
    *(volatile uint32_t *)0xA4600014u = lat;
    *(volatile uint32_t *)0xA4600018u = pwd;
    *(volatile uint32_t *)0xA460001Cu = pgs;
    *(volatile uint32_t *)0xA4600020u = rls;
    return true;
}

static uint32_t sd_pi_probe_hash(const uint8_t *data, uint32_t bytes)
{
    uint32_t h = 2166136261u;
    for (uint32_t i = 0; i < bytes; ++i)
        h = (h ^ data[i]) * 16777619u;
    return h;
}

static bool sd_pi_probe_read(void *dst, uint32_t cart_addr, uint32_t bytes,
    uint32_t timeout_ticks, uint32_t *issue_pre, uint32_t *issue_post,
    uint32_t *done_observed)
{
    if (!dst || !bytes || (bytes & 1u) || ((uintptr_t)dst & 7u) || (cart_addr & 1u))
        return false;
    uint32_t wait_start = TICKS_READ();
    while (SD_PI_STATUS_Q & 3u) {
        if ((uint32_t)(TICKS_READ() - wait_start) > timeout_ticks) {
            SD_PI_STATUS_Q = 3u;
            return false;
        }
    }
    data_cache_hit_invalidate(dst, bytes);
    SD_PI_DRAM_ADDR = (uint32_t)(uintptr_t)dst & 0x1FFFFFFFu;
    SD_PI_CART_ADDR = cart_addr & 0x1FFFFFFFu;
    uint32_t pre = TICKS_READ();
    SD_PI_WR_LEN = bytes - 1u;
    uint32_t post = TICKS_READ();
    while (SD_PI_STATUS_Q & 3u) {
        if ((uint32_t)(TICKS_READ() - post) > timeout_ticks) {
            SD_PI_STATUS_Q = 3u;
            for (uint32_t spin = 0; spin < 100000u && (SD_PI_STATUS_Q & 3u); ++spin) { }
            if (issue_pre) *issue_pre = pre;
            if (issue_post) *issue_post = post;
            if (done_observed) *done_observed = TICKS_READ();
            return false;
        }
    }
    uint32_t done = TICKS_READ();
    data_cache_hit_invalidate(dst, bytes);
    if (issue_pre) *issue_pre = pre;
    if (issue_post) *issue_post = post;
    if (done_observed) *done_observed = done;
    return true;
}

static bool sd_pi_qualify_profile(sd_t *s)
{
    enum {
        SD_PI_QUALIFY_PROBES = 4,
        SD_PI_QUALIFY_REPEATS = 8,
    };
    const uint32_t probe_tensor[SD_PI_QUALIFY_PROBES] = {
        1u,
        SD_TENSORS / 3u,
        (SD_TENSORS * 2u) / 3u,
        SD_TENSORS - 1u,
    };
    uint32_t probe_hash[SD_PI_QUALIFY_PROBES] = {0};
    uint32_t probe_bytes[SD_PI_QUALIFY_PROBES] = {0};
    uint32_t probe_source[SD_PI_QUALIFY_PROBES] = {0};
    uint32_t timeout_ticks = (uint32_t)TICKS_PER_SECOND / 2u;

    /* SC64's own test software and libcart both use 05/0C/0F/02. Build-time
     * overrides exist for controlled experiments; unspecified fields default
     * to the documented SC64 profile rather than to an unrelated fast-cart
     * timing tuple. */
    uint32_t requested_lat = T64_SMOL_PI_LAT >= 0 ? (uint32_t)T64_SMOL_PI_LAT : 5u;
    uint32_t requested_pwd = T64_SMOL_PI_PWD >= 0 ? (uint32_t)T64_SMOL_PI_PWD : 12u;
    uint32_t requested_pgs = T64_SMOL_PI_PGS >= 0 ? (uint32_t)T64_SMOL_PI_PGS : 15u;
    uint32_t requested_rls = T64_SMOL_PI_RLS >= 0 ? (uint32_t)T64_SMOL_PI_RLS : 2u;

#if T64_MODEL_HARDWARE_TELEMETRY
    t64_hwtelemetry_show_status("Qualifying cartridge PI timing", 0, 0);
    t64_hwtelemetry_checkpoint(T64_HW_STAGE_STARTUP, 1u, 2u, 0u);
#endif

    if (!sd_pi_set_timing(sd_pi_boot_lat, sd_pi_boot_pwd,
            sd_pi_boot_pgs, sd_pi_boot_rls))
        return false;

    uint64_t reference_min_ticks = 0;
    uint64_t reference_max_ticks = 0;
    uint64_t reference_issue_ticks = 0;
    for (uint32_t p = 0; p < SD_PI_QUALIFY_PROBES; ++p) {
        const sd_tensor_t *T = &s->tensors[probe_tensor[p]];
        uint32_t bytes = T->slab_bytes;
        if (!bytes || bytes > SD_SLAB_BYTES)
            return false;
        probe_bytes[p] = bytes;
        probe_source[p] = sd_pi_base + T->offset;

        for (uint32_t rep = 0; rep < SD_PI_QUALIFY_REPEATS; ++rep) {
            uint32_t pre = 0, post = 0, done = 0;
            if (!sd_pi_probe_read(s->slab[0], probe_source[p], bytes,
                    timeout_ticks, &pre, &post, &done))
                return false;
            uint32_t hash = sd_pi_probe_hash(s->slab[0], bytes);
            if (rep == 0)
                probe_hash[p] = hash;
            else if (hash != probe_hash[p])
                return false;
            reference_min_ticks += (uint32_t)(done - post);
            reference_max_ticks += (uint32_t)(done - pre);
            reference_issue_ticks += (uint32_t)(post - pre);
        }
    }

    debugf("T64BENCH,PI_QUALIFY_BASELINE,profile=boot,lat=%" PRIu32
        ",pwd=%" PRIu32 ",pgs=%" PRIu32 ",rls=%" PRIu32
        ",probes=%u,repeats=%u,service_min_ticks=%llu,service_max_ticks=%llu"
        ",issue_window_ticks=%llu\n",
        sd_pi_boot_lat, sd_pi_boot_pwd, sd_pi_boot_pgs, sd_pi_boot_rls,
        (unsigned)SD_PI_QUALIFY_PROBES, (unsigned)SD_PI_QUALIFY_REPEATS,
        SD_U64(reference_min_ticks), SD_U64(reference_max_ticks),
        SD_U64(reference_issue_ticks));

    bool requested_same_as_boot =
        requested_lat == sd_pi_boot_lat && requested_pwd == sd_pi_boot_pwd &&
        requested_pgs == sd_pi_boot_pgs && requested_rls == sd_pi_boot_rls;
    bool requested_ok = requested_same_as_boot;
    uint64_t requested_min_ticks = reference_min_ticks;
    uint64_t requested_max_ticks = reference_max_ticks;
    uint64_t requested_issue_ticks = reference_issue_ticks;
    uint32_t failed_probe = UINT32_MAX;
    uint32_t failed_rep = UINT32_MAX;
    uint32_t observed_hash = 0;

    if (!requested_same_as_boot) {
        requested_ok = sd_pi_set_timing(
            requested_lat, requested_pwd, requested_pgs, requested_rls);
        requested_min_ticks = requested_max_ticks = requested_issue_ticks = 0;

        for (uint32_t p = 0; requested_ok && p < SD_PI_QUALIFY_PROBES; ++p) {
            for (uint32_t rep = 0; rep < SD_PI_QUALIFY_REPEATS; ++rep) {
                uint32_t pre = 0, post = 0, done = 0;
                if (!sd_pi_probe_read(s->slab[0], probe_source[p], probe_bytes[p],
                        timeout_ticks, &pre, &post, &done)) {
                    requested_ok = false;
                    failed_probe = p;
                    failed_rep = rep;
                    break;
                }
                requested_min_ticks += (uint32_t)(done - post);
                requested_max_ticks += (uint32_t)(done - pre);
                requested_issue_ticks += (uint32_t)(post - pre);
                observed_hash = sd_pi_probe_hash(s->slab[0], probe_bytes[p]);
                if (observed_hash != probe_hash[p]) {
                    requested_ok = false;
                    failed_probe = p;
                    failed_rep = rep;
                    break;
                }
            }
        }
    }

    uint32_t post_dram = SD_PI_DRAM_ADDR;
    uint32_t post_cart = SD_PI_CART_ADDR;
    uint32_t post_len = SD_PI_WR_LEN;
    uint32_t post_status = SD_PI_STATUS_Q;
    debugf("T64BENCH,PI_QUALIFY_CASE,profile=sc64_requested,lat=%" PRIu32
        ",pwd=%" PRIu32 ",pgs=%" PRIu32 ",rls=%" PRIu32
        ",transfer_ok=%u,hash_match=%u,service_min_ticks=%llu"
        ",service_max_ticks=%llu,issue_window_ticks=%llu,failed_probe=%" PRIu32
        ",failed_rep=%" PRIu32 ",observed_hash=%08" PRIx32
        ",post_dram=%08" PRIx32 ",post_cart=%08" PRIx32
        ",post_len=%08" PRIx32 ",post_status=%08" PRIx32 "\n",
        requested_lat, requested_pwd, requested_pgs, requested_rls,
        (unsigned)requested_ok, (unsigned)requested_ok,
        SD_U64(requested_min_ticks), SD_U64(requested_max_ticks),
        SD_U64(requested_issue_ticks), failed_probe, failed_rep, observed_hash,
        post_dram, post_cart, post_len, post_status);

    /* A passing fast profile must also beat the conservative upper-bound
     * issue->completion sum. Otherwise keep the boot timing. */
    bool select_requested = requested_ok &&
        requested_max_ticks < reference_max_ticks;
    uint32_t final_lat = select_requested ? requested_lat : sd_pi_boot_lat;
    uint32_t final_pwd = select_requested ? requested_pwd : sd_pi_boot_pwd;
    uint32_t final_pgs = select_requested ? requested_pgs : sd_pi_boot_pgs;
    uint32_t final_rls = select_requested ? requested_rls : sd_pi_boot_rls;
    const char *selected = select_requested ? "sc64_requested" : "boot";

    if (!sd_pi_set_timing(final_lat, final_pwd, final_pgs, final_rls))
        return false;
    debugf("T64BENCH,PI_QUALIFY,selected=%s,selected_lat=%" PRIu32
        ",selected_pwd=%" PRIu32 ",selected_pgs=%" PRIu32
        ",selected_rls=%" PRIu32 ",reference_max_ticks=%llu"
        ",requested_max_ticks=%llu\n",
        selected, final_lat, final_pwd, final_pgs, final_rls,
        SD_U64(reference_max_ticks), SD_U64(requested_max_ticks));

#if T64_MODEL_HARDWARE_TELEMETRY
    t64_hwtelemetry_checkpoint(T64_HW_STAGE_STARTUP, 2u, 2u,
        select_requested ? 1u : 0u);
    t64_hwtelemetry_show_status(
        select_requested ? "SC64 PI timing qualified" : "Using conservative PI timing",
        0, 0);
    t64_hwtelemetry_flush(false);
#endif
    return true;
}

#else
static bool sd_pi_qualify_profile(sd_t *s)
{
    (void)s;
    return true;
}
#endif

#if !defined(T64_NATIVE_SMOL) && T64_FALCON_DEV_RELAUNCH
static bool sd_dev_controls_ready;

static void sd_sc64_halt_before_ack(void)
{
#if T64_MODEL_HARDWARE_TELEMETRY
    t64_hwtelemetry_logf("T64BENCH,SC64_AUX,halt_before_ack=1\n");
    t64_hwtelemetry_flush(false);
    t64_hwtelemetry_show_status("SC64 host halt; waiting for ROM relaunch", 0, 0);
#endif
}

static void sd_dev_controls_init(void)
{
    joypad_init();
    sc64aux_init(sd_sc64_halt_before_ack);
    sd_dev_controls_ready = true;
    debugf("T64BENCH,SC64_AUX,ready=1,policy=safe_points_only,combo=L+R+Z+START\n");
}

static void sd_dev_control_poll(uint32_t position)
{
    if (!sd_dev_controls_ready)
        return;

#if T64_FALCON_RING
    sd_ring_pause();
#endif
    uint32_t message = sc64aux_poll();
    if (message == SC64_AUX_HALT) {
        /*
         * upload --reboot overwrites ROM only after Halt is acknowledged, then
         * sends Reboot. Stay quiescent and service only AUX until that arrives.
         */
        for (;;) {
            sc64aux_poll();
            wait_ms(1);
        }
    }

    joypad_poll();
    joypad_buttons_t held = joypad_get_buttons_held(JOYPAD_PORT_1);
    if (held.l && held.r && held.z && held.start) {
#if T64_MODEL_HARDWARE_TELEMETRY
        t64_hwtelemetry_logf("T64BENCH,SC64_AUX,controller_relaunch,position=%" PRIu32 "\n",
            position);
        t64_hwtelemetry_flush(false);
        t64_hwtelemetry_show_status("Developer relaunch requested", 0, 0);
#endif
        sc64aux_reboot();
    }
#if T64_FALCON_RING
    sd_ring_resume();
#endif
}
#else
#define sd_dev_controls_init() ((void)0)
#define sd_dev_control_poll(position) ((void)(position))
#endif

#if T64_FALCON_W8_RUNTIME_PROMPT
#if !T64_FALCON_SD_TEST_FS && (T64_FALCON_RING || T64_MODEL_HARDWARE_TELEMETRY || T64_SMOL_INTERACTIVE)
#error "raw runtime prompt control requires single-user PI and noninteractive decode"
#endif

static inline __attribute__((always_inline)) uintptr_t sd_runtime_prompt_stack(void)
{
    uintptr_t sp;
    __asm__ volatile ("move %0,$sp" : "=r"(sp));
    if (get_memory_size() != 8u * 1024u * 1024u ||
        (sp & 7u) || sp > 0x80800000u || sp < 0x807f8000u) {
        sd_log_err("w8_runtime_prompt_stack", (uint32_t)sp);
        return 0;
    }
    return sp;
}

#if !T64_FALCON_SD_TEST_FS
static uint32_t sd_raw_prompt_ids[14];
static fw8_prompt_pi_stats sd_raw_prompt_stats;
static uintptr_t sd_raw_prompt_sp;

/* Finish DFS lookups and cart DMAs at the boot timings. Once the raw bank
 * has taken PI and selected fast SD timings, do not touch the cart encoder. */
static bool sd_raw_prompt_before_card(void)
{
    sd_raw_prompt_sp = 0;
    const uintptr_t sp = sd_runtime_prompt_stack();
    if (!sp || benchmark_dfs_init() != DFS_ESUCCESS ||
        !fw8_encode_prompt1(sd_raw_prompt_ids, &sd_raw_prompt_stats)) {
        sd_log_err("w8_runtime_prompt_raw_boot", 0u);
        return false;
    }
    sd_raw_prompt_sp = sp;
    return true;
}
#endif
#endif

/* Keep cadence strictly on the fixed W8 raw-SD diagnostic. */
#if T64_FALCON_CADENCE && (!T64_FALCON_W8_RUNTIME_PROMPT || T64_FALCON_SD_TEST_FS || \
    !T64_FALCON_SD_BANK || !T64_FALCON_W8 || T64_SMOL_MAX_NEW != 32 || \
    T64_MODEL_HARDWARE_TELEMETRY || defined(T64_NATIVE_SMOL))
#error "cadence requires the fixed W8 raw runtime-prompt diagnostic"
#endif

#ifndef T64_FALCON_STATE_DUMP
#define T64_FALCON_STATE_DUMP 0
#endif
#ifndef T64_FALCON_STATE_LOAD
#define T64_FALCON_STATE_LOAD 0
#endif
#ifndef T64_FALCON_STATE_CRC
#define T64_FALCON_STATE_CRC 0
#endif
#if T64_FALCON_STATE_DUMP || T64_FALCON_STATE_LOAD || T64_FALCON_STATE_CRC
#if !T64_FALCON_W8
#error "prefill state snapshot is W8 (FP16 KV) only"
#endif
/* Prefill snapshot: big-endian blob = 64 B header, conv, ssm, [ssm_scale], then the filled KV
 * rows [layer][k|v][pos < P]. CRC32s are over the big-endian bytes, so a little-endian host and
 * the console agree on them. Header words (be32): "T64P" "ST01", version, P, ctx, ids_fnv,
 * tok, logit_bits, logits_crc, margin_bits, crc_conv, crc_ssm, crc_scale, crc_kv, payload_bytes, 0. */
#define SD_STATE_CONV_N ((size_t)SD_LAYERS * SD_CONV_DIM * (SD_CONV_K - 1u))
#define SD_STATE_SSM_N ((size_t)SD_LAYERS * SD_SSM_HEADS * SD_SSM_HD * SD_SSM_N)
#define SD_STATE_SCALE_N ((size_t)SD_LAYERS * SD_SSM_HEADS * SD_SSM_HD)
#define SD_STATE_HDR_WORDS 16u

static uint32_t sd_state_crc32(uint32_t crc, const uint8_t *p, size_t n)
{
    static uint32_t table[256];
    static bool ready;
    if (!ready) {
        for (uint32_t i = 0; i < 256u; ++i) {
            uint32_t c = i;
            for (uint32_t k = 0; k < 8u; ++k)
                c = (c >> 1) ^ (0xEDB88320u & (uint32_t)-(int32_t)(c & 1u));
            table[i] = c;
        }
        ready = true;
    }
    uint32_t c = ~crc;
    while (n--) c = (c >> 8) ^ table[(c ^ *p++) & 0xffu];
    return ~c;
}

/* CRC of `count` elements of `esz` bytes as big-endian bytes. */
static uint32_t sd_state_crc_be(uint32_t crc, const void *ptr, size_t esz, size_t count)
{
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    const uint8_t *b = ptr;
    for (size_t i = 0; i < count; ++i)
        for (size_t k = esz; k; --k) crc = sd_state_crc32(crc, b + i * esz + k - 1u, 1u);
    return crc;
#else
    return sd_state_crc32(crc, ptr, esz * count);
#endif
}

static uint32_t sd_state_ids_fnv(const uint32_t *ids, uint32_t P)
{
    uint32_t h = 2166136261u;
    for (uint32_t i = 0; i < P; ++i) h = (h ^ ids[i]) * 16777619u;
    return h;
}

static void sd_state_crcs(const sd_t *s, uint32_t P, uint32_t out[4])
{
    out[0] = sd_state_crc_be(0, s->conv, sizeof(float), SD_STATE_CONV_N);
    out[1] = sd_state_crc_be(0, s->ssm, sizeof(sd_state_t), SD_STATE_SSM_N);
#if T64_FALCON_INT16_MAMBA
    out[2] = sd_state_crc_be(0, s->ssm_scale, sizeof(float), SD_STATE_SCALE_N);
#else
    out[2] = 0;
#endif
    uint32_t c = 0;
    for (uint32_t L = 0; L < SD_LAYERS; ++L)
        for (uint32_t w = 0; w < 2u; ++w)
            c = sd_state_crc_be(c, (const uint16_t *)s->kv + sd_kv_idx(L, w, 0) * SD_KVW,
                                sizeof(uint16_t), (size_t)P * SD_KVW);
    out[3] = c;
}

static uint32_t sd_state_payload_bytes(uint32_t P)
{
    return (uint32_t)(SD_STATE_CONV_N * sizeof(float) + SD_STATE_SSM_N * sizeof(sd_state_t) +
#if T64_FALCON_INT16_MAMBA
        SD_STATE_SCALE_N * sizeof(float) +
#endif
        (size_t)SD_LAYERS * 2u * P * SD_KVW * sizeof(uint16_t));
}

static void sd_state_log(const char *src, const sd_t *s, uint32_t P, uint32_t tok, int match)
{
    uint32_t c[4];
    sd_state_crcs(s, P, c);
    debugf("T64BENCH,STATE_CRC,src=%s,P=%u,tok=%u,logits_crc=%08x,conv=%08x,ssm=%08x,scale=%08x,kv=%08x,match=%d\n",
        src, (unsigned)P, (unsigned)tok, (unsigned)s->last_logits_crc, (unsigned)c[0], (unsigned)c[1],
        (unsigned)c[2], (unsigned)c[3], match);
}
#endif

#if T64_FALCON_STATE_DUMP && defined(T64_NATIVE_SMOL)
static void sd_state_put_be(FILE *f, const void *ptr, size_t esz, size_t count)
{
    const uint8_t *b = ptr;
    for (size_t i = 0; i < count; ++i)
        for (size_t k = esz; k; --k) fputc(b[i * esz + k - 1u], f);
}

static bool sd_state_dump(const sd_t *s, const uint32_t *ids, uint32_t P, uint32_t tok, float logit)
{
    const char *path = getenv("T64_STATE_OUT");
    if (!path) return true;
    FILE *f = fopen(path, "wb");
    if (!f) return false;
    uint32_t c[4], lb, mb;
    sd_state_crcs(s, P, c);
    memcpy(&lb, &logit, 4);
    memcpy(&mb, &s->last_margin, 4);
    uint32_t hdr[SD_STATE_HDR_WORDS] = {
        0x54363450u, 0x53543031u, 1u, P, T64_SMOL_MAX_CTX, sd_state_ids_fnv(ids, P), tok, lb,
        s->last_logits_crc, mb, c[0], c[1], c[2], c[3], sd_state_payload_bytes(P), 0
    };
    sd_state_put_be(f, hdr, 4, SD_STATE_HDR_WORDS);
    sd_state_put_be(f, s->conv, sizeof(float), SD_STATE_CONV_N);
    sd_state_put_be(f, s->ssm, sizeof(sd_state_t), SD_STATE_SSM_N);
#if T64_FALCON_INT16_MAMBA
    sd_state_put_be(f, s->ssm_scale, sizeof(float), SD_STATE_SCALE_N);
#endif
    for (uint32_t L = 0; L < SD_LAYERS; ++L)
        for (uint32_t w = 0; w < 2u; ++w)
            sd_state_put_be(f, (const uint16_t *)s->kv + sd_kv_idx(L, w, 0) * SD_KVW,
                            sizeof(uint16_t), (size_t)P * SD_KVW);
    bool ok = fclose(f) == 0;
    sd_state_log("host", s, P, tok, 1);
    return ok;
}
#endif

#if T64_FALCON_STATE_LOAD && !defined(T64_NATIVE_SMOL)
/* Boot-time restore of a host-computed prefill, so the console decodes from token 1. The blob is a
 * DragonFS file; ROM reads run at the boot PI timing and the raw-SD fast timing is restored. */
static void sd_state_pi_wait_idle(void)
{
    volatile uint32_t *pi = (volatile uint32_t *)0xA4600000u;
    uint32_t start = TICKS_READ();
    while ((pi[4] & 3u) && (uint32_t)(TICKS_READ() - start) < (uint32_t)TICKS_PER_SECOND / 2u) {}
}

static bool sd_state_dfs_read(int h, void *dst, size_t bytes)
{
    return dfs_read(dst, 1, (int)bytes, h) == (int)bytes;
}

static bool sd_state_load(sd_t *s, const uint32_t *ids, uint32_t P, uint32_t *tok, float *logit)
{
    static uint32_t hdr[SD_STATE_HDR_WORDS] __attribute__((aligned(16)));
    volatile uint32_t *pi = (volatile uint32_t *)0xA4600000u;
    if (benchmark_dfs_init() != DFS_ESUCCESS) { sd_log_err("state_dfs_init", 0); return false; }
    int h = dfs_open("falcon_state.bin");
    if (h < 0) { sd_log_err("state_open", 0); return false; }
#if !T64_FALCON_SD_TEST_FS
    disable_interrupts();
    sd_state_pi_wait_idle();
    pi[5] = 0x40u; pi[6] = 0x12u; pi[7] = 7u; pi[8] = 3u;
    enable_interrupts();
#endif
    bool ok = sd_state_dfs_read(h, hdr, sizeof hdr);
    if (ok && (hdr[0] != 0x54363450u || hdr[1] != 0x53543031u || hdr[2] != 1u || hdr[3] != P ||
               hdr[4] != T64_SMOL_MAX_CTX || hdr[5] != sd_state_ids_fnv(ids, P) ||
               hdr[14] != sd_state_payload_bytes(P))) {
        sd_log_err("state_header", hdr[3]);
        ok = false;
    }
    if (ok) ok = sd_state_dfs_read(h, s->conv, SD_STATE_CONV_N * sizeof(float));
    if (ok) ok = sd_state_dfs_read(h, s->ssm, SD_STATE_SSM_N * sizeof(sd_state_t));
#if T64_FALCON_INT16_MAMBA
    if (ok) ok = sd_state_dfs_read(h, s->ssm_scale, SD_STATE_SCALE_N * sizeof(float));
#endif
    for (uint32_t L = 0; ok && L < SD_LAYERS; ++L)
        for (uint32_t w = 0; ok && w < 2u; ++w)
            ok = sd_state_dfs_read(h, (uint16_t *)s->kv + sd_kv_idx(L, w, 0) * SD_KVW,
                                   (size_t)P * SD_KVW * sizeof(uint16_t));
#if !T64_FALCON_SD_TEST_FS
    disable_interrupts();
    sd_state_pi_wait_idle();
    pi[5] = 5u; pi[6] = 5u; pi[7] = 15u; pi[8] = 1u;
    sd_state_pi_wait_idle();
    pi[5] = 5u; pi[6] = 4u; pi[7] = 15u; pi[8] = 0u;
    enable_interrupts();
#else
    (void)pi;
#endif
    dfs_close(h);
    if (!ok) { sd_log_err("state_read", 0); return false; }
    uint32_t c[4];
    sd_state_crcs(s, P, c);
    bool match = c[0] == hdr[10] && c[1] == hdr[11] && c[2] == hdr[12] && c[3] == hdr[13];
    memcpy(logit, &hdr[7], 4);
    memcpy(&s->last_margin, &hdr[9], 4);
    s->last_logits_crc = hdr[8];
    *tok = hdr[6];
    sd_state_log("loaded", s, P, *tok, match);
    if (!match) { sd_log_err("state_crc", 0); return false; }
    return true;
}
#endif

static bool sd_generate(sd_t *s, uint32_t prompt_index)
{
#if T64_MODEL_HARDWARE_TELEMETRY && !defined(T64_NATIVE_SMOL)
    sd_ui_live_render_ticks = 0;
    sd_ui_live_render_count = 0;
#endif
    char label[49];
    uint32_t P = 0, ids[64];
    if (prompt_index == 4u) {
        /* Built-in test prompt 4: "What is the Nintendo 64?" */
        static const char p_label[] = "What is the Nintendo 64?";
        static const uint32_t p_ids[] = {
            709, 227, 2101, 709, 4662, 860, 784, 941, 898, 32019, 731, 545, 543, 554, 228, 709, 227, 963, 10259, 709
        };
        memcpy(label, p_label, sizeof(p_label));
        P = sizeof(p_ids) / sizeof(p_ids[0]);
        if (P > T64_SMOL_PROMPT_TRUNC) P = T64_SMOL_PROMPT_TRUNC;
        for (uint32_t i = 0; i < P; ++i) ids[i] = p_ids[i];
    } else if (prompt_index == 5u) {
        /* Built-in test prompt 5 (factual): "The capital of France is" */
        static const char p_label[] = "The capital of France is";
        static const uint32_t p_ids[] = {
            709, 227, 2101, 709, 1243, 7889, 813, 10513, 860, 228, 709, 227, 963, 10259, 709
        };
        memcpy(label, p_label, sizeof(p_label));
        P = sizeof(p_ids) / sizeof(p_ids[0]);
        if (P > T64_SMOL_PROMPT_TRUNC) P = T64_SMOL_PROMPT_TRUNC;
        for (uint32_t i = 0; i < P; ++i) ids[i] = p_ids[i];
    } else if (prompt_index == 6u) {
        /* Built-in test prompt 6 (repetition): "A B C D A B C D A B" */
        static const char p_label[] = "A B C D A B C D A B";
        static const uint32_t p_ids[] = {
            709, 227, 2101, 709, 556, 925, 852, 904, 854, 925, 852, 904, 854, 925, 228, 709, 227, 963, 10259, 709
        };
        memcpy(label, p_label, sizeof(p_label));
        P = sizeof(p_ids) / sizeof(p_ids[0]);
        if (P > T64_SMOL_PROMPT_TRUNC) P = T64_SMOL_PROMPT_TRUNC;
        for (uint32_t i = 0; i < P; ++i) ids[i] = p_ids[i];
    } else if (prompt_index == 7u) {
        /* Built-in test prompt 7 (reasoning): "Explain fruit vs vegetable" */
        static const char p_label[] = "Explain fruit vs vegetable";
        static const uint32_t p_ids[] = {
            709, 227, 2101, 709, 17724, 949, 784, 5320, 1945, 774, 10808, 823, 774, 24105, 809, 1703, 14131, 537, 228, 709, 227, 963, 10259, 709
        };
        memcpy(label, p_label, sizeof(p_label));
        P = sizeof(p_ids) / sizeof(p_ids[0]);
        if (P > T64_SMOL_PROMPT_TRUNC) P = T64_SMOL_PROMPT_TRUNC;
        for (uint32_t i = 0; i < P; ++i) ids[i] = p_ids[i];
    } else {
        uint8_t rec[SD_PROMPT_RECORD] __attribute__((aligned(16)));
        if (!sd_rom_read(s, s->prompt_off + prompt_index * SD_PROMPT_RECORD, rec, SD_PROMPT_RECORD))
            return false;
        memcpy(label, rec, 48);
        label[48] = '\0';
        P = sd_be32(rec + 48);
        if (P > T64_SMOL_PROMPT_TRUNC) P = T64_SMOL_PROMPT_TRUNC;
        for (uint32_t i = 0; i < P; ++i) ids[i] = sd_be32(rec + 52 + 4 * i);
    }
#if T64_FALCON_W8_RUNTIME_PROMPT
    const uintptr_t prompt_stack_floor = 0x807f0000u;
#if T64_FALCON_SD_TEST_FS
    /* TestFS bank lookup is synchronous and has already completed. */
    uintptr_t prompt_sp = sd_runtime_prompt_stack();
    fw8_prompt_pi_stats cart_stats;
    if (!prompt_sp || prompt_index != 1u || !fw8_runtime_prompt1(ids, P, &cart_stats)) {
        sd_log_err("w8_runtime_prompt", prompt_index);
        return false;
    }
#else
    /* The raw SD bank supplies only the control, never the decoder input. */
    const uintptr_t prompt_sp = sd_raw_prompt_sp;
    const fw8_prompt_pi_stats cart_stats = sd_raw_prompt_stats;
    if (!prompt_sp || prompt_index != 1u || P != 14u ||
        memcmp(ids, sd_raw_prompt_ids, sizeof sd_raw_prompt_ids) != 0) {
        sd_log_err("w8_runtime_prompt_raw_control", prompt_index);
        return false;
    }
    memcpy(ids, sd_raw_prompt_ids, sizeof sd_raw_prompt_ids);
#endif
    sd_logf("T64BENCH,W8_PROMPT_CART,index=1,ids=%" PRIu32 ",base=%08" PRIx32
            ",extent=%" PRIu32 ",init_reads=%" PRIu32 ",init_bytes=%" PRIu32
            ",encode_reads=%" PRIu32 ",encode_bytes=%" PRIu32
            ",sp=%08" PRIx32 ",stack_free=%" PRIu32 "\n",
            P, cart_stats.base, cart_stats.extent, cart_stats.init_reads, cart_stats.init_bytes,
            cart_stats.encode_reads, cart_stats.encode_bytes,
            (uint32_t)prompt_sp, (uint32_t)(prompt_sp - prompt_stack_floor));
    /* Preserve the tokenizer evidence even if prefill never returns. */
    sd_log_flush();
#endif
#if T64_FALCON_CADENCE
    /* Accept-to-status and status-to-status. Keep all timestamp formatting
     * after generation so the added logging is outside the timed window. */
    uint64_t cadence_sample[T64_SMOL_MAX_NEW];
    uint64_t cadence_start = sd_now64();
#endif
    debugf("T64BENCH,SMOL_PROMPT,index=%" PRIu32 ",tokens=%" PRIu32 ",label=%s\n",
        prompt_index, P, label);
#if T64_FALCON_W8 && T64_FALCON_SD_TEST_FS && !defined(T64_NATIVE_SMOL)
    sd_log_flush(); /* Distinguish prompt accepted from model init only. */
#endif
    char text[SD_TEXT_BYTES];
    uint32_t text_len = 0;
    text[0] = '\0';
#if T64_FALCON_SD_BANK && !defined(T64_NATIVE_SMOL)
    sd_render_prefill(label, 0, P);
#else
    sd_render(label, "(prefill...)", 0, 0, 0.0f, false);
#endif

    memset(s->conv, 0, (size_t)SD_LAYERS * SD_CONV_DIM * (SD_CONV_K - 1u) * sizeof(float));
    memset(s->ssm, 0, (size_t)SD_LAYERS * SD_SSM_HEADS * SD_SSM_HD * SD_SSM_N * sizeof(sd_state_t));
#if T64_FALCON_INT16_MAMBA
    if (s->ssm_scale)
        memset(s->ssm_scale, 0, (size_t)SD_LAYERS * SD_SSM_HEADS * SD_SSM_HD * sizeof(float));
#endif
#if !defined(T64_NATIVE_SMOL) && T64_FALCON_RING
    s->prof.rf = sd_ring.total_roofline;
#endif
    sd_prof_t p0 = s->prof;
    uint64_t prefill_diag_ticks = 0;
    uint64_t prefill_ui_ticks = 0;
    uint64_t t0 = sd_now64();
#if T64_MODEL_HARDWARE_TELEMETRY && !defined(T64_NATIVE_SMOL) && T64_FALCON_STALL_DIAGNOSTICS
    prefill_diag_ticks += sd_persist_checkpoint(
        T64_HW_STAGE_PREFILL, 0u, SD_LAYERS, 0u);
    {
        uint32_t ui0 = TICKS_READ();
        t64_hwtelemetry_show_status("Falcon prefill: embeddings", 0, SD_LAYERS);
        prefill_ui_ticks += TICKS_READ() - ui0;
    }
    sd_dev_control_poll(0);
#endif
#if T64_FALCON_STATE_LOAD && !defined(T64_NATIVE_SMOL)
    uint32_t tok = 0;
    float logit = 0.0f;
    uint64_t t_head = 0, t_total = 0;
    if (!sd_state_load(s, ids, P, &tok, &logit)) return false;
#else
    for (uint32_t p = 0; p < P; ++p)
        if (!sd_embed(s, ids[p], s->h + (size_t)p * SD_HID)) { sd_log_err("embed", ids[p]); return false; }
#if T64_FALCON_LAYER_CRC
    sd_trace_token = 0;
#endif
    for (uint32_t L = 0; L < SD_LAYERS; ++L) {
#if T64_EVAL_HOOKS
        if (s_eval_ctx && (s_eval_ctx->layer_skip_mask & (1u << L))) continue;
#endif
#if T64_MODEL_HARDWARE_TELEMETRY && !defined(T64_NATIVE_SMOL) && T64_FALCON_STALL_DIAGNOSTICS
        prefill_diag_ticks += sd_persist_checkpoint(
            T64_HW_STAGE_PREFILL, L, SD_LAYERS, 1u);
        sd_dev_control_poll(0);
        if (L == 0u || ((L + 1u) % 5u) == 0u || L + 1u == SD_LAYERS) {
            uint32_t ui0 = TICKS_READ();
            t64_hwtelemetry_show_status("Falcon prefill: transformer layers", L + 1u, SD_LAYERS);
            prefill_ui_ticks += TICKS_READ() - ui0;
        }
#endif
        if (!sd_run_layer(s, L, P, 0)) { sd_log_err("layer_failed", L); return false; }
#if T64_FALCON_SD_BANK && !defined(T64_NATIVE_SMOL)
        {   /* TV progress, excluded from the prefill timing window */
            uint64_t ui0 = sd_now64();
            sd_render_prefill(label, L + 1u, P);
            t0 += sd_now64() - ui0;
        }
#endif
    }
    uint32_t tok = 0;
    float logit = 0.0f;
#if T64_MODEL_HARDWARE_TELEMETRY && !defined(T64_NATIVE_SMOL) && T64_FALCON_STALL_DIAGNOSTICS
    prefill_diag_ticks += sd_persist_checkpoint(
        T64_HW_STAGE_PREFILL, SD_LAYERS, SD_LAYERS, 2u);
    {
        uint32_t ui0 = TICKS_READ();
        t64_hwtelemetry_show_status("Falcon prefill: vocabulary head", SD_LAYERS, SD_LAYERS);
        prefill_ui_ticks += TICKS_READ() - ui0;
    }
    sd_dev_control_poll(0);
#endif
    uint64_t th = sd_now64();
    if (!sd_head_greedy(s, s->h + (size_t)(P - 1u) * SD_HID, &tok, &logit)) {
        sd_log_err("head_failed", 0);
        return false;
    }
#if T64_EVAL_HOOKS
    if (s_eval_ctx) {
        s_eval_ctx->generated_tokens[0] = tok;
        s_eval_ctx->winner_logits[0] = s->last_best_logit;
        s_eval_ctx->runnerup_logits[0] = s->last_second_logit;
        s_eval_ctx->runnerup_tokens[0] = s->last_second_token;
        s_eval_ctx->margins[0] = s->last_margin;
        memcpy(s_eval_ctx->h_hidden[0], s->h + (size_t)(P - 1u) * SD_HID, SD_HID * sizeof(float));
    }
#endif
    uint64_t t_end = sd_now64(), t_head = t_end - th, t_total = t_end - t0;
#if T64_FALCON_STATE_CRC && !defined(T64_NATIVE_SMOL)
    sd_state_log("console_prefill", s, P, tok, -1);
#endif
#if T64_FALCON_STATE_DUMP && defined(T64_NATIVE_SMOL)
    if (!sd_state_dump(s, ids, P, tok, logit)) return false;
#endif
#endif /* T64_FALCON_STATE_LOAD */
#if T64_MODEL_HARDWARE_TELEMETRY && !defined(T64_NATIVE_SMOL) && T64_FALCON_STALL_DIAGNOSTICS
    prefill_diag_ticks += sd_persist_checkpoint(
        T64_HW_STAGE_PREFILL, SD_LAYERS, SD_LAYERS, 3u);
    t64_hwtelemetry_logf("T64BENCH,STALL_DIAGNOSTIC_PREFILL,timing_valid=0"
        ",checkpoint_ticks=%llu,ui_ticks=%llu,raw_prefill_ticks=%llu\n",
        SD_U64(prefill_diag_ticks), SD_U64(prefill_ui_ticks), SD_U64(t_total));
#endif
#if !defined(T64_NATIVE_SMOL) && T64_FALCON_RING
    s->prof.rf = sd_ring.total_roofline;
#endif
    sd_prof_log("SMOL_PREFILL", P, &p0, &s->prof, t_total, sd_heap_used());
    debugf("T64BENCH,SMOL_PREFILL_HEAD,head_ticks=%llu\n", SD_U64(t_head));
#if T64_MODEL_HARDWARE_TELEMETRY && !defined(T64_NATIVE_SMOL)
    sd_persist_checkpoint(T64_HW_STAGE_PREFILL, P, P, tok);
#endif

    /* Per-token TOK line state: the timed window of the step that produced the token. */
    uint64_t tok_cum = t_total, tok_dt = t_total, tok_fwd = t_total - t_head, tok_head = t_head;
    sd_prof_t tok_a = p0, tok_b = s->prof;
    uint32_t pos = P, generated = 0;
    uint32_t output_token_count = 0;
    uint32_t output_token_hash = 2166136261u;
    uint32_t last_ticks = (uint32_t)t_total;
    for (;;) {
        uint8_t piece[48];
        uint32_t n = sd_token_bytes(s, tok, piece, sizeof(piece));
        debugf("T64BENCH,SMOL_TOKEN,n=%" PRIu32 ",id=%" PRIu32 ",pos=%" PRIu32
            ",logit_milli=%ld,hex=", generated, tok, pos, (long)lrintf(logit * 1000.0f));
        for (uint32_t i = 0; i < n; ++i) debugf("%02x", piece[i]);
        debugf("\n");
#if T64_FALCON_TOKEN_CRC
        debugf("T64BENCH,FALCON_TOKEN,n=%" PRIu32 ",id=%" PRIu32 ",logits_crc=%08" PRIx32 "\n",
            generated, tok, s->last_logits_crc);
#if T64_FALCON_W8 && T64_FALCON_SD_TEST_FS && !defined(T64_NATIVE_SMOL)
        /* Capture a complete emitted-ID/CRC pair before the next long step.
         * This is TestFS diagnostics only; its timings are not physical. */
        sd_log_flush();
#endif
#endif
#if T64_FALCON_SD_BANK && !defined(T64_NATIVE_SMOL)
        /* One live USB line per token, after it is produced and outside every timed window. */
        debugf("T64BENCH,TOK,i=%" PRIu32 ",id=%" PRIu32 ",crc=%08" PRIx32
            ",ticks=%llu,dt=%llu,fwd=%llu,head=%llu,sd_ticks=%llu,sd_bytes=%llu"
            ",sdram_ticks=%llu,sdram_bytes=%llu,pia_ticks=%llu\n",
            generated, tok,
#if T64_FALCON_TOKEN_CRC
            s->last_logits_crc,
#else
            0u,
#endif
            SD_U64(tok_cum), SD_U64(tok_dt), SD_U64(tok_fwd), SD_U64(tok_head),
            SD_U64(tok_b.sd_raw_ticks - tok_a.sd_raw_ticks),
            SD_U64(tok_b.sd_raw_bytes - tok_a.sd_raw_bytes),
            SD_U64(tok_b.sdram_ticks - tok_a.sdram_ticks),
            SD_U64(tok_b.sdram_bytes - tok_a.sdram_bytes),
            SD_U64(tok_b.pia_ticks - tok_a.pia_ticks));
#endif
        output_token_hash = (output_token_hash ^ tok) * 16777619u;
        ++output_token_count;
        if (tok == s->eos0 || tok == s->eos1) break;
        for (uint32_t i = 0; i < n && text_len + 1u < SD_TEXT_BYTES; ++i) {
            uint8_t c = piece[i];
            text[text_len++] = (c == '\n' || (c >= 32 && c < 127)) ? (char)c : (c >= 128 ? '?' : ' ');
        }
        text[text_len] = '\0';
        ++generated;
        if (T64_FALCON_SD_BANK || generated == 1u || generated % 4u == 0u)
            sd_render(label, text, generated, last_ticks, s->last_margin, false);
#if T64_FALCON_CADENCE
        cadence_sample[generated - 1u] = sd_now64();
#endif
        if (generated >= T64_SMOL_MAX_NEW || pos >= T64_SMOL_MAX_CTX) break;

#if !defined(T64_NATIVE_SMOL) && T64_FALCON_RING
        s->prof.rf = sd_ring.total_roofline;
#endif
#if T64_MODEL_HARDWARE_TELEMETRY && !defined(T64_NATIVE_SMOL)
        sd_persist_checkpoint(T64_HW_STAGE_DECODE_STEP, generated,
            T64_SMOL_MAX_NEW, pos);
#endif
        sd_dev_control_poll(pos);
        sd_prof_t a = s->prof;
        uint64_t diagnostic_ticks = 0;
        uint64_t ts = sd_now64();
        SD_SCHED_TOKEN_BEGIN(generated);
        if (!sd_embed(s, tok, s->h)) { sd_log_err("embed", tok); return false; }
#if T64_FALCON_LAYER_CRC
        sd_trace_token = generated;
#endif
        for (uint32_t L = 0; L < SD_LAYERS; ++L) {
#if T64_EVAL_HOOKS
            if (s_eval_ctx && (s_eval_ctx->layer_skip_mask & (1u << L))) continue;
#endif
#if T64_MODEL_HARDWARE_TELEMETRY && !defined(T64_NATIVE_SMOL) && T64_FALCON_STALL_DIAGNOSTICS
            if (generated == 1u) {
                diagnostic_ticks += sd_persist_checkpoint(
                    T64_HW_STAGE_DECODE_LAYER, L, SD_LAYERS, generated);
                sd_dev_control_poll(pos);
            }
#endif
            if (!sd_run_layer(s, L, 1u, pos)) { sd_log_err("layer_failed", L); return false; }
        }
        uint64_t tf = sd_now64();
#if T64_MODEL_HARDWARE_TELEMETRY && !defined(T64_NATIVE_SMOL) && T64_FALCON_STALL_DIAGNOSTICS
        if (generated == 1u)
            diagnostic_ticks += sd_persist_checkpoint(
                T64_HW_STAGE_DECODE_HEAD, generated, T64_SMOL_MAX_NEW, pos);
        sd_diag_head_step = generated;
#endif
        if (!sd_head_greedy(s, s->h, &tok, &logit)) { sd_log_err("head_failed", pos); return false; }
#if T64_MODEL_HARDWARE_TELEMETRY && !defined(T64_NATIVE_SMOL) && T64_FALCON_STALL_DIAGNOSTICS
        sd_diag_head_step = 0u;
#endif
#if T64_EVAL_HOOKS
        if (s_eval_ctx && generated < EVAL_MAX_GEN) {
            s_eval_ctx->generated_tokens[generated] = tok;
            s_eval_ctx->winner_logits[generated] = s->last_best_logit;
            s_eval_ctx->runnerup_logits[generated] = s->last_second_logit;
            s_eval_ctx->runnerup_tokens[generated] = s->last_second_token;
            s_eval_ctx->margins[generated] = s->last_margin;
            memcpy(s_eval_ctx->h_hidden[generated], s->h, SD_HID * sizeof(float));
        }
#endif
        uint64_t te = sd_now64();
        last_ticks = (uint32_t)(te - ts);
        tok_dt = te - ts; tok_cum += tok_dt; tok_fwd = tf - ts; tok_head = te - tf;
        tok_a = a; tok_b = s->prof;
        SD_SCHED_TOKEN_EMIT(generated); /* outside the timed step */
#if T64_MODEL_HARDWARE_TELEMETRY && !defined(T64_NATIVE_SMOL)
        sd_persist_checkpoint(T64_HW_STAGE_DECODE_DONE, generated,
            T64_SMOL_MAX_NEW, pos);
#if T64_FALCON_STALL_DIAGNOSTICS
        if (generated == 1u)
            t64_hwtelemetry_logf("T64BENCH,STALL_DIAGNOSTIC,n=%" PRIu32
                ",timing_valid=0,checkpoint_ticks=%llu,raw_step_ticks=%llu\n",
                generated, SD_U64(diagnostic_ticks), SD_U64(te - ts));
#endif
#endif
#if !defined(T64_NATIVE_SMOL) && T64_FALCON_RING
        s->prof.rf = sd_ring.total_roofline;
#endif
        /* Short hardware comparison runs fit every step in SRAM; longer runs stay sparse. */
        if (generated <= 2u || generated % 10u == 0u || T64_FALCON_PROFILE_ALL_STEPS) {
            sd_prof_log("SMOL_STEP", generated, &a, &s->prof, te - ts, sd_heap_used());
            debugf("T64BENCH,SMOL_STEP_SPLIT,n=%" PRIu32 ",fwd=%llu,head=%llu\n",
                generated, SD_U64(tf - ts), SD_U64(te - tf));
        }
        ++pos;
    }
#if T64_FALCON_CADENCE
    debugf("T64BENCH,W8_CADENCE_START,hz=%lu,ticks=%llu\n",
        (unsigned long)TICKS_PER_SECOND, SD_U64(cadence_start));
    for (uint32_t i = 0; i < generated; ++i)
        debugf("T64BENCH,W8_CADENCE,n=%" PRIu32 ",ticks=%llu\n",
            i, SD_U64(cadence_sample[i]));
#endif
    debugf("T64BENCH,SMOL_TEXT_DONE,generated=%" PRIu32 ",prompt_tokens=%" PRIu32 "\n", generated, P);
#if SD_EARLY_K_ACTIVE
    debugf("T64BENCH,SCHED1_EARLY_K,starts=%" PRIu32 ",hits=%" PRIu32
           ",fallback=%" PRIu32 "\n",
           sd_early_k.starts, sd_early_k.hits, sd_early_k.fallback);
#endif
#if T64_FALCON_HARDWARE_VERIFY
    static const char expected_hardware_verify_text[] =
        "Gravity is a fundamental force of nature, discovered by Sir Humphrelle of Pascal in the early 17";
    sd_hwverify_golden_match =
        generated == 24u && P == 14u && strcmp(text, expected_hardware_verify_text) == 0;
    debugf("T64BENCH,FALCON_VERIFY_RESULT,generated=%" PRIu32
        ",prompt_tokens=%" PRIu32 ",golden_match=%u\n",
        generated, P, sd_hwverify_golden_match ? 1u : 0u);
#endif
#if T64_MODEL_HARDWARE_TELEMETRY && !defined(T64_NATIVE_SMOL)
    t64_hwtelemetry_logf("T64BENCH,MODEL_OUTPUT,token_count=%" PRIu32
        ",token_fnv1a32=%08" PRIx32 "\n", output_token_count, output_token_hash);
#if T64_FALCON_HARDWARE_VERIFY
    t64_hwtelemetry_logf("T64BENCH,FALCON_VERIFY_RESULT,generated=%" PRIu32
        ",prompt_tokens=%" PRIu32 ",golden_match=%u\n",
        generated, P, sd_hwverify_golden_match ? 1u : 0u);
#endif
#endif
#if !defined(T64_NATIVE_SMOL) && !T64_FALCON_SD_BANK
    sd_completion_effect(generated, tok, s->last_margin);
#endif
    sd_render(label, text, generated, last_ticks, s->last_margin, true);
#if T64_MODEL_HARDWARE_TELEMETRY && !defined(T64_NATIVE_SMOL)
    t64_hwtelemetry_logf("UI_STATUS_SUMMARY,indicator=%u,cadence_tokens=4,live_updates=%" PRIu32
        ",live_render_ticks=%" PRIu64 ",mean_render_ticks=%" PRIu64
        ",amortized_ticks_per_output=%" PRIu64 ",output_tokens=%" PRIu32
        ",output_token_fnv1a32=%08" PRIx32 "\n",
        (unsigned)T64_FALCON_STATUS_INDICATOR, sd_ui_live_render_count,
        sd_ui_live_render_ticks,
        sd_ui_live_render_count ? sd_ui_live_render_ticks / sd_ui_live_render_count : UINT64_C(0),
        generated ? sd_ui_live_render_ticks / generated : UINT64_C(0),
        output_token_count, output_token_hash);
#endif
#if T64_EVAL_HOOKS
    if (s_eval_ctx) {
        s_eval_ctx->num_generated = generated;
        strncpy(s_eval_ctx->output_text, text, sizeof(s_eval_ctx->output_text) - 1);
        s_eval_ctx->output_text[sizeof(s_eval_ctx->output_text) - 1] = '\0';
    }
#endif
#ifdef T64_NATIVE_SMOL
    printf("\n--- %s ---\n%s\n", label, text);
#endif
#if T64_FALCON_HARDWARE_VERIFY
    return sd_hwverify_golden_match;
#else
    return true;
#endif
}

bool benchmark_falcon_decoder(void)
{
    static sd_t S;
    sd_t *s = &S;
    memset(s, 0, sizeof(*s));
#if T64_MODEL_HARDWARE_TELEMETRY && !defined(T64_NATIVE_SMOL) && !T64_FALCON_SD_BANK
    t64_hwtelemetry_show_status("Loading Falcon model from ROM", 0, 0);
#endif
#if !defined(T64_NATIVE_SMOL)
    if (get_memory_size() < 8u * 1024u * 1024u) {
        sd_log_err("expansion_pak_required", (uint32_t)get_memory_size());
#if !T64_FALCON_SD_BANK
        console_clear();
        printf("========================================\n");
        printf("        EXPANSION PAK REQUIRED\n");
        printf("========================================\n\n");
        printf("Falcon-H1-Tiny-90M requires 8 MiB RDRAM.\n\n");
        printf("The working set (Mamba state, KV cache,\n");
        printf("resident vocabulary slabs, and streaming\n");
        printf("buffers) exceeds base 4 MiB memory.\n\n");
        printf("Please install the Nintendo 64\n");
        printf("Expansion Pak (NUS-007) to continue.\n\n");
        printf("Detected RDRAM: %" PRIu32 " bytes\n", (uint32_t)get_memory_size());
        console_render();
#endif
        return false;
    }
#endif
#if T64_FALCON_W8_RUNTIME_PROMPT && !T64_FALCON_SD_TEST_FS
    if (!sd_raw_prompt_before_card()) return false;
#endif
    if (!sd_load(s)) {
#if T64_MODEL_HARDWARE_TELEMETRY && !defined(T64_NATIVE_SMOL) && !T64_FALCON_SD_BANK
        t64_hwtelemetry_show_status("Model load failed; inspect SRAM capture", 0, 0);
#endif
        return false;
    }
    if (!sd_allocate(s)) {
#if T64_MODEL_HARDWARE_TELEMETRY && !defined(T64_NATIVE_SMOL) && !T64_FALCON_SD_BANK
        t64_hwtelemetry_show_status("Model allocation failed; inspect SRAM capture", 0, 0);
#endif
        return false;
    }
#if !defined(T64_NATIVE_SMOL)
    if (!sd_pi_qualify_profile(s)) {
        sd_log_err("pi_qualify_reference_failed", 0);
#if T64_MODEL_HARDWARE_TELEMETRY && !T64_FALCON_SD_BANK
        t64_hwtelemetry_show_status("PI qualification failed even at boot timing", 0, 0);
#endif
        return false;
    }
#endif
#if T64_MODEL_HARDWARE_TELEMETRY && !defined(T64_NATIVE_SMOL) && !T64_FALCON_SD_BANK
    t64_hwtelemetry_show_status("Model ready; starting decode", 0, 0);
#endif
    sd_gemv_init();
    s->pin_slabs = T64_FALCON_PIN_SLABS < s->tensors[0].slab_count ?
        T64_FALCON_PIN_SLABS : s->tensors[0].slab_count;
    if (s->pin_slabs) {
        uint32_t sb = s->tensors[0].slab_bytes;
        s->pin = sd_alloc((size_t)s->pin_slabs * sb);
        if (!s->pin || !sd_rom_read(s, s->tensors[0].offset, s->pin, s->pin_slabs * sb)) {
            sd_log_err("pin_failed", s->pin_slabs);
            return false;
        }
        s->prof.bytes = 0;
    }
#if !defined(T64_NATIVE_SMOL)
    extern void *sbrk(int);
#if T64_FALCON_W8
    const uintptr_t slab = (uintptr_t)s->slab[0];
    const uintptr_t heap_top = (uintptr_t)sbrk(0);
    /* Match the linked libdragon sbrk ceiling: top of RDRAM minus 64 KiB. */
    const uintptr_t stack_floor = 0x80000000u + get_memory_size() - 0x10000u;
    if (slab < 0x80000000u || slab > heap_top ||
        (slab & 15u) || heap_top > stack_floor ||
        SD_SLAB_BYTES > heap_top - slab) {
        sd_log_err("w8_slab_out_of_heap_bounds", (uint32_t)slab);
        return false;
    }
    debugf("T64BENCH,W8_HEAP_SLAB,start=%p,end=%p,heap_top=%p,stack_floor=%p\n",
        (void *)slab, (void *)(slab + SD_SLAB_BYTES), (void *)heap_top, (void *)stack_floor);
#else
    uint8_t *heap_top = (uint8_t *)sbrk(0);
    debugf("T64BENCH,HEAP_SAFETY,heap_top=%p,slab0=%p,headroom=%ld\n",
        heap_top, s->slab[0], (long)(s->slab[0] - heap_top));
    if (heap_top >= s->slab[0]) {
        sd_log_err("heap_slab_collision", (uint32_t)(uintptr_t)heap_top);
#if T64_MODEL_HARDWARE_TELEMETRY && !defined(T64_NATIVE_SMOL)
        t64_hwtelemetry_show_status("Heap/slab overlap; reduce pinned slabs", 0, 0);
#endif
        return false;
    }
#endif /* T64_FALCON_W8 */
#endif /* !T64_NATIVE_SMOL */
#if T64_FALCON_VOCAB_SHORTLIST
    if (!sd_init_centroids(s)) {
        sd_log_err("centroids_failed", 0);
        return false;
    }
#endif
#if !defined(T64_NATIVE_SMOL) && T64_FALCON_RING
    sd_ring_init(s, s->slab[0], 2u * SD_SLAB_BYTES);
    sd_ring_reset(0, 0);
    sd_ring_publish_forward(s);
#endif
    sd_dev_controls_init();
    debugf("T64BENCH,SMOL_INIT,ctx=%u,max_prompt=%" PRIu32 ",heap_used=%" PRIu32
        ",rdram=%" PRIu32 "\n", (unsigned)T64_SMOL_MAX_CTX, s->max_prompt,
        sd_heap_used(), (uint32_t)get_memory_size());
#if defined(T64_FALCON_PIBENCH) && !defined(T64_NATIVE_SMOL)
    /* raw ROM->RDRAM streaming rate, back-to-back DMAs of a fixed size (idle CPU/RSP) */
    {
        static const uint32_t sizes[] = {16384u, 65536u, 262144u, 491520u};
        for (uint32_t k = 0; k < 4u; ++k) {
            uint32_t len = sizes[k], n = (8u << 20) / len;
            uint64_t t0 = sd_now64();
            for (uint32_t i = 0; i < n; ++i) {
                sd_stream_begin(s->slab[0], s->tensors[1].offset + (i & 3u) * 4096u, len);
                sd_stream_wait();
            }
            uint64_t dt = sd_now64() - t0;
            sd_logf("T64BENCH,PIBENCH,len=%u,total_bytes=%u,ticks=%llu\n", (unsigned)len,
                (unsigned)(n * len), SD_U64(dt));
        }
        debugf("T64BENCH,SMOL_RUN_DONE,1\n");
        return true;
    }
#endif
#if T64_SMOL_INTERACTIVE && !defined(T64_NATIVE_SMOL)
    joypad_init();
    uint32_t sel = 0;
    for (;;) {
        console_clear();
        printf("FALCON-H1 PROMPT MENU\n\n");
        for (uint32_t i = 0; i < s->prompt_count; ++i) {
            uint8_t rec[SD_PROMPT_RECORD] __attribute__((aligned(16)));
            if (!sd_rom_read(s, s->prompt_off + i * SD_PROMPT_RECORD, rec, SD_PROMPT_RECORD)) return false;
            printf("%c %.40s\n", i == sel ? '>' : ' ', (const char *)rec);
        }
        printf("\nUp/Down select, A start\n");
        console_render();
        for (;;) {
            joypad_poll();
            joypad_buttons_t pr = joypad_get_buttons_pressed(JOYPAD_PORT_1);
            if (pr.d_up && sel > 0) { --sel; break; }
            if (pr.d_down && sel + 1 < s->prompt_count) { ++sel; break; }
            if (pr.a) {
                bool ok = sd_generate(s, sel);
                debugf("T64BENCH,SMOL_RUN_DONE,%d\n", ok);
                if (!ok) return false;
                for (;;) { joypad_poll(); if (joypad_get_buttons_pressed(JOYPAD_PORT_1).b) break; wait_ms(16); }
                break;
            }
            wait_ms(16);
        }
    }
#else
    bool ok = sd_generate(s, T64_SMOL_PROMPT == 4u ? 4u : (T64_SMOL_PROMPT < s->prompt_count ? T64_SMOL_PROMPT : 0u));
#if T64_MODEL_HARDWARE_TELEMETRY && !defined(T64_NATIVE_SMOL)
    t64_hwtelemetry_logf("STATUS,actual_decode,%s\n", ok ? "passed" : "failed");
    if (ok) {
#if T64_FALCON_SD_TEST_FS
        t64_hwtelemetry_logf(
            "STATUS,model_pi_suite,skipped_file_backed_sd_test\n");
#elif T64_FALCON_HARDWARE_VERIFY
        t64_hwtelemetry_logf(
            "STATUS,model_pi_suite,skipped_hardware_verification\n");
#else
#if T64_FALCON_RING
        /* Stop the production descriptor pump before direct PI sweeps reuse its ring. */
        sd_ring_pause();
#endif
        bool pi_ok = t64_hwtelemetry_run_model_pi(
            get_memory_size() >= 8u * 1024u * 1024u,
            s->slab[0], SD_SLAB_BYTES);
        t64_hwtelemetry_logf("T64BENCH,MODEL_PI_DONE,%d\n", pi_ok);
        t64_hwtelemetry_logf("STATUS,model_pi_suite,%s\n", pi_ok ? "passed" : "incomplete");
        ok = ok && pi_ok;
#endif
    }
#endif
    debugf("T64BENCH,SMOL_RUN_DONE,%d\n", ok);
    return ok;
#endif
}
