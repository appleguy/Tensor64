#ifndef TENSOR64_PEBBLE_CORE_H
#define TENSOR64_PEBBLE_CORE_H

/* Portable Pebble-25M / Pebble-10M forward pass over a T64PBL01 cartridge pack.
 *
 * One implementation, two consumers: the native host parity harness and the
 * N64 guest. No libdragon, no N64 address arithmetic, no RSP calls here; the
 * caller supplies a byte reader.
 *
 * Evidence class: nothing in this file is a measurement. Parity against
 * pebble_ref.py is HOST. The guest yields PHYSICAL numbers only when it runs
 * on a real console. */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define PB_MAGIC "T64PBL01"
#define PB_NAME_MAX 40
#define PB_MAX_LAYERS 8
#define PB_MAX_COLS 3072
#define PB_SLAB_ROWS 32

typedef struct {
    char name[PB_NAME_MAX + 1];
    uint32_t rows, cols, cols_padded, kind;
    uint32_t code_off, code_bytes, scale_off, scale_bytes, f32_off, f32_bytes, bits;
} pb_entry;

typedef struct {
    uint32_t d_model, d_inner, d_state, d_conv, mamba_headdim;
    uint32_t attn_heads, mlp_hidden, vocab, n_layers, attn_mask;
    uint32_t tensor_count, table_off, data_off, group, flags;
} pb_header;

/* Fill dst with `bytes` from pack offset `off`. Returns false on failure. */
typedef bool (*pb_read_fn)(void *ctx, uint32_t off, void *dst, uint32_t bytes);
/* Optional: start filling dst and return at once.  The next read with the same
 * (off, dst, bytes) only waits for it; dst must not be touched before then.
 * Returns false when the transfer was not started (unmapped/aligned/queue full),
 * so the caller knows the read will be synchronous. */
typedef bool (*pb_prefetch_fn)(void *ctx, uint32_t off, void *dst, uint32_t bytes);
/* Optional: the whole tensor, resident in RAM in pack order (code then scale
 * bytes).  Returns NULL to stream it.  `bytes` gets the resident length. */
typedef const uint8_t *(*pb_map_fn)(void *ctx, const pb_entry *e, uint32_t *bytes);

typedef struct {
    /* float arena, carved in pb_model_init */
    float *arena;
    float *x, *norm, *mix, *conv, *feat, *y, *z, *gate;
    float *mlp, *logits, *attn_out, *qkv, *tmp;
    /* streaming buffers */
    uint8_t *slab;      /* PB_SLAB_ROWS * PB_MAX_COLS code bytes */
    uint8_t *scales;    /* PB_SLAB_ROWS * (PB_MAX_COLS/64+1) * 2 bytes */
} pb_workspace;

typedef struct {
    pb_header h;
    pb_entry *tensors;
    int32_t idx[PB_MAX_LAYERS][9];
    int32_t idx_wte, idx_lnf;
    void *io;
    pb_read_fn read;
    pb_prefetch_fn prefetch;   /* NULL = reads are synchronous */
    pb_map_fn map;             /* NULL = every tensor streams from the cart */
    pb_workspace w;

    /* Resident (small) tensors, loaded once. Non-quantized data is 234 KB at 25M. */
    float *r_const;         /* arena for every F32 payload in the pack */
    uint32_t r_const_words;
    int32_t r_off[96];      /* r_const offset per tensor id, -1 when not resident */
    /* Resident FP16 scale arrays (PB_FLAG_SCALES_RESIDENT packs): the views
     * are the pack's scale_off minus scale_res_base.  792 KB at 25M. */
    uint8_t *scale_res;
    uint32_t scale_res_base, scale_res_bytes;

    int32_t n_mamba, n_attn, heads;

    uint8_t *slab;          /* alias of w.slab, kept for call symmetry */
    uint64_t bytes_read;    /* quantized payload bytes streamed so far */

    float *conv_state;      /* n_mamba * conv_dim * d_conv, ring buffer */
    float *ssm_state;       /* n_mamba * heads * headdim * d_state */
    float *a_exp;           /* n_mamba * heads, exp(A_log) precomputed at init */
#ifdef PB_KV_INT8
    int8_t *kvq;            /* n_attn * 2 * heads * ctx * head_dim codes */
    float *kvscale;         /* n_attn * 2 * heads * ctx, one scale per row */
#else
    float *kv;              /* n_attn * 2 * heads * ctx * head_dim */
#endif
    uint32_t *kv_len;       /* n_attn entry counters */
    uint32_t ctx;
    uint32_t position;
} pb_model;

/* T64TIL04 exact-fit tail (header flag bit 5).  A 6-bit tensor whose column
 * count is not a multiple of 64 has a short last group; with this flag its
 * last-group records hold 24 byte planes (32 columns) + 16 B FP16 scales
 * (208 B) instead of the normal 48 planes + scales (400 B).  Every earlier
 * group keeps the 400-byte stride.  Compile-time opt-in: without
 * PEBBLE_EXACT_FIT the pack must not carry the flag. */
/* Header flag bit 6: the FP16 scales are not interleaved with the code
 * records.  Each record tensor carries a separate 16-B-per-record scale array
 * in pack order; the guest preloads those arrays into RDRAM once, so the
 * per-token PI stream carries code planes only.  Compile-time opt-in: the
 * build's record stride must match the pack (PEBBLE_SCALES_RESIDENT). */
#define PB_FLAG_EXACT_FIT 32u
#define PB_FLAG_SCALES_RESIDENT 64u
/* Header flag bit 7: T64TIL06 mixed 4/5-bit records.  Every code tensor
 * carries its own width in the table (4 or 5); the 4-bit records are 256 B
 * full and 128 B in the exact-fit tail, the 5-bit ones keep the TIL05
 * 320/192 B.  Compile-time opt-in: the RSP overlay selects its entry from
 * the width, so the build must match the pack. */
#define PB_FLAG_TIL06 128u
#ifndef PEBBLE_TIL06
#define PEBBLE_TIL06 0
#endif
#ifndef PEBBLE_SCALES_RESIDENT
#define PEBBLE_SCALES_RESIDENT 0
#endif
/* Five-bit T64TIL05 records (PEBBLE_W5): 40 byte planes per full record,
 * 24 per exact-fit tail; same container flags as TIL04. */
#ifndef PEBBLE_W5
#define PEBBLE_W5 0
#endif
#if PEBBLE_W5
#define PB_TIL05_REC 320u
#define PB_TIL05_CODE 320u
/* Record code bias: five-bit stores u = code + 16, six-bit code + 32. */
#define PB_REC_BIAS 16
/* Bits per code in a T64TIL04/T64TIL05 record. */
#define PB_REC_BITS 5u
#else
#define PB_REC_BIAS 32
#define PB_REC_BITS 6u
#endif
#if PEBBLE_SCALES_RESIDENT
#define PB_TIL04_TAIL_REC 192u   /* code-only short tail record */
#else
#define PB_TIL04_TAIL_REC 208u
#endif
#define PB_TIL04_TAIL_CODE 192u
#ifndef PEBBLE_EXACT_FIT
#define PEBBLE_EXACT_FIT 0
#endif

/* Code widths this build stages.  A T64TIL05 build stages five-bit records
 * only; a T64TIL06 build stages both widths, chosen per tensor from the pack
 * table. */
static inline bool pb_rec_width_ok(const pb_entry *e)
{
#if PEBBLE_TIL06
    return e->bits == 4u || e->bits == PB_REC_BITS;
#else
    return e->bits == PB_REC_BITS;
#endif
}

static inline bool pb_exact_tail_group(const pb_model *m, const pb_entry *e,
                                       uint32_t g)
{
#if PEBBLE_TIL06
    /* TIL06 packs store every group at the full record width; the last group
     * of a short tensor carries zero-code columns instead of a short tail. */
    (void)m; (void)e; (void)g;
    return false;
#elif PEBBLE_EXACT_FIT
    return (m->h.flags & PB_FLAG_EXACT_FIT) != 0u && e->kind == 0u &&
           pb_rec_width_ok(e) &&
           e->cols_padded > e->cols &&
           e->cols_padded % 64u == 0u &&
           g == e->cols_padded / 64u - 1u;
#else
    (void)m; (void)e; (void)g;
    return false;
#endif
}

uint32_t pb_conv_dim(const pb_header *h);      /* d_inner + 2*d_state */
uint32_t pb_in_proj_rows(const pb_header *h);  /* 2*d_inner + 2*d_state + heads */
uint32_t pb_mamba_heads(const pb_header *h);   /* d_inner / mamba_headdim */
uint32_t pb_head_dim(const pb_header *h);      /* d_model / attn_heads */
bool pb_layer_is_attn(const pb_header *h, uint32_t layer);
uint32_t pb_pack_bytes(const pb_model *m);     /* payload bytes of the whole pack */

/* Allocate, validate and preload the resident small tensors. ctx 0 -> 128. */
bool pb_model_init(pb_model *m, void *io, pb_read_fn read, uint32_t ctx);
void pb_model_free(pb_model *m);

/* One decode step: embed `token`, run 8 blocks, fill m->w.logits. */
bool pb_step(pb_model *m, uint16_t token);

void pb_reset(pb_model *m);
uint16_t pb_argmax(const float *logits, uint32_t n);

/* Deterministic sampler (t64-lead 2026-12-01). Repetition penalty over a window
 * of recent tokens, then top-k, then temperature via an integer exp table, then
 * a xorshift32 draw. No libm: for identical logits the host and guest pick the
 * same token (IEEE single subtract/multiply/divide only; build the host with
 * -ffp-contract=off). temp_q8 == 0 or top_k <= 1 degrades to greedy over the
 * penalised logits. */
#define PB_SAMPLE_WINDOW 64
#define PB_SAMPLE_MAX_K 64
typedef struct {
    uint32_t rng;                 /* xorshift32 state, never 0 */
    uint16_t top_k;               /* 0/1 -> greedy */
    uint16_t temp_q8;             /* temperature * 256; 0 -> greedy */
    uint16_t rep_q8;              /* repetition penalty * 256; 256 -> off */
    uint16_t window;              /* recent tokens considered (<= PB_SAMPLE_WINDOW) */
    uint16_t n_recent, head;
    uint16_t recent[PB_SAMPLE_WINDOW];
} pb_sampler;

void pb_sampler_init(pb_sampler *s, uint32_t seed, uint16_t top_k,
                     uint16_t temp_q8, uint16_t rep_q8, uint16_t window);
void pb_sampler_clear(pb_sampler *s);              /* drop history, keep rng */
void pb_sampler_push(pb_sampler *s, uint16_t token);
/* Applies the penalty to `logits` in place, then picks the next token. */
uint16_t pb_sample(pb_sampler *s, float *logits, uint32_t n);

/* Decode one row of a quantized matrix into `out` (cols floats). */
bool pb_row_decode(pb_model *m, const pb_entry *e, uint32_t row, float *out);

#endif
