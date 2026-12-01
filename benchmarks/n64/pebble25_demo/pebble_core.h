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
    pb_workspace w;

    /* Resident (small) tensors, loaded once. Non-quantized data is 234 KB at 25M. */
    float *r_const;         /* arena for every F32 payload in the pack */
    uint32_t r_const_words;
    int32_t r_off[96];      /* r_const offset per tensor id, -1 when not resident */

    int32_t n_mamba, n_attn, heads;

    uint8_t *slab;          /* alias of w.slab, kept for call symmetry */
    uint64_t bytes_read;    /* quantized payload bytes streamed so far */

    float *conv_state;      /* n_mamba * conv_dim * d_conv */
    float *ssm_state;       /* n_mamba * heads * headdim * d_state */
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

/* Decode one row of a quantized matrix into `out` (cols floats). */
bool pb_row_decode(pb_model *m, const pb_entry *e, uint32_t row, float *out);

#endif
