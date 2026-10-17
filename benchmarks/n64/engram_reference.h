#ifndef TENSOR64_ENGRAM_REFERENCE_H
#define TENSOR64_ENGRAM_REFERENCE_H

/**
 * engram_reference.h - Standalone C Reference for Engram v2 (N64 R4300 / Host).
 *
 * Spec:
 *   - orders: (2, 3), heads: 4, d_head: 64, d_mem: 512, d_model: 512
 *   - rows: [98317, 163841] (8 tables total: 4 for order 2, 4 for order 3)
 *   - INT8 per-row quantization with FP16 per-row scale:
 *       qmax = 127.0
 *       scale = absmax / 127.0 (clamped min 1e-8)
 *       q_int8 = round(w / scale).clamp(-128, 127).to(int8)
 *       scale stored as 2-byte IEEE-754 half float (big-endian)
 *       row format: 64 bytes INT8 followed by 2 bytes FP16 scale = 66 bytes/row.
 *   - Deterministic 256-byte header with magic "T64ENG02".
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define T64_ENGRAM_MAGIC "T64ENG02"
#define T64_ENGRAM_VERSION 2
#define T64_ENGRAM_ORDERS_COUNT 2
#define T64_ENGRAM_HEADS 4
#define T64_ENGRAM_D_HEAD 64
#define T64_ENGRAM_TABLE_BITS 8
#define T64_ENGRAM_ROW_BYTES 66
#define T64_ENGRAM_INT4_ROW_BYTES 34
#define T64_ENGRAM_TOTAL_TABLES 8
#define T64_ENGRAM_D_MODEL 512
#define T64_ENGRAM_D_MEM 512
#define T64_ENGRAM_HEADER_BYTES 256
#define T64_ENGRAM_SENTINEL 8192
#define T64_ENGRAM_RMS_EPS 1e-6f

#ifdef __cplusplus
extern "C" {
#endif

/* Binary table info descriptor (8 bytes) */
typedef struct {
    uint32_t num_rows;
    uint32_t offset;
} engram_table_entry_t;

/* Exact 256-byte binary header */
#pragma pack(push, 1)
typedef struct {
    char magic[8];                         /* 0..7: "T64ENG02" */
    uint32_t version;                      /* 8..11: 2 */
    uint32_t orders_count;                 /* 12..15: 2 */
    uint32_t heads;                        /* 16..19: 4 */
    uint32_t d_head;                       /* 20..23: 64 */
    uint32_t table_bits;                   /* 24..27: 8 */
    uint32_t row_bytes;                    /* 28..31: 66 */
    uint32_t total_tables;                 /* 32..35: 8 */
    uint32_t d_model;                      /* 36..39: 512 */
    uint32_t d_mem;                        /* 40..43: 512 */
    float scale;                           /* 44..47: 1.0f / sqrt(512) */
    uint32_t k_proj_offset;                /* 48..51 */
    uint32_t v_proj_offset;                /* 52..55 */
    uint32_t h_norm_offset;                /* 56..59 */
    uint32_t k_norm_offset;                /* 60..63 */
    engram_table_entry_t tables[8];        /* 64..127: 8 tables x 8 bytes */
    uint32_t header_bytes;                 /* 128..131: 256 */
    uint32_t total_file_bytes;             /* 132..135 */
    uint8_t payload_sha256[32];            /* 136..167 */
    uint8_t reserved[88];                  /* 168..255 */
} engram_header_t;
#pragma pack(pop)

/* In-memory parsed model state for CPU inference */
typedef struct {
    engram_header_t header;
    const uint8_t *raw_file_base;
    const uint8_t *table_ptrs[T64_ENGRAM_TOTAL_TABLES];
    const float *k_proj;        /* shape: [d_model, d_mem] = 512 x 512 */
    const float *v_proj;        /* shape: [d_model, d_mem] = 512 x 512 */
    const float *h_norm_weight; /* shape: [d_model] = 512 */
    const float *k_norm_weight; /* shape: [d_model] = 512 */
    float scale;
    float rms_eps;
    bool weights_allocated;     /* true if host converted big-endian floats */
} engram_model_t;

/* Multipliers precomputed for seed=0 on R4300 MIPS */
extern const uint32_t engram_multipliers_o2[4][3];
extern const uint32_t engram_multipliers_o3[4][4];
extern const uint32_t engram_table_rows[8];

/* --- Hash Functions --- */
uint64_t engram_splitmix64(uint64_t x);
void engram_compute_multipliers(int order, int head, uint32_t seed, uint32_t *out_mult);
uint32_t engram_v2_hash_o2(int head, uint32_t t0, uint32_t t1, uint32_t num_rows);
uint32_t engram_v2_hash_o3(int head, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t num_rows);
uint32_t engram_v2_hash(int n, int k, const uint32_t *tokens, uint32_t num_rows, uint32_t seed);
void engram_compute_all_indices(
    const uint32_t *tokens,
    int seq_len,
    int pos,
    uint32_t sentinel,
    uint32_t out_indices[T64_ENGRAM_TOTAL_TABLES]
);

/* --- Lookup & FP16 Dequantization --- */
float engram_fp16_to_fp32(uint16_t h);
void engram_dequantize_row(const uint8_t *raw_row, float *out_row, int d_head);
/* Host/reference v3 row format: low nibble is even dim, high nibble odd dim,
 * signed two's-complement codes, followed by a big-endian FP16 scale. */
void engram_dequantize_row_int4(const uint8_t *raw_row, float *out_row, int d_head);
void engram_fetch_and_dequantize_all(
    const engram_model_t *model,
    const uint32_t indices[T64_ENGRAM_TOTAL_TABLES],
    float out_mem[T64_ENGRAM_D_MEM]
);

/* --- CPU Math: Projections, RMSNorm & Sigmoid Gate --- */
void engram_rmsnorm(const float *x, const float *weight, int d, float eps, float *out);
float engram_dot_product(const float *a, const float *b, int d);
float engram_sigmoid(float x);
void engram_matvec_mul(const float *mat, const float *vec, int rows, int cols, float *out);
float engram_compute_gate(
    const engram_model_t *model,
    const float *x,
    const float *k_vec
);
void engram_forward_step(
    const engram_model_t *model,
    const float *x,
    const uint32_t *tokens,
    int seq_len,
    int pos,
    float *out_x,
    float *out_gate,
    uint32_t *out_indices
);

/* --- Model Management --- */
int engram_model_init(engram_model_t *model, const void *bin_data, size_t bin_len);
void engram_model_free(engram_model_t *model);

#ifdef __cplusplus
}
#endif

#endif /* TENSOR64_ENGRAM_REFERENCE_H */
