/**
 * engram_reference.c - Standalone C Reference for Engram v2 (N64 R4300 / Host).
 */
#include "engram_reference.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Precomputed multipliers for seed=0:
 * Order 2 (heads 0..3): 2 token multipliers + 1 final mixer
 * Order 3 (heads 0..3): 3 token multipliers + 1 final mixer
 */
const uint32_t engram_multipliers_o2[4][3] = {
    { 0xF148CE9BU, 0x7CA7FD45U, 0xAFA582FBU },  /* Head 0 */
    { 0xEFE97E1BU, 0x0BFEC08DU, 0xB00B7A83U },  /* Head 1 */
    { 0x9A798529U, 0xC6661B15U, 0x3C312E63U },  /* Head 2 */
    { 0x5A4B125DU, 0x45AFAF27U, 0xF099C175U },  /* Head 3 */
};

const uint32_t engram_multipliers_o3[4][4] = {
    { 0x683CF3FBU, 0xD0340EF9U, 0xBF04DCD5U, 0x655D015BU },  /* Head 0 */
    { 0x43B2A959U, 0x256E625DU, 0x78FE66DFU, 0x85565663U },  /* Head 1 */
    { 0x49E081DBU, 0x2DD96C09U, 0xBFC36509U, 0x054B13F3U },  /* Head 2 */
    { 0xAAD065EDU, 0x0CE4FB15U, 0x450165F3U, 0x3B963767U },  /* Head 3 */
};

const uint32_t engram_table_rows[8] = {
    98317U, 98317U, 98317U, 98317U,
    163841U, 163841U, 163841U, 163841U
};

/* Endianness helpers */
static inline uint32_t engram_bswap32(uint32_t x) {
    return ((x << 24) & 0xFF000000U) |
           ((x <<  8) & 0x00FF0000U) |
           ((x >>  8) & 0x0000FF00U) |
           ((x >> 24) & 0x000000FFU);
}

static inline bool engram_is_little_endian(void) {
    const uint16_t one = 1;
    return *((const uint8_t *)&one) == 1;
}

static inline uint32_t engram_read_be32(const void *p) {
    uint32_t val;
    memcpy(&val, p, sizeof(val));
    return engram_is_little_endian() ? engram_bswap32(val) : val;
}

static inline float engram_read_befloat(const void *p) {
    uint32_t u = engram_read_be32(p);
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

/* --- Hash Functions --- */

uint64_t engram_splitmix64(uint64_t x) {
    x = (x + 0x9E3779B97F4A7C15ULL);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

void engram_compute_multipliers(int order, int head, uint32_t seed, uint32_t *out_mult) {
    uint64_t base = engram_splitmix64(((uint64_t)seed << 16) ^ ((uint64_t)order << 8) ^ (uint64_t)head);
    for (int i = 0; i <= order; i++) {
        base = engram_splitmix64(base + (uint64_t)i);
        out_mult[i] = ((uint32_t)base) | 1U;
    }
}

uint32_t engram_v2_hash_o2(int head, uint32_t t0, uint32_t t1, uint32_t num_rows) {
    const uint32_t *m = engram_multipliers_o2[head];
    uint32_t h = (t0 * m[0]) ^ (t1 * m[1]);
    h = h ^ (h >> 15);
    h = h * m[2];
    h = h ^ (h >> 13);
    return num_rows ? (h % num_rows) : h;
}

uint32_t engram_v2_hash_o3(int head, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t num_rows) {
    const uint32_t *m = engram_multipliers_o3[head];
    uint32_t h = (t0 * m[0]) ^ (t1 * m[1]) ^ (t2 * m[2]);
    h = h ^ (h >> 15);
    h = h * m[3];
    h = h ^ (h >> 13);
    return num_rows ? (h % num_rows) : h;
}

uint32_t engram_v2_hash(int n, int k, const uint32_t *tokens, uint32_t num_rows, uint32_t seed) {
    if (seed == 0) {
        if (n == 2 && k >= 0 && k < 4) {
            return engram_v2_hash_o2(k, tokens[0], tokens[1], num_rows);
        }
        if (n == 3 && k >= 0 && k < 4) {
            return engram_v2_hash_o3(k, tokens[0], tokens[1], tokens[2], num_rows);
        }
    }

    uint32_t mult[8];
    engram_compute_multipliers(n, k, seed, mult);
    uint32_t h = 0;
    for (int j = 0; j < n; j++) {
        h ^= (tokens[j] * mult[j]);
    }
    h = h ^ (h >> 15);
    h = h * mult[n];
    h = h ^ (h >> 13);
    return num_rows ? (h % num_rows) : h;
}

void engram_compute_all_indices(
    const uint32_t *tokens,
    int seq_len,
    int pos,
    uint32_t sentinel,
    uint32_t out_indices[T64_ENGRAM_TOTAL_TABLES]
) {
    /* For order 2 (bigram): tokens are [pos - 1, pos] */
    uint32_t o2_t0 = (pos >= 1) ? tokens[pos - 1] : sentinel;
    uint32_t o2_t1 = tokens[pos];

    /* For order 3 (trigram): tokens are [pos - 2, pos - 1, pos] */
    uint32_t o3_t0 = (pos >= 2) ? tokens[pos - 2] : sentinel;
    uint32_t o3_t1 = (pos >= 1) ? tokens[pos - 1] : sentinel;
    uint32_t o3_t2 = tokens[pos];

    (void)seq_len;

    /* Order 2, 4 heads */
    out_indices[0] = engram_v2_hash_o2(0, o2_t0, o2_t1, engram_table_rows[0]);
    out_indices[1] = engram_v2_hash_o2(1, o2_t0, o2_t1, engram_table_rows[1]);
    out_indices[2] = engram_v2_hash_o2(2, o2_t0, o2_t1, engram_table_rows[2]);
    out_indices[3] = engram_v2_hash_o2(3, o2_t0, o2_t1, engram_table_rows[3]);

    /* Order 3, 4 heads */
    out_indices[4] = engram_v2_hash_o3(0, o3_t0, o3_t1, o3_t2, engram_table_rows[4]);
    out_indices[5] = engram_v2_hash_o3(1, o3_t0, o3_t1, o3_t2, engram_table_rows[5]);
    out_indices[6] = engram_v2_hash_o3(2, o3_t0, o3_t1, o3_t2, engram_table_rows[6]);
    out_indices[7] = engram_v2_hash_o3(3, o3_t0, o3_t1, o3_t2, engram_table_rows[7]);
}

/* --- FP16 Dequantization --- */

float engram_fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000U) << 16;
    int32_t exp = (int32_t)((h >> 10) & 0x1FU);
    uint32_t mant = (uint32_t)(h & 0x03FFU);

    if (exp == 0) {
        /* Flush subnormals to zero on MIPS VR4300 to prevent FPU Unimplemented Op exceptions */
        return 0.0f;
    } else if (exp == 31) {
        /* Clamp Inf / NaN to maximum normal FP16 */
        return sign ? -65504.0f : 65504.0f;
    } else {
        exp = exp - 15 + 127;
    }

    union { uint32_t u; float f; } v;
    v.u = sign | ((uint32_t)exp << 23) | (mant << 13);
    return v.f;
}

void engram_dequantize_row(const uint8_t *raw_row, float *out_row, int d_head) {
    /* raw_row has d_head (64) INT8 values followed by 2 bytes big-endian FP16 */
    uint16_t scale_u16 = ((uint16_t)raw_row[d_head] << 8) | raw_row[d_head + 1];
    float scale = engram_fp16_to_fp32(scale_u16);
    if (scale <= 0.0f || scale > 100.0f) {
        scale = 0.015625f; /* Safe fallback (1/64) for uninitialized memory / test fixtures */
    }
    const int8_t *q = (const int8_t *)raw_row;

    for (int i = 0; i < d_head; i++) {
        out_row[i] = (float)q[i] * scale;
    }
}

void engram_dequantize_row_int4(const uint8_t *raw_row, float *out_row, int d_head) {
    /* v3 host reference format: 2 signed two's-complement nibbles per byte,
     * lower nibble first, then a big-endian FP16 scale. For d_head=64 this is
     * 32 packed bytes + 2 scale bytes. The T64ENG02 binary loader remains INT8. */
    const size_t packed_bytes = ((size_t)d_head + 1U) / 2U;
    uint16_t scale_u16 = ((uint16_t)raw_row[packed_bytes] << 8) | raw_row[packed_bytes + 1U];
    float scale = engram_fp16_to_fp32(scale_u16);
    if (scale <= 0.0f || scale > 100.0f) {
        scale = 0.015625f; /* Match the INT8 reference fallback. */
    }

    for (int i = 0; i < d_head; i++) {
        const uint8_t packed = raw_row[(size_t)i / 2U];
        int q = (i & 1) ? (int)(packed >> 4) : (int)(packed & 0x0FU);
        if (q & 0x08) q -= 16;
        out_row[i] = (float)q * scale;
    }
}

void engram_fetch_and_dequantize_all(
    const engram_model_t *model,
    const uint32_t indices[T64_ENGRAM_TOTAL_TABLES],
    float out_mem[T64_ENGRAM_D_MEM]
) {
    for (int t = 0; t < T64_ENGRAM_TOTAL_TABLES; t++) {
        uint32_t row_idx = indices[t];
        const uint8_t *row_ptr = model->table_ptrs[t] + (size_t)row_idx * T64_ENGRAM_ROW_BYTES;
        engram_dequantize_row(row_ptr, &out_mem[t * T64_ENGRAM_D_HEAD], T64_ENGRAM_D_HEAD);
    }
}

/* --- CPU Math: Projections, RMSNorm & Sigmoid Gate --- */

void engram_rmsnorm(const float *x, const float *weight, int d, float eps, float *out) {
    float sum_sq = 0.0f;
    for (int i = 0; i < d; i++) {
        sum_sq += x[i] * x[i];
    }
    float rms = sqrtf((sum_sq / (float)d) + eps);
    float inv_rms = 1.0f / rms;
    for (int i = 0; i < d; i++) {
        out[i] = (x[i] * inv_rms) * weight[i];
    }
}

float engram_dot_product(const float *a, const float *b, int d) {
    float sum = 0.0f;
    for (int i = 0; i < d; i++) {
        sum += a[i] * b[i];
    }
    return sum;
}

float engram_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

void engram_matvec_mul(const float *mat, const float *vec, int rows, int cols, float *out) {
    for (int r = 0; r < rows; r++) {
        float sum = 0.0f;
        const float *row = &mat[r * cols];
        for (int c = 0; c < cols; c++) {
            sum += row[c] * vec[c];
        }
        out[r] = sum;
    }
}

float engram_compute_gate(
    const engram_model_t *model,
    const float *x,
    const float *k_vec
) {
    float h_normed[T64_ENGRAM_D_MODEL];
    float k_normed[T64_ENGRAM_D_MODEL];

    engram_rmsnorm(x, model->h_norm_weight, T64_ENGRAM_D_MODEL, model->rms_eps, h_normed);
    engram_rmsnorm(k_vec, model->k_norm_weight, T64_ENGRAM_D_MODEL, model->rms_eps, k_normed);

    float dot = engram_dot_product(h_normed, k_normed, T64_ENGRAM_D_MODEL);
    return engram_sigmoid(dot * model->scale);
}

void engram_forward_step(
    const engram_model_t *model,
    const float *x,
    const uint32_t *tokens,
    int seq_len,
    int pos,
    float *out_x,
    float *out_gate,
    uint32_t *out_indices
) {
    uint32_t indices[T64_ENGRAM_TOTAL_TABLES];
    engram_compute_all_indices(tokens, seq_len, pos, T64_ENGRAM_SENTINEL, indices);
    if (out_indices) {
        memcpy(out_indices, indices, sizeof(indices));
    }

    /* Lookup and FP16 dequantize all 8 tables -> mem (512 floats) */
    float mem[T64_ENGRAM_D_MEM];
    engram_fetch_and_dequantize_all(model, indices, mem);

    /* Linear projections */
    float k[T64_ENGRAM_D_MODEL];
    float v[T64_ENGRAM_D_MODEL];
    engram_matvec_mul(model->k_proj, mem, T64_ENGRAM_D_MODEL, T64_ENGRAM_D_MEM, k);
    engram_matvec_mul(model->v_proj, mem, T64_ENGRAM_D_MODEL, T64_ENGRAM_D_MEM, v);

    /* Gate */
    float gate = engram_compute_gate(model, x, k);
    if (out_gate) {
        *out_gate = gate;
    }

    /* Output: x + gate * v */
    for (int i = 0; i < T64_ENGRAM_D_MODEL; i++) {
        out_x[i] = x[i] + gate * v[i];
    }
}

/* --- Model Management --- */

int engram_model_init(engram_model_t *model, const void *bin_data, size_t bin_len) {
    if (!model || !bin_data || bin_len < T64_ENGRAM_HEADER_BYTES) {
        return -1;
    }

    memset(model, 0, sizeof(*model));
    const uint8_t *raw = (const uint8_t *)bin_data;
    model->raw_file_base = raw;

    /* Parse header */
    memcpy(model->header.magic, raw, 8);
    if (memcmp(model->header.magic, T64_ENGRAM_MAGIC, 8) != 0) {
        return -2;
    }

    model->header.version = engram_read_be32(raw + 8);
    model->header.orders_count = engram_read_be32(raw + 12);
    model->header.heads = engram_read_be32(raw + 16);
    model->header.d_head = engram_read_be32(raw + 20);
    model->header.table_bits = engram_read_be32(raw + 24);
    model->header.row_bytes = engram_read_be32(raw + 28);
    model->header.total_tables = engram_read_be32(raw + 32);
    model->header.d_model = engram_read_be32(raw + 36);
    model->header.d_mem = engram_read_be32(raw + 40);
    model->header.scale = engram_read_befloat(raw + 44);
    model->header.k_proj_offset = engram_read_be32(raw + 48);
    model->header.v_proj_offset = engram_read_be32(raw + 52);
    model->header.h_norm_offset = engram_read_be32(raw + 56);
    model->header.k_norm_offset = engram_read_be32(raw + 60);

    for (int i = 0; i < T64_ENGRAM_TOTAL_TABLES; i++) {
        model->header.tables[i].num_rows = engram_read_be32(raw + 64 + i * 8);
        model->header.tables[i].offset = engram_read_be32(raw + 64 + i * 8 + 4);
    }
    model->header.header_bytes = engram_read_be32(raw + 128);
    model->header.total_file_bytes = engram_read_be32(raw + 132);

    if (bin_len < model->header.total_file_bytes) {
        return -3;
    }

    model->scale = model->header.scale;
    model->rms_eps = T64_ENGRAM_RMS_EPS;

    /* Set table pointers */
    for (int i = 0; i < T64_ENGRAM_TOTAL_TABLES; i++) {
        model->table_ptrs[i] = raw + model->header.tables[i].offset;
    }

    /* Convert big-endian weights on little-endian platforms if needed */
    if (engram_is_little_endian()) {
        size_t mat_size = T64_ENGRAM_D_MODEL * T64_ENGRAM_D_MEM;
        size_t vec_size = T64_ENGRAM_D_MODEL;

        float *k_p = (float *)malloc(mat_size * sizeof(float));
        float *v_p = (float *)malloc(mat_size * sizeof(float));
        float *h_n = (float *)malloc(vec_size * sizeof(float));
        float *k_n = (float *)malloc(vec_size * sizeof(float));

        if (!k_p || !v_p || !h_n || !k_n) {
            free(k_p); free(v_p); free(h_n); free(k_n);
            return -4;
        }

        const uint8_t *k_raw = raw + model->header.k_proj_offset;
        const uint8_t *v_raw = raw + model->header.v_proj_offset;
        const uint8_t *h_raw = raw + model->header.h_norm_offset;
        const uint8_t *k_n_raw = raw + model->header.k_norm_offset;

        for (size_t i = 0; i < mat_size; i++) {
            k_p[i] = engram_read_befloat(k_raw + i * 4);
            v_p[i] = engram_read_befloat(v_raw + i * 4);
        }
        for (size_t i = 0; i < vec_size; i++) {
            h_n[i] = engram_read_befloat(h_raw + i * 4);
            k_n[i] = engram_read_befloat(k_n_raw + i * 4);
        }

        model->k_proj = k_p;
        model->v_proj = v_p;
        model->h_norm_weight = h_n;
        model->k_norm_weight = k_n;
        model->weights_allocated = true;
    } else {
        /* Big-endian: direct zero-copy cast */
        model->k_proj = (const float *)(raw + model->header.k_proj_offset);
        model->v_proj = (const float *)(raw + model->header.v_proj_offset);
        model->h_norm_weight = (const float *)(raw + model->header.h_norm_offset);
        model->k_norm_weight = (const float *)(raw + model->header.k_norm_offset);
        model->weights_allocated = false;
    }

    return 0;
}

void engram_model_free(engram_model_t *model) {
    if (model && model->weights_allocated) {
        free((void *)model->k_proj);
        free((void *)model->v_proj);
        free((void *)model->h_norm_weight);
        free((void *)model->k_norm_weight);
        model->k_proj = NULL;
        model->v_proj = NULL;
        model->h_norm_weight = NULL;
        model->k_norm_weight = NULL;
        model->weights_allocated = false;
    }
}
