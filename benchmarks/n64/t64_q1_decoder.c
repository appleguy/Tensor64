#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <libdragon.h>
#include <malloc.h>

#include "hardware_telemetry.h"
#include "model_trace.h"
#include "rsp/gemv_i4.h"
#include "t64_q1_decoder.h"

#define Q1_MAGIC "T64Q1PAK"
#define Q1_FILE "model_weights.bin"
#define Q1_SLAB_BYTES (64u * 1024u)

#define Q1_VOCAB 8192u
#define Q1_D_MODEL 512u
#define Q1_LAYERS 10u
#define Q1_HEADS 8u
#define Q1_KV_HEADS 2u
#define Q1_HEAD_DIM 64u
#define Q1_FFN_HIDDEN 1408u
#define Q1_MAX_CTX 512u
#define Q1_RESIDENT_LAYERS 2u
#define Q1_STREAMED_LAYERS (Q1_LAYERS - Q1_RESIDENT_LAYERS)

#define Q1_TICKS_PER_SEC 46875000.0

#define Q1_LOGF(fmt, ...) do { \
    t64_hwtelemetry_logf(fmt, ##__VA_ARGS__); \
    debugf(fmt, ##__VA_ARGS__); \
} while (0)

/* Fixed 13 prompt tokens: "Once upon a time, there was a little girl named Lily." */
static const uint32_t Q1_DEFAULT_PROMPT[] = {
    980, 922, 259, 556, 13, 564, 347, 259, 769, 1016, 1168, 745, 15
};
#define Q1_DEFAULT_PROMPT_LEN (sizeof(Q1_DEFAULT_PROMPT) / sizeof(Q1_DEFAULT_PROMPT[0]))

#define Q1_MAX_GEN_TOKENS 64u

typedef struct {
    uint32_t rows;
    uint32_t cols;
    uint32_t code_bytes;
    uint32_t meta_bytes;
    uint32_t total_bytes;
} q1_mat_meta_t;

static const q1_mat_meta_t Q1_LAYER_MATS[] = {
    {512u, 512u, 131072u, 2048u, 133120u},   /* 0: q_proj */
    {128u, 512u, 32768u, 512u, 33280u},      /* 1: k_proj */
    {128u, 512u, 32768u, 512u, 33280u},      /* 2: v_proj */
    {512u, 512u, 131072u, 2048u, 133120u},   /* 3: o_proj */
    {1408u, 512u, 360448u, 5632u, 366080u},  /* 4: gate_proj */
    {1408u, 512u, 360448u, 5632u, 366080u},  /* 5: up_proj */
    {512u, 1408u, 360448u, 5632u, 366080u},  /* 6: down_proj */
};
#define Q1_NUM_LAYER_MATS (sizeof(Q1_LAYER_MATS) / sizeof(Q1_LAYER_MATS[0]))
#define Q1_LAYER_PACKED_BYTES 1431040u
#define Q1_MAX_MAT_BYTES 366080u

static const uint32_t Q1_MAT_OFFSETS[Q1_NUM_LAYER_MATS] = {
    0u,                                  /* q_proj */
    133120u,                             /* k_proj */
    133120u + 33280u,                    /* v_proj: 166400 */
    133120u + 33280u + 33280u,           /* o_proj: 199680 */
    133120u + 33280u + 33280u + 133120u, /* gate_proj: 332800 */
    332800u + 366080u,                   /* up_proj: 698880 */
    332800u + 366080u + 366080u,         /* down_proj: 1064960 */
};

/* Chunked DMA helper that feeds watchdog and guarantees cache safety */
static void q1_dma_read(void *dst, uint32_t cart_addr, uint32_t len)
{
    uint8_t *p = (uint8_t *)dst;
    uint32_t remaining = len;
    uint32_t offset = 0;
    while (remaining > 0) {
        uint32_t chunk = remaining < (64u * 1024u) ? remaining : (64u * 1024u);
        dma_read_async(p + offset, cart_addr + offset, chunk);
        dma_wait();
        offset += chunk;
        remaining -= chunk;
        t64_hwtelemetry_heartbeat();
    }
}

/* Tokenizer in-memory representation */
typedef struct {
    uint32_t vocab_size;
    uint32_t *offsets;
    uint16_t *lengths;
    char *pool;
} q1_tokenizer_t;

/* Decoder engine state */
typedef struct {
    uint32_t cart_base;
    uint32_t res_offset;
    uint32_t res_len;
    uint32_t stream_offset;
    uint32_t stream_len;
    uint32_t stream_slabs;

    /* Norms: 21 * 512 float32s in uncached RDRAM */
    float *norms;

    /* Resident weights in uncached RDRAM */
    uint8_t *resident_buf;
    uint8_t *emb_codes;
    int16_t *emb_meta;
    uint8_t *layer_res_codes[Q1_RESIDENT_LAYERS][Q1_NUM_LAYER_MATS];
    int16_t *layer_res_meta[Q1_RESIDENT_LAYERS][Q1_NUM_LAYER_MATS];

    /* Buffer for streaming non-resident matrices from Cartridge ROM */
    uint8_t *stream_mat_buf;

    /* INT8 KV cache */
    int8_t *kv_k;
    int8_t *kv_v;
    float *k_scales;
    float *v_scales;

    /* Working activation buffers */
    float *x;
    float *normed;
    float *attn_q;
    float *attn_ctx;
    float *hidden;
    int16_t *act_i16;
    int32_t *gsum;
    uint16_t *dots_buf;

    q1_tokenizer_t tok;
} q1_engine_t;

static q1_engine_t g_engine;

static uint32_t read_be32(const uint8_t *p)
{
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8)  | (uint32_t)p[3];
}

static inline float decode_scale_q14(int16_t q_sc, int16_t exp)
{
    return (float)q_sc * ldexpf(1.0f, (int)exp - 14);
}

/* Fast RMSNorm */
static void q1_rmsnorm(const float * restrict in, float * restrict out,
                       const float * restrict weight, uint32_t dim, float eps)
{
    double sum = 0.0;
    for (uint32_t i = 0; i < dim; ++i) {
        sum += (double)in[i] * in[i];
    }
    float inv_rms = 1.0f / sqrtf((float)(sum / (double)dim) + eps);
    for (uint32_t i = 0; i < dim; ++i) {
        out[i] = (in[i] * inv_rms) * weight[i];
    }
}

/* Quantize activation vector to INT16 dynamic range for RSP GEMV */
static float q1_quantize_act(const float * restrict x, int16_t * restrict a_i16,
                            int32_t * restrict gsum, uint32_t cols)
{
    float max_val = 1e-8f;
    for (uint32_t c = 0; c < cols; ++c) {
        float v = fabsf(x[c]);
        if (v > max_val) max_val = v;
    }
    float act_scale = max_val / 8191.0f;
    float inv_scale = 1.0f / act_scale;

    uint32_t groups = cols / 64u;
    for (uint32_t g = 0; g < groups; ++g) {
        int32_t sum = 0;
        for (uint32_t c = 0; c < 64u; ++c) {
            long r = lrintf(x[g * 64u + c] * inv_scale);
            if (r > 8191) r = 8191;
            if (r < -8191) r = -8191;
            a_i16[g * 64u + c] = (int16_t)r;
            sum += (int32_t)r;
        }
        gsum[g] = sum;
    }
    return act_scale;
}

/* Simulate int16 activation dynamic range clamping */
static void q1_simulate_int16_act(float *x, uint32_t cols)
{
    float max_val = 1e-8f;
    for (uint32_t c = 0; c < cols; ++c) {
        float v = fabsf(x[c]);
        if (v > max_val) max_val = v;
    }
    float scale = max_val / 8191.0f;
    float inv_scale = 1.0f / scale;
    for (uint32_t c = 0; c < cols; ++c) {
        long r = lrintf(x[c] * inv_scale);
        if (r > 8191) r = 8191;
        if (r < -8191) r = -8191;
        x[c] = (float)r * scale;
    }
}

/* RSP INT4 GEMV execution with b1_q14 tiles and tile scaling */
static void q1_gemv(q1_engine_t *e, const uint8_t *codes, const int16_t *meta,
                    const float *x_in, float *y_out, uint32_t rows, uint32_t cols)
{
    uint32_t groups = cols / 64u;
    uint32_t row_tiles = rows / 8u;

    float act_scale = q1_quantize_act(x_in, e->act_i16, e->gsum, cols);

    /* Enqueue RSP GEMV commands across 64-col groups */
    for (uint32_t g = 0; g < groups; ++g) {
        const uint8_t *w_group = codes + g * (rows * 32u);
        const int16_t *a_group = e->act_i16 + g * 64u;
        gemv_i4v_submit(w_group, a_group, e->dots_buf + g * (rows * 2u), rows);
    }
    rspq_wait();

    /* Epilogue: y[r] = act_scale * sum_g (scale_tile * (dot_u - 8 * gsum)) */
    for (uint32_t r = 0; r < rows; ++r) {
        uint32_t b = r / 8u;
        uint32_t lane = r % 8u;
        double acc = 0.0;

        for (uint32_t g = 0; g < groups; ++g) {
            uint32_t dot_idx = g * (rows * 2u) + b * 16u + lane;
            uint16_t lo = e->dots_buf[dot_idx];
            int16_t hi = (int16_t)e->dots_buf[dot_idx + 8u];
            int32_t dot_u = ((int32_t)hi << 16) | (int32_t)lo;
            int32_t dot_signed = dot_u - 8 * e->gsum[g];

            uint32_t meta_idx = (g * row_tiles + b) * 2u;
            int16_t q_sc = meta[meta_idx];
            int16_t exp = meta[meta_idx + 1];
            float tile_sc = decode_scale_q14(q_sc, exp);

            acc += (double)dot_signed * (double)tile_sc;
        }
        y_out[r] = (float)(acc * (double)act_scale);
    }
}

/* RoPE application for single token position */
static void q1_apply_rope(float *q, float *k, uint32_t pos)
{
    for (uint32_t i = 0; i < Q1_HEAD_DIM / 2u; ++i) {
        float theta = (float)pos / powf(10000.0f, (float)(2u * i) / (float)Q1_HEAD_DIM);
        float cos_th = cosf(theta);
        float sin_th = sinf(theta);

        for (uint32_t h = 0; h < Q1_HEADS; ++h) {
            float *qh = q + h * Q1_HEAD_DIM;
            float q0 = qh[i];
            float q1 = qh[i + Q1_HEAD_DIM / 2u];
            qh[i] = q0 * cos_th - q1 * sin_th;
            qh[i + Q1_HEAD_DIM / 2u] = q1 * cos_th + q0 * sin_th;
        }

        for (uint32_t kh_idx = 0; kh_idx < Q1_KV_HEADS; ++kh_idx) {
            float *kh = k + kh_idx * Q1_HEAD_DIM;
            float k0 = kh[i];
            float k1 = kh[i + Q1_HEAD_DIM / 2u];
            kh[i] = k0 * cos_th - k1 * sin_th;
            kh[i + Q1_HEAD_DIM / 2u] = k1 * cos_th + k0 * sin_th;
        }
    }
}

/* INT8 KV cache store */
static void q1_kv_store(q1_engine_t *e, uint32_t layer, uint32_t pos,
                        const float *k, const float *v)
{
    for (uint32_t kh = 0; kh < Q1_KV_HEADS; ++kh) {
        uint32_t base_idx = ((layer * Q1_MAX_CTX + pos) * Q1_KV_HEADS + kh) * Q1_HEAD_DIM;
        uint32_t scale_idx = (layer * Q1_MAX_CTX + pos) * Q1_KV_HEADS + kh;

        float max_k = 1e-8f, max_v = 1e-8f;
        for (uint32_t d = 0; d < Q1_HEAD_DIM; ++d) {
            float ak = fabsf(k[kh * Q1_HEAD_DIM + d]);
            float av = fabsf(v[kh * Q1_HEAD_DIM + d]);
            if (ak > max_k) max_k = ak;
            if (av > max_v) max_v = av;
        }
        float sc_k = max_k / 127.0f;
        float sc_v = max_v / 127.0f;
        e->k_scales[scale_idx] = sc_k;
        e->v_scales[scale_idx] = sc_v;

        float inv_k = 1.0f / sc_k;
        float inv_v = 1.0f / sc_v;
        for (uint32_t d = 0; d < Q1_HEAD_DIM; ++d) {
            long rk = lrintf(k[kh * Q1_HEAD_DIM + d] * inv_k);
            long rv = lrintf(v[kh * Q1_HEAD_DIM + d] * inv_v);
            if (rk > 127) { rk = 127; }
            if (rk < -128) { rk = -128; }
            if (rv > 127) { rv = 127; }
            if (rv < -128) { rv = -128; }
            e->kv_k[base_idx + d] = (int8_t)rk;
            e->kv_v[base_idx + d] = (int8_t)rv;
        }
    }
}

/* Multi-head GQA Attention */
static void q1_attention(q1_engine_t *e, uint32_t layer, uint32_t pos)
{
    uint32_t seq_len = pos + 1;
    float scale = 1.0f / sqrtf((float)Q1_HEAD_DIM);
    float scores[Q1_MAX_CTX];

    for (uint32_t h = 0; h < Q1_HEADS; ++h) {
        uint32_t kv_h = h / (Q1_HEADS / Q1_KV_HEADS);
        const float *q_vec = e->attn_q + h * Q1_HEAD_DIM;
        float max_score = -INFINITY;

        for (uint32_t p = 0; p < seq_len; ++p) {
            uint32_t base_idx = ((layer * Q1_MAX_CTX + p) * Q1_KV_HEADS + kv_h) * Q1_HEAD_DIM;
            uint32_t scale_idx = (layer * Q1_MAX_CTX + p) * Q1_KV_HEADS + kv_h;
            float k_sc = e->k_scales[scale_idx];

            float dot = 0.0f;
            for (uint32_t d = 0; d < Q1_HEAD_DIM; ++d) {
                dot += q_vec[d] * ((float)e->kv_k[base_idx + d] * k_sc);
            }
            float sc = dot * scale;
            scores[p] = sc;
            if (sc > max_score) max_score = sc;
        }

        float denom = 0.0f;
        for (uint32_t p = 0; p < seq_len; ++p) {
            scores[p] = expf(scores[p] - max_score);
            denom += scores[p];
        }
        float inv_denom = 1.0f / denom;

        float *ctx_h = e->attn_ctx + h * Q1_HEAD_DIM;
        memset(ctx_h, 0, Q1_HEAD_DIM * sizeof(float));

        for (uint32_t p = 0; p < seq_len; ++p) {
            uint32_t base_idx = ((layer * Q1_MAX_CTX + p) * Q1_KV_HEADS + kv_h) * Q1_HEAD_DIM;
            uint32_t scale_idx = (layer * Q1_MAX_CTX + p) * Q1_KV_HEADS + kv_h;
            float v_sc = e->v_scales[scale_idx];
            float w = scores[p] * inv_denom;

            for (uint32_t d = 0; d < Q1_HEAD_DIM; ++d) {
                ctx_h[d] += w * ((float)e->kv_v[base_idx + d] * v_sc);
            }
        }
    }
}

/* Execute one transformer layer */
static void q1_forward_layer(q1_engine_t *e, uint32_t layer, uint32_t pos)
{
    bool is_resident = (layer < Q1_RESIDENT_LAYERS);
    uint32_t streamed_idx = is_resident ? 0 : (layer - Q1_RESIDENT_LAYERS);
    uint32_t layer_rom_offset = e->stream_offset + streamed_idx * Q1_LAYER_PACKED_BYTES;

    /* 1. Input RMSNorm */
    const float *w_in = e->norms + (layer * 2u) * Q1_D_MODEL;
    q1_rmsnorm(e->x, e->normed, w_in, Q1_D_MODEL, 1e-6f);

    /* 2. Attention Q, K, V projections */
    float k_proj[Q1_KV_HEADS * Q1_HEAD_DIM];
    float v_proj[Q1_KV_HEADS * Q1_HEAD_DIM];

    #define GET_MAT(m, out_codes, out_meta) do { \
        if (is_resident) { \
            out_codes = e->layer_res_codes[layer][m]; \
            out_meta = e->layer_res_meta[layer][m]; \
        } else { \
            uint32_t mat_offset = Q1_MAT_OFFSETS[m]; \
            uint32_t target_rom = layer_rom_offset + mat_offset; \
            uint32_t dma_bytes = (Q1_LAYER_MATS[m].total_bytes + 15u) & ~15u; \
            q1_dma_read(e->stream_mat_buf, e->cart_base + target_rom, dma_bytes); \
            out_codes = e->stream_mat_buf; \
            out_meta = (const int16_t *)(e->stream_mat_buf + Q1_LAYER_MATS[m].code_bytes); \
        } \
    } while (0)

    const uint8_t *c_mat;
    const int16_t *m_mat;

    /* Q proj */
    GET_MAT(0, c_mat, m_mat);
    q1_gemv(e, c_mat, m_mat, e->normed, e->attn_q, 512, 512);

    /* K proj */
    GET_MAT(1, c_mat, m_mat);
    q1_gemv(e, c_mat, m_mat, e->normed, k_proj, 128, 512);

    /* V proj */
    GET_MAT(2, c_mat, m_mat);
    q1_gemv(e, c_mat, m_mat, e->normed, v_proj, 128, 512);

    /* 3. RoPE + KV Cache store */
    q1_apply_rope(e->attn_q, k_proj, pos);
    q1_kv_store(e, layer, pos, k_proj, v_proj);

    /* 4. Attention context */
    q1_attention(e, layer, pos);

    /* 5. Output projection + Residual 1 */
    float o_out[Q1_D_MODEL];
    GET_MAT(3, c_mat, m_mat);
    q1_gemv(e, c_mat, m_mat, e->attn_ctx, o_out, 512, 512);
    q1_simulate_int16_act(o_out, Q1_D_MODEL);
    for (uint32_t i = 0; i < Q1_D_MODEL; ++i) e->x[i] += o_out[i];

    /* 6. Post-attention RMSNorm */
    const float *w_post = e->norms + (layer * 2u + 1u) * Q1_D_MODEL;
    q1_rmsnorm(e->x, e->normed, w_post, Q1_D_MODEL, 1e-6f);

    /* 7. SwiGLU FFN: Gate + Up */
    float gate[Q1_FFN_HIDDEN];
    float up[Q1_FFN_HIDDEN];
    GET_MAT(4, c_mat, m_mat);
    q1_gemv(e, c_mat, m_mat, e->normed, gate, 1408, 512);

    GET_MAT(5, c_mat, m_mat);
    q1_gemv(e, c_mat, m_mat, e->normed, up, 1408, 512);

    /* SiLU(gate) * up */
    for (uint32_t i = 0; i < Q1_FFN_HIDDEN; ++i) {
        float g = gate[i];
        float silu = g * (1.0f / (1.0f + expf(-g)));
        e->hidden[i] = silu * up[i];
    }
    q1_simulate_int16_act(e->hidden, Q1_FFN_HIDDEN);

    /* 8. Down projection + Residual 2 */
    float mlp_out[Q1_D_MODEL];
    GET_MAT(6, c_mat, m_mat);
    q1_gemv(e, c_mat, m_mat, e->hidden, mlp_out, 512, 1408);
    q1_simulate_int16_act(mlp_out, Q1_D_MODEL);
    for (uint32_t i = 0; i < Q1_D_MODEL; ++i) e->x[i] += mlp_out[i];

    #undef GET_MAT
}

/* Embedding lookup: dequantize row token_id into e->x */
static void q1_lookup_embedding(q1_engine_t *e, uint32_t token_id)
{
    uint32_t b = token_id / 8u;
    uint32_t lane = token_id % 8u;

    for (uint32_t g = 0; g < 8u; ++g) {
        /* Vector j (0..15), lane r (0..7) */
        uint32_t block_base = (g * 1024u + b) * 128u;
        const uint16_t *blk_u16 = (const uint16_t *)e->emb_codes + block_base;

        uint32_t meta_idx = (g * 1024u + b) * 2u;
        int16_t q_sc = e->emb_meta[meta_idx];
        int16_t exp = e->emb_meta[meta_idx + 1];
        float tile_sc = decode_scale_q14(q_sc, exp);

        for (uint32_t j = 0; j < 16u; ++j) {
            uint16_t word = blk_u16[j * 8u + lane];
            for (uint32_t k = 0; k < 4u; ++k) {
                uint8_t nib = (word >> (k * 4u)) & 0x0Fu;
                int8_t code = (int8_t)nib - 8;
                e->x[g * 64u + j * 4u + k] = (float)code * tile_sc;
            }
        }
    }
}

/* LM Head: dot product of final normed vector against embedding rows -> argmax */
static uint32_t q1_lm_head_argmax(q1_engine_t *e)
{
    float best_val = -INFINITY;
    uint32_t best_tok = 0;

    /* Precompute act_i16 and gsum for normed final vector */
    float act_scale = q1_quantize_act(e->normed, e->act_i16, e->gsum, Q1_D_MODEL);

    /* Submit GEMVs on resident embedding in slabs of 1024 rows */
    for (uint32_t slab = 0; slab < 8u; ++slab) {
        uint32_t slab_rows = 1024u;

        for (uint32_t g = 0; g < 8u; ++g) {
            const uint8_t *w_group = e->emb_codes + g * (8192u * 32u) + slab * (1024u * 32u);
            const int16_t *a_group = e->act_i16 + g * 64u;
            gemv_i4v_submit(w_group, a_group, e->dots_buf + g * (slab_rows * 2u), slab_rows);
        }
        rspq_wait();

        /* Epilogue argmax check */
        for (uint32_t r = 0; r < slab_rows; ++r) {
            uint32_t global_r = slab * slab_rows + r;
            uint32_t b_global = global_r / 8u;
            uint32_t b_local = r / 8u;
            uint32_t lane = r % 8u;
            double acc = 0.0;

            for (uint32_t g = 0; g < 8u; ++g) {
                uint32_t dot_idx = g * (slab_rows * 2u) + b_local * 16u + lane;
                uint16_t lo = e->dots_buf[dot_idx];
                int16_t hi = (int16_t)e->dots_buf[dot_idx + 8u];
                int32_t dot_u = ((int32_t)hi << 16) | (int32_t)lo;
                int32_t dot_signed = dot_u - 8 * e->gsum[g];

                uint32_t meta_idx = (g * 1024u + b_global) * 2u;
                int16_t q_sc = e->emb_meta[meta_idx];
                int16_t exp = e->emb_meta[meta_idx + 1];
                float tile_sc = decode_scale_q14(q_sc, exp);

                acc += (double)dot_signed * (double)tile_sc;
            }

            float logit = (float)(acc * (double)act_scale);
            if (logit > best_val) {
                best_val = logit;
                best_tok = global_r;
            }
        }
    }
    return best_tok;
}

/* Single autoregressive step */
static uint32_t q1_forward_step(q1_engine_t *e, uint32_t token_id, uint32_t pos)
{
    /* 1. Embedding lookup */
    q1_lookup_embedding(e, token_id);

    /* 2. Layers 0..9 */
    for (uint32_t l = 0; l < Q1_LAYERS; ++l) {
        q1_forward_layer(e, l, pos);
    }

    /* 3. Final RMSNorm */
    const float *w_final = e->norms + (Q1_LAYERS * 2u) * Q1_D_MODEL;
    q1_rmsnorm(e->x, e->normed, w_final, Q1_D_MODEL, 1e-6f);
    q1_simulate_int16_act(e->normed, Q1_D_MODEL);

    /* 4. LM Head Argmax */
    return q1_lm_head_argmax(e);
}

/* Initialize engine and load cart pack */
static bool q1_engine_init(q1_engine_t *e)
{
    memset(e, 0, sizeof(*e));

    int dfs_rc = benchmark_dfs_init();
    if (dfs_rc != DFS_ESUCCESS) {
        Q1_LOGF("STATUS,dfs_init,failed_%d\n", dfs_rc);
        return false;
    }

    uint32_t cart_addr = dfs_rom_addr(Q1_FILE);
    if (!cart_addr) {
        cart_addr = dfs_rom_addr("pi_blob.bin");
        if (!cart_addr) {
            cart_addr = 0x100000u;
        }
    }
    e->cart_base = ((cart_addr & 0x0FFFFFFFu) | 0x10000000u) & ~15u;

    /* Read 128 B header into uncached RDRAM to guarantee cache coherence with PI DMA */
    uint8_t *hdr = malloc_uncached(128);
    if (!hdr) {
        Q1_LOGF("STATUS,hdr_alloc,failed\n");
        return false;
    }
    dma_read_async(hdr, e->cart_base, 128);
    dma_wait();

    Q1_LOGF("NOTE,cart_base,addr=0x%08" PRIx32 "\n", e->cart_base);
    Q1_LOGF("NOTE,magic_read,%02x%02x%02x%02x%02x%02x%02x%02x\n",
            hdr[0], hdr[1], hdr[2], hdr[3], hdr[4], hdr[5], hdr[6], hdr[7]);

    if (memcmp(hdr, Q1_MAGIC, 8) != 0) {
        Q1_LOGF("STATUS,bad_magic,failed\n");
        free_uncached(hdr);
        return false;
    }

    uint32_t total_size = read_be32(hdr + 12);
    uint32_t vocab = read_be32(hdr + 16);
    uint32_t d_model = read_be32(hdr + 20);
    uint32_t layers = read_be32(hdr + 24);
    uint32_t resident_layers = read_be32(hdr + 48);

    uint32_t tok_offset = read_be32(hdr + 52);
    uint32_t tok_len = read_be32(hdr + 56);
    uint32_t norms_offset = read_be32(hdr + 68);
    uint32_t norms_len = read_be32(hdr + 72);
    e->res_offset = read_be32(hdr + 76);
    e->res_len = read_be32(hdr + 80);
    e->stream_offset = read_be32(hdr + 84);
    e->stream_len = read_be32(hdr + 88);
    e->stream_slabs = read_be32(hdr + 92);
    free_uncached(hdr);

    Q1_LOGF("NOTE,t64_q1_decoder,vocab=%" PRIu32 ",d_model=%" PRIu32 ",layers=%" PRIu32 ",res_layers=%" PRIu32 "\n",
            vocab, d_model, layers, resident_layers);
    Q1_LOGF("NOTE,storage,total_size=%" PRIu32 ",res_bytes=%" PRIu32 ",stream_bytes=%" PRIu32 ",slabs=%" PRIu32 "\n",
            total_size, e->res_len, e->stream_len, e->stream_slabs);

    /* Allocate Norms in uncached RDRAM */
    e->norms = malloc_uncached(norms_len + 32u);
    if (!e->norms) {
        Q1_LOGF("STATUS,norms_alloc,failed\n");
        return false;
    }
    q1_dma_read(e->norms, e->cart_base + norms_offset, norms_len);

    /* Allocate and load Resident Weights (~4.99 MB in uncached RDRAM) */
    e->resident_buf = malloc_uncached(e->res_len + 32u);
    if (!e->resident_buf) {
        Q1_LOGF("STATUS,resident_alloc,failed_%" PRIu32 "\n", e->res_len);
        return false;
    }
    q1_dma_read(e->resident_buf, e->cart_base + e->res_offset, e->res_len);

    /* Setup resident pointers:
     * Embedding: 2097152 B codes + 32768 B meta = 2129920 B */
    e->emb_codes = e->resident_buf;
    e->emb_meta = (int16_t *)(e->resident_buf + 2097152u);
    uint32_t cursor = 2129920u;

    for (uint32_t l = 0; l < Q1_RESIDENT_LAYERS; ++l) {
        for (uint32_t m = 0; m < Q1_NUM_LAYER_MATS; ++m) {
            e->layer_res_codes[l][m] = e->resident_buf + cursor;
            e->layer_res_meta[l][m] = (int16_t *)(e->resident_buf + cursor + Q1_LAYER_MATS[m].code_bytes);
            cursor += Q1_LAYER_MATS[m].total_bytes;
        }
    }

    /* Allocate buffer for streaming non-resident layer matrices */
    e->stream_mat_buf = malloc_uncached(Q1_MAX_MAT_BYTES + 64u);

    /* Allocate INT8 KV Cache */
    uint32_t kv_elements = Q1_LAYERS * Q1_MAX_CTX * Q1_KV_HEADS * Q1_HEAD_DIM;
    e->kv_k = malloc_uncached(kv_elements);
    e->kv_v = malloc_uncached(kv_elements);
    e->k_scales = malloc_uncached(Q1_LAYERS * Q1_MAX_CTX * Q1_KV_HEADS * sizeof(float));
    e->v_scales = malloc_uncached(Q1_LAYERS * Q1_MAX_CTX * Q1_KV_HEADS * sizeof(float));

    /* Allocate Activations */
    e->x = malloc_uncached(Q1_D_MODEL * sizeof(float));
    e->normed = malloc_uncached(Q1_D_MODEL * sizeof(float));
    e->attn_q = malloc_uncached(Q1_HEADS * Q1_HEAD_DIM * sizeof(float));
    e->attn_ctx = malloc_uncached(Q1_HEADS * Q1_HEAD_DIM * sizeof(float));
    e->hidden = malloc_uncached(Q1_FFN_HIDDEN * sizeof(float));
    e->act_i16 = malloc_uncached(Q1_FFN_HIDDEN * sizeof(int16_t));
    e->gsum = malloc_uncached((Q1_FFN_HIDDEN / 64u) * sizeof(int32_t));
    e->dots_buf = malloc_uncached(23000u * sizeof(uint16_t));

    if (!e->stream_mat_buf || !e->kv_k || !e->kv_v || !e->k_scales || !e->v_scales ||
        !e->x || !e->normed || !e->attn_q || !e->attn_ctx || !e->hidden ||
        !e->act_i16 || !e->gsum || !e->dots_buf) {
        Q1_LOGF("STATUS,act_alloc,failed\n");
        return false;
    }

    /* Load Tokenizer Asset if present */
    if (tok_len > 0) {
        uint8_t *tok_buf = malloc_uncached(tok_len + 32u);
        if (tok_buf) {
            q1_dma_read(tok_buf, e->cart_base + tok_offset, tok_len);
            uint32_t vocab_size = read_be32(tok_buf + 12);
            uint32_t rec_len = read_be32(tok_buf + 16);
            uint32_t pool_len = read_be32(tok_buf + 20);
            e->tok.vocab_size = vocab_size;
            e->tok.offsets = malloc(vocab_size * sizeof(uint32_t));
            e->tok.lengths = malloc(vocab_size * sizeof(uint16_t));
            e->tok.pool = malloc(pool_len + 1);

            const uint8_t *recs = tok_buf + 64;
            for (uint32_t i = 0; i < vocab_size; ++i) {
                e->tok.offsets[i] = read_be32(recs + i * 6u);
                e->tok.lengths[i] = ((uint16_t)recs[i * 6u + 4] << 8) | recs[i * 6u + 5];
            }
            memcpy(e->tok.pool, tok_buf + 64 + rec_len, pool_len);
            e->tok.pool[pool_len] = '\0';
            free_uncached(tok_buf);
        }
    }

    Q1_LOGF("STATUS,t64_q1_engine_init,passed\n");
    return true;
}

bool t64_q1_decoder_run(bool expansion_pak)
{
    Q1_LOGF(
        "META,schema=16,kind=t64_q1_decoder,ticks_per_second=%" PRIu32
        ",expansion_pak=%d,vocab=8192,d_model=512,layers=10\n",
        UINT32_C(46875000), expansion_pak ? 1 : 0);

    if (!expansion_pak) {
        Q1_LOGF("STATUS,expansion_pak,failed\n");
        return false;
    }

    Q1_LOGF("STATUS,t64_q1_decoder,starting\n");

    if (!q1_engine_init(&g_engine)) {
        Q1_LOGF("STATUS,t64_q1_decoder,failed_init\n");
        t64_hwtelemetry_flush(false);
        return false;
    }
    t64_hwtelemetry_flush(false);

    q1_engine_t *e = &g_engine;

    /* 1. Prompt Prefill */
    uint32_t prompt_len = Q1_DEFAULT_PROMPT_LEN;
    Q1_LOGF("STATUS,prompt_prefill,tokens=%" PRIu32 "\n", prompt_len);

    uint32_t t_prefill_start = TICKS_READ();
    for (uint32_t p = 0; p < prompt_len - 1; ++p) {
        uint32_t tok = Q1_DEFAULT_PROMPT[p];
        q1_forward_step(e, tok, p);
        t64_hwtelemetry_heartbeat();
    }
    uint32_t t_prefill_end = TICKS_READ();
    uint32_t prefill_ticks = t_prefill_end - t_prefill_start;
    Q1_LOGF("T64BENCH,Q1_PREFILL,ticks=%" PRIu32 ",tokens=%" PRIu32 "\n",
            prefill_ticks, prompt_len - 1);
    t64_hwtelemetry_flush(false);

    /* 2. Autoregressive Greedy Generation */
    Q1_LOGF("STATUS,generation,max_tokens=%" PRIu32 "\n", (uint32_t)Q1_MAX_GEN_TOKENS);

    uint32_t last_token = Q1_DEFAULT_PROMPT[prompt_len - 1];
    uint32_t generated_tokens[Q1_MAX_GEN_TOKENS];
    uint32_t token_ticks[Q1_MAX_GEN_TOKENS];

    uint32_t t_gen_total_start = TICKS_READ();

    for (uint32_t step = 0; step < Q1_MAX_GEN_TOKENS; ++step) {
        uint32_t pos = prompt_len - 1 + step;
        uint32_t t0 = TICKS_READ();

        uint32_t next_tok = q1_forward_step(e, last_token, pos);

        uint32_t t1 = TICKS_READ();
        uint32_t dt = t1 - t0;

        generated_tokens[step] = next_tok;
        token_ticks[step] = dt;
        (void)generated_tokens;
        (void)token_ticks;
        last_token = next_tok;

        /* Decode token string if tokenizer available */
        char piece_str[64] = "";
        if (e->tok.pool && next_tok < e->tok.vocab_size) {
            uint32_t off = e->tok.offsets[next_tok];
            uint16_t len = e->tok.lengths[next_tok];
            if (len < 63) {
                memcpy(piece_str, e->tok.pool + off, len);
                piece_str[len] = '\0';
            }
        }

        double step_tok_sec = Q1_TICKS_PER_SEC / (double)dt;
        Q1_LOGF("T64BENCH,TOKEN,step=%" PRIu32 ",id=%" PRIu32 ",ticks=%" PRIu32 ",tok_s_milli=%" PRIu32 ",piece=%s\n",
                step, next_tok, dt, (uint32_t)(step_tok_sec * 1000.0), piece_str);

        /* Flush SRAM after each generated token */
        t64_hwtelemetry_flush(false);
        t64_hwtelemetry_heartbeat();
    }

    uint32_t t_gen_total_end = TICKS_READ();
    uint32_t total_gen_ticks = t_gen_total_end - t_gen_total_start;

    double total_sec = (double)total_gen_ticks / Q1_TICKS_PER_SEC;
    double avg_tok_sec = (double)Q1_MAX_GEN_TOKENS / total_sec;

    Q1_LOGF(
        "T64BENCH,Q1_GENERATION_SUMMARY,tokens=%" PRIu32 ",total_ticks=%" PRIu32
        ",total_sec_milli=%" PRIu32 ",tok_per_sec_milli=%" PRIu32
        ",resident_bytes=%" PRIu32 ",streamed_bytes_per_tok=%" PRIu32 "\n",
        (uint32_t)Q1_MAX_GEN_TOKENS, total_gen_ticks, (uint32_t)(total_sec * 1000.0),
        (uint32_t)(avg_tok_sec * 1000.0), e->res_len,
        (uint32_t)(Q1_STREAMED_LAYERS * Q1_LAYER_PACKED_BYTES));

    Q1_LOGF("STATUS,t64_q1_decoder,passed\n");
    return true;
}
