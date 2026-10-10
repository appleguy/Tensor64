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
#define Q1_MAX_CTX 128u
#define Q1_RESIDENT_LAYERS 2u
#define Q1_STREAMED_LAYERS (Q1_LAYERS - Q1_RESIDENT_LAYERS)

#define Q1_TICKS_PER_SEC 46875000.0

#define Q1_LOGF(fmt, ...) do { \
    t64_hwtelemetry_logf(fmt, ##__VA_ARGS__); \
    debugf(fmt, ##__VA_ARGS__); \
} while (0)

#ifndef Q1_PROMPT_INDEX
#ifdef T64_Q1_PROMPT
#define Q1_PROMPT_INDEX T64_Q1_PROMPT
#else
#define Q1_PROMPT_INDEX 0
#endif
#endif

/* 3 fixed evaluation prompts:
 * 0: Story (13 tokens): "Once upon a time, there was a little girl named Lily."
 * 1: Factual (8 tokens): "The Earth orbits around the Sun because"
 * 2: Instruct (15 tokens): "User: How can I build a wooden toy box?\nAssistant:"
 */
static const uint32_t Q1_PROMPT_STORY[] = {
    980, 922, 259, 556, 13, 564, 347, 259, 769, 1016, 1168, 745, 15
};
static const uint32_t Q1_PROMPT_FACTUAL[] = {
    441, 2449, 363, 4727, 888, 263, 4658, 918
};
static const uint32_t Q1_PROMPT_INSTRUCT[] = {
    917, 27, 1163, 401, 342, 1273, 259, 2588, 272, 2309, 2120, 32, 200, 919, 27
};

typedef struct {
    const char *name;
    const uint32_t *tokens;
    uint32_t len;
} q1_prompt_desc_t;

static const q1_prompt_desc_t Q1_PROMPTS[3] = {
    {"story", Q1_PROMPT_STORY, sizeof(Q1_PROMPT_STORY) / sizeof(Q1_PROMPT_STORY[0])},
    {"factual", Q1_PROMPT_FACTUAL, sizeof(Q1_PROMPT_FACTUAL) / sizeof(Q1_PROMPT_FACTUAL[0])},
    {"instruct", Q1_PROMPT_INSTRUCT, sizeof(Q1_PROMPT_INSTRUCT) / sizeof(Q1_PROMPT_INSTRUCT[0])},
};
#define Q1_NUM_PROMPTS 3u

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

/* Fast power-of-2 table for scale decoding */
static float s_pow2_table[128];
static void q1_init_pow2_table(void)
{
    for (int i = -64; i < 64; ++i) {
        s_pow2_table[i + 64] = ldexpf(1.0f, i);
    }
}

static inline float q1_fast_decode_scale(int16_t q_sc, int16_t exp)
{
    int idx = (int)exp - 14 + 64;
    if (idx < 0) idx = 0;
    if (idx > 127) idx = 127;
    return (float)q_sc * s_pow2_table[idx];
}

/* Cache operations guaranteeing 16-byte alignment */
static inline void q1_dcache_inv(void *addr, uint32_t len)
{
    data_cache_hit_invalidate(addr, (len + 15u) & ~15u);
}
static inline void q1_dcache_wb(void *addr, uint32_t len)
{
    data_cache_hit_writeback(addr, (len + 15u) & ~15u);
}
static inline void q1_dcache_wbinv(void *addr, uint32_t len)
{
    data_cache_hit_writeback_invalidate(addr, (len + 15u) & ~15u);
}

/* Fine-grained per-token performance instrumentation */
typedef struct {
    uint32_t t_pi_wait;      /* Ticks waiting for PI DMA */
    uint32_t t_rsp_gemv;     /* Ticks waiting for RSP GEMV */
    uint32_t t_gemv_epi;     /* Ticks in CPU GEMV epilogue */
    uint32_t t_cpu_norm;     /* Ticks in RMSNorm */
    uint32_t t_cpu_rope;     /* Ticks in RoPE */
    uint32_t t_cpu_kv;       /* Ticks in KV quant and store */
    uint32_t t_cpu_attn;     /* Ticks in GQA Attention */
    uint32_t t_cpu_swiglu;   /* Ticks in SwiGLU activation */
    uint32_t t_lm_head;      /* Ticks in LM head (GEMV + epilogue + argmax) */
    uint32_t t_cache_ops;    /* Ticks in cache writeback/invalidate */
    uint32_t t_total;        /* Total ticks for token */
} q1_timing_breakdown_t;

typedef struct {
    uint64_t t_pi_wait;
    uint64_t t_rsp_gemv;
    uint64_t t_gemv_epi;
    uint64_t t_cpu_norm;
    uint64_t t_cpu_rope;
    uint64_t t_cpu_kv;
    uint64_t t_cpu_attn;
    uint64_t t_cpu_swiglu;
    uint64_t t_lm_head;
    uint64_t t_cache_ops;
    uint64_t t_total;
} q1_accum_timing_t;

/* Chunked DMA helper used during startup initialization */
static void q1_dma_read_init(void *dst, uint32_t cart_addr, uint32_t len)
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

    /* Norms: 21 * 512 float32s in cached RDRAM */
    float *norms;

    /* Resident weights in cached RDRAM */
    uint8_t *resident_buf;
    uint8_t *emb_codes;
    int16_t *emb_meta;
    uint8_t *layer_res_codes[Q1_RESIDENT_LAYERS][Q1_NUM_LAYER_MATS];
    int16_t *layer_res_meta[Q1_RESIDENT_LAYERS][Q1_NUM_LAYER_MATS];

    /* Double buffers for streaming non-resident matrices in cached RDRAM */
    uint8_t *mat_buf[2];

    /* INT8 KV cache in cached RDRAM */
    int8_t *kv_k;
    int8_t *kv_v;
    float *k_scales;
    float *v_scales;

    /* Working activation buffers in cached RDRAM */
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

/* Fast RSP INT4 GEMV execution with tile looping in L1 D-Cache */
static void q1_gemv(q1_engine_t *e, const uint8_t *codes, const int16_t *meta,
                    const float *x_in, float *y_out, uint32_t rows, uint32_t cols,
                    q1_timing_breakdown_t *tb)
{
    uint32_t groups = cols / 64u;
    uint32_t row_tiles = rows / 8u;

    float act_scale = q1_quantize_act(x_in, e->act_i16, e->gsum, cols);

    uint32_t tc0 = TICKS_READ();
    q1_dcache_wb(e->act_i16, cols * sizeof(int16_t));
    if (tb) tb->t_cache_ops += TICKS_READ() - tc0;

    /* Enqueue RSP GEMV commands across 64-col groups */
    for (uint32_t g = 0; g < groups; ++g) {
        const uint8_t *w_group = codes + g * (rows * 32u);
        const int16_t *a_group = e->act_i16 + g * 64u;
        gemv_i4v_submit(w_group, a_group, e->dots_buf + g * (rows * 2u), rows);
    }

    uint32_t tr0 = TICKS_READ();
    rspq_wait();
    if (tb) tb->t_rsp_gemv += TICKS_READ() - tr0;

    tc0 = TICKS_READ();
    q1_dcache_inv(e->dots_buf, groups * (rows * 2u) * sizeof(uint16_t));
    if (tb) tb->t_cache_ops += TICKS_READ() - tc0;

    /* Fast Tiled Epilogue in L1 D-Cache */
    uint32_t te0 = TICKS_READ();
    int32_t gsum8[24];
    for (uint32_t g = 0; g < groups; ++g) {
        gsum8[g] = e->gsum[g] * 8;
    }

    for (uint32_t b = 0; b < row_tiles; ++b) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

        for (uint32_t g = 0; g < groups; ++g) {
            uint32_t meta_idx = (g * row_tiles + b) * 2u;
            float sc = q1_fast_decode_scale(meta[meta_idx], meta[meta_idx + 1]);
            int32_t gs = gsum8[g];
            const uint16_t *dots = e->dots_buf + g * (rows * 2u) + b * 16u;

            int32_t d0 = (((int32_t)(int16_t)dots[8]) << 16 | dots[0]) - gs;
            int32_t d1 = (((int32_t)(int16_t)dots[9]) << 16 | dots[1]) - gs;
            int32_t d2 = (((int32_t)(int16_t)dots[10]) << 16 | dots[2]) - gs;
            int32_t d3 = (((int32_t)(int16_t)dots[11]) << 16 | dots[3]) - gs;
            int32_t d4 = (((int32_t)(int16_t)dots[12]) << 16 | dots[4]) - gs;
            int32_t d5 = (((int32_t)(int16_t)dots[13]) << 16 | dots[5]) - gs;
            int32_t d6 = (((int32_t)(int16_t)dots[14]) << 16 | dots[6]) - gs;
            int32_t d7 = (((int32_t)(int16_t)dots[15]) << 16 | dots[7]) - gs;

            acc0 += (float)d0 * sc;
            acc1 += (float)d1 * sc;
            acc2 += (float)d2 * sc;
            acc3 += (float)d3 * sc;
            acc4 += (float)d4 * sc;
            acc5 += (float)d5 * sc;
            acc6 += (float)d6 * sc;
            acc7 += (float)d7 * sc;
        }

        y_out[b * 8u + 0] = acc0 * act_scale;
        y_out[b * 8u + 1] = acc1 * act_scale;
        y_out[b * 8u + 2] = acc2 * act_scale;
        y_out[b * 8u + 3] = acc3 * act_scale;
        y_out[b * 8u + 4] = acc4 * act_scale;
        y_out[b * 8u + 5] = acc5 * act_scale;
        y_out[b * 8u + 6] = acc6 * act_scale;
        y_out[b * 8u + 7] = acc7 * act_scale;
    }
    if (tb) tb->t_gemv_epi += TICKS_READ() - te0;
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

            float dot = 0.0f;
            const int8_t *k_ptr = e->kv_k + base_idx;
            for (uint32_t d = 0; d < Q1_HEAD_DIM; d += 4u) {
                dot += q_vec[d + 0] * (float)k_ptr[d + 0];
                dot += q_vec[d + 1] * (float)k_ptr[d + 1];
                dot += q_vec[d + 2] * (float)k_ptr[d + 2];
                dot += q_vec[d + 3] * (float)k_ptr[d + 3];
            }
            float sc = (dot * e->k_scales[scale_idx]) * scale;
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
            float w = scores[p] * inv_denom * e->v_scales[scale_idx];

            const int8_t *v_ptr = e->kv_v + base_idx;
            for (uint32_t d = 0; d < Q1_HEAD_DIM; d += 4u) {
                ctx_h[d + 0] += w * (float)v_ptr[d + 0];
                ctx_h[d + 1] += w * (float)v_ptr[d + 1];
                ctx_h[d + 2] += w * (float)v_ptr[d + 2];
                ctx_h[d + 3] += w * (float)v_ptr[d + 3];
            }
        }
    }
}

/* Double-buffering streamer helper */
typedef struct {
    int active_buf;
} q1_streamer_t;

static inline void q1_streamer_fetch(q1_engine_t *e, q1_streamer_t *s,
                                    uint32_t l, uint32_t m,
                                    const uint8_t **out_codes, const int16_t **out_meta,
                                    q1_timing_breakdown_t *tb)
{
    if (l < Q1_RESIDENT_LAYERS) {
        *out_codes = e->layer_res_codes[l][m];
        *out_meta = e->layer_res_meta[l][m];

        /* If we are at the end of resident layers (layer 1, down_proj), prefetch layer 2 q_proj */
        if (l == Q1_RESIDENT_LAYERS - 1 && m == Q1_NUM_LAYER_MATS - 1) {
            uint32_t next_cart = e->cart_base + e->stream_offset + Q1_MAT_OFFSETS[0];
            uint32_t next_bytes = (Q1_LAYER_MATS[0].total_bytes + 15u) & ~15u;
            dma_read_async(e->mat_buf[0], next_cart, next_bytes);
            s->active_buf = 0;
        }
        return;
    }

    /* Streamed layer (l >= 2) */
    uint32_t tw0 = TICKS_READ();
    dma_wait();
    if (tb) tb->t_pi_wait += TICKS_READ() - tw0;

    uint32_t tc0 = TICKS_READ();
    q1_dcache_inv(e->mat_buf[s->active_buf] + Q1_LAYER_MATS[m].code_bytes, Q1_LAYER_MATS[m].meta_bytes);
    if (tb) tb->t_cache_ops += TICKS_READ() - tc0;

    *out_codes = e->mat_buf[s->active_buf];
    *out_meta = (const int16_t *)(e->mat_buf[s->active_buf] + Q1_LAYER_MATS[m].code_bytes);

    /* Determine next matrix in sequence to stream concurrently */
    uint32_t next_l, next_m;
    if (m + 1 < Q1_NUM_LAYER_MATS) {
        next_l = l;
        next_m = m + 1;
    } else if (l + 1 < Q1_LAYERS) {
        next_l = l + 1;
        next_m = 0;
    } else {
        next_l = Q1_LAYERS;
        next_m = 0;
    }

    if (next_l < Q1_LAYERS) {
        int next_buf = 1 - s->active_buf;
        uint32_t next_cart = e->cart_base + e->stream_offset +
                             (next_l - Q1_RESIDENT_LAYERS) * Q1_LAYER_PACKED_BYTES +
                             Q1_MAT_OFFSETS[next_m];
        uint32_t next_bytes = (Q1_LAYER_MATS[next_m].total_bytes + 15u) & ~15u;
        dma_read_async(e->mat_buf[next_buf], next_cart, next_bytes);
        s->active_buf = next_buf;
    }
}

/* Execute one transformer layer with overlapped streaming */
static void q1_forward_layer(q1_engine_t *e, q1_streamer_t *s, uint32_t layer, uint32_t pos,
                            q1_timing_breakdown_t *tb)
{
    /* 1. Input RMSNorm */
    uint32_t tn0 = TICKS_READ();
    const float *w_in = e->norms + (layer * 2u) * Q1_D_MODEL;
    q1_rmsnorm(e->x, e->normed, w_in, Q1_D_MODEL, 1e-6f);
    if (tb) tb->t_cpu_norm += TICKS_READ() - tn0;

    /* 2. Attention Q, K, V projections */
    float k_proj[Q1_KV_HEADS * Q1_HEAD_DIM];
    float v_proj[Q1_KV_HEADS * Q1_HEAD_DIM];

    const uint8_t *c_mat;
    const int16_t *m_mat;

    /* Q proj */
    q1_streamer_fetch(e, s, layer, 0, &c_mat, &m_mat, tb);
    q1_gemv(e, c_mat, m_mat, e->normed, e->attn_q, 512, 512, tb);

    /* K proj */
    q1_streamer_fetch(e, s, layer, 1, &c_mat, &m_mat, tb);
    q1_gemv(e, c_mat, m_mat, e->normed, k_proj, 128, 512, tb);

    /* V proj */
    q1_streamer_fetch(e, s, layer, 2, &c_mat, &m_mat, tb);
    q1_gemv(e, c_mat, m_mat, e->normed, v_proj, 128, 512, tb);

    /* 3. RoPE + KV Cache store */
    uint32_t trp0 = TICKS_READ();
    q1_apply_rope(e->attn_q, k_proj, pos);
    if (tb) tb->t_cpu_rope += TICKS_READ() - trp0;

    uint32_t tkv0 = TICKS_READ();
    q1_kv_store(e, layer, pos, k_proj, v_proj);
    if (tb) tb->t_cpu_kv += TICKS_READ() - tkv0;

    /* 4. Attention context */
    uint32_t ta0 = TICKS_READ();
    q1_attention(e, layer, pos);
    if (tb) tb->t_cpu_attn += TICKS_READ() - ta0;

    /* 5. Output projection + Residual 1 */
    float o_out[Q1_D_MODEL];
    q1_streamer_fetch(e, s, layer, 3, &c_mat, &m_mat, tb);
    q1_gemv(e, c_mat, m_mat, e->attn_ctx, o_out, 512, 512, tb);
    q1_simulate_int16_act(o_out, Q1_D_MODEL);
    for (uint32_t i = 0; i < Q1_D_MODEL; ++i) e->x[i] += o_out[i];

    /* 6. Post-attention RMSNorm */
    tn0 = TICKS_READ();
    const float *w_post = e->norms + (layer * 2u + 1u) * Q1_D_MODEL;
    q1_rmsnorm(e->x, e->normed, w_post, Q1_D_MODEL, 1e-6f);
    if (tb) tb->t_cpu_norm += TICKS_READ() - tn0;

    /* 7. SwiGLU FFN: Gate + Up */
    float gate[Q1_FFN_HIDDEN];
    float up[Q1_FFN_HIDDEN];

    q1_streamer_fetch(e, s, layer, 4, &c_mat, &m_mat, tb);
    q1_gemv(e, c_mat, m_mat, e->normed, gate, 1408, 512, tb);

    q1_streamer_fetch(e, s, layer, 5, &c_mat, &m_mat, tb);
    q1_gemv(e, c_mat, m_mat, e->normed, up, 1408, 512, tb);

    /* SiLU(gate) * up in L1 D-Cache */
    uint32_t tsw0 = TICKS_READ();
    for (uint32_t i = 0; i < Q1_FFN_HIDDEN; ++i) {
        float g = gate[i];
        float silu = g * (1.0f / (1.0f + expf(-g)));
        e->hidden[i] = silu * up[i];
    }
    q1_simulate_int16_act(e->hidden, Q1_FFN_HIDDEN);
    if (tb) tb->t_cpu_swiglu += TICKS_READ() - tsw0;

    /* 8. Down projection + Residual 2 */
    float mlp_out[Q1_D_MODEL];
    q1_streamer_fetch(e, s, layer, 6, &c_mat, &m_mat, tb);
    q1_gemv(e, c_mat, m_mat, e->hidden, mlp_out, 512, 1408, tb);
    q1_simulate_int16_act(mlp_out, Q1_D_MODEL);
    for (uint32_t i = 0; i < Q1_D_MODEL; ++i) e->x[i] += mlp_out[i];
}

/* Embedding lookup: dequantize row token_id into e->x */
static void q1_lookup_embedding(q1_engine_t *e, uint32_t token_id)
{
    uint32_t b = token_id / 8u;
    uint32_t lane = token_id % 8u;

    for (uint32_t g = 0; g < 8u; ++g) {
        uint32_t block_base = (g * 1024u + b) * 128u;
        const uint16_t *blk_u16 = (const uint16_t *)e->emb_codes + block_base;

        uint32_t meta_idx = (g * 1024u + b) * 2u;
        float tile_sc = q1_fast_decode_scale(e->emb_meta[meta_idx], e->emb_meta[meta_idx + 1]);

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

/* Fast LM Head Argmax with slab-level pipelining in L1 D-Cache */
static uint32_t q1_lm_head_argmax(q1_engine_t *e, q1_timing_breakdown_t *tb)
{
    uint32_t tlm0 = TICKS_READ();

    q1_quantize_act(e->normed, e->act_i16, e->gsum, Q1_D_MODEL);

    uint32_t tc0 = TICKS_READ();
    q1_dcache_wb(e->act_i16, Q1_D_MODEL * sizeof(int16_t));
    if (tb) tb->t_cache_ops += TICKS_READ() - tc0;

    float best_acc = -INFINITY;
    uint32_t best_tok = 0;

    uint32_t slab_rows = 1024u;
    uint32_t slab_words = 8u * (slab_rows * 2u); /* 16384 words = 32 KiB */
    uint16_t *slab_dots[2] = { e->dots_buf, e->dots_buf + slab_words };

    int32_t gsum8[8];
    for (uint32_t g = 0; g < 8u; ++g) {
        gsum8[g] = e->gsum[g] * 8;
    }

    /* Submit initial slab 0 */
    for (uint32_t g = 0; g < 8u; ++g) {
        const uint8_t *w_group = e->emb_codes + g * (8192u * 32u);
        gemv_i4v_submit(w_group, e->act_i16 + g * 64u, slab_dots[0] + g * (slab_rows * 2u), slab_rows);
    }

    for (uint32_t slab = 0; slab < 8u; ++slab) {
        int curr_s = slab % 2;
        int next_s = 1 - curr_s;

        uint32_t tr0 = TICKS_READ();
        rspq_wait();
        if (tb) tb->t_rsp_gemv += TICKS_READ() - tr0;

        tc0 = TICKS_READ();
        q1_dcache_inv(slab_dots[curr_s], slab_words * sizeof(uint16_t));
        if (tb) tb->t_cache_ops += TICKS_READ() - tc0;

        /* Pipelined submit of next slab while CPU scans current slab */
        if (slab + 1 < 8u) {
            for (uint32_t g = 0; g < 8u; ++g) {
                const uint8_t *w_group = e->emb_codes + g * (8192u * 32u) + (slab + 1) * (1024u * 32u);
                gemv_i4v_submit(w_group, e->act_i16 + g * 64u, slab_dots[next_s] + g * (slab_rows * 2u), slab_rows);
            }
        }

        /* Fast unrolled argmax across 128 tiles of current slab */
        for (uint32_t b_local = 0; b_local < slab_rows / 8u; ++b_local) {
            uint32_t b_global = slab * (slab_rows / 8u) + b_local;

            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

            for (uint32_t g = 0; g < 8u; ++g) {
                uint32_t meta_idx = (g * 1024u + b_global) * 2u;
                float sc = q1_fast_decode_scale(e->emb_meta[meta_idx], e->emb_meta[meta_idx + 1]);
                int32_t gs = gsum8[g];
                const uint16_t *dots = slab_dots[curr_s] + g * (slab_rows * 2u) + b_local * 16u;

                int32_t d0 = (((int32_t)(int16_t)dots[8]) << 16 | dots[0]) - gs;
                int32_t d1 = (((int32_t)(int16_t)dots[9]) << 16 | dots[1]) - gs;
                int32_t d2 = (((int32_t)(int16_t)dots[10]) << 16 | dots[2]) - gs;
                int32_t d3 = (((int32_t)(int16_t)dots[11]) << 16 | dots[3]) - gs;
                int32_t d4 = (((int32_t)(int16_t)dots[12]) << 16 | dots[4]) - gs;
                int32_t d5 = (((int32_t)(int16_t)dots[13]) << 16 | dots[5]) - gs;
                int32_t d6 = (((int32_t)(int16_t)dots[14]) << 16 | dots[6]) - gs;
                int32_t d7 = (((int32_t)(int16_t)dots[15]) << 16 | dots[7]) - gs;

                acc0 += (float)d0 * sc;
                acc1 += (float)d1 * sc;
                acc2 += (float)d2 * sc;
                acc3 += (float)d3 * sc;
                acc4 += (float)d4 * sc;
                acc5 += (float)d5 * sc;
                acc6 += (float)d6 * sc;
                acc7 += (float)d7 * sc;
            }

            uint32_t base_tok = b_global * 8u;
            if (acc0 > best_acc) { best_acc = acc0; best_tok = base_tok + 0; }
            if (acc1 > best_acc) { best_acc = acc1; best_tok = base_tok + 1; }
            if (acc2 > best_acc) { best_acc = acc2; best_tok = base_tok + 2; }
            if (acc3 > best_acc) { best_acc = acc3; best_tok = base_tok + 3; }
            if (acc4 > best_acc) { best_acc = acc4; best_tok = base_tok + 4; }
            if (acc5 > best_acc) { best_acc = acc5; best_tok = base_tok + 5; }
            if (acc6 > best_acc) { best_acc = acc6; best_tok = base_tok + 6; }
            if (acc7 > best_acc) { best_acc = acc7; best_tok = base_tok + 7; }
        }
    }

    if (tb) tb->t_lm_head += TICKS_READ() - tlm0;
    return best_tok;
}

/* Single autoregressive step */
static uint32_t q1_forward_step(q1_engine_t *e, uint32_t token_id, uint32_t pos,
                                bool need_lm_head, q1_timing_breakdown_t *tb)
{
    /* 1. Embedding lookup */
    q1_lookup_embedding(e, token_id);

    /* 2. Layers 0..9 with pipelined double-buffering streaming */
    q1_streamer_t s;
    memset(&s, 0, sizeof(s));

    for (uint32_t l = 0; l < Q1_LAYERS; ++l) {
        q1_forward_layer(e, &s, l, pos, tb);
    }

    if (!need_lm_head) {
        return 0;
    }

    /* 3. Final RMSNorm */
    uint32_t tn0 = TICKS_READ();
    const float *w_final = e->norms + (Q1_LAYERS * 2u) * Q1_D_MODEL;
    q1_rmsnorm(e->x, e->normed, w_final, Q1_D_MODEL, 1e-6f);
    q1_simulate_int16_act(e->normed, Q1_D_MODEL);
    if (tb) tb->t_cpu_norm += TICKS_READ() - tn0;

    /* 4. LM Head Argmax */
    return q1_lm_head_argmax(e, tb);
}

/* Initialize engine and load cart pack */
static bool q1_engine_init(q1_engine_t *e)
{
    memset(e, 0, sizeof(*e));
    q1_init_pow2_table();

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

    /* Allocate Norms in cached RDRAM */
    e->norms = memalign(16u, (norms_len + 31u) & ~15u);
    if (!e->norms) {
        Q1_LOGF("STATUS,norms_alloc,failed\n");
        return false;
    }
    q1_dma_read_init(e->norms, e->cart_base + norms_offset, norms_len);
    q1_dcache_inv(e->norms, norms_len);

    /* Allocate and load Resident Weights (~4.99 MB in cached RDRAM) */
    e->resident_buf = memalign(16u, (e->res_len + 31u) & ~15u);
    if (!e->resident_buf) {
        Q1_LOGF("STATUS,resident_alloc,failed_%" PRIu32 "\n", e->res_len);
        return false;
    }
    q1_dma_read_init(e->resident_buf, e->cart_base + e->res_offset, e->res_len);
    q1_dcache_inv(e->resident_buf, e->res_len);

    /* Setup resident pointers in cached RDRAM */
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

    /* Allocate double buffers for streaming non-resident layer matrices in cached RDRAM */
    e->mat_buf[0] = memalign(16u, (Q1_MAX_MAT_BYTES + 63u) & ~15u);
    e->mat_buf[1] = memalign(16u, (Q1_MAX_MAT_BYTES + 63u) & ~15u);

    /* Allocate INT8 KV Cache in cached RDRAM */
    uint32_t kv_elements = Q1_LAYERS * Q1_MAX_CTX * Q1_KV_HEADS * Q1_HEAD_DIM;
    e->kv_k = memalign(16u, (kv_elements + 15u) & ~15u);
    e->kv_v = memalign(16u, (kv_elements + 15u) & ~15u);
    e->k_scales = memalign(16u, (Q1_LAYERS * Q1_MAX_CTX * Q1_KV_HEADS * sizeof(float) + 15u) & ~15u);
    e->v_scales = memalign(16u, (Q1_LAYERS * Q1_MAX_CTX * Q1_KV_HEADS * sizeof(float) + 15u) & ~15u);

    /* Allocate Activations & Scratch in cached RDRAM */
    e->x = memalign(16u, (Q1_D_MODEL * sizeof(float) + 15u) & ~15u);
    e->normed = memalign(16u, (Q1_D_MODEL * sizeof(float) + 15u) & ~15u);
    e->attn_q = memalign(16u, (Q1_HEADS * Q1_HEAD_DIM * sizeof(float) + 15u) & ~15u);
    e->attn_ctx = memalign(16u, (Q1_HEADS * Q1_HEAD_DIM * sizeof(float) + 15u) & ~15u);
    e->hidden = memalign(16u, (Q1_FFN_HIDDEN * sizeof(float) + 15u) & ~15u);
    e->act_i16 = memalign(16u, (Q1_FFN_HIDDEN * sizeof(int16_t) + 15u) & ~15u);
    e->gsum = memalign(16u, ((Q1_FFN_HIDDEN / 64u) * sizeof(int32_t) + 15u) & ~15u);
    e->dots_buf = memalign(16u, (32768u * sizeof(uint16_t) + 15u) & ~15u);

    if (!e->mat_buf[0] || !e->mat_buf[1] || !e->kv_k || !e->kv_v || !e->k_scales || !e->v_scales ||
        !e->x || !e->normed || !e->attn_q || !e->attn_ctx || !e->hidden ||
        !e->act_i16 || !e->gsum || !e->dots_buf) {
        Q1_LOGF("STATUS,act_alloc,failed\n");
        return false;
    }

    /* Load Tokenizer Asset if present */
    if (tok_len > 0) {
        uint8_t *tok_buf = memalign(16u, (tok_len + 31u) & ~15u);
        if (tok_buf) {
            q1_dma_read_init(tok_buf, e->cart_base + tok_offset, tok_len);
            q1_dcache_inv(tok_buf, tok_len);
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
            free(tok_buf);
        }
    }

    Q1_LOGF("STATUS,t64_q1_engine_init,passed\n");
    return true;
}

bool t64_q1_decoder_run(bool expansion_pak)
{
    uint32_t prompt_idx = (uint32_t)(Q1_PROMPT_INDEX);
    if (prompt_idx >= Q1_NUM_PROMPTS) prompt_idx = 0;
    const q1_prompt_desc_t *pdesc = &Q1_PROMPTS[prompt_idx];
    const uint32_t *prompt_tokens = pdesc->tokens;
    uint32_t prompt_len = pdesc->len;

    Q1_LOGF(
        "META,schema=16,kind=t64_q1_decoder,prompt=%s,prompt_id=%" PRIu32 ",ticks_per_second=%" PRIu32
        ",expansion_pak=%d,vocab=8192,d_model=512,layers=10\n",
        pdesc->name, prompt_idx, UINT32_C(46875000), expansion_pak ? 1 : 0);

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
    Q1_LOGF("STATUS,prompt_prefill,prompt=%s,tokens=%" PRIu32 "\n", pdesc->name, prompt_len);

    uint32_t t_prefill_start = TICKS_READ();
    for (uint32_t p = 0; p < prompt_len - 1; ++p) {
        uint32_t tok = prompt_tokens[p];
        q1_forward_step(e, tok, p, false, NULL);
        t64_hwtelemetry_heartbeat();
    }
    uint32_t t_prefill_end = TICKS_READ();
    uint32_t prefill_ticks = t_prefill_end - t_prefill_start;
    Q1_LOGF("T64BENCH,Q1_PREFILL,prompt=%s,ticks=%" PRIu32 ",tokens=%" PRIu32 "\n",
            pdesc->name, prefill_ticks, prompt_len - 1);
    t64_hwtelemetry_flush(false);

    /* 2. Autoregressive Greedy Generation */
    Q1_LOGF("STATUS,generation,max_tokens=%" PRIu32 "\n", (uint32_t)Q1_MAX_GEN_TOKENS);

    uint32_t last_token = prompt_tokens[prompt_len - 1];
    uint32_t generated_tokens[Q1_MAX_GEN_TOKENS];
    uint32_t token_ticks[Q1_MAX_GEN_TOKENS];
    (void)generated_tokens;
    (void)token_ticks;

    q1_accum_timing_t acc_tb;
    memset(&acc_tb, 0, sizeof(acc_tb));

    for (uint32_t step = 0; step < Q1_MAX_GEN_TOKENS; ++step) {
        uint32_t pos = prompt_len - 1 + step;
        q1_timing_breakdown_t tb;
        memset(&tb, 0, sizeof(tb));

        uint32_t t0 = TICKS_READ();

        uint32_t next_tok = q1_forward_step(e, last_token, pos, true, &tb);

        uint32_t t1 = TICKS_READ();
        uint32_t dt = t1 - t0;
        tb.t_total = dt;

        generated_tokens[step] = next_tok;
        token_ticks[step] = dt;
        last_token = next_tok;

        /* Accumulate breakdown */
        acc_tb.t_pi_wait += tb.t_pi_wait;
        acc_tb.t_rsp_gemv += tb.t_rsp_gemv;
        acc_tb.t_gemv_epi += tb.t_gemv_epi;
        acc_tb.t_cpu_norm += tb.t_cpu_norm;
        acc_tb.t_cpu_rope += tb.t_cpu_rope;
        acc_tb.t_cpu_kv += tb.t_cpu_kv;
        acc_tb.t_cpu_attn += tb.t_cpu_attn;
        acc_tb.t_cpu_swiglu += tb.t_cpu_swiglu;
        acc_tb.t_lm_head += tb.t_lm_head;
        acc_tb.t_cache_ops += tb.t_cache_ops;
        acc_tb.t_total += tb.t_total;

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

        /* Log fine-grained breakdown on steps 0, 1, and 63 */
        if (step == 0 || step == 1 || step == Q1_MAX_GEN_TOKENS - 1) {
            Q1_LOGF("T64BENCH,PERF_BREAKDOWN,step=%" PRIu32 ",pi_wait=%" PRIu32 ",rsp_gemv=%" PRIu32
                    ",gemv_epi=%" PRIu32 ",norm=%" PRIu32 ",rope=%" PRIu32 ",kv=%" PRIu32
                    ",attn=%" PRIu32 ",swiglu=%" PRIu32 ",lm_head=%" PRIu32 ",cache=%" PRIu32
                    ",total=%" PRIu32 "\n",
                    step, tb.t_pi_wait, tb.t_rsp_gemv, tb.t_gemv_epi, tb.t_cpu_norm,
                    tb.t_cpu_rope, tb.t_cpu_kv, tb.t_cpu_attn, tb.t_cpu_swiglu,
                    tb.t_lm_head, tb.t_cache_ops, tb.t_total);
        }

        /* Flush SRAM after each generated token */
        t64_hwtelemetry_flush(false);
        t64_hwtelemetry_heartbeat();
    }

    uint64_t total_gen_ticks = acc_tb.t_total;
    double total_sec = (double)total_gen_ticks / (double)Q1_TICKS_PER_SEC;
    double avg_tok_sec = (double)Q1_MAX_GEN_TOKENS / total_sec;

    /* Log average per-token breakdown */
    uint32_t n = Q1_MAX_GEN_TOKENS;
    Q1_LOGF("T64BENCH,AVG_BREAKDOWN,tokens=%" PRIu32 ",pi_wait=%" PRIu32 ",rsp_gemv=%" PRIu32
            ",gemv_epi=%" PRIu32 ",norm=%" PRIu32 ",rope=%" PRIu32 ",kv=%" PRIu32
            ",attn=%" PRIu32 ",swiglu=%" PRIu32 ",lm_head=%" PRIu32 ",cache=%" PRIu32
            ",avg_ticks_per_tok=%" PRIu32 "\n",
            n, (uint32_t)(acc_tb.t_pi_wait / n), (uint32_t)(acc_tb.t_rsp_gemv / n), (uint32_t)(acc_tb.t_gemv_epi / n),
            (uint32_t)(acc_tb.t_cpu_norm / n), (uint32_t)(acc_tb.t_cpu_rope / n), (uint32_t)(acc_tb.t_cpu_kv / n),
            (uint32_t)(acc_tb.t_cpu_attn / n), (uint32_t)(acc_tb.t_cpu_swiglu / n), (uint32_t)(acc_tb.t_lm_head / n),
            (uint32_t)(acc_tb.t_cache_ops / n), (uint32_t)(acc_tb.t_total / n));

    Q1_LOGF(
        "T64BENCH,Q1_GENERATION_SUMMARY,tokens=%" PRIu32 ",avg_ticks_per_tok=%" PRIu32
        ",total_sec_milli=%" PRIu32 ",tok_per_sec_milli=%" PRIu32
        ",resident_bytes=%" PRIu32 ",streamed_bytes_per_tok=%" PRIu32 "\n",
        (uint32_t)Q1_MAX_GEN_TOKENS, (uint32_t)(total_gen_ticks / n), (uint32_t)(total_sec * 1000.0),
        (uint32_t)(avg_tok_sec * 1000.0), e->res_len,
        (uint32_t)(Q1_STREAMED_LAYERS * Q1_LAYER_PACKED_BYTES));

    Q1_LOGF("STATUS,t64_q1_decoder,passed\n");
    return true;
}
