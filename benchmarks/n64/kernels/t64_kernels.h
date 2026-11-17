#ifndef T64_KERNELS_H
#define T64_KERNELS_H

/* Tensor64 Durable N64 Kernel Library
 * Unified C API for accelerated and host-reference inference primitives.
 *
 * All kernels strictly follow the bit-exact numerical contract of Tensor64 L30:
 * - Integer INT4 GEMV with Q0.15 tile scales, floor-per-group Q6 math,
 *   int64 totals and checked signed 32-bit results.
 * - Dynamic INT16 activation quantization (+-8191 peak, per-group sums).
 * - Fused RMSNorm + activation quantization.
 * - Deterministic SwiGLU activation with exact exp approximation.
 * - High-precision Rotary Position Embedding (RoPE).
 * - GQA attention over 128-token INT8 KV cache.
 * - Head projection with fused greedy argmax / top-k shortlisting.
 * - INT8 KV cache quantization and planar store.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

/* VR4300 COP1 conversion uses the caller's FCSR rounding mode, just as
 * lrintf does. Quantization inputs are finite and within signed 32-bit range.
 * The host oracle deliberately stays on libm to detect guest drift in Ares. */
static inline long t64_fast_lrintf(float x) {
#if defined(__mips__)
    int32_t out;
    __asm__ volatile("cvt.w.s %1, %1\n\tmfc1 %0, %1"
                     : "=r"(out), "+f"(x));
    return (long)out;
#else
    return lrintf(x);
#endif
}

/* -------------------------------------------------------------------------
 * Common Types & Matrix Representation
 * ------------------------------------------------------------------------- */

/* INT4 weight matrix:
 * codes: planar tiles (8 rows x 64 cols packed in 256 bytes per tile).
 * scales: unsigned Q0.15 scale per (8 rows x 64 cols) tile, big-endian uint16. */
typedef struct {
    unsigned rows;
    unsigned cols;
    const uint8_t *codes;
    const uint8_t *scales;
} t64_mat;

/* Quantized activation vector (+-8191 dynamic range, 64-col group sums) */
typedef struct {
    int16_t *act;       /* 16-byte aligned */
    int32_t *sums;      /* cols / 64 entries */
    float scale;
    unsigned cols;
} t64_quant;

/* Checked v1 numerical operations use a status separate from their outputs.
 * T64_STATUS_OVERFLOW never authorizes consuming a partial score array. */
typedef enum {
    T64_STATUS_OK = 0,
    T64_STATUS_ARGUMENT,
    T64_STATUS_NONFINITE,
    T64_STATUS_RANGE,
    T64_STATUS_OVERFLOW,
    T64_STATUS_ALLOCATION
} t64_status;

/* -------------------------------------------------------------------------
 * Kernel 1: INT4 GEMV with fused Q0.15 scale epilogue
 * ------------------------------------------------------------------------- */

/* Compute integer Q6 partials: out_q6[r] = sum_g floor(
 * dot(W_rg, act_g) * Scale_rg * 2^scale_exp / 512). The exponent is applied
 * before each tile's floor, matching D640/G3 per-matrix extended Q0.15 scales. */
bool t64_gemv_i4_q6(const t64_mat *m, const t64_quant *q, int32_t *out_q6);
t64_status t64_gemv_i4_q6_checked(const t64_mat *m, const t64_quant *q, int32_t *out_q6);
bool t64_gemv_i4_q6_exp(const t64_mat *m, const t64_quant *q,
                        unsigned scale_exp, int32_t *out_q6);
t64_status t64_gemv_i4_q6_exp_checked(const t64_mat *m, const t64_quant *q,
                                      unsigned scale_exp, int32_t *out_q6);

/* Fused GEMV + scale epilogue directly yielding float32 outputs:
 * out_f32[r] = out_q6[r] * (q->scale / 64.0f) */
bool t64_gemv_i4_f32(const t64_mat *m, const t64_quant *q, float *out_f32);

/* RSP overlay ABI (rsp_scaled_i4.S), command 1:
 *   codes, act, output, rows, scales, group_sums, cols/64, reserved=0.
 * rows is a multiple of 32; cols is a multiple of 64, at most 4096.
 * Inputs retain the Q6 floor contract above. Each 32-row output chunk is
 * planar low/high uint16 halves, grouped by eight rows (32 bytes per group).
 * Callers own input writeback, completion fence and output invalidation.
 * Weight tiles use ping-pong SP DMA; sums stay in DMEM across column groups.
 * Command 0 and the portable C references retain their original interfaces.
 * Physical evidence and optional candidates: SOL5 research note. */

/* Helper to unpack a single code from tiled INT4 storage */
int t64_mat_get_code(const t64_mat *m, unsigned r, unsigned c);
unsigned t64_mat_get_scale_q15(const t64_mat *m, unsigned r, unsigned g);

/* -------------------------------------------------------------------------
 * Kernel 2: Fused RMSNorm + Dynamic Activation Quantization
 * ------------------------------------------------------------------------- */

/* Computes RMSNorm(x, gamma, d) and quantizes normalized output to q (+-8191):
 * y[i] = (x[i] / sqrt(mean(x^2) + 1e-6)) * gamma[i]
 * q->scale = max(|y|) / 8191.0f
 * q->act[i] = clamp(round(y[i] / q->scale), -8191, 8191)
 * Optional y_out: if non-NULL, writes float normalized vector y. */
bool t64_norm_quant(const float *x, const float *gamma, unsigned d, t64_quant *q, float *y_out);
bool t64_norm_quant_eps(const float *x, const float *gamma, unsigned d, float eps,
                        t64_quant *q, float *y_out);

/* Standalone RMSNorm */
void t64_rmsnorm(const float *x, const float *gamma, unsigned d, float *out);
void t64_rmsnorm_eps(const float *x, const float *gamma, unsigned d, float eps,
                     float *out);

/* Standalone activation quantization */
bool t64_quantize_act(const float *x, unsigned cols, t64_quant *q);
int32_t t64_rne_f32_to_i32(float value);
bool t64_q6_epilogue(int32_t q6, float activation_scale, float *out);

/* -------------------------------------------------------------------------
 * Kernel 3: SwiGLU Activation & Residual Addition
 * ------------------------------------------------------------------------- */

/* SwiGLU: ff[i] = (gate[i] / (1.0f + exp(-gate[i]))) * up[i]
 * Followed by residual: x[i] = x[i] + down[i] */
void t64_swiglu(const float *gate, const float *up, unsigned f_dim, float *ff_out);
void t64_vec_add(float *x, const float *res, unsigned dim);

/* Deterministic IEEE binary32 exponential matching simulation oracle */
static inline float t64_expf(float x) {
    if (x < -86.0f) return 0.0f;
    if (x > 87.0f) x = 87.0f;
    float y = x * 0x1.715476p+0f;
    int n = (int)t64_fast_lrintf(y);
    float r = (y - (float)n) * 0x1.62e43p-1f;
    float p = 0x1.a01a02p-13f;
    p = p * r + 0x1.6c16c2p-10f;
    p = p * r + 0x1.111112p-7f;
    p = p * r + 0x1.555556p-5f;
    p = p * r + 0x1.555556p-3f;
    p = p * r + 0x1.0p-1f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    uint32_t bits = (uint32_t)(n + 127) << 23;
    union { uint32_t u; float f; } u;
    u.u = bits;
    return p * u.f;
}

/* -------------------------------------------------------------------------
 * Kernel 4: Rotary Position Embedding (RoPE)
 * ------------------------------------------------------------------------- */

/* Applies 2D rotary embedding across 32 pairs per head for given sequence position:
 * x[h*64 + j]      = a * cos - b * sin
 * x[h*64 + j + 32] = b * cos + a * sin */
void t64_rope(float *x, unsigned heads, unsigned pos,
              const float cos_table[128][32], const float sin_table[128][32]);
/* Build host-sampler-compatible RoPE tables for positions [0, positions). */
bool t64_rope_build_table(float *cos_table, float *sin_table,
                          unsigned positions, float theta);

/* -------------------------------------------------------------------------
 * Kernel 5: GQA Attention over 128-token INT8 KV
 * ------------------------------------------------------------------------- */

/* Attention configuration */
typedef struct {
    unsigned q_heads;   /* 8 */
    unsigned kv_heads;  /* 2 (each serves 4 Q heads) */
    unsigned head_dim;  /* 64 */
    unsigned max_ctx;   /* 128 */
} t64_attn_config;

/* GQA attention forward pass:
 * 1. Quantize Q -> qcodes (int16 +-8191) & qscale
 * 2. Q * K^T -> kdots (int32)
 * 3. Softmax across active context n = pos + 1 -> probabilities wcodes (int16 0..32767) & wscale
 * 4. W * V -> vdots (int32)
 * 5. Scale output: out_a[h * 64 + d] = vdots * wscale */
bool t64_attention_gqa(
    const float *q,             /* [q_heads * head_dim] */
    const int8_t *kc,           /* K cache bank: [kv_heads][(ctx/8)*head_dim*8] */
    const float *ks,            /* K scales: [kv_heads][ctx] */
    const int8_t *vc,           /* V cache bank: [kv_heads][ctx * head_dim] */
    const float *vs,            /* V scales: [kv_heads][ctx] */
    unsigned pos,               /* Active sequence position 0..max_ctx-1 */
    const t64_attn_config *cfg,
    float *out_a                /* [q_heads * head_dim] */
);

/* -------------------------------------------------------------------------
 * Kernel 6: Head with Fused Argmax / Top-K Shortlisting
 * ------------------------------------------------------------------------- */

/* Computes head projection and returns greedy argmax token:
 * If out_logits is non-NULL, writes full vocab float32 logits.
 * Stage A materializes binary32 outputs for requantization. Stage B retains
 * signed Q6 scores for integer winner selection even when diagnostic logits
 * are requested. Overflow returns a status and UINT32_MAX, never a token. */
t64_status t64_head_stage_a(
    const t64_mat *head_a,
    const t64_quant *q,
    float *out_f32,
    unsigned out_count
);

t64_status t64_head_stage_b(
    const t64_mat *emb,
    const t64_quant *q,
    float *out_logits,          /* Optional, length 8192 */
    unsigned vocab_size,
    uint32_t *out_token
);

/* Compatibility entry point for existing host/ROM callers: returns token ID
 * or -1 on any checked failure. New code should use t64_head_stage_b. */
int t64_head_argmax(const t64_mat *emb, const t64_quant *q,
                    float *out_logits, unsigned vocab_size);
uint32_t t64_argmax_q6(const int32_t *scores, unsigned count);

/* Deterministic router arithmetic for the host reference. expf is the
 * versioned host-libm exponential implementation; see t64_math_version(). */
const char *t64_math_version(void);
t64_status t64_router_logits(const float *input, const float *weights,
                             unsigned experts, unsigned width, float *logits);
t64_status t64_router_softmax(const float *logits, unsigned experts,
                              float *probabilities, uint32_t *out_expert,
                              float *out_raw_gate);

/* -------------------------------------------------------------------------
 * Kernel 7: INT8 KV Store
 * ------------------------------------------------------------------------- */

/* Quantizes per-token K and V vectors to INT8 (+-127) and stores them into
 * the planar strided K bank and linear V bank:
 * K: [pos/8][dim64][pos%8]
 * V: [pos][dim64] */
/* ctx must be a nonzero multiple of eight; all banks must hold kv_heads
 * times ctx positions. Returns false without writing for invalid geometry. */
bool t64_kv_store_ctx(const float *k, const float *v, unsigned kv_heads,
                      unsigned head_dim, unsigned ctx, unsigned pos,
                      int8_t *kc_bank, float *ks_table,
                      int8_t *vc_bank, float *vs_table);

/* Legacy 128-position interface. */
void t64_kv_store(
    const float *k,             /* [kv_heads * head_dim] */
    const float *v,             /* [kv_heads * head_dim] */
    unsigned kv_heads,          /* 2 */
    unsigned head_dim,          /* 64 */
    unsigned pos,               /* active token position */
    int8_t *kc_bank,            /* K cache buffer */
    float *ks_table,            /* K scales buffer */
    int8_t *vc_bank,            /* V cache buffer */
    float *vs_table             /* V scales buffer */
);

/* -------------------------------------------------------------------------
 * Utility & Checksum Functions
 * ------------------------------------------------------------------------- */
uint32_t t64_crc32(uint32_t crc, const void *buf, size_t len);
uint32_t t64_crc32_be_floats(const float *x, unsigned n);

#ifdef __cplusplus
}
#endif

#endif /* T64_KERNELS_H */
