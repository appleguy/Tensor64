#ifndef T64_E2E_CORE_H
#define T64_E2E_CORE_H
/* Portable e2e decoder core (host + N64). Arithmetic contract is bit-identical to
 * experiments/t64_quality/e2e_decoder_v1/sim_e2e_v1.py: exact integer GEMV/attention dots,
 * single IEEE binary32 ops elsewhere, deterministic exp. Build with -ffp-contract=off. */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Shape knobs (config-only retargeting; defaults are the trained L30 decoder). Must match the weights blob. */
#ifndef E_F_CFG
#define E_F_CFG 1024
#endif
#ifndef E_LOOPS_CFG
#define E_LOOPS_CFG 4
#endif
#ifndef E_D_CFG
#define E_D_CFG 512 /* residual width; attention width is E_NH*E_HD */
#endif
#ifndef E_NH_CFG
#define E_NH_CFG 8
#endif
#ifndef E_NKV_CFG
#define E_NKV_CFG 2
#endif
#ifndef E_HD_CFG
#define E_HD_CFG 64
#endif
#ifndef E_LAYERS_CFG
#define E_LAYERS_CFG 3
#endif
#if E_D_CFG != 256 && E_D_CFG != 512 && E_D_CFG != 640
#error "E_D_CFG must be 256, 512 or 640"
#endif
#if E_HD_CFG != 64 || E_NH_CFG < 1 || E_NKV_CFG < 1 || E_NH_CFG % E_NKV_CFG != 0
#error "unsupported attention head geometry"
#endif
#if E_LAYERS_CFG < 1
#error "E_LAYERS_CFG must be positive"
#endif
#ifndef E_CTX_CFG
#define E_CTX_CFG 128
#endif
#if E_CTX_CFG != 128 && E_CTX_CFG != 256
#error "E_CTX_CFG must be 128 or 256"
#endif
#ifndef E_EXACT_KV_F32_CFG
#define E_EXACT_KV_F32_CFG 0
#endif
#if E_EXACT_KV_F32_CFG != 0 && E_EXACT_KV_F32_CFG != 1
#error "E_EXACT_KV_F32_CFG must be 0 or 1"
#endif
#ifndef E_KV_SPILL_CFG
#define E_KV_SPILL_CFG 0
#endif
#if E_KV_SPILL_CFG != 0 && E_KV_SPILL_CFG != 1
#error "E_KV_SPILL_CFG must be 0 or 1"
#endif
#if E_KV_SPILL_CFG && !E_EXACT_KV_F32_CFG
#error "E_KV_SPILL_CFG requires exact FP32 KV"
#endif
#ifndef E_ENABLE_ASSET_STREAMING_CFG
#define E_ENABLE_ASSET_STREAMING_CFG 0
#endif
#if E_ENABLE_ASSET_STREAMING_CFG != 0 && E_ENABLE_ASSET_STREAMING_CFG != 1
#error "E_ENABLE_ASSET_STREAMING_CFG must be 0 or 1"
#endif
enum { E_D = E_D_CFG, E_QD = E_NH_CFG * E_HD_CFG, E_EM = 512, E_F = E_F_CFG,
       E_NH = E_NH_CFG, E_NKV = E_NKV_CFG, E_HD = E_HD_CFG, E_CTX = E_CTX_CFG,
       E_VOCAB = 8192, E_LAYERS = E_LAYERS_CFG, E_LOOPS = E_LOOPS_CFG,
       E_STEPS = E_LAYERS_CFG * E_LOOPS_CFG, E_NMAT = 7, E_ENGRAM_DIM = (E_D_CFG > 512 ? E_D_CFG : 512),
       E_MAXCOLS = (E_F_CFG > E_D_CFG ? E_F_CFG : E_D_CFG) };
#define E_STREAM_MAX_ELEMS_CFG \
    (((E_F_CFG * E_D_CFG) > (E_NH_CFG * E_HD_CFG * E_D_CFG)) ? \
      (E_F_CFG * E_D_CFG) : (E_NH_CFG * E_HD_CFG * E_D_CFG))
enum { E_STREAM_BLOB_BYTES = E_STREAM_MAX_ELEMS_CFG / 2 + E_STREAM_MAX_ELEMS_CFG / 256 + 16 };
#if E_D_CFG == 640
#define E_SQRT_D 25.298221281347036f /* sqrtf(640.0f) */
#elif E_D_CFG == 256
#define E_SQRT_D 16.0f /* sqrtf(256.0f) */
#else
#define E_SQRT_D 22.627416997969522f /* sqrtf(512.0f) */
#endif
enum { M_WQ, M_WK, M_WV, M_WO, M_WG, M_WU, M_WD };

typedef bool (*e_asset_read_fn)(void *ctx, uint32_t offset, void *dst, size_t bytes);
typedef bool (*e_asset_prefetch_fn)(void *ctx, uint32_t offset, void *dst, size_t bytes);
typedef struct { e_asset_read_fn read; e_asset_prefetch_fn prefetch; void *ctx; uint32_t bytes; } e_asset_source;
typedef struct { uint32_t data_offset, data_bytes; } e_stream_mat;
typedef struct { unsigned rows, cols; const uint8_t *codes, *scales; unsigned scale_exp; } e_mat;
#define E_MAT_STREAMED_FLAG 0x80000000u
typedef struct {
    bool is_v2;
    float rms_norm_eps;
    e_mat w[E_LAYERS][E_NMAT];
    e_mat emb;
    e_mat head_a, head_b;
    e_mat engram_k_proj, engram_v_proj;
    e_asset_source streamed_asset;
    e_stream_mat stream_mats[E_LAYERS][E_NMAT];
    float attn_norm[E_LAYERS][E_D], ffn_norm[E_LAYERS][E_D], final_norm[E_D], step_embed[E_STEPS][E_D];
    float rope_cos[E_CTX][32], rope_sin[E_CTX][32];
    float engram_h_norm[E_D], engram_k_norm[E_D];
    const uint8_t *engram_tables[8];
    uint32_t engram_cart_addr[8];
} e_model;

typedef struct { int16_t act[E_MAXCOLS] __attribute__((aligned(16))); int32_t sums[(E_MAXCOLS + 63) / 64]; float scale; } e_quant;

#if E_KV_SPILL_CFG
typedef bool (*e_kv_read_layer_fn)(void *ctx, unsigned layer, unsigned positions,
                                   float *keys, float *values);
typedef bool (*e_kv_write_token_fn)(void *ctx, unsigned layer, unsigned position,
                                    const float *key, const float *value);
#endif

/* Move the small nonnegative Q15 scale exponent onto RSP operands: doubling
 * both activation codes and signed group sums is algebraically identical to
 * doubling each dot product before the existing per-group floor. */
static inline bool e_quant_exp_inputs(const e_quant *q, unsigned cols, unsigned scale_exp,
                                      int16_t *scaled_act, int32_t *scaled_sums,
                                      const int16_t **act_out, const int32_t **sums_out) {
    if (!q || !act_out || !sums_out || !cols || cols > E_MAXCOLS || (cols & 63u) || scale_exp > 1)
        return false;
    *act_out = q->act;
    *sums_out = q->sums;
    if (!scale_exp) return true;
    if (!scaled_act || !scaled_sums) return false;
    for (unsigned i = 0; i < cols; ++i) {
        int32_t value = (int32_t)q->act[i] * 2;
        if (value < INT16_MIN || value > INT16_MAX) return false;
        scaled_act[i] = (int16_t)value;
    }
    for (unsigned g = 0; g < cols / 64; ++g) {
        int64_t value = (int64_t)q->sums[g] * 2;
        if (value < INT32_MIN || value > INT32_MAX) return false;
        scaled_sums[g] = (int32_t)value;
    }
    *act_out = scaled_act;
    *sums_out = scaled_sums;
    return true;
}

/* Profiling stages (ticks accumulated by e_step when clock != NULL). */
enum { S_EMBED, S_NORM, S_QUANT, S_GEMV, S_EPI, S_ROPE, S_KVSTORE, S_AQUANT, S_AKEY, S_ASOFT, S_AVAL, S_AFIN,
       S_ACT, S_HEAD, S_ARGMAX, S_ENGRAM, S_NSTAGE };
extern const char *const e_stage_names[S_NSTAGE];

typedef struct e_backend {
    void *ctx;
    /* act already quantized (q); out_q6[rows] receives sum over tiles of floor(dot*Q15/512). */
    bool (*gemv)(void *ctx, const e_mat *m, const e_quant *q, int32_t *out_q6);
    /* qcodes[E_NH][E_HD] int16 -> dots[E_NH][E_CTX] int32 (GQA ratio E_NH/E_NKV). */
    bool (*key_dots)(void *ctx, unsigned layer, const int16_t *qcodes, int32_t *dots);
    /* wcodes[E_NH][E_CTX] int16 -> dots[E_NH][E_HD] int32. */
    bool (*value_dots)(void *ctx, unsigned layer, const int16_t *wcodes, int32_t *dots);
    /* Called after the CPU wrote RSP-visible memory (cache writeback on N64; NULL on host). */
    void (*sync_out)(void *ctx, const void *ptr, size_t bytes);
    /* Optional DMA read from cartridge for Engram rows: NULL on host */
    void (*cart_read)(void *ctx, void *dst, uint32_t cart_addr, size_t bytes);
} e_backend;

typedef struct {
    float x[E_D], n[E_D], q[E_QD], k[E_NKV * E_HD], v[E_NKV * E_HD], a[E_QD], o[E_D], gate[E_F], up[E_F], ff[E_F], down[E_D];
    float logits[E_VOCAB];
    int32_t q6[E_VOCAB];
#if E_ENABLE_ASSET_STREAMING_CFG
    uint8_t stream_blob[2][E_STREAM_BLOB_BYTES] __attribute__((aligned(64)));
    unsigned stream_slot;
#endif
    e_quant quant __attribute__((aligned(16)));
#if !E_EXACT_KV_F32_CFG
    int16_t qcodes[E_NH * E_HD] __attribute__((aligned(16))), wcodes[E_NH * E_CTX] __attribute__((aligned(16)));
    float qscale[E_NH], wscale[E_NH];
    int32_t kdots[E_NH * E_CTX], vdots[E_NH * E_HD];
    /* K bank per (layer,kvh): [pos/8][dim64][pos%8]; V bank: [pos][dim64]. */
    int8_t kc[E_LAYERS][E_NKV][E_CTX * E_HD] __attribute__((aligned(16)));
    int8_t vc[E_LAYERS][E_NKV][E_CTX * E_HD] __attribute__((aligned(16)));
    float ks[E_LAYERS][E_NKV][E_CTX], vs[E_LAYERS][E_NKV][E_CTX];
#endif
#if E_EXACT_KV_F32_CFG
#if E_KV_SPILL_CFG
    float kc_f32[E_NKV][E_CTX * E_HD];
    float vc_f32[E_NKV][E_CTX * E_HD];
    e_kv_read_layer_fn kv_read_layer;
    e_kv_write_token_fn kv_write_token;
    void *kv_ctx;
#else
    float kc_f32[E_LAYERS][E_NKV][E_CTX * E_HD];
    float vc_f32[E_LAYERS][E_NKV][E_CTX * E_HD];
#endif
#endif
    unsigned pos;
    uint32_t (*clock)(void);
    uint64_t ticks[S_NSTAGE]; /* accumulated wrap-safe deltas of the 32-bit clock */
    /* V2 Engram and factorized head state */
    uint32_t tokens[E_CTX];
    bool engram_prefetched;
    uint8_t engram_prefetch_buf[8 * 80] __attribute__((aligned(16)));
    float engram_mem[E_ENGRAM_DIM] __attribute__((aligned(16)));
    float engram_k[E_D] __attribute__((aligned(16)));
    float engram_v[E_D] __attribute__((aligned(16)));
    float h_mid[128] __attribute__((aligned(16)));
    int32_t q6_mid[128] __attribute__((aligned(16)));
} e_state;

bool e_model_load(e_model *m, const uint8_t *blob, size_t len);
bool e_model_load_monad_stream(e_model *m, const uint8_t header[64], size_t len,
                               e_asset_read_fn read_asset, e_asset_prefetch_fn prefetch,
                               void *asset_ctx,
                               uint8_t *embedding_storage, size_t embedding_storage_bytes);
bool e_model_set_rms_norm_eps(e_model *m, float eps);
void e_model_set_engram_tables(e_model *m, const uint8_t *blob, uint32_t cart_base);
void e_state_reset(e_state *s);
int e_code(const e_mat *m, unsigned r, unsigned c);
unsigned e_scale_q15(const e_mat *m, unsigned r, unsigned g);
extern const e_backend e_cpu_backend;
/* Issue asynchronous prefetch of Engram rows for next_token. Overlaps compute until next e_step. */
void e_engram_prefetch(const e_model *m, e_state *s, unsigned next_token, const e_backend *be);
/* Returns argmax token (>=0) when want_logits, 0 when not, -1 on numeric/range error. */
int e_step(const e_model *m, e_state *s, const e_backend *be, unsigned token, bool want_logits);
uint32_t e_crc32_be_floats(const float *x, unsigned n);
uint32_t e_crc32(uint32_t crc, const void *p, size_t n); /* crc starts at 0 */
float e_expf(float x);
#endif
