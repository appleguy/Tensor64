#include "e2e_core.h"
#include "../kernels/t64_kernels.h"
#include "../kernels/gemv_i4.c"
#include "../kernels/norm_quant.c"
#include "../kernels/swiglu.c"
#include "../kernels/rope.c"
#include "../kernels/attn_gqa.c"
#include "../kernels/head_argmax.c"
#include "../kernels/kv_store.c"
#include "../kernels/utils.c"
#include <math.h>
#include <string.h>
#include <stdio.h>

const char *const e_stage_names[S_NSTAGE] = {"embed", "norm", "quant", "gemv", "epilogue", "rope", "kvstore",
    "aquant", "akey", "asoft", "aval", "afin", "act", "head", "argmax", "engram"};

static uint32_t rd32(const uint8_t *p) { return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3]; }
static float rdf(const uint8_t *p) { uint32_t u = rd32(p); float f; memcpy(&f, &u, 4); return f; }

enum { N_ENTRIES_V1 = E_LAYERS * E_NMAT * 2 + 8, N_ENTRIES_V2 = E_LAYERS * E_NMAT * 2 + 18 };
static const unsigned MROWS[E_NMAT] = {E_QD, E_NKV * E_HD, E_NKV * E_HD, E_D, E_F, E_F, E_D};
static const unsigned MCOLS[E_NMAT] = {E_D, E_D, E_D, E_QD, E_D, E_D, E_F};

static bool monad_take(const uint8_t **cursor, const uint8_t *end, size_t n,
                       const uint8_t **out) {
    if (!cursor || !*cursor || !end || !out || *cursor > end || (size_t)(end - *cursor) < n)
        return false;
    *out = *cursor;
    *cursor += n;
    return true;
}

static bool monad_matrix(const uint8_t **cursor, const uint8_t *end, e_mat *m,
                         unsigned rows, unsigned cols) {
    const uint8_t *exponent, *codes, *scales;
    if (!m || rows % 8 || cols % 64 ||
        !monad_take(cursor, end, 1, &exponent) || *exponent > 30 ||
        !monad_take(cursor, end, (size_t)rows * cols / 2, &codes) ||
        !monad_take(cursor, end, (size_t)(rows / 8) * (cols / 64) * 2, &scales)) return false;
    m->rows = rows;
    m->cols = cols;
    m->codes = codes;
    m->scales = scales;
    m->scale_exp = *exponent;
    return true;
}

static bool monad_norm(const uint8_t **cursor, const uint8_t *end, float *out,
                       unsigned count) {
    const uint8_t *bytes;
    if (!out || !monad_take(cursor, end, (size_t)count * 4, &bytes)) return false;
    for (unsigned i = 0; i < count; ++i) {
        out[i] = rdf(bytes + (size_t)i * 4);
        if (!isfinite(out[i])) return false;
    }
    return true;
}

/* Direct view of the trained, sequential T64MON1 pack; matrix bytes stay in
 * caller-owned storage while the small BE norm vectors are decoded in place. */
static bool e_model_load_monad(e_model *m, const uint8_t *b, size_t len) {
    static const uint8_t magic[8] = {'T','6','4','M','O','N','1',0};
    const uint8_t *cursor, *end;
    if (!m || !b || len < 64 || memcmp(b, magic, sizeof(magic)) != 0 ||
        rd32(b + 8) != 1 || rd32(b + 12) != E_LAYERS || rd32(b + 16) != E_VOCAB ||
        rd32(b + 20) != E_D || rd32(b + 24) != E_NH || rd32(b + 28) != E_NKV ||
        rd32(b + 32) != E_F || rd32(b + 36) < E_CTX || rd32(b + 36) > 2048 ||
        rd32(b + 40) != E_HD || rd32(b + 44) != 1 || rd32(b + 56) != 1 ||
        rd32(b + 60) != 1 + E_LAYERS * E_NMAT) return false;
    m->rms_norm_eps = rdf(b + 48);
    float rope_theta = rdf(b + 52);
    if (!isfinite(m->rms_norm_eps) || m->rms_norm_eps <= 0.0f ||
        !isfinite(rope_theta) || rope_theta <= 0.0f) return false;
    m->is_v2 = false;
    memset(m->step_embed, 0, sizeof(m->step_embed));
    cursor = b + 64;
    end = b + len;
    if (!monad_matrix(&cursor, end, &m->emb, E_VOCAB, E_D)) return false;
    for (unsigned l = 0; l < E_LAYERS; ++l) {
        if (!monad_norm(&cursor, end, m->attn_norm[l], E_D)) return false;
        for (unsigned k = 0; k < E_NMAT; ++k) {
            if (k == M_WG) {
                if (!monad_norm(&cursor, end, m->ffn_norm[l], E_D)) return false;
            }
            if (!monad_matrix(&cursor, end, &m->w[l][k], MROWS[k], MCOLS[k])) return false;
        }
    }
    if (!monad_norm(&cursor, end, m->final_norm, E_D) || cursor != end) return false;
    for (unsigned p = 0; p < E_CTX; ++p) {
        for (unsigned j = 0; j < E_HD / 2; ++j) {
            float inv = 1.0f / powf(rope_theta, (float)(2 * j) / (float)E_HD);
            float angle = (float)p * inv;
            m->rope_cos[p][j] = cosf(angle);
            m->rope_sin[p][j] = sinf(angle);
        }
    }
    return true;
}

#if E_ENABLE_ASSET_STREAMING_CFG
static bool monad_stream_span(size_t off, size_t n, size_t len) {
    return off <= len && n <= len - off && off <= UINT32_MAX && n <= UINT32_MAX - off;
}

static bool monad_stream_matrix(e_mat *m, size_t *cursor, size_t len,
                                e_asset_read_fn read_asset, void *ctx,
                                e_asset_source *source,
                                e_stream_mat *stream_mat,
                                unsigned rows, unsigned cols,
                                uint8_t *resident, size_t resident_bytes) {
    uint8_t exponent = 0;
    size_t codes_bytes = (size_t)rows * cols / 2;
    size_t scales_bytes = (size_t)(rows / 8) * (cols / 64) * 2;
    size_t payload_bytes = codes_bytes + scales_bytes;
    if (!m || !cursor || !read_asset || rows % 8 || cols % 64 ||
        !monad_stream_span(*cursor, 1 + payload_bytes, len)) return false;
    if (resident && (!read_asset(ctx, (uint32_t)*cursor, &exponent, 1) || exponent > 30)) return false;
    m->rows = rows;
    m->cols = cols;
    if (resident) {
        if (resident_bytes < payload_bytes ||
            !read_asset(ctx, (uint32_t)(*cursor + 1), resident, payload_bytes)) return false;
        m->codes = resident;
        m->scales = resident + codes_bytes;
        m->scale_exp = exponent;
    } else {
        if (!source || !stream_mat || *cursor >= UINT32_MAX) return false;
        stream_mat->data_offset = (uint32_t)*cursor;
        stream_mat->data_bytes = (uint32_t)(1 + payload_bytes);
        m->codes = (const uint8_t *)stream_mat;
        m->scales = (const uint8_t *)source;
        m->scale_exp = E_MAT_STREAMED_FLAG;
    }
    *cursor += 1 + payload_bytes;
    return true;
}

static bool monad_stream_norm(size_t *cursor, size_t len, e_asset_read_fn read_asset,
                              void *ctx, float *out, unsigned count) {
    uint8_t bytes[E_D * 4];
    size_t n = (size_t)count * 4;
    if (!cursor || !read_asset || !out || count > E_D || !monad_stream_span(*cursor, n, len) ||
        !read_asset(ctx, (uint32_t)*cursor, bytes, n)) return false;
    for (unsigned i = 0; i < count; ++i) {
        out[i] = rdf(bytes + (size_t)i * 4);
        if (!isfinite(out[i])) return false;
    }
    *cursor += n;
    return true;
}

bool e_model_load_monad_stream(e_model *m, const uint8_t header[64], size_t len,
                               e_asset_read_fn read_asset, e_asset_prefetch_fn prefetch,
                               void *asset_ctx,
                               uint8_t *embedding_storage, size_t embedding_storage_bytes) {
    static const uint8_t magic[8] = {'T','6','4','M','O','N','1',0};
    if (!m || !header || !read_asset || !embedding_storage || len < 64 || len > UINT32_MAX ||
        embedding_storage_bytes < (size_t)E_VOCAB * E_D / 2 +
                                  (size_t)(E_VOCAB / 8) * (E_D / 64) * 2 ||
        memcmp(header, magic, sizeof(magic)) != 0 || rd32(header + 8) != 1 ||
        rd32(header + 12) != E_LAYERS || rd32(header + 16) != E_VOCAB ||
        rd32(header + 20) != E_D || rd32(header + 24) != E_NH ||
        rd32(header + 28) != E_NKV || rd32(header + 32) != E_F ||
        rd32(header + 36) < E_CTX || rd32(header + 36) > 2048 ||
        rd32(header + 40) != E_HD || rd32(header + 44) != 1 ||
        rd32(header + 56) != 1 || rd32(header + 60) != 1 + E_LAYERS * E_NMAT) return false;
    memset(m, 0, sizeof(*m));
    m->rms_norm_eps = rdf(header + 48);
    float rope_theta = rdf(header + 52);
    if (!isfinite(m->rms_norm_eps) || m->rms_norm_eps <= 0.0f ||
        !isfinite(rope_theta) || rope_theta <= 0.0f) return false;
    size_t cursor = 64;
    m->streamed_asset = (e_asset_source){read_asset, prefetch, asset_ctx, (uint32_t)len};
    size_t embedding_bytes = (size_t)E_VOCAB * E_D / 2 +
                             (size_t)(E_VOCAB / 8) * (E_D / 64) * 2;
    if (!monad_stream_matrix(&m->emb, &cursor, len, read_asset, asset_ctx,
                             &m->streamed_asset, NULL,
                             E_VOCAB, E_D, embedding_storage, embedding_bytes)) return false;
    for (unsigned l = 0; l < E_LAYERS; ++l) {
        if (!monad_stream_norm(&cursor, len, read_asset, asset_ctx, m->attn_norm[l], E_D)) return false;
        for (unsigned k = 0; k < E_NMAT; ++k) {
            if (k == M_WG &&
                !monad_stream_norm(&cursor, len, read_asset, asset_ctx, m->ffn_norm[l], E_D)) return false;
            if (!monad_stream_matrix(&m->w[l][k], &cursor, len, read_asset, asset_ctx,
                                    &m->streamed_asset, &m->stream_mats[l][k],
                                    MROWS[k], MCOLS[k], NULL, 0)) return false;
        }
    }
    if (!monad_stream_norm(&cursor, len, read_asset, asset_ctx, m->final_norm, E_D) || cursor != len)
        return false;
    for (unsigned p = 0; p < E_CTX; ++p) {
        for (unsigned j = 0; j < E_HD / 2; ++j) {
            float inv = 1.0f / powf(rope_theta, (float)(2 * j) / (float)E_HD);
            float angle = (float)p * inv;
            m->rope_cos[p][j] = cosf(angle);
            m->rope_sin[p][j] = sinf(angle);
        }
    }
    return true;
}
#else
bool e_model_load_monad_stream(e_model *m, const uint8_t header[64], size_t len,
                               e_asset_read_fn read_asset, e_asset_prefetch_fn prefetch,
                               void *asset_ctx,
                               uint8_t *embedding_storage, size_t embedding_storage_bytes) {
    (void)m; (void)header; (void)len; (void)read_asset; (void)prefetch; (void)asset_ctx;
    (void)embedding_storage; (void)embedding_storage_bytes;
    return false;
}
#endif

bool e_model_load(e_model *m, const uint8_t *b, size_t len) {
    if (!m || !b || len < 1024) return false;
    memset(m, 0, sizeof(*m));
    if (len >= 8 && memcmp(b, "T64MON1\0", 8) == 0) return e_model_load_monad(m, b, len);
    bool is_v1 = (memcmp(b, "T64E2E01", 8) == 0 && rd32(b + 8) == N_ENTRIES_V1);
    bool is_v2 = (memcmp(b, "T64E2E02", 8) == 0 && rd32(b + 8) == N_ENTRIES_V2);
    if (!is_v1 && !is_v2) return false;
    unsigned n_ent = is_v2 ? N_ENTRIES_V2 : N_ENTRIES_V1;
    m->is_v2 = is_v2;
    m->rms_norm_eps = 1e-6f;
    uint32_t off[N_ENTRIES_V2], sz[N_ENTRIES_V2];
    for (unsigned i = 0; i < n_ent; i++) {
        off[i] = rd32(b + 16 + 8 * i); sz[i] = rd32(b + 20 + 8 * i);
        if ((size_t)off[i] + sz[i] > len || (off[i] & 15)) return false;
    }
    unsigned e = 0;
    for (unsigned l = 0; l < E_LAYERS; l++)
        for (unsigned k = 0; k < E_NMAT; k++) {
            e_mat *w = &m->w[l][k];
            w->rows = MROWS[k]; w->cols = MCOLS[k];
            w->scale_exp = 0;
            if (sz[e] != w->rows * w->cols / 2 || sz[e + 1] != w->rows * w->cols / 256) return false;
            w->codes = b + off[e]; w->scales = b + off[e + 1]; e += 2;
        }
    m->emb.rows = E_VOCAB; m->emb.cols = E_D;
    m->emb.scale_exp = 0;
    if (sz[e] != E_VOCAB * E_D / 2 || sz[e + 1] != E_VOCAB * E_D / 256) return false;
    m->emb.codes = b + off[e]; m->emb.scales = b + off[e + 1]; e += 2;

    if (is_v2) {
        m->head_a.rows = 128; m->head_a.cols = E_D;
        m->head_a.scale_exp = 0;
        if (sz[e] != 128 * E_D / 2 || sz[e + 1] != 128 * E_D / 256) return false;
        m->head_a.codes = b + off[e]; m->head_a.scales = b + off[e + 1]; e += 2;

        m->head_b.rows = E_VOCAB; m->head_b.cols = 128;
        m->head_b.scale_exp = 0;
        if (sz[e] != E_VOCAB * 128 / 2 || sz[e + 1] != E_VOCAB * 128 / 256) return false;
        m->head_b.codes = b + off[e]; m->head_b.scales = b + off[e + 1]; e += 2;

        m->engram_k_proj.rows = E_D; m->engram_k_proj.cols = E_EM;
        m->engram_k_proj.scale_exp = 0;
        if (sz[e] != E_D * E_EM / 2 || sz[e + 1] != E_D * E_EM / 256) return false;
        m->engram_k_proj.codes = b + off[e]; m->engram_k_proj.scales = b + off[e + 1]; e += 2;

        m->engram_v_proj.rows = E_D; m->engram_v_proj.cols = E_EM;
        m->engram_v_proj.scale_exp = 0;
        if (sz[e] != E_D * E_EM / 2 || sz[e + 1] != E_D * E_EM / 256) return false;
        m->engram_v_proj.codes = b + off[e]; m->engram_v_proj.scales = b + off[e + 1]; e += 2;
    }

    const struct { void *dst; unsigned n; } f[8] = {
        {m->attn_norm, E_LAYERS * E_D}, {m->ffn_norm, E_LAYERS * E_D},
        {m->final_norm, E_D}, {m->step_embed, E_STEPS * E_D},
        {m->rope_cos, E_CTX * 32}, {m->rope_sin, E_CTX * 32},
        {m->engram_h_norm, E_D}, {m->engram_k_norm, E_D}
    };
    unsigned n_floats = is_v2 ? 8 : 6;
    for (unsigned i = 0; i < n_floats; i++, e++) {
        if (sz[e] != f[i].n * 4) return false;
        float *d = f[i].dst;
        for (unsigned j = 0; j < f[i].n; j++) d[j] = rdf(b + off[e] + 4 * j);
    }
    return true;
}

bool e_model_set_rms_norm_eps(e_model *m, float eps) {
    if (m == NULL || !isfinite(eps) || eps <= 0.0f) return false;
    m->rms_norm_eps = eps;
    return true;
}

void e_model_set_engram_tables(e_model *m, const uint8_t *blob, uint32_t cart_base) {
    static const uint32_t rows[8] = {98317, 98317, 98317, 98317, 163841, 163841, 163841, 163841};
    uint32_t off = 256;
    for (int i = 0; i < 8; i++) {
        if (blob) m->engram_tables[i] = blob + off;
        if (cart_base) m->engram_cart_addr[i] = cart_base + off;
        off += rows[i] * 66;
    }
}

int e_code(const e_mat *m, unsigned r, unsigned c) {
    return t64_mat_get_code((const t64_mat *)m, r, c);
}
unsigned e_scale_q15(const e_mat *m, unsigned r, unsigned g) {
    return t64_mat_get_scale_q15((const t64_mat *)m, r, g);
}

void e_state_reset(e_state *s) {
    uint32_t (*clk)(void) = s->clock;
    memset(s, 0, sizeof(*s));
    s->clock = clk;
}

static bool cpu_gemv(void *ctx, const e_mat *m, const e_quant *q, int32_t *out) {
    (void)ctx;
    t64_quant tq = {(int16_t *)q->act, (int32_t *)q->sums, q->scale, m->cols};
    return t64_gemv_i4_q6_exp((const t64_mat *)m, &tq, m->scale_exp, out);
}
#if !E_EXACT_KV_F32_CFG
/* CPU backend: ctx NULL means the e_state (it owns the KV banks). */
static bool cpu_key(void *ctx, unsigned l, const int16_t *qc, int32_t *dots) {
    const e_state *s = ctx;
    for (unsigned h = 0; h < E_NH; h++) {
        const int8_t *k = s->kc[l][h / (E_NH / E_NKV)];
        for (unsigned t = 0; t < E_CTX; t++) {
            int64_t sum = 0;
            for (unsigned d = 0; d < E_HD; d++) sum += (int64_t)k[((t >> 3) * E_HD + d) * 8 + (t & 7)] * qc[h * E_HD + d];
            if (sum < INT32_MIN || sum > INT32_MAX) return false;
            dots[h * E_CTX + t] = (int32_t)sum;
        }
    }
    return true;
}
static bool cpu_val(void *ctx, unsigned l, const int16_t *wc, int32_t *dots) {
    const e_state *s = ctx;
    for (unsigned h = 0; h < E_NH; h++) {
        const int8_t *v = s->vc[l][h / (E_NH / E_NKV)];
        for (unsigned d = 0; d < E_HD; d++) {
            int64_t sum = 0;
            for (unsigned t = 0; t < E_CTX; t++) sum += (int64_t)v[t * E_HD + d] * wc[h * E_CTX + t];
            if (sum < INT32_MIN || sum > INT32_MAX) return false;
            dots[h * E_HD + d] = (int32_t)sum;
        }
    }
    return true;
}
const e_backend e_cpu_backend = {NULL, cpu_gemv, cpu_key, cpu_val, NULL, NULL};
#else
const e_backend e_cpu_backend = {NULL, cpu_gemv, NULL, NULL, NULL, NULL};
#endif
/* ctx for the CPU backend is the e_state; callers use e_backend_cpu_for(). */

/* ---- deterministic exp (mirrors sim exp_f32) ---- */
float e_expf(float x) {
    return t64_expf(x);
}

uint32_t e_crc32(uint32_t crc, const void *p, size_t n) {
    return t64_crc32(crc, p, n);
}
uint32_t e_crc32_be_floats(const float *x, unsigned n) {
    return t64_crc32_be_floats(x, n);
}

/* ---- decoder ---- */
#define TICK(st, stage, ...) do { uint32_t t0_ = (st)->clock ? (st)->clock() : 0; __VA_ARGS__; if ((st)->clock) (st)->ticks[stage] += (uint32_t)((st)->clock() - t0_); } while (0)

static void rms_norm(const float *x, const float *g, float *y, float eps) {
    t64_rmsnorm_eps(x, g, E_D, eps, y);
}

static bool quantize(const float *x, unsigned cols, e_quant *q) {
    t64_quant tq = {q->act, q->sums, 0.0f, cols};
    bool ok = t64_quantize_act(x, cols, &tq);
    q->scale = tq.scale;
    return ok;
}

static bool gemv_with_quant(e_state *s, const e_backend *be, const e_mat *m, const e_quant *q,
                            float *out, const e_mat *next) {
#if !E_ENABLE_ASSET_STREAMING_CFG
    (void)next;
#endif
    bool ok = true;
    e_mat loaded = *m;
    if (m->scale_exp & E_MAT_STREAMED_FLAG) {
#if E_ENABLE_ASSET_STREAMING_CFG
        size_t codes_bytes = (size_t)m->rows * m->cols / 2;
        size_t scales_bytes = (size_t)(m->rows / 8) * (m->cols / 64) * 2;
        size_t matrix_bytes = codes_bytes + scales_bytes;
        size_t payload_bytes = 1 + matrix_bytes;
        const e_stream_mat *stream_mat = (const e_stream_mat *)m->codes;
        const e_asset_source *source = (const e_asset_source *)m->scales;
        unsigned current_slot = s->stream_slot & 1u;
        bool next_pending = false;
        if (!stream_mat || !source || !source->read || payload_bytes > sizeof(s->stream_blob[0]) ||
            stream_mat->data_offset > source->bytes ||
            payload_bytes > source->bytes - stream_mat->data_offset) return false;
        TICK(s, S_GEMV, {
            ok = source->read(source->ctx, stream_mat->data_offset,
                              s->stream_blob[current_slot], payload_bytes);
            if (ok) {
                unsigned loaded_exp = s->stream_blob[current_slot][0];
                if (loaded_exp > 30) ok = false;
                else {
                    memmove(s->stream_blob[current_slot], s->stream_blob[current_slot] + 1,
                            matrix_bytes);
                    loaded.scale_exp = loaded_exp;
                    loaded.codes = s->stream_blob[current_slot];
                    loaded.scales = s->stream_blob[current_slot] + codes_bytes;
                    if (next && (next->scale_exp & E_MAT_STREAMED_FLAG) && source->prefetch) {
                        const e_stream_mat *next_mat = (const e_stream_mat *)next->codes;
                        const e_asset_source *next_source = (const e_asset_source *)next->scales;
                        unsigned next_slot = current_slot ^ 1u;
                        if (!next_mat || next_source != source || !next_mat->data_bytes ||
                            next_mat->data_bytes > sizeof(s->stream_blob[0]) ||
                            next_mat->data_offset > source->bytes ||
                            next_mat->data_bytes > source->bytes - next_mat->data_offset)
                            ok = false;
                        else {
                            ok = source->prefetch(source->ctx, next_mat->data_offset,
                                s->stream_blob[next_slot], next_mat->data_bytes);
                            next_pending = ok;
                        }
                    }
                    if (ok && be->sync_out) be->sync_out(be->ctx, loaded.codes, matrix_bytes);
                    if (ok) ok = be->gemv(be->ctx ? be->ctx : s, &loaded, q, s->q6);
                }
            }
        });
        if (ok && next_pending) s->stream_slot = current_slot ^ 1u;
#else
        return false;
#endif
    } else {
        TICK(s, S_GEMV, ok = be->gemv(be->ctx ? be->ctx : s, &loaded, q, s->q6));
    }
    if (!ok) return false;
    TICK(s, S_EPI, {
        float f = q->scale / 64.0f;
        unsigned r = 0;
        for (; r + 8 <= m->rows; r += 8) {
            float v0 = (float)s->q6[r + 0] * f;
            float v1 = (float)s->q6[r + 1] * f;
            float v2 = (float)s->q6[r + 2] * f;
            float v3 = (float)s->q6[r + 3] * f;
            float v4 = (float)s->q6[r + 4] * f;
            float v5 = (float)s->q6[r + 5] * f;
            float v6 = (float)s->q6[r + 6] * f;
            float v7 = (float)s->q6[r + 7] * f;
            out[r + 0] = v0;
            out[r + 1] = v1;
            out[r + 2] = v2;
            out[r + 3] = v3;
            out[r + 4] = v4;
            out[r + 5] = v5;
            out[r + 6] = v6;
            out[r + 7] = v7;
        }
        for (; r < m->rows; r++) out[r] = (float)s->q6[r] * f;
    });
    return ok;
}

static bool linear(e_state *s, const e_backend *be, const e_mat *m, const float *x,
                   float *out, const e_mat *next) {
    e_quant *q = &s->quant;
    bool ok = true;
    TICK(s, S_QUANT, ok = quantize(x, m->cols, q));
    if (!ok) return false;
    return gemv_with_quant(s, be, m, q, out, next);
}

static void rope(const e_model *m, unsigned pos, float *x, unsigned heads) {
    t64_rope(x, heads, pos, (const float (*)[32])m->rope_cos, (const float (*)[32])m->rope_sin);
}

static bool store_kv(e_state *s, const e_backend *be, unsigned l) {
#if E_EXACT_KV_F32_CFG
    (void)be;
#if E_KV_SPILL_CFG
    if (!s->kv_read_layer || !s->kv_write_token ||
        (s->pos && !s->kv_read_layer(s->kv_ctx, l, s->pos,
                                     &s->kc_f32[0][0], &s->vc_f32[0][0]))) return false;
    for (unsigned h = 0; h < E_NKV; ++h) {
        memcpy(&s->kc_f32[h][s->pos * E_HD], &s->k[h * E_HD], E_HD * sizeof(float));
        memcpy(&s->vc_f32[h][s->pos * E_HD], &s->v[h * E_HD], E_HD * sizeof(float));
    }
    return s->kv_write_token(s->kv_ctx, l, s->pos, s->k, s->v);
#else
    for (unsigned h = 0; h < E_NKV; ++h) {
        memcpy(&s->kc_f32[l][h][s->pos * E_HD], &s->k[h * E_HD], E_HD * sizeof(float));
        memcpy(&s->vc_f32[l][h][s->pos * E_HD], &s->v[h * E_HD], E_HD * sizeof(float));
    }
    return true;
#endif
#else
    if (!t64_kv_store_ctx(s->k, s->v, E_NKV, E_HD, E_CTX, s->pos,
                          (int8_t *)s->kc[l], (float *)s->ks[l],
                          (int8_t *)s->vc[l], (float *)s->vs[l])) return false;
    if (be->sync_out) {
        unsigned p = s->pos;
        for (unsigned h = 0; h < E_NKV; h++) {
            be->sync_out(be->ctx, &s->kc[l][h][(p >> 3) * E_HD * 8], E_HD * 8);
            be->sync_out(be->ctx, &s->vc[l][h][p * E_HD], E_HD);
        }
    }
    return true;
#endif
}

#if E_EXACT_KV_F32_CFG
static bool attention_f32_exact(e_state *s, unsigned l) {
#if E_KV_SPILL_CFG
    (void)l;
#endif
    float scores[E_CTX];
    unsigned n = s->pos + 1;
    for (unsigned h = 0; h < E_NH; ++h) {
        const float *q = &s->q[h * E_HD];
#if E_KV_SPILL_CFG
        const float *keys = s->kc_f32[h / (E_NH / E_NKV)];
#else
        const float *keys = s->kc_f32[l][h / (E_NH / E_NKV)];
#endif
        float max_score = -INFINITY;
        for (unsigned t = 0; t < n; ++t) {
            const float *k = &keys[t * E_HD];
            float dot = 0.0f;
            for (unsigned d = 0; d < E_HD; ++d) dot = dot + q[d] * k[d];
            scores[t] = dot * (1.0f / 8.0f);
            if (scores[t] > max_score) max_score = scores[t];
        }
        float denominator = 0.0f;
        float weighted[E_HD] = {0};
#if E_KV_SPILL_CFG
        const float *values = s->vc_f32[h / (E_NH / E_NKV)];
#else
        const float *values = s->vc_f32[l][h / (E_NH / E_NKV)];
#endif
        for (unsigned t = 0; t < n; ++t) {
            float weight = expf(scores[t] - max_score);
            const float *v = &values[t * E_HD];
            denominator = denominator + weight;
            for (unsigned d = 0; d < E_HD; ++d)
                weighted[d] = weighted[d] + weight * v[d];
        }
        for (unsigned d = 0; d < E_HD; ++d)
            s->a[h * E_HD + d] = weighted[d] / denominator;
    }
    return true;
}
#endif

static bool attention(e_state *s, const e_backend *be, unsigned l) {
#if E_EXACT_KV_F32_CFG
    (void)be;
    return attention_f32_exact(s, l);
#else
    unsigned n = s->pos + 1;
    bool ok = true;
    TICK(s, S_AQUANT, {
        for (unsigned h = 0; h < E_NH && ok; h++) {
            float mx = 1e-8f;
            for (unsigned d = 0; d < E_HD; d++) { float v = s->q[h * E_HD + d]; if (!isfinite(v)) ok = false; float a = fabsf(v); if (a > mx) mx = a; }
            float qs = mx / 8191.0f; s->qscale[h] = qs;
            for (unsigned d = 0; d < E_HD; d++) {
                long c = t64_fast_lrintf(s->q[h * E_HD + d] / qs);
                if (c > 8191) c = 8191;
                if (c < -8191) c = -8191;
                s->qcodes[h * E_HD + d] = (int16_t)c;
            }
        }
        if (be->sync_out) be->sync_out(be->ctx, s->qcodes, sizeof(s->qcodes));
    });
    if (!ok) return false;
    TICK(s, S_AKEY, ok = be->key_dots(be->ctx ? be->ctx : s, l, s->qcodes, s->kdots));
    if (!ok) return false;
    TICK(s, S_ASOFT, {
        for (unsigned h = 0; h < E_NH; h++) {
            const float *ks = s->ks[l][h / (E_NH / E_NKV)], *vs = s->vs[l][h / (E_NH / E_NKV)];
            float sc[E_CTX], mxs = -3.402823466e+38f;
            for (unsigned t = 0; t < n; t++) {
                float v = (float)s->kdots[h * E_CTX + t] * s->qscale[h];
                v = v * ks[t]; v = v * 0.125f;
                sc[t] = v; if (v > mxs) mxs = v;
            }
            float sum = 0.0f;
            for (unsigned t = 0; t < n; t++) { sc[t] = e_expf(sc[t] - mxs); sum = sum + sc[t]; }
            float maxw = 0.0f;
            for (unsigned t = 0; t < n; t++) { float w = (sc[t] / sum) * vs[t]; sc[t] = w; if (w > maxw) maxw = w; }
            float ws = maxw / 32767.0f;
            if (ws < 1e-12f) ws = 1e-12f;
            s->wscale[h] = ws;
            for (unsigned t = 0; t < E_CTX; t++) {
                long c = 0;
                if (t < n) { c = t64_fast_lrintf(sc[t] / ws); if (c < 0) c = 0; if (c > 32767) c = 32767; }
                s->wcodes[h * E_CTX + t] = (int16_t)c;
            }
        }
        if (be->sync_out) be->sync_out(be->ctx, s->wcodes, sizeof(s->wcodes));
    });
    TICK(s, S_AVAL, ok = be->value_dots(be->ctx ? be->ctx : s, l, s->wcodes, s->vdots));
    if (!ok) return false;
    TICK(s, S_AFIN, {
        for (unsigned h = 0; h < E_NH; h++)
            for (unsigned d = 0; d < E_HD; d++) s->a[h * E_HD + d] = (float)s->vdots[h * E_HD + d] * s->wscale[h];
    });
    return true;
#endif
}

static const uint32_t engram_mult_o2[4][3] = {
    { 0xF148CE9BU, 0x7CA7FD45U, 0xAFA582FBU },
    { 0xEFE97E1BU, 0x0BFEC08DU, 0xB00B7A83U },
    { 0x9A798529U, 0xC6661B15U, 0x3C312E63U },
    { 0x5A4B125DU, 0x45AFAF27U, 0xF099C175U },
};
static const uint32_t engram_mult_o3[4][4] = {
    { 0x683CF3FBU, 0xD0340EF9U, 0xBF04DCD5U, 0x655D015BU },
    { 0x43B2A959U, 0x256E625DU, 0x78FE66DFU, 0x85565663U },
    { 0x49E081DBU, 0x2DD96C09U, 0xBFC36509U, 0x054B13F3U },
    { 0xAAD065EDU, 0x0CE4FB15U, 0x450165F3U, 0x3B963767U },
};

static inline uint32_t e_hash_o2(int head, uint32_t t0, uint32_t t1) {
    const uint32_t *m = engram_mult_o2[head];
    uint32_t h = (t0 * m[0]) ^ (t1 * m[1]);
    h ^= (h >> 15);
    h *= m[2];
    h ^= (h >> 13);
    return h % 98317U;
}

static inline uint32_t e_hash_o3(int head, uint32_t t0, uint32_t t1, uint32_t t2) {
    const uint32_t *m = engram_mult_o3[head];
    uint32_t h = (t0 * m[0]) ^ (t1 * m[1]) ^ (t2 * m[2]);
    h ^= (h >> 15);
    h *= m[3];
    h ^= (h >> 13);
    return h % 163841U;
}

static inline float e_fp16_to_fp32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000U)) << 16;
    uint32_t exp  = (h >> 10) & 0x1FU;
    uint32_t mant = h & 0x03FFU;
    if (exp == 0) {
        /* Flush subnormals to zero on MIPS VR4300 to prevent FPU Unimplemented Op exceptions */
        return 0.0f;
    } else if (exp == 31) {
        /* Clamp Inf / NaN to maximum normal FP16 */
        return sign ? -65504.0f : 65504.0f;
    }
    uint32_t u32 = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    float f; memcpy(&f, &u32, sizeof(f));
    return f;
}

void e_engram_prefetch(const e_model *m, e_state *s, unsigned next_token, const e_backend *be) {
    if (!m->is_v2) return;
    uint32_t t0 = s->pos >= 1 ? s->tokens[s->pos - 1] : E_VOCAB;
    uint32_t t1 = next_token;
    uint32_t t_0 = s->pos >= 2 ? s->tokens[s->pos - 2] : E_VOCAB;
    uint32_t t_1 = s->pos >= 1 ? s->tokens[s->pos - 1] : E_VOCAB;
    uint32_t t_2 = next_token;
    uint32_t idx[8];
    idx[0] = e_hash_o2(0, t0, t1);
    idx[1] = e_hash_o2(1, t0, t1);
    idx[2] = e_hash_o2(2, t0, t1);
    idx[3] = e_hash_o2(3, t0, t1);
    idx[4] = e_hash_o3(0, t_0, t_1, t_2);
    idx[5] = e_hash_o3(1, t_0, t_1, t_2);
    idx[6] = e_hash_o3(2, t_0, t_1, t_2);
    idx[7] = e_hash_o3(3, t_0, t_1, t_2);
    for (int i = 0; i < 8; i++) {
        if (m->engram_tables[i]) {
            memcpy(s->engram_prefetch_buf + i * 80, m->engram_tables[i] + idx[i] * 66, 66);
        } else if (be && be->cart_read && m->engram_cart_addr[i]) {
            be->cart_read(be->ctx, s->engram_prefetch_buf + i * 80, m->engram_cart_addr[i] + idx[i] * 66, 66);
        }
    }
    s->engram_prefetched = true;
}

int e_step(const e_model *m, e_state *s, const e_backend *be, unsigned token, bool want_logits) {
    if (token >= E_VOCAB || s->pos >= E_CTX) return -1;
#if E_KV_SPILL_CFG
    if (!s->kv_read_layer || !s->kv_write_token) return -1;
#endif
    s->tokens[s->pos] = token;
    TICK(s, S_EMBED, {
        for (unsigned c = 0; c < E_D; c++) {
            float sc = ldexpf((float)e_scale_q15(&m->emb, token, c / 64) / 32768.0f,
                              (int)m->emb.scale_exp);
            s->x[c] = (float)e_code(&m->emb, token, c) * sc;
        }
    });
#if T64_GATE_PA
extern void t64_gate_pa_mid_token(void);
#endif
    for (unsigned r = 0; r < E_LOOPS; r++)
        for (unsigned l = 0; l < E_LAYERS; l++) {
#if T64_GATE_PA
            if (want_logits && r == 2 && l == 0) {
                t64_gate_pa_mid_token();
            }
#endif
            const e_mat *W = m->w[l];
            const float *se = m->step_embed[r * E_LAYERS + l];
            for (unsigned d = 0; d < E_D; d++) s->x[d] = s->x[d] + se[d];
            bool ok = true;
            t64_quant tq_attn = {s->quant.act, s->quant.sums, 0.0f, E_D};
            TICK(s, S_NORM, ok = t64_norm_quant_eps(s->x, m->attn_norm[l], E_D, m->rms_norm_eps, &tq_attn, s->n));
            s->quant.scale = tq_attn.scale;
            if (!ok) return -1;
            if (!gemv_with_quant(s, be, &W[M_WQ], &s->quant, s->q,
                                 r == 0 ? &W[M_WK] : &W[M_WO])) return -1;
            if (r == 0) {
                if (!gemv_with_quant(s, be, &W[M_WK], &s->quant, s->k, &W[M_WV]) ||
                    !gemv_with_quant(s, be, &W[M_WV], &s->quant, s->v, &W[M_WO])) return -1;
            }
            TICK(s, S_ROPE, { rope(m, s->pos, s->q, E_NH); if (r == 0) rope(m, s->pos, s->k, E_NKV); });
            if (r == 0) TICK(s, S_KVSTORE, store_kv(s, be, l));
            if (!attention(s, be, l)) return -1;
            if (!linear(s, be, &W[M_WO], s->a, s->o, &W[M_WG])) return -1;
            for (unsigned d = 0; d < E_D; d++) s->x[d] = s->x[d] + s->o[d];
            t64_quant tq_ffn = {s->quant.act, s->quant.sums, 0.0f, E_D};
            TICK(s, S_NORM, ok = t64_norm_quant_eps(s->x, m->ffn_norm[l], E_D, m->rms_norm_eps, &tq_ffn, s->n));
            s->quant.scale = tq_ffn.scale;
            if (!ok) return -1;
            if (!gemv_with_quant(s, be, &W[M_WG], &s->quant, s->gate, &W[M_WU]) ||
                !gemv_with_quant(s, be, &W[M_WU], &s->quant, s->up, &W[M_WD])) return -1;
            TICK(s, S_ACT, {
#if E_EXACT_KV_F32_CFG
                for (unsigned d = 0; d < E_F; ++d)
                    s->ff[d] = (s->gate[d] / (1.0f + expf(-s->gate[d]))) * s->up[d];
#else
                t64_swiglu(s->gate, s->up, E_F, s->ff);
#endif
            });
            const e_mat *next_layer = l + 1 < E_LAYERS ? &m->w[l + 1][M_WQ] :
                                      r + 1 < E_LOOPS ? &m->w[0][M_WQ] : NULL;
            if (!linear(s, be, &W[M_WD], s->ff, s->down, next_layer)) return -1;
            TICK(s, S_ACT, t64_vec_add(s->x, s->down, E_D));

            if (m->is_v2 && r == 0 && l == 0) {
                bool eng_ok = true;
                TICK(s, S_ENGRAM, {
                    if (!s->engram_prefetched) {
                        e_engram_prefetch(m, s, s->tokens[s->pos], be);
                    }
                    s->engram_prefetched = false;
                    for (int i = 0; i < 8; i++) {
                        const uint8_t *row = s->engram_prefetch_buf + i * 80;
                        uint16_t sc_u = ((uint16_t)row[64] << 8) | row[65];
                        float sc = e_fp16_to_fp32(sc_u);
                        for (int d = 0; d < 64; d++)
                            s->engram_mem[i * 64 + d] = (float)(int8_t)row[d] * sc;
                    }
                    if (!linear(s, be, &m->engram_k_proj, s->engram_mem, s->engram_k, NULL)) eng_ok = false;
                    if (eng_ok && !linear(s, be, &m->engram_v_proj, s->engram_mem, s->engram_v, NULL)) eng_ok = false;
                    if (eng_ok) {
                        float h_norm_x[E_D], k_norm_k[E_D];
                        rms_norm(s->x, m->engram_h_norm, h_norm_x, m->rms_norm_eps);
                        rms_norm(s->engram_k, m->engram_k_norm, k_norm_k, m->rms_norm_eps);
                        float dot = 0.0f;
                        for (int d = 0; d < E_D; d++) dot += h_norm_x[d] * k_norm_k[d];
                        float scaled = dot / E_SQRT_D;
                        float gate = 1.0f / (1.0f + e_expf(-scaled));
                        for (int d = 0; d < E_D; d++) s->x[d] += gate * s->engram_v[d];
                    }
                });
                if (!eng_ok) return -1;
            }
        }
    s->pos++;
    if (!want_logits) return 0;
    if (m->is_v2) {
        e_quant *q = &s->quant; bool ok = true;
        t64_quant tq_final = {q->act, q->sums, 0.0f, E_D};
        TICK(s, S_NORM, ok = t64_norm_quant_eps(s->x, m->final_norm, E_D, m->rms_norm_eps, &tq_final, s->n));
        q->scale = tq_final.scale;
        if (!ok) return -1;
        TICK(s, S_HEAD, {
            ok = be->gemv(be->ctx ? be->ctx : s, &m->head_a, q, s->q6_mid);
            if (ok) {
                float f_a = q->scale / 64.0f;
                for (unsigned d = 0; d < 128; d++) s->h_mid[d] = (float)s->q6_mid[d] * f_a;
                ok = quantize(s->h_mid, 128, q);
                if (ok) {
                    ok = be->gemv(be->ctx ? be->ctx : s, &m->head_b, q, s->q6);
                }
            }
        });
        if (!ok) return -1;
        int best = 0;
        TICK(s, S_EPI, {
            float f = q->scale / 64.0f;
            int best_q = s->q6[0];
            for (unsigned r = 0; r < E_VOCAB; r += 4) {
                int q0 = s->q6[r + 0];
                int q1 = s->q6[r + 1];
                int q2 = s->q6[r + 2];
                int q3 = s->q6[r + 3];
                s->logits[r + 0] = (float)q0 * f;
                s->logits[r + 1] = (float)q1 * f;
                s->logits[r + 2] = (float)q2 * f;
                s->logits[r + 3] = (float)q3 * f;
                if (q0 > best_q) { best_q = q0; best = (int)(r + 0); }
                if (q1 > best_q) { best_q = q1; best = (int)(r + 1); }
                if (q2 > best_q) { best_q = q2; best = (int)(r + 2); }
                if (q3 > best_q) { best_q = q3; best = (int)(r + 3); }
            }
        });
        return best;
    }
    {
        e_quant *q = &s->quant; bool ok = true;
        t64_quant tq_final = {q->act, q->sums, 0.0f, E_D};
        TICK(s, S_NORM, ok = t64_norm_quant_eps(s->x, m->final_norm, E_D, m->rms_norm_eps, &tq_final, s->n));
        q->scale = tq_final.scale;
        if (!ok) return -1;
        TICK(s, S_HEAD, ok = be->gemv(be->ctx ? be->ctx : s, &m->emb, q, s->q6));
        if (!ok) return -1;
        int best = 0;
        TICK(s, S_EPI, {
            float f = q->scale / 64.0f;
            int best_q = s->q6[0];
            for (unsigned r = 0; r < E_VOCAB; r += 4) {
                int q0 = s->q6[r + 0];
                int q1 = s->q6[r + 1];
                int q2 = s->q6[r + 2];
                int q3 = s->q6[r + 3];
                s->logits[r + 0] = (float)q0 * f;
                s->logits[r + 1] = (float)q1 * f;
                s->logits[r + 2] = (float)q2 * f;
                s->logits[r + 3] = (float)q3 * f;
                if (q0 > best_q) { best_q = q0; best = (int)(r + 0); }
                if (q1 > best_q) { best_q = q1; best = (int)(r + 1); }
                if (q2 > best_q) { best_q = q2; best = (int)(r + 2); }
                if (q3 > best_q) { best_q = q3; best = (int)(r + 3); }
            }
        });
        return best;
    }
}
