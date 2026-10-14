#include "e2e_core.h"
#include <math.h>
#include <string.h>

const char *const e_stage_names[S_NSTAGE] = {"embed", "norm", "quant", "gemv", "epilogue", "rope", "kvstore",
    "aquant", "akey", "asoft", "aval", "afin", "act", "head", "argmax"};

static uint32_t rd32(const uint8_t *p) { return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3]; }
static float rdf(const uint8_t *p) { uint32_t u = rd32(p); float f; memcpy(&f, &u, 4); return f; }

enum { N_ENTRIES = E_LAYERS * E_NMAT * 2 + 8 };
static const unsigned MROWS[E_NMAT] = {512, 128, 128, 512, E_F, E_F, 512};
static const unsigned MCOLS[E_NMAT] = {512, 512, 512, 512, 512, 512, E_F};

bool e_model_load(e_model *m, const uint8_t *b, size_t len) {
    if (len < 1024 || memcmp(b, "T64E2E01", 8) != 0 || rd32(b + 8) != N_ENTRIES) return false;
    uint32_t off[N_ENTRIES], sz[N_ENTRIES];
    for (unsigned i = 0; i < N_ENTRIES; i++) {
        off[i] = rd32(b + 16 + 8 * i); sz[i] = rd32(b + 20 + 8 * i);
        if ((size_t)off[i] + sz[i] > len || (off[i] & 15)) return false;
    }
    unsigned e = 0;
    for (unsigned l = 0; l < E_LAYERS; l++)
        for (unsigned k = 0; k < E_NMAT; k++) {
            e_mat *w = &m->w[l][k];
            w->rows = MROWS[k]; w->cols = MCOLS[k];
            if (sz[e] != w->rows * w->cols / 2 || sz[e + 1] != w->rows * w->cols / 256) return false;
            w->codes = b + off[e]; w->scales = b + off[e + 1]; e += 2;
        }
    m->emb.rows = E_VOCAB; m->emb.cols = E_D;
    if (sz[e] != E_VOCAB * E_D / 2 || sz[e + 1] != E_VOCAB * E_D / 256) return false;
    m->emb.codes = b + off[e]; m->emb.scales = b + off[e + 1]; e += 2;
    const struct { void *dst; unsigned n; } f[6] = {{m->attn_norm, E_LAYERS * E_D}, {m->ffn_norm, E_LAYERS * E_D},
        {m->final_norm, E_D}, {m->step_embed, E_STEPS * E_D}, {m->rope_cos, E_CTX * 32}, {m->rope_sin, E_CTX * 32}};
    for (unsigned i = 0; i < 6; i++, e++) {
        if (sz[e] != f[i].n * 4) return false;
        float *d = f[i].dst;
        for (unsigned j = 0; j < f[i].n; j++) d[j] = rdf(b + off[e] + 4 * j);
    }
    return true;
}

int e_code(const e_mat *m, unsigned r, unsigned c) {
    size_t t = (size_t)(c / 64) * (m->rows / 8) + r / 8;
    size_t p = t * 256 + ((c % 64) / 4) * 16 + (r % 8) * 2;
    unsigned word = ((unsigned)m->codes[p] << 8) | m->codes[p + 1];
    return (int)((word >> (4 * (c % 4))) & 15u) - 8;
}
unsigned e_scale_q15(const e_mat *m, unsigned r, unsigned g) {
    size_t t = (size_t)g * (m->rows / 8) + r / 8;
    return ((unsigned)m->scales[2 * t] << 8) | m->scales[2 * t + 1];
}

void e_state_reset(e_state *s) {
    uint32_t (*clk)(void) = s->clock;
    memset(s, 0, sizeof(*s));
    s->clock = clk;
}

static bool cpu_gemv(void *ctx, const e_mat *m, const e_quant *q, int32_t *out) {
    (void)ctx;
    for (unsigned r = 0; r < m->rows; r++) {
        int64_t acc = 0;
        for (unsigned g = 0; g < m->cols / 64; g++) {
            int32_t dot = 0;
            for (unsigned j = 0; j < 64; j++) dot += e_code(m, r, g * 64 + j) * (int32_t)q->act[g * 64 + j];
            int64_t prod = (int64_t)dot * e_scale_q15(m, r, g);
            acc += prod >= 0 ? prod / 512 : -((-prod + 511) / 512);
        }
        if (acc < INT32_MIN || acc > INT32_MAX) return false;
        out[r] = (int32_t)acc;
    }
    return true;
}
/* CPU backend: ctx NULL means the e_state (it owns the KV banks). */
static bool cpu_key(void *ctx, unsigned l, const int16_t *qc, int32_t *dots) {
    const e_state *s = ctx;
    for (unsigned h = 0; h < E_NH; h++) {
        const int8_t *k = s->kc[l][h / 4];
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
        const int8_t *v = s->vc[l][h / 4];
        for (unsigned d = 0; d < E_HD; d++) {
            int64_t sum = 0;
            for (unsigned t = 0; t < E_CTX; t++) sum += (int64_t)v[t * E_HD + d] * wc[h * E_CTX + t];
            if (sum < INT32_MIN || sum > INT32_MAX) return false;
            dots[h * E_HD + d] = (int32_t)sum;
        }
    }
    return true;
}
const e_backend e_cpu_backend = {NULL, cpu_gemv, cpu_key, cpu_val, NULL};
/* ctx for the CPU backend is the e_state; callers use e_backend_cpu_for(). */

/* ---- deterministic exp (mirrors sim exp_f32) ---- */
float e_expf(float x) {
    if (x < -86.0f) return 0.0f;
    if (x > 87.0f) x = 87.0f;
    float y = x * 0x1.715476p+0f;
    int n = (int)lrintf(y);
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
    float sc; memcpy(&sc, &bits, 4);
    return p * sc;
}

uint32_t e_crc32(uint32_t crc, const void *p, size_t n) {
    const uint8_t *b = p; crc = ~crc;
    for (size_t i = 0; i < n; i++) { crc ^= b[i]; for (int k = 0; k < 8; k++) crc = (crc >> 1) ^ (0xedb88320u & (uint32_t)-(int32_t)(crc & 1u)); }
    return ~crc;
}
uint32_t e_crc32_be_floats(const float *x, unsigned n) {
    uint32_t crc = 0;
    for (unsigned i = 0; i < n; i++) {
        uint32_t u; memcpy(&u, x + i, 4);
        uint8_t b[4] = {(uint8_t)(u >> 24), (uint8_t)(u >> 16), (uint8_t)(u >> 8), (uint8_t)u};
        crc = e_crc32(crc, b, 4);
    }
    return crc;
}

/* ---- decoder ---- */
#define TICK(st, stage, ...) do { uint32_t t0_ = (st)->clock ? (st)->clock() : 0; __VA_ARGS__; if ((st)->clock) (st)->ticks[stage] += (uint32_t)((st)->clock() - t0_); } while (0)

static void rms_norm(const float *x, const float *g, float *y) {
    float s = 0.0f;
    for (unsigned d = 0; d < E_D; d++) s += x[d] * x[d];
    float inv = 1.0f / sqrtf(s / 512.0f + 1e-6f);
    for (unsigned d = 0; d < E_D; d++) y[d] = (x[d] * inv) * g[d];
}

static bool quantize(const float *x, unsigned cols, e_quant *q) {
    float amax = 1e-8f;
    for (unsigned c = 0; c < cols; c++) { if (!isfinite(x[c])) return false; float a = fabsf(x[c]); if (a > amax) amax = a; }
    q->scale = amax / 8191.0f;
    float inv = 1.0f / q->scale;
    memset(q->sums, 0, sizeof(q->sums));
    for (unsigned c = 0; c < cols; c++) {
        long a = lrintf(x[c] * inv);
        if (a > 8191) a = 8191;
        if (a < -8191) a = -8191;
        q->act[c] = (int16_t)a; q->sums[c / 64] += (int32_t)a;
    }
    return true;
}

static bool linear(e_state *s, const e_backend *be, const e_mat *m, const float *x, float *out) {
    e_quant *q = &s->quant;
    bool ok = true;
    TICK(s, S_QUANT, ok = quantize(x, m->cols, q));
    if (!ok) return false;
    TICK(s, S_GEMV, ok = be->gemv(be->ctx ? be->ctx : s, m, q, s->q6));
    if (!ok) return false;
    TICK(s, S_EPI, {
        float f = q->scale / 64.0f;
        for (unsigned r = 0; r < m->rows; r++) { out[r] = (float)s->q6[r] * f; if (!isfinite(out[r])) ok = false; }
    });
    return ok;
}

static void rope(const e_model *m, unsigned pos, float *x, unsigned heads) {
    for (unsigned h = 0; h < heads; h++)
        for (unsigned j = 0; j < 32; j++) {
            float a = x[h * 64 + j], b = x[h * 64 + j + 32], c = m->rope_cos[pos][j], sn = m->rope_sin[pos][j];
            x[h * 64 + j] = a * c - b * sn;
            x[h * 64 + j + 32] = b * c + a * sn;
        }
}

static bool store_kv(e_state *s, const e_backend *be, unsigned l) {
    unsigned p = s->pos;
    for (unsigned h = 0; h < 2; h++) {
        float km = 1e-8f, vm = 1e-8f;
        for (unsigned d = 0; d < 64; d++) {
            float k = fabsf(s->k[h * 64 + d]), v = fabsf(s->v[h * 64 + d]);
            if (k > km) km = k;
            if (v > vm) vm = v;
        }
        float ks = km / 127.0f, vs = vm / 127.0f;
        s->ks[l][h][p] = ks; s->vs[l][h][p] = vs;
        for (unsigned d = 0; d < 64; d++) {
            long k = lrintf(s->k[h * 64 + d] / ks), v = lrintf(s->v[h * 64 + d] / vs);
            if (k > 127) k = 127;
            if (k < -127) k = -127;
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            s->kc[l][h][((p >> 3) * E_HD + d) * 8 + (p & 7)] = (int8_t)k;
            s->vc[l][h][p * E_HD + d] = (int8_t)v;
        }
        if (be->sync_out) {
            be->sync_out(be->ctx, &s->kc[l][h][(p >> 3) * E_HD * 8], E_HD * 8);
            be->sync_out(be->ctx, &s->vc[l][h][p * E_HD], E_HD);
        }
    }
    return true;
}

static bool attention(e_state *s, const e_backend *be, unsigned l) {
    unsigned n = s->pos + 1;
    bool ok = true;
    TICK(s, S_AQUANT, {
        for (unsigned h = 0; h < E_NH && ok; h++) {
            float mx = 1e-8f;
            for (unsigned d = 0; d < E_HD; d++) { float v = s->q[h * 64 + d]; if (!isfinite(v)) ok = false; float a = fabsf(v); if (a > mx) mx = a; }
            float qs = mx / 8191.0f; s->qscale[h] = qs;
            for (unsigned d = 0; d < E_HD; d++) {
                long c = lrintf(s->q[h * 64 + d] / qs);
                if (c > 8191) c = 8191;
                if (c < -8191) c = -8191;
                s->qcodes[h * 64 + d] = (int16_t)c;
            }
        }
        if (be->sync_out) be->sync_out(be->ctx, s->qcodes, sizeof(s->qcodes));
    });
    if (!ok) return false;
    TICK(s, S_AKEY, ok = be->key_dots(be->ctx ? be->ctx : s, l, s->qcodes, s->kdots));
    if (!ok) return false;
    TICK(s, S_ASOFT, {
        for (unsigned h = 0; h < E_NH; h++) {
            const float *ks = s->ks[l][h / 4], *vs = s->vs[l][h / 4];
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
                if (t < n) { c = lrintf(sc[t] / ws); if (c < 0) c = 0; if (c > 32767) c = 32767; }
                s->wcodes[h * E_CTX + t] = (int16_t)c;
            }
        }
        if (be->sync_out) be->sync_out(be->ctx, s->wcodes, sizeof(s->wcodes));
    });
    TICK(s, S_AVAL, ok = be->value_dots(be->ctx ? be->ctx : s, l, s->wcodes, s->vdots));
    if (!ok) return false;
    TICK(s, S_AFIN, {
        for (unsigned h = 0; h < E_NH; h++)
            for (unsigned d = 0; d < E_HD; d++) s->a[h * 64 + d] = (float)s->vdots[h * E_HD + d] * s->wscale[h];
    });
    return true;
}

int e_step(const e_model *m, e_state *s, const e_backend *be, unsigned token, bool want_logits) {
    if (token >= E_VOCAB || s->pos >= E_CTX) return -1;
    TICK(s, S_EMBED, {
        for (unsigned c = 0; c < E_D; c++) {
            float sc = (float)e_scale_q15(&m->emb, token, c / 64) / 32768.0f;
            s->x[c] = (float)e_code(&m->emb, token, c) * sc;
        }
    });
    for (unsigned r = 0; r < E_LOOPS; r++)
        for (unsigned l = 0; l < E_LAYERS; l++) {
            const e_mat *W = m->w[l];
            TICK(s, S_NORM, {
                const float *se = m->step_embed[r * 3 + l];
                for (unsigned d = 0; d < E_D; d++) s->x[d] = s->x[d] + se[d];
                rms_norm(s->x, m->attn_norm[l], s->n);
            });
            if (!linear(s, be, &W[M_WQ], s->n, s->q)) return -1;
            if (r == 0) {
                if (!linear(s, be, &W[M_WK], s->n, s->k) || !linear(s, be, &W[M_WV], s->n, s->v)) return -1;
            }
            TICK(s, S_ROPE, { rope(m, s->pos, s->q, E_NH); if (r == 0) rope(m, s->pos, s->k, E_NKV); });
            if (r == 0) TICK(s, S_KVSTORE, store_kv(s, be, l));
            if (!attention(s, be, l)) return -1;
            if (!linear(s, be, &W[M_WO], s->a, s->o)) return -1;
            TICK(s, S_NORM, {
                for (unsigned d = 0; d < E_D; d++) s->x[d] = s->x[d] + s->o[d];
                rms_norm(s->x, m->ffn_norm[l], s->n);
            });
            if (!linear(s, be, &W[M_WG], s->n, s->gate) || !linear(s, be, &W[M_WU], s->n, s->up)) return -1;
            TICK(s, S_ACT, {
                for (unsigned d = 0; d < E_F; d++) {
                    float g = s->gate[d], na = -g;
                    if (na > 87.0f) na = 87.0f;
                    float e = e_expf(na);
                    s->ff[d] = (g / (1.0f + e)) * s->up[d];
                }
            });
            if (!linear(s, be, &W[M_WD], s->ff, s->down)) return -1;
            TICK(s, S_ACT, for (unsigned d = 0; d < E_D; d++) s->x[d] = s->x[d] + s->down[d]);
        }
    s->pos++;
    if (!want_logits) return 0;
    TICK(s, S_NORM, rms_norm(s->x, m->final_norm, s->n));
    {
        e_quant *q = &s->quant; bool ok = true;
        TICK(s, S_QUANT, ok = quantize(s->n, E_D, q));
        if (!ok) return -1;
        TICK(s, S_HEAD, ok = be->gemv(be->ctx ? be->ctx : s, &m->emb, q, s->q6));
        if (!ok) return -1;
        TICK(s, S_EPI, {
            float f = q->scale / 64.0f;
            for (unsigned r = 0; r < E_VOCAB; r++) { s->logits[r] = (float)s->q6[r] * f; if (!isfinite(s->logits[r])) ok = false; }
        });
        if (!ok) return -1;
    }
    int best = 0;
    TICK(s, S_ARGMAX, { for (unsigned r = 1; r < E_VOCAB; r++) if (s->logits[r] > s->logits[best]) best = (int)r; });
    return best;
}
