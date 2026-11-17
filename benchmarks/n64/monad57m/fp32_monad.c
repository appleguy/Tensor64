/* Monad 57M FP32-math decoder (b-17tn6). BF16 weights are read through a callback (host file or N64 SD),
 * upcast exactly, and all arithmetic is FP32/FP64 IEEE with one deterministic exp; build with
 * -ffp-contract=off -fno-fast-math so host and VR4300 agree bit for bit. */
#include <stdint.h>
#include <string.h>
#include "fp32_monad.h"
#include "monad_rope_table.h"

#define D 256
#define FFN 768
#define HD 64
#define NH 4
#define LAYERS 64
#define VOCAB 8192

static double mn_exp(double x) {
    if (x < -700.0) return 0.0;
    if (x > 700.0) x = 700.0;
    double t = x * 1.4426950408889634;
    int k = (int)(t + (t >= 0 ? 0.5 : -0.5));
    double r = x - k * 0.6931471805599453;
    double p = 1.0, term = 1.0;
    for (int i = 1; i <= 14; ++i) { term = term * r / i; p += term; }
    union { double d; uint64_t u; } s;
    s.u = (uint64_t)(k + 1023) << 52;
    return p * s.d;
}

/* BF16 -> FP32; denormal BF16 flush to +-0 (the VR4300 cannot do denormals, FCR31.FS) */
static float bf(uint16_t be) {
    union { uint32_t u; float f; } v;
    v.u = (be & 0x7f80u) ? (uint32_t)be << 16 : (uint32_t)(be & 0x8000u) << 16;
    return v.f;
}
static uint16_t rd16(const uint8_t *p) { return (uint16_t)((p[0] << 8) | p[1]); }
static float fbits(unsigned int u) { union { unsigned int u; float f; } v; v.u = u; return v.f; }

/* weight stream offsets, bf16 elements */
static uint64_t off_embed(void) { return 0; }
static uint64_t off_layer(int l) { return (uint64_t)VOCAB * D + (uint64_t)l * (2 * D + 4 * D * D + 3 * D * FFN); }
#define LN1 0
#define WQ (D)
#define WK (D + D * D)
#define WV (D + 2 * D * D)
#define WO (D + 3 * D * D)
#define LN2 (D + 4 * D * D)
#define WG (2 * D + 4 * D * D)
#define WU (2 * D + 4 * D * D + FFN * D)
#define WD (2 * D + 4 * D * D + 2 * FFN * D)
uint64_t monad_bank_bytes(void) { return 2 * ((uint64_t)VOCAB * D + (uint64_t)LAYERS * (2 * D + 4 * D * D + 3 * D * FFN) + D); }

static int rdv(MonadCtx *c, uint64_t elem, uint32_t n, uint8_t *dst) { return c->rd(c->user, elem * 2, dst, n * 2); }

/* y[rows] = W[rows][cols] * x, rows streamed, double accumulation in fixed column order */
static int matvec(MonadCtx *c, uint64_t elem, int rows, int cols, const float *x, float *y) {
    int chunk = (int)(sizeof(c->buf) / (2u * (unsigned)cols));
    if (chunk < 1) return 1;
    for (int r0 = 0; r0 < rows; r0 += chunk) {
        int n = rows - r0 < chunk ? rows - r0 : chunk;
        if (rdv(c, elem + (uint64_t)r0 * cols, (uint32_t)(n * cols), c->buf)) return 1;
        for (int r = 0; r < n; ++r) {
            const uint8_t *w = c->buf + (size_t)r * cols * 2;
            double acc = 0.0;
            for (int k = 0; k < cols; ++k) acc += (double)bf(rd16(w + 2 * k)) * (double)x[k];
            y[r0 + r] = (float)acc;
        }
    }
    return 0;
}

static int rmsnorm(MonadCtx *c, uint64_t elem, const float *x, float *y) {
    uint8_t w[2 * D];
    if (rdv(c, elem, D, w)) return 1;
    double ss = 0.0;
    for (int i = 0; i < D; ++i) ss += (double)x[i] * (double)x[i];
    float inv = (float)(1.0 / __builtin_sqrt(ss / D + 1e-5f));
    for (int i = 0; i < D; ++i) y[i] = bf(rd16(w + 2 * i)) * (x[i] * inv);
    return 0;
}

static void rope(float *v, int pos) {
    for (int h = 0; h < NH; ++h) {
        float *q = v + h * HD;
        for (int j = 0; j < HD / 2; ++j) {
            float co = fbits(monad_rope_cos[pos][j]), si = fbits(monad_rope_sin[pos][j]);
            float a = q[j], b = q[j + HD / 2];
            q[j] = a * co - b * si;
            q[j + HD / 2] = b * co + a * si;
        }
    }
}

uint32_t monad_crc(uint32_t crc, const void *p, size_t n) {
    const uint8_t *b = p;
    crc = ~crc;
    while (n--) { crc ^= *b++; for (int i = 0; i < 8; ++i) crc = (crc >> 1) ^ (0xedb88320u & (0u - (crc & 1))); }
    return ~crc;
}

/* One token at absolute position pos. cache holds window slots of LAYERS*2*D floats. Returns 0 and fills hidden[D]. */
int monad_step(MonadCtx *c, int tok, int pos, float *hidden) {
    float *x = c->x, *xn = c->xn, *q = c->q, *att = c->att;
    uint8_t row[2 * D];
    if (pos >= MONAD_ROPE_NPOS) return 2;
    if (rdv(c, off_embed() + (uint64_t)tok * D, D, row)) return 1;
    for (int i = 0; i < D; ++i) x[i] = bf(rd16(row + 2 * i));
    int slot = c->window ? pos % c->window : pos;
    int first = c->window && pos + 1 > c->window ? pos + 1 - c->window : 0;
    for (int l = 0; l < LAYERS; ++l) {
        uint64_t lo = off_layer(l);
        float *kc = c->kv_rd ? c->rec : c->cache + ((size_t)slot * LAYERS + l) * 2 * D, *vc = kc + D;
        if (rmsnorm(c, lo + LN1, x, xn)) return 1;
        if (matvec(c, lo + WQ, D, D, xn, q)) return 1;
        if (matvec(c, lo + WK, D, D, xn, kc)) return 1;
        if (matvec(c, lo + WV, D, D, xn, vc)) return 1;
        rope(q, pos); rope(kc, pos);
        if (c->kv_rd) { /* external KV (SDRAM): layer-major [l][MONAD_MAXPOS] records of K[D],V[D] */
            uint64_t base = ((uint64_t)l * MONAD_MAXPOS) * (2 * D * sizeof(float));
            if (c->kv_wr(c->kv_user, base + (uint64_t)pos * (2 * D * sizeof(float)), c->rec, 2 * D * sizeof(float))) return 3;
            if (pos && c->kv_rd(c->kv_user, base, c->kvbuf, (uint32_t)pos * (2 * D * sizeof(float)))) return 3;
            memcpy(c->kvbuf + (size_t)pos * 2 * D, c->rec, 2 * D * sizeof(float));
        }
        for (int h = 0; h < NH; ++h) {
            double m = -1e300;
            int n = pos + 1 - first;
            for (int t = 0; t < n; ++t) {
                int p = first + t, s = c->window ? p % c->window : p;
                const float *kk = (c->kv_rd ? c->kvbuf + (size_t)p * 2 * D : c->cache + ((size_t)s * LAYERS + l) * 2 * D) + h * HD;
                double a = 0.0;
                for (int j = 0; j < HD; ++j) a += (double)q[h * HD + j] * (double)kk[j];
                c->sc[t] = a * 0.125;
                if (c->sc[t] > m) m = c->sc[t];
            }
            double sum = 0.0;
            for (int t = 0; t < n; ++t) { c->sc[t] = mn_exp(c->sc[t] - m); sum += c->sc[t]; }
            for (int j = 0; j < HD; ++j) {
                double a = 0.0;
                for (int t = 0; t < n; ++t) {
                    int s = c->window ? (first + t) % c->window : first + t;
                    a += c->sc[t] * (double)(c->kv_rd ? c->kvbuf[(size_t)(first + t) * 2 * D + D + h * HD + j]
                                                      : c->cache[((size_t)s * LAYERS + l) * 2 * D + D + h * HD + j]);
                }
                att[h * HD + j] = (float)(a / sum);
            }
        }
        if (matvec(c, lo + WO, D, D, att, xn)) return 1;
        for (int i = 0; i < D; ++i) x[i] += xn[i];
        if (rmsnorm(c, lo + LN2, x, xn)) return 1;
        if (matvec(c, lo + WG, FFN, D, xn, c->g)) return 1;
        if (matvec(c, lo + WU, FFN, D, xn, c->u)) return 1;
        for (int i = 0; i < FFN; ++i) {
            double g = c->g[i];
            c->g[i] = (float)(g / (1.0 + mn_exp(-g))) * c->u[i];
        }
        if (matvec(c, lo + WD, D, FFN, c->g, xn)) return 1;
        for (int i = 0; i < D; ++i) x[i] += xn[i];
    }
    if (rmsnorm(c, off_layer(LAYERS), x, hidden)) return 1;
    return 0;
}

/* tied-embedding logits argmax, first max wins */
int monad_argmax(MonadCtx *c, const float *hidden, int *best) {
    uint32_t rows = sizeof(c->buf) / (2 * D);
    float bv = 0; int bi = -1;
    for (uint32_t r0 = 0; r0 < VOCAB; r0 += rows) {
        uint32_t n = VOCAB - r0 < rows ? VOCAB - r0 : rows;
        if (rdv(c, (uint64_t)r0 * D, n * D, c->buf)) return 1;
        for (uint32_t r = 0; r < n; ++r) {
            const uint8_t *w = c->buf + (size_t)r * D * 2;
            double acc = 0.0;
            for (int k = 0; k < D; ++k) acc += (double)bf(rd16(w + 2 * k)) * (double)hidden[k];
            float v = (float)acc;
            if (bi < 0 || v > bv) { bv = v; bi = (int)(r0 + r); }
        }
    }
    *best = bi;
    return 0;
}
