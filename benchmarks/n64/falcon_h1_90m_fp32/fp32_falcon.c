/* Falcon-H1-Tiny-90M FP32-math decoder (b-17tn6). BF16 weights come through a callback (host file or N64 SD), are
 * upcast exactly, and all arithmetic is FP32/FP64 IEEE with one deterministic exp/log1p; build with
 * -ffp-contract=off -fno-fast-math so host and VR4300 agree bit for bit. Hybrid layer: parallel Mamba2 + GQA attention. */
#include <stdint.h>
#include <string.h>
#include "fp32_falcon.h"
#include "falcon_rope_table.h"

#define D 512
#define FFN 768
#define HD 64
#define NQ 8
#define NKV 2
#define KVD 128
#define VOCAB 32768
#define DSSM 768
#define NSH 24
#define SHD 32
#define NST 64
#define CONVD 896
#define PROJ 1688
#ifdef FX_TRACE
extern void fx_mark(int, int);
#define MARK(a, b) fx_mark(a, b)
#else
#define MARK(a, b) ((void)0)
#endif
#define EMB_MUL 0.11083984375f

static double fx_exp(double x) {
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
/* ln(1+e^x) = x + ln(1+e^-x) for x>0; ln(1+y) by atanh series on y/(2+y), y in (0,1] */
static double fx_log1p(double y) {
    double z = y / (2.0 + y), z2 = z * z, p = 0.0;
    for (int i = 41; i >= 1; i -= 2) p = p * z2 + 1.0 / i;
    return 2.0 * z * p;
}
static double fx_softplus(double x) { /* torch threshold 20 */
    if (x > 20.0) return x;
    if (x >= 0.0) return x + fx_log1p(fx_exp(-x));
    return fx_log1p(fx_exp(x));
}
static double fx_silu(double g) { return g / (1.0 + fx_exp(-g)); }

/* VR4300 traps on denormal operands (FS only flushes results): flush denormal BF16 weights to +-0. */
static float bf(uint16_t be) { union { uint32_t u; float f; } v; v.u = (be & 0x7f80u) ? (uint32_t)be << 16 : (uint32_t)(be & 0x8000u) << 16; return v.f; }
static uint16_t rd16(const uint8_t *p) { return (uint16_t)((p[0] << 8) | p[1]); }
static float fbits(unsigned int u) { union { unsigned int u; float f; } v; v.u = u; return v.f; }

#define LN1 0
#define ALOG (D)
#define DD (D + NSH)
#define CB (D + 2 * NSH)
#define CW (D + 2 * NSH + CONVD)
#define DTB (D + 2 * NSH + CONVD + CONVD * 4)
#define INP (D + 3 * NSH + CONVD + CONVD * 4)
#define OUTP (INP + PROJ * D)
#define WQ (OUTP + D * DSSM)
#define WK (WQ + D * D)
#define WV (WK + KVD * D)
#define WO (WV + KVD * D)
#define LN2 (WO + D * D)
#define WG (LN2 + D)
#define WU (WG + FFN * D)
#define WD (WU + FFN * D)
#define LAYER_ELEMS (WD + D * FFN)
static uint64_t off_layer(int l) { return (uint64_t)VOCAB * D + (uint64_t)l * LAYER_ELEMS; }
uint64_t falcon_bank_bytes(void) { return 2 * ((uint64_t)VOCAB * D + (uint64_t)FALCON_LAYERS * LAYER_ELEMS + D); }

static int rdv(FalconCtx *c, uint64_t elem, uint32_t n, uint8_t *dst) { return c->rd(c->user, elem * 2, dst, n * 2); }

static int matvec(FalconCtx *c, uint64_t elem, int rows, int cols, const float *x, float *y) {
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

static int rmsnorm(FalconCtx *c, uint64_t elem, const float *x, float *y) {
    uint8_t w[2 * D];
    if (rdv(c, elem, D, w)) return 1;
    double ss = 0.0;
    for (int i = 0; i < D; ++i) ss += (double)x[i] * (double)x[i];
    float inv = (float)(1.0 / __builtin_sqrt(ss / D + 1e-5f));
    for (int i = 0; i < D; ++i) y[i] = bf(rd16(w + 2 * i)) * (x[i] * inv);
    return 0;
}

static void rope(float *v, int nheads, int pos) {
    for (int h = 0; h < nheads; ++h) {
        float *q = v + h * HD;
        for (int j = 0; j < HD / 2; ++j) {
            float co = fbits(falcon_rope_cos[pos][j]), si = fbits(falcon_rope_sin[pos][j]);
            float a = q[j], b = q[j + HD / 2];
            q[j] = a * co - b * si;
            q[j + HD / 2] = b * co + a * si;
        }
    }
}

uint32_t falcon_crc(uint32_t crc, const void *p, size_t n) {
    const uint8_t *b = p;
    crc = ~crc;
    while (n--) { crc ^= *b++; for (int i = 0; i < 8; ++i) crc = (crc >> 1) ^ (0xedb88320u & (0u - (crc & 1))); }
    return ~crc;
}

/* Mamba2 mixer for one token: h in xn[D], result (out_proj) into y[D]. */
static int mamba(FalconCtx *c, int l, uint64_t lo, const float *h, float *out) {
    float *proj = c->proj, *bc = c->bc, *sy = c->sy;
    float *cs = c->conv + (size_t)l * CONVD * 3;
    float *st = c->ssm + (size_t)l * NSH * SHD * NST;
    uint8_t w[2 * CONVD * 4], b[2 * CONVD], sm[2 * NSH], dm[2 * NSH], dtb[2 * NSH];
    if (matvec(c, lo + INP, PROJ, D, h, proj)) return 1;
    MARK(6,l);
    const float *gate = proj, *xbc = proj + DSSM, *dtr = proj + DSSM + CONVD;
    if (rdv(c, lo + CW, CONVD * 4, w) || rdv(c, lo + CB, CONVD, b)) return 1;
    for (int ch = 0; ch < CONVD; ++ch) {
        float *s = cs + ch * 3;
        /* taps 0..2 over the three previous inputs (oldest first), tap 3 over the current one */
        double acc = (double)bf(rd16(b + 2 * ch));
        float a0 = bf(rd16(w + 8 * ch)) * s[0], a1 = bf(rd16(w + 8 * ch + 2)) * s[1];
        float a2 = bf(rd16(w + 8 * ch + 4)) * s[2], a3 = bf(rd16(w + 8 * ch + 6)) * xbc[ch];
        acc = (double)a0 + (double)a1 + (double)a2 + (double)a3 + acc;
        s[0] = s[1]; s[1] = s[2]; s[2] = xbc[ch];
        bc[ch] = (float)fx_silu((double)(float)acc);
    }
    MARK(7,l);
    if (rdv(c, lo + ALOG, NSH, sm) || rdv(c, lo + DD, NSH, dm) || rdv(c, lo + DTB, NSH, dtb)) return 1;
    const float *xs = bc, *B = bc + DSSM, *C = bc + DSSM + NST;
    for (int hh = 0; hh < NSH; ++hh) {
        if (l == 22) MARK(8,hh);
        float dt = (float)fx_softplus((double)(dtr[hh] + bf(rd16(dtb + 2 * hh))));
        float A = (float)-fx_exp((double)bf(rd16(sm + 2 * hh)));
        float dA = (float)fx_exp((double)(dt * A));
        float Dh = bf(rd16(dm + 2 * hh));
        for (int p = 0; p < SHD; ++p) {
            float xv = xs[hh * SHD + p];
            float *sp = st + ((size_t)hh * SHD + p) * NST;
            double acc = 0.0;
            for (int n = 0; n < NST; ++n) {
                float s = sp[n] * dA + (dt * B[n]) * xv;
                sp[n] = s;
                acc += (double)C[n] * (double)s;
            }
            sy[hh * SHD + p] = (float)acc + Dh * xv;
        }
    }
    MARK(9,l);
    for (int i = 0; i < DSSM; ++i) sy[i] = sy[i] * (float)fx_silu((double)gate[i]);
    return matvec(c, lo + OUTP, D, DSSM, sy, out);
}

/* GQA attention for one token; q/k/v from h; kv cache of this layer in c->kv (n positions incl. current). */
static int attention(FalconCtx *c, int l, uint64_t lo, const float *h, int pos, float *out) {
    float *q = c->q, *att = c->att;
    float *kvn = c->kv + (size_t)pos * 2 * KVD;
    if (matvec(c, lo + WQ, D, D, h, q)) return 1;
    if (matvec(c, lo + WK, KVD, D, h, kvn)) return 1;
    if (matvec(c, lo + WV, KVD, D, h, kvn + KVD)) return 1;
    rope(q, NQ, pos); rope(kvn, NKV, pos);
    if (c->kv_store(c->user, l, pos, kvn)) return 1;
    for (int hq = 0; hq < NQ; ++hq) {
        int kh = hq / (NQ / NKV);
        double m = -1e300;
        for (int t = 0; t <= pos; ++t) {
            const float *kk = c->kv + (size_t)t * 2 * KVD + kh * HD;
            double a = 0.0;
            for (int j = 0; j < HD; ++j) a += (double)q[hq * HD + j] * (double)kk[j];
            c->sc[t] = a * 0.125;
            if (c->sc[t] > m) m = c->sc[t];
        }
        double sum = 0.0;
        for (int t = 0; t <= pos; ++t) { c->sc[t] = fx_exp(c->sc[t] - m); sum += c->sc[t]; }
        for (int j = 0; j < HD; ++j) {
            double a = 0.0;
            for (int t = 0; t <= pos; ++t) a += c->sc[t] * (double)c->kv[(size_t)t * 2 * KVD + KVD + kh * HD + j];
            att[hq * HD + j] = (float)(a / sum);
        }
    }
    return matvec(c, lo + WO, D, D, att, out);
}

int falcon_step(FalconCtx *c, int tok, int pos, float *hidden) {
    float *x = c->x, *xn = c->xn, *y = c->y, *ao = c->ao;
    uint8_t row[2 * D];
    MARK(1, pos);
    if (pos >= FALCON_ROPE_NPOS) return 2;
    if (rdv(c, (uint64_t)tok * D, D, row)) return 1;
    for (int i = 0; i < D; ++i) x[i] = bf(rd16(row + 2 * i)) * EMB_MUL;
    for (int l = 0; l < FALCON_LAYERS; ++l) {
        uint64_t lo = off_layer(l);
        MARK(2, l);
        if (rmsnorm(c, lo + LN1, x, xn)) return 1;
        if (pos > 0 && c->kv_load(c->user, l, pos, c->kv)) return 1;
        MARK(3, l);
        if (mamba(c, l, lo, xn, y)) return 1;
        MARK(4, l);
        if (attention(c, l, lo, xn, pos, ao)) return 1;
        MARK(5, l);
        for (int i = 0; i < D; ++i) x[i] = x[i] + (y[i] + ao[i]);
        if (rmsnorm(c, lo + LN2, x, xn)) return 1;
        if (matvec(c, lo + WG, FFN, D, xn, c->g)) return 1;
        if (matvec(c, lo + WU, FFN, D, xn, c->u)) return 1;
        for (int i = 0; i < FFN; ++i) c->g[i] = c->u[i] * (float)fx_silu((double)c->g[i]);
        if (matvec(c, lo + WD, D, FFN, c->g, y)) return 1;
        for (int i = 0; i < D; ++i) x[i] += y[i];
    }
    return rmsnorm(c, off_layer(FALCON_LAYERS), x, hidden);
}

/* tied-embedding logits argmax (positive lm_head multiplier does not change it), first max wins */
int falcon_argmax(FalconCtx *c, const float *hidden, int *best) {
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
