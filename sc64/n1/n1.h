/* N1 decoder in portable C, bit-exact with sc64/image/n1ref.py. Host and N64 build the same file.
 * The includer provides n1_read(dst, image offset, bytes). Compile with -ffp-contract=off.
 * Plain scalar kernels; RSP kernels replace n1_gold / n1_w8 / the expert body one at a time. */
#ifndef N1_H
#define N1_H
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "n1_map.h"
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
#define BE16(x) (x)
#define BE32(x) (x)
#else
#define BE16(x) __builtin_bswap16(x)
#define BE32(x) __builtin_bswap32(x)
#endif
enum { N1_W = 512, N1_WIN = 128, N1_TILE = 1032, N1_HX = 5 };   /* HX 5: 0.070 nats better than 7 (ML HX-CHECK.md, December 21, 2026) */
static void n1_read(void *dst, uint32_t off, uint32_t bytes);
static uint8_t *n1_res;                       /* resident.bin, 8-byte aligned */
static uint8_t *n1_buf;                       /* weight staging, 304 KiB */
static const char *n1_err;
static uint32_t n1_sat;                       /* expert content lanes clipped to 13 bits */
/* one layer's cache. Keys: dims down, 8 positions across. Values: positions down, 8 dims across. The attention kernel reads both as is.
 * On the console k and v are written uncached and never read by the CPU. */
typedef struct { int8_t k[4][N1_WIN / 8][64][8], v[4][8][N1_WIN][8]; float ks[4][N1_WIN], vs[4][N1_WIN]; } __attribute__((aligned(16))) n1_kv;
#ifndef N1_KVW
#define N1_KVW(p) (p)                   /* address to write the cache through */
#endif

static uint32_t n1_crc_tab[256];
static uint32_t n1_crc32(uint32_t c, uint32_t word, int bytes) {   /* big-endian bytes of word */
    if (!n1_crc_tab[1]) for (uint32_t i = 0; i < 256; i++) { uint32_t r = i; for (int j = 0; j < 8; j++) r = (r >> 1) ^ (0xEDB88320u & -(r & 1)); n1_crc_tab[i] = r; }
    while (bytes--) c = (c >> 8) ^ n1_crc_tab[(c ^ (word >> (8 * bytes))) & 255];
    return c;
}
static uint32_t n1_crcf(const float *x, int n) { uint32_t c = ~0u; for (int i = 0; i < n; i++) { uint32_t u; memcpy(&u, x + i, 4); c = n1_crc32(c, u, 4); } return ~c; }
static uint32_t n1_crcs(const int16_t *x, int n) { uint32_t c = ~0u; for (int i = 0; i < n; i++) c = n1_crc32(c, (uint16_t)x[i], 2); return ~c; }
#ifndef N1_TRACE
#define N1_TRACE(name, crc) ((void)0)
#endif
#ifndef N1_SITE
#define N1_SITE(i) ((void)0)           /* core visit 0..14; dense -2, -1, 15; whole-token values 99 */
#endif
#ifdef N1_RSP                          /* exact replacements supplied by the includer */
static void n1_rsp_gemv(int64_t *o, const uint8_t *t, int rows, int cols, const int16_t *q);
static void n1_prefetch(int L, const int16_t *ids);            /* start loading the routed experts */
static void n1_rsp_w8(int32_t *d, const uint8_t *block, uint32_t cart, const int16_t *x);
static void n1_rsp_pairs(int64_t *acc, int L, const int16_t *x1, const int16_t *x2, const int64_t *us, const int16_t *ids, const int16_t *mq, int gs, int cs);
/* d[query head][position] = sum of c * key; c is 4 times the operand (fits 16 bits). a[query head][dim] = sum of w * value, w zero past the last position */
typedef struct { uint16_t lo[8]; int16_t hi[8]; } n1_lane;
#define LANE(b, i) ((int32_t)((uint32_t)(b)[(i) >> 3].hi[(i) & 7] << 16 | (b)[(i) >> 3].lo[(i) & 7]))
static const n1_lane *n1_rsp_dots(const n1_kv *kv, const int16_t *c4, int n);     /* [4][16][2] */
static const n1_lane *n1_rsp_sums(const n1_kv *kv, const int16_t *w, int n);      /* [4][8][2] */
#define N1_GEMV n1_rsp_gemv
#else
#define N1_GEMV(o, t, rows, cols, q) n1_gold(o, t, rows, cols, q, 0)
#endif

static inline int32_t n1_rne(float x) {
#ifdef __mips__
    float f; int32_t r; __asm__("round.w.s %0,%1" : "=f"(f) : "f"(x)); __asm__("mfc1 %0,%1" : "=r"(r) : "f"(f)); return r;
#else
    return (int32_t)rintf(x);
#endif
}
static inline int32_t n1_clip(int32_t x, int32_t m) { return x > m ? m : x < -m ? -m : x; }
#ifdef __mips__                         /* tables are aligned and big-endian */
typedef float n1_fa __attribute__((may_alias)); typedef uint32_t n1_ua __attribute__((may_alias));
static inline float n1_resf(uint32_t off, int i) { return ((const n1_fa *)(n1_res + off))[i]; }
#else
static float n1_resf(uint32_t off, int i) { uint32_t u; memcpy(&u, n1_res + off + 4 * i, 4); u = BE32(u); float f; memcpy(&f, &u, 4); return f; }
#endif
static float n1_half(uint16_t h) {            /* binary16 to binary32, exact */
    uint32_t e = (h >> 10) & 31, m = h & 1023, u = (uint32_t)(h & 0x8000) << 16; float f;
    if (e == 31) n1_err = "nonfinite half";
    if (!e) { f = (float)(int32_t)m * 0x1p-24f; return u ? -f : f; }
    u |= (e + 112) << 23 | m << 13; memcpy(&f, &u, 4); return f;
}
static uint16_t n1_to_half(float f) {         /* nearest even; caller floors at 2^-14 */
    uint32_t u; memcpy(&u, &f, 4); int e = (int)(u >> 23 & 255) - 112; uint32_t m = u & 0x7fffff;
    if (e < 1) return 0x0400;
    uint32_t r = ((uint32_t)e << 10) | (m >> 13), t = m & 8191; r += t > 4096 || (t == 4096 && (r & 1)); if (r >= 0x7c00) n1_err = "KV scale range"; return (uint16_t)r;
}
static inline float n1_exp(float x) {
    if (x < -86.f) return 0;
    if (x > 87.f) x = 87.f;
    int32_t n = n1_rne(x * 0x1.715476p+0f); float r = (x * 0x1.715476p+0f - (float)n) * 0x1.62e43p-1f, p = 0x1.a01a02p-13f;
    p = p * r + 0x1.6c16c2p-10f; p = p * r + 0x1.111112p-7f; p = p * r + 0x1.555556p-5f; p = p * r + 0x1.555556p-3f; p = p * r + 0.5f; p = p * r + 1.f; p = p * r + 1.f;
    uint32_t b = (uint32_t)(n + 127) << 23; float w; memcpy(&w, &b, 4); return p * w;
}
static float n1_sig(float x) { return 1.f / (1.f + n1_exp(-x)); }
#ifdef __mips__                         /* magnitudes order like their bit patterns; a NaN is above infinity */
static float n1_peak(const float *x, int n) { const n1_ua *u = (const n1_ua *)x; uint32_t m = 0; for (int i = 0; i < n; i++) { uint32_t b = u[i] & 0x7fffffff; if (b > m) m = b; } float a; memcpy(&a, &m, 4); if (!(a <= 3e38f)) n1_err = "nonfinite"; return a; }
#else
static float n1_peak(const float *x, int n) { float a = 0; for (int i = 0; i < n; i++) { float b = fabsf(x[i]); if (!(b <= 3e38f)) n1_err = "nonfinite"; if (b > a) a = b; } return a; }
#endif
static void n1_rms(float *y, const float *x, const float *unused, uint32_t gain) {     /* gain: resident offset or ~0u */
    (void)unused; float s = 0; for (int i = 0; i < N1_W; i++) { float q = x[i] * x[i]; s = i ? s + q : q; }
    float inv = 1.f / sqrtf(s / 512.f + 1e-5f); for (int i = 0; i < N1_W; i++) { y[i] = x[i] * inv; if (gain != ~0u) y[i] *= n1_resf(gain, i); }
}

/* ---- W4: out += sum over 64-column groups of floor(dot * scale / 512) */
/* optional CPU timers: 0 attention, 1 expert choice */
#ifndef N1_T0
#define N1_T0 ((void)0)
#define N1_T1(k) ((void)0)
#endif
static void n1_gold(int64_t *out, const uint8_t *t, int rows, int cols, const int16_t *x, int pair) {
    for (int rb = 0; rb < rows / 32; rb++) for (int g = 0; g < cols / 64; g++, t += N1_TILE) {
        int32_t d[32] = { 0 }, sum = 0; const int16_t *a = x + 64 * g; const uint8_t *p = t;
        for (int c = 0; c < 64; c++) sum += a[c];
        if (pair) for (int h = 0; h < 2; h++) for (int c = 0; c < 64; c++) for (int r = 0; r < 8; r++, p++) { d[16 * h + r] += (*p & 15) * a[c]; d[16 * h + 8 + r] += (*p >> 4) * a[c]; }
        else for (int h = 0; h < 4; h++) for (int c = 0; c < 64; c += 2) for (int r = 0; r < 8; r++, p++) d[8 * h + r] += (*p & 15) * a[c] + (*p >> 4) * a[c + 1];
        for (int r = 0; r < 32; r++) { uint32_t s = t[1024 + r / 8 * 2] << 8 | t[1025 + r / 8 * 2]; out[32 * rb + r] += ((int64_t)(d[r] - 8 * sum) * s) >> 9; }
    }
}
/* y = W x. Matrices with the same input that lie one after another are one call with all their rows */
#ifdef N1_RSP
static void n1_w4(float *y, const uint8_t *t, int rows, int cols, const float *x);
#else
static void n1_w4(float *y, const uint8_t *t, int rows, int cols, const float *x) {
    static int16_t q[1152] __attribute__((aligned(16))); static int64_t o[1152]; float a = n1_peak(x, cols); if (a < 1e-8f) a = 1e-8f;
    float s = a / 8191.f, inv = 1.f / s, f = s / 64.f;
    for (int i = 0; i < cols; i++) q[i] = n1_clip(n1_rne(x[i] * inv), 8191);
    memset(o, 0, rows * sizeof *o); N1_GEMV(o, t, rows, cols, q);
    for (int i = 0; i < rows; i++) { if (o[i] > INT32_MAX || o[i] < INT32_MIN) n1_err = "Q6 range"; y[i] = (float)(int32_t)o[i] * f; }
}
#endif
/* weights already in RAM, by image offset; 0 when not kept. The includer may define N1_KEPT */
#ifndef N1_KEPT
#define N1_KEPT(cart) ((const uint8_t *)0)
#endif
/* always stages into n1_buf */
static const uint8_t *n1_stage(const t64_blk *b) { uint32_t n = 0; for (; b->bytes; b++) { n1_read(n1_buf + n, b->cart, b->bytes); n += b->bytes; } return n1_buf; }
static const uint8_t *n1_load(const t64_blk *b) { const uint8_t *k = N1_KEPT(b->cart); return k ? k : n1_stage(b); }
#define TILES(r, c) ((r) / 32 * ((c) / 64) * N1_TILE)
static void n1_glu3(float *y, const uint8_t *t, int h, const float *x) { static float a[256]; n1_w4(a, t, 2 * h, N1_W, x); for (int i = 0; i < h; i++) a[i] = a[i] * n1_sig(a[i]) * a[h + i]; n1_w4(y, t + 2 * TILES(h, 512), N1_W, h, a); }
/* ---- W8 rows, 128 per block; logit = (dot * row scale) * m */
static void n1_w8(float *y, const t64_blk *b, const int16_t *x, float m) {
    static int32_t d[128];
    for (; b->bytes; b++, y += 128) { const uint8_t *t = N1_KEPT(b->cart); if (!t) { n1_read(n1_buf, b->cart, b->bytes); t = n1_buf; }
#ifdef N1_RSP
        n1_rsp_w8(d, t, b->cart, x);
#else
        const int8_t *w = (const int8_t *)t; for (int r = 0; r < 128; r++, w += 512) { d[r] = 0; for (int i = 0; i < 512; i++) d[r] += w[i] * x[i]; }
#endif
        for (int r = 0; r < 128; r++) { const uint8_t *s = t + 65536 + 2 * r; y[r] = (float)d[r] * n1_half(s[0] << 8 | s[1]) * m; } }
}

/* ---- attention over kv[0..p]; q/k/v tiles contiguous in t */
static void n1_rope(float *x, int heads, int p) {
    for (int h = 0; h < heads; h++, x += 64) for (int j = 0; j < 32; j++) { float c = n1_resf(RES_ROPE_COS, 32 * p + j), s = n1_resf(RES_ROPE_SIN, 32 * p + j), a = x[j], b = x[j + 32]; x[j] = a * c - b * s; x[j + 32] = b * c + a * s; }
}
static void n1_kvq(int8_t *q, float *scale, const float *x) {
    float a = n1_peak(x, 64), s = 1.f; if (a != 0) s = n1_half(n1_to_half(a / 127.f)); float inv = 1.f / s; *scale = s;
    for (int i = 0; i < 64; i++) q[i] = n1_clip(n1_rne(x[i] * inv), 127);
}
/* tiles in t: q, then k and v when append */
static void n1_attn(float *y, const uint8_t *t4, const t64_blk *lo, const float *x, n1_kv *kv, int p, int append) {
    static float q[1024], w[N1_WIN], av[512]; static int32_t d[8][N1_WIN], acc[512]; static int16_t c[512] __attribute__((aligned(16))), wq[8][N1_WIN] __attribute__((aligned(16))); float qs[8], ws[8]; int n = p + 1, n16 = (n + 15) & ~15;
    n1_w4(q, t4, append ? 1024 : 512, 512, x);
    if (append) { float *k = q + 512, *v = q + 768; n1_rope(k, 4, p); n1_kv *o = N1_KVW(kv);
        for (int h = 0; h < 4; h++) { int8_t b[64] __attribute__((aligned(4))); n1_kvq(b, &kv->ks[h][p], k + 64 * h); for (int i = 0; i < 64; i++) o->k[h][p >> 3][i][p & 7] = b[i];
            n1_kvq(b, &kv->vs[h][p], v + 64 * h); for (int g = 0; g < 8; g++) memcpy(o->v[h][g][p], b + 8 * g, 8); } }
    n1_rope(q, 8, p);
    N1_T0; for (int h = 0; h < 8; h++) { float a = n1_peak(q + 64 * h, 64); if (a < 1e-8f) a = 1e-8f; qs[h] = a / 8191.f;
        for (int i = 64 * h; i < 64 * h + 64; i++) c[i] = 4 * n1_clip(n1_rne(q[i] / qs[h]), 8191); }
#ifdef N1_RSP
    const n1_lane *D = n1_rsp_dots(kv, c, n);
    for (int h = 0; h < 8; h++) for (int t = 0; t < n; t++) { const n1_lane *b = D + 32 * (h >> 1) + (h & 1) + 2 * (t >> 3); d[h][t] = LANE(b, t & 7); }
#else
    for (int h = 0; h < 8; h++) for (int t = 0; t < n; t++) { int32_t s = 0; for (int i = 0; i < 64; i++) s += (c[64 * h + i] >> 2) * kv->k[h / 2][t >> 3][i][t & 7]; d[h][t] = s; }
#endif
    for (int h = 0; h < 8; h++) { const float *ks = kv->ks[h / 2], *vs = kv->vs[h / 2]; float mx = -INFINITY, tot = 0, mc = 0;
        for (int t = 0; t < n; t++) { w[t] = (float)d[h][t] * qs[h] * ks[t] * 0.125f; if (w[t] > mx) mx = w[t]; }
        for (int t = 0; t < n; t++) { w[t] = n1_exp(w[t] - mx); tot = t ? tot + w[t] : w[t]; }
        for (int t = 0; t < n; t++) { w[t] = w[t] / tot * vs[t]; if (w[t] > mc) mc = w[t]; }
        float u = mc / 32767.f; if (u < 1e-12f) u = 1e-12f; ws[h] = u;
        for (int t = 0; t < n; t++) { int32_t k = n1_rne(w[t] / u); if (k < 0) k = 0; if (k > 32767) k = 32767; wq[h][t] = k; }
        for (int t = n; t < n16; t++) wq[h][t] = 0; }
#ifdef N1_RSP                                   /* 128 * 32767 * 128 < 2^31 */
    const n1_lane *S = n1_rsp_sums(kv, wq[0], n);
    for (int h = 0; h < 8; h++) for (int i = 0; i < 64; i++) { const n1_lane *b = S + 16 * (h >> 1) + (h & 1) + 2 * (i >> 3); acc[64 * h + i] = LANE(b, i & 7); }
#else
    for (int h = 0; h < 8; h++) for (int i = 0; i < 64; i++) { int32_t s = 0; for (int t = 0; t < n; t++) s += wq[h][t] * kv->v[h / 2][i >> 3][t][i & 7]; acc[64 * h + i] = s; }
#endif
    for (int h = 0; h < 8; h++) for (int i = 0; i < 64; i++) av[64 * h + i] = (float)acc[64 * h + i] * ws[h];
    N1_T1(0); N1_TRACE(append ? "av" : "av.reread", n1_crcf(av, 512));
    n1_w4(y, n1_load(lo), 512, 512, av);
    N1_TRACE(append ? "attn" : "attn.reread", n1_crcf(y, 512));
}

/* ---- routed experts */
static int n1_pow2(int16_t *q, const float *x) {
    float a = n1_peak(x, 512); if (a < 1e-8f) a = 1e-8f; float r = 8191.f / a; uint32_t u; memcpy(&u, &r, 4); int k = (int)(u >> 23) - 127;
    if (k < 0 || k > 30) { n1_err = "pow2 range"; k = 0; } float s = (float)(1u << k); for (int i = 0; i < 512; i++) q[i] = n1_clip(n1_rne(x[i] * s), 8191); return k;
}
static inline int32_t n1_mf(int32_t a, int32_t b) { int32_t r = (a * b + 16384) >> 15; return r > 32767 ? 32767 : r < -32768 ? -32768 : r; }
static void n1_experts(float *y, int L, const float *u1, const float *u2, const int16_t *ids, const int16_t *mq) {
    static const uint32_t up[5] = { RES_CORE_0_UP_SHARED, RES_CORE_1_UP_SHARED, RES_CORE_2_UP_SHARED, RES_CORE_3_UP_SHARED, RES_CORE_4_UP_SHARED };
    static int16_t x1[512] __attribute__((aligned(16))), x2[512] __attribute__((aligned(16))); static int64_t acc[512], us[32]; int k1 = n1_pow2(x1, u1), k2 = n1_pow2(x2, u2), gs = k1 + 2, cs = k2 + 3 - N1_HX;
    N1_TRACE("x1", n1_crcs(x1, 512)); N1_TRACE("x2", n1_crcs(x2, 512)); if (cs < 0) { n1_err = "content shift"; cs = 0; }
    memset(us, 0, sizeof us); N1_GEMV(us, n1_res + up[L], 32, 512, x2); memset(acc, 0, sizeof acc);
#ifdef N1_RSP
    n1_rsp_pairs(acc, L, x1, x2, us, ids, mq, gs, cs);
#else
    for (int e = 0; e < 32; e++) {
        int64_t g[64] = { 0 }, c[64] = { 0 }; int16_t h[64]; n1_read(n1_buf, N1_EXPERT[L][ids[e]], 41280);
        n1_gold(g, n1_buf, 64, 512, x1, 1); n1_gold(c, n1_buf + TILES(64, 512), 32, 512, x2, 1); memcpy(c + 32, us, sizeof us);
        for (int i = 0; i < 64; i++) { int64_t a = g[i] >> gs, b = c[i] >> cs; a = a < -128 ? -128 : a > 127 ? 127 : a; if (b > 8191 || b < -8191) { n1_sat++; b = b > 0 ? 8191 : -8191; }
            uint16_t l; memcpy(&l, n1_res + RES_SILU_LUT + 2 * (128 + a), 2); h[i] = n1_mf(n1_mf((int16_t)BE16(l), (int32_t)b), mq[e]); }
        n1_gold(acc, n1_buf + TILES(64, 512) + TILES(32, 512), 512, 64, h, 1);
    }
#endif
    for (int i = 0; i < 512; i++) y[i] = (float)acc[i] * (1.f / (1 << (N1_HX + 6))) * 11.3185f;
    N1_TRACE("pair", n1_crcf(y, 512));
}
static void n1_route(int16_t *ids, int16_t *mq, int L, int site, const float *z) {
    static int16_t q[512] __attribute__((aligned(16))); static float s[256], o[256];
    for (int i = 0; i < 512; i++) { float v = z[i] * 256.f, a = floorf(fabsf(v) + 0.5f); if (a > 32767.f) a = 32767.f; q[i] = v < 0 ? -(int)a : (int)a; }
    N1_TRACE("route.q", n1_crcs(q, 512)); n1_w8(s, N1_ROUTE[L], q, 1.f / 256.f); N1_TRACE("route.logit", n1_crcf(s, 256));
    N1_T0; for (int i = 0; i < 256; i++) { s[i] = n1_sig(s[i]); o[i] = s[i] + n1_resf(RES_ROUTE_OFFSET, 256 * site + i); }
    /* the 32 largest in order, lowest index first on a tie: insertion into a sorted list */
    float top[33], t = 0; int m = 0; for (int i = 0; i < 256; i++) { float v = o[i]; if (m == 32 && !(v > top[31])) continue; int j = m < 32 ? m++ : 31; for (; j && v > top[j - 1]; j--) { top[j] = top[j - 1]; ids[j] = ids[j - 1]; } top[j] = v; ids[j] = i; }
    for (int e = 0; e < 32; e++) t = e ? t + s[ids[e]] : s[ids[e]];
#ifdef N1_RSP
    n1_prefetch(L, ids);
#endif
    if (t < 1e-9f) t = 1e-9f;
    for (int e = 0; e < 32; e++) { int32_t m = n1_rne(s[ids[e]] / t * 32768.f); mq[e] = m > 32767 ? 32767 : m; }
    N1_T1(1); N1_TRACE("route.ids", n1_crcs(ids, 32)); N1_TRACE("route.mix", n1_crcs(mq, 32));
}
/* ---- one core visit, in place. kv: this visit's 128-entry cache */
static void n1_core(float *x, int L, int pass, n1_kv *kv, int p) {
    static float zr[512], z[512], r[512], u1[512], u2[512], ch[512], t[512], mid[64]; static int16_t ids[32], mq[32]; int site = 5 * pass + L; const uint8_t *w;
    N1_SITE(site);
    n1_rms(zr, x, 0, RES_ATTENTION_GAIN + 2048 * (site + 2)); n1_route(ids, mq, L, site, zr);
    w = n1_load(N1_QKV[L]); n1_attn(r, w, N1_O[L], zr, kv, p, 1);
    if (L == 4) { for (int i = 0; i < 512; i++) x[i] += r[i]; n1_rms(z, x, 0, RES_REREAD_GAIN + 2048 * pass); w = n1_load(N1_QKV[L]); n1_attn(r, w, N1_O[L], z, kv, p, 0); }
    for (int i = 0; i < 512; i++) x[i] += r[i];
    n1_rms(z, x, 0, RES_FFN_GAIN + 2048 * (site + 2));
    w = n1_load(N1_REFINE[0]); n1_glu3(t, w, 128, z); for (int i = 0; i < 512; i++) t[i] = z[i] + t[i]; n1_rms(u1, t, 0, ~0u);
    n1_glu3(t, w, 128, u1); for (int i = 0; i < 512; i++) t[i] = u1[i] + t[i]; n1_rms(u2, t, 0, ~0u);
    n1_experts(ch, L, u1, u2, ids, mq);
    n1_glu3(t, n1_load(N1_SHARED[L]), 128, z); for (int i = 0; i < 512; i++) ch[i] += t[i];
    if (pass) { w = n1_load(pass == 1 ? N1_AD2[L] : N1_AD3[L]); n1_w4(mid, w, 64, 512, z); n1_w4(t, w + TILES(64, 512), 512, 64, mid); for (int i = 0; i < 512; i++) ch[i] += t[i]; }
    for (int i = 0; i < 512; i++) x[i] += ch[i];
    N1_TRACE("out", n1_crcf(x, 512));
}

/* ---- whole token. The includer also provides n1_row(dst, row): 64 big-endian bytes of the Engram table */
#ifdef N1_TOKEN
static void n1_row(uint8_t *dst, uint32_t row);
typedef struct { n1_kv kv[18]; int16_t ids[N1_WIN]; float raw[4][256]; int n; } n1_state;   /* kv: stem0 stem1 core[15] coda */
static void n1_dense(float *x, int d, int gi, n1_kv *kv, int p) {
    static float z[512], r[512]; const t64_blk (*b)[sizeof N1_DENSE[0] / sizeof(t64_blk)] = N1_DENSE + 7 * d;
    N1_SITE(gi - 2); n1_rms(z, x, 0, RES_ATTENTION_GAIN + 2048 * gi);
    /* one projection at a time: q k v fit the staging buffer together */
    uint8_t *keep = n1_buf; n1_stage(b[0]); n1_buf += TILES(512, 512); n1_stage(b[1]); n1_buf += TILES(256, 512); n1_stage(b[2]); n1_buf = keep;
    n1_attn(r, keep, b[3], z, kv, p, 1);
    for (int i = 0; i < 512; i++) x[i] += r[i];
    static float a[1152], c[1152]; n1_rms(z, x, 0, RES_FFN_GAIN + 2048 * gi);
    n1_w4(a, n1_load(b[4]), 1152, 512, z); n1_w4(c, n1_load(b[5]), 1152, 512, z);
    for (int i = 0; i < 1152; i++) a[i] = a[i] * n1_sig(a[i]) * c[i];
    n1_w4(r, n1_load(b[6]), 512, 1152, a); for (int i = 0; i < 512; i++) x[i] += r[i];
}
static void n1_engram(float *x, n1_state *s) {
    static const uint32_t size[8] = { 1u << 22, 1u << 20, 1u << 20, 1u << 20, 1u << 18, 1u << 18, 1u << 18, 1u << 18 };
    static const uint32_t salt[7] = { 0x47B55D71, 0xAE613E3B, 0x735A2D39, 0xE214C617, 0x236A71CD, 0xBBEF930D, 0x3107FAB9 };
    static float f[256], xr[512], kr[512]; int p = s->n - 1; float *raw = s->raw[p & 3]; const int16_t *t = s->ids + p; uint32_t off = 0;
    for (int b = 0; b < 8; b++) { int order = b == 0 ? 2 : b < 4 ? 3 : 4; uint32_t r; uint8_t h[64];
        if (p < order - 1) memset(raw + 32 * b, 0, 128);
        else { if (!b) r = t[-1] * 2048 + t[0]; else { r = salt[b - 1]; for (int i = order - 1; i >= 0; i--) r = (r ^ (uint32_t)t[-i]) * 16777619u; r &= size[b] - 1; }
            n1_row(h, off + r); for (int i = 0; i < 32; i++) raw[32 * b + i] = n1_half(h[2 * i] << 8 | h[2 * i + 1]); }
        off += size[b]; }
    memcpy(f, raw, sizeof f);
    for (int d = 0; d < 4 && d <= p; d++) for (int i = 0; i < 256; i++) f[i] += s->raw[(p - d) & 3][i] * n1_resf(RES_ENGRAM_FILTER, 256 * d + i);
    for (int i = 0; i < 256; i++) if (p < (i < 32 ? 1 : i < 128 ? 2 : 3)) f[i] = 0;
    N1_TRACE("engram.feat", n1_crcf(f, 256));
    const uint8_t *w = n1_load(N1_NGRAM[0]); static float kv[1024]; n1_w4(kv, w, 1024, 256, f); const float *k = kv, *v = kv + 512;
    n1_rms(xr, x, 0, ~0u); n1_rms(kr, k, 0, ~0u); float g = 0; for (int i = 0; i < 512; i++) { float m = xr[i] * kr[i]; g = i ? g + m : m; }
    g = n1_sig(g / sqrtf(512.f)); for (int i = 0; i < 512; i++) x[i] += g * v[i];
    N1_TRACE("engram.out", n1_crcf(x, 512));
}
/* append token, fill y[2048], return the greedy choice (lowest id wins a tie) */
static int n1_step(n1_state *s, int tok, float *y) {
    static float x[512], z[512]; static int16_t q[512] __attribute__((aligned(16))); int p = s->n; if (p >= N1_WIN) { n1_err = "window full"; return 0; }
    s->ids[p] = tok; s->n = p + 1;
    const t64_blk *b = &N1_HEAD[0][tok / 128]; static uint8_t e[528] __attribute__((aligned(16)));
    /* cart reads stay 8-byte aligned in RAM and even on the cart */
    n1_read(e, b->cart + 512 * (tok % 128), 512); for (int i = 0; i < 512; i++) x[i] = (int8_t)e[i];
    n1_read(e, b->cart + 65536 + 2 * (tok % 128), 16); float rs = n1_half(e[0] << 8 | e[1]); for (int i = 0; i < 512; i++) x[i] *= rs;
    N1_SITE(99); N1_TRACE("embed", n1_crcf(x, 512));
    n1_dense(x, 0, 0, &s->kv[0], p); N1_SITE(99); N1_TRACE("stem0.out", n1_crcf(x, 512)); n1_engram(x, s);
    n1_dense(x, 1, 1, &s->kv[1], p); N1_SITE(99); N1_TRACE("stem1.out", n1_crcf(x, 512));
    for (int i = 0; i < 15; i++) n1_core(x, i % 5, i / 5, &s->kv[2 + i], p);
    n1_dense(x, 2, 17, &s->kv[17], p); N1_SITE(99); N1_TRACE("coda.out", n1_crcf(x, 512));
    n1_rms(z, x, 0, RES_FINAL_GAIN); float a = n1_peak(z, 512); if (a < 1e-8f) a = 1e-8f; a /= 8191.f; float inv = 1.f / a;
    for (int i = 0; i < 512; i++) q[i] = n1_clip(n1_rne(z[i] * inv), 8191);
    N1_TRACE("head.q", n1_crcs(q, 512)); n1_w8(y, N1_HEAD[0], q, a); n1_peak(y, 2048); int m = 0; for (int i = 1; i < 2048; i++) if (y[i] > y[m]) m = i;
    return m;
}
#endif
#endif
