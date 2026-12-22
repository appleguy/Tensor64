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
/* keys and values of 16 positions of one layer. The layers lie side by side, b[N1_KVN * (t / 16)] for position t, so the positions not yet reached are one free piece of RAM, which n1_rsp.h uses for experts */
enum { N1_KVN = 18 };
typedef struct { int8_t k[4][2][64][8], v[4][8][16][8]; } __attribute__((aligned(16))) n1_kvb;
typedef struct { n1_kvb *b; float ks[4][N1_WIN] __attribute__((aligned(16))), vs[4][N1_WIN]; } n1_kv;
static n1_kvb *n1_kv_init(n1_kv *kv, int n, n1_kvb *m) { for (int i = 0; i < n; i++) kv[i].b = m + i; return m; }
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
static void n1_prefetch(int L, const int16_t *ids, int site);  /* start loading the routed experts; after the last core visit also the next dense layers */
static const uint8_t *n1_streamed(const t64_blk *b);           /* dense weights read ahead, in the order n1_step uses them */
static void n1_freed(void);                                    /* everything asked for so far has been used */
static void n1_wake(int p); static void n1_rest(void);          /* background reads run only inside n1_step */
static void n1_rsp_pairs_go(const uint8_t *up, const int16_t *x1, const int *sum, const int16_t *mq, int gs, int cs);
static void n1_rsp_ahead(const float *x, const float *a, const float *b, float inv, int site); static void n1_rsp_x1(const int16_t *x1, const int *sum); static int16_t *n1_rsp_x2(void);
static const uint32_t *n1_rsp_pairs_get(void);              /* 64 blocks of eight sums, see n1_lane8 */
/* d[query head][position] = sum of c * key; c is 4 times the operand (fits 16 bits). a[query head][dim] = sum of w * value, w zero past the last position */
typedef struct { uint16_t lo[8]; int16_t hi[8]; } n1_lane;
#define LANE(b, i) ((int32_t)((uint32_t)(b)[(i) >> 3].hi[(i) & 7] << 16 | (b)[(i) >> 3].lo[(i) & 7]))
static const n1_lane *n1_rsp_dots(const n1_kv *kv, const int16_t *c4, int n);     /* [4][16][2] */
static const n1_lane *n1_rsp_sums(const n1_kv *kv, const int16_t *w, int n);      /* [4][8][2] */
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
/* nearest even integer of a value well inside +-2^22 */
static inline int32_t n1_ri(float v) { v += 12582912.f; int32_t u; memcpy(&u, &v, 4); return u - 0x4B400000; }
static inline int32_t n1_clip(int32_t x, int32_t m) { return x > m ? m : x < -m ? -m : x; }
typedef uint32_t n1_ua __attribute__((may_alias));
#ifdef __mips__                         /* tables are aligned and big-endian */
typedef float n1_fa __attribute__((may_alias));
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
/* e^x for x <= 87; adding 1.5 * 2^23 rounds to the nearest even integer */
static inline float n1_expn(float x) {
    if (x < -86.f) return 0;
    float v = x * 0x1.715476p+0f, m = v + 12582912.f; uint32_t b; memcpy(&b, &m, 4); float r = (v - (m - 12582912.f)) * 0x1.62e43p-1f, p = 0x1.a01a02p-13f;
    p = p * r + 0x1.6c16c2p-10f; p = p * r + 0x1.111112p-7f; p = p * r + 0x1.555556p-5f; p = p * r + 0x1.555556p-3f; p = p * r + 0.5f; p = p * r + 1.f; p = p * r + 1.f;
    b = (b - 0x4B400000u + 127) << 23; float w; memcpy(&w, &b, 4); return p * w;
}
static inline float n1_exp(float x) { return n1_expn(x > 87.f ? 87.f : x); }
static float n1_sig(float x) { return 1.f / (1.f + n1_exp(-x)); }
/* the statements for j = 0 to 7, written out, so that eight values stay in registers. Loops read eight of one array, then eight of the next: arrays that share cache lines then cost one miss per line, not one per value */
#define N1_8(...) do { { enum { j = 0 }; __VA_ARGS__ } { enum { j = 1 }; __VA_ARGS__ } { enum { j = 2 }; __VA_ARGS__ } { enum { j = 3 }; __VA_ARGS__ } { enum { j = 4 }; __VA_ARGS__ } { enum { j = 5 }; __VA_ARGS__ } { enum { j = 6 }; __VA_ARGS__ } { enum { j = 7 }; __VA_ARGS__ } } while (0)
/* sigmoid within 0.0004, from a table; for decisions that do not need the last bit */
static float n1_sigt[258];
static inline float n1_sigq(float x) { float u = x * 16.f + 128.f; if (u < 0) u = 0; if (u > 255.9f) u = 255.9f; int k = (int)u; const float *t = n1_sigt + k; return t[0] + (u - (float)k) * (t[1] - t[0]); }
#ifdef __mips__                         /* magnitudes order like their bit patterns; a NaN is above infinity */
static float n1_peak(const float *x, int n) { const n1_ua *u = (const n1_ua *)x; uint32_t m = 0; for (int i = 0; i < n; i++) { uint32_t b = u[i] & 0x7fffffff; if (b > m) m = b; } float a; memcpy(&a, &m, 4); if (!(a <= 3e38f)) n1_err = "nonfinite"; return a; }
#else
static float n1_peak(const float *x, int n) { float a = 0; for (int i = 0; i < n; i++) { float b = fabsf(x[i]); if (!(b <= 3e38f)) n1_err = "nonfinite"; if (b > a) a = b; } return a; }
#endif
/* Results are written eight at a time to whole cache lines. N1_OWN takes the two lines without reading them from RAM first; every byte must then be written, so such arrays are aligned to 16 */
#define N1_A16 __attribute__((aligned(16)))
#ifdef __mips__
#define N1_OWN(p) __asm__ volatile("cache 0xd,0(%0); cache 0xd,16(%0)" :: "r"(p) : "memory")
#define N1_OWN1(p) __asm__ volatile("cache 0xd,0(%0)" :: "r"(p) : "memory")
#else
#define N1_OWN(p) ((void)0)
#define N1_OWN1(p) ((void)0)
#endif
static inline uint32_t n1_mag(float v) { uint32_t u; memcpy(&u, &v, 4); return u & 0x7fffffff; }
static inline float n1_top(uint32_t m) { float a; memcpy(&a, &m, 4); if (!(a <= 3e38f)) n1_err = "nonfinite"; return a; }
/* y = x / rms(x) * gain, s the sum of squares of x; returns the peak of y. gain: resident offset or ~0u */
static float n1_inv;                            /* 1 / rms of the last n1_norm */
static float n1_norm(float *y, const float *x, float s, uint32_t gain) {
    float inv = n1_inv = 1.f / sqrtf(s / 512.f + 1e-5f); uint32_t m = 0;
    for (int i = 0; i < N1_W; i += 8, x += 8, y += 8) { float v[8]; N1_8(v[j] = x[j] * inv;); if (gain != ~0u) N1_8(v[j] *= n1_resf(gain, i + j);); N1_OWN(y); N1_8(uint32_t u = n1_mag(v[j]); y[j] = v[j]; if (u > m) m = u;); }
    return n1_top(m);
}
static float n1_rms(float *y, const float *x, uint32_t gain) { float s = 0; for (int i = 0; i < N1_W; i += 8) N1_8(s += x[i + j] * x[i + j];); return n1_norm(y, x, s, gain); }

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
/* y = W x in three steps, so that the RSP multiplies while the CPU works on something else.
 * prep: quantize x (up to 512 values with largest magnitude pk) into operand slot o. go: start W with that operand, result into slot r; waits for the product before it.
 * get: rows from..from+n of result r as floats, waiting for them if needed. Slots may be reused once their readers are done. */
#ifdef N1_RSP
static void n1_w4_prep(int o, const float *x, int cols, float pk);
static void n1_w4_go(int o, int r, const uint8_t *t, int rows);
static void n1_w4_get(float *y, int r, int from, int n);
static void n1_w4wide(float *y, const uint8_t *t, int rows, int cols, const float *x, float pk);     /* any width, all at once */
static void n1_idle(void);                                                                /* wait for the RSP */
#else
static struct { int16_t q[512] __attribute__((aligned(16))); float f; int cols; } n1_op[5]; static struct { int64_t o[1152]; float f; } n1_rs[4];
static void n1_idle(void) {}
static void n1_out(float *y, const int64_t *o, int n, float f) { for (int i = 0; i < n; i++) { if (o[i] > INT32_MAX || o[i] < INT32_MIN) n1_err = "Q6 range"; y[i] = (float)(int32_t)o[i] * f; } }
static void n1_w4_prep(int o, const float *x, int cols, float pk) {
    if (pk < 1e-8f) pk = 1e-8f; float s = pk / 8191.f, inv = 1.f / s; n1_op[o].f = s / 64.f; n1_op[o].cols = cols; for (int i = 0; i < cols; i++) n1_op[o].q[i] = n1_clip(n1_rne(x[i] * inv), 8191);
}
static void n1_w4_go(int o, int r, const uint8_t *t, int rows) { n1_rs[r].f = n1_op[o].f; memset(n1_rs[r].o, 0, sizeof n1_rs[r].o); N1_GEMV(n1_rs[r].o, t, rows, n1_op[o].cols, n1_op[o].q); }
static void n1_w4_get(float *y, int r, int from, int n) { n1_out(y, n1_rs[r].o + from, n, n1_rs[r].f); }
static void n1_w4wide(float *y, const uint8_t *t, int rows, int cols, const float *x, float pk) {
    static int16_t q[1152] __attribute__((aligned(16))); static int64_t o[1152]; float a = pk; if (a < 1e-8f) a = 1e-8f;
    float s = a / 8191.f, inv = 1.f / s;
    for (int i = 0; i < cols; i++) q[i] = n1_clip(n1_rne(x[i] * inv), 8191);
    memset(o, 0, rows * sizeof *o); N1_GEMV(o, t, rows, cols, q); n1_out(y, o, rows, s / 64.f);
}
#endif
/* eight results at a time: n1_w4_at gives the block that holds row i of result r, waiting for it if needed; n1_w4_8 converts it */
#ifndef N1_RSP
static const int64_t *n1_w4_at(int r, int i) { return n1_rs[r].o + i; }
static float n1_w4_f(int r) { return n1_rs[r].f; }
static void n1_w4_8(float *v, const int64_t *o, float f) { n1_out(v, o, 8, f); }
#define N1_RES const int64_t
#else
/* eight sums kept as [8 low halves][8 high halves], times f */
static inline void n1_lane8(float *v, const n1_ua *b, float f) {
#define N1_2(i) { uint32_t lo = b[i], hi = b[i + 4]; v[2 * i] = (float)(int32_t)((hi & 0xffff0000u) | lo >> 16) * f; v[2 * i + 1] = (float)(int32_t)(hi << 16 | (lo & 0xffff)) * f; }
    N1_2(0) N1_2(1) N1_2(2) N1_2(3)
}
#define N1_RES const n1_ua
#define n1_w4_8 n1_lane8
static const n1_ua *n1_w4_at(int r, int i); static float n1_w4_f(int r);
#endif
/* y = b + result, y may be b; returns the sum of squares of y */
static float n1_w4_add(float *y, const float *b, int r) {
    float s = 0, f = n1_w4_f(r); for (int i = 0; i < 512; i += 8, y += 8, b += 8) { float v[8]; N1_RES *o = n1_w4_at(r, i); n1_w4_8(v, o, f); N1_8(v[j] = b[j] + v[j];); N1_OWN(y); N1_8(y[j] = v[j]; s += v[j] * v[j];); }
    return s;
}
/* a = a * result; returns the peak of a */
static float n1_w4_mul(float *a, int r, int from, int n) {
    float f = n1_w4_f(r); uint32_t m = 0; for (int i = 0; i < n; i += 8, a += 8) { float v[8]; N1_RES *o = n1_w4_at(r, from + i); n1_w4_8(v, o, f); N1_8(float t = a[j] * v[j]; uint32_t u = n1_mag(t); a[j] = t; if (u > m) m = u;); }
    return n1_top(m);
}
static inline uint32_t n1_rcrc(int r) { static float y[512] N1_A16; n1_w4_get(y, r, 0, 512); return n1_crcf(y, 512); }      /* for traces */
/* weights already in RAM, by image offset; 0 when not kept. The includer may define N1_KEPT */
#ifndef N1_KEPT
#define N1_KEPT(cart) ((const uint8_t *)0)
#endif
/* always stages into n1_buf */
static const uint8_t *n1_stage(const t64_blk *b) { n1_idle(); uint32_t n = 0; for (; b->bytes; b++) { n1_read(n1_buf + n, b->cart, b->bytes); n += b->bytes; } return n1_buf; }
#ifdef N1_RSP
static const uint8_t *n1_load(const t64_blk *b) { const uint8_t *k = N1_KEPT(b->cart); return k ? k : n1_streamed(b); }
#else
static void n1_wake(int p) {} static void n1_rest(void) {} static void n1_freed(void) {}
static const uint8_t *n1_load(const t64_blk *b) { const uint8_t *k = N1_KEPT(b->cart); return k ? k : n1_stage(b); }
#endif
#define TILES(r, c) ((r) / 32 * ((c) / 64) * N1_TILE)
/* a = g * sigmoid(g), g rows 0..h of result r */
static void n1_glu(float *a, int r, int h) {
    float f = n1_w4_f(r); for (int i = 0; i < h; i += 8, a += 8) { float v[8]; N1_RES *o = n1_w4_at(r, i); n1_w4_8(v, o, f); N1_OWN(a); for (int j = 0; j < 8; j++) a[j] = v[j] * n1_sig(v[j]); }
}
/* gate and up of h rows each from result r, gated in a; returns the peak */
static float n1_gate(float *a, int r, int h) { n1_glu(a, r, h); return n1_w4_mul(a, r, h, h); }
/* ---- W8 rows, 128 per block; logit = (dot * row scale) * m */
/* go: start a layer of up to 16 blocks on x. get: the logits of its block i, waiting for them if needed */
#ifdef N1_RSP
static void n1_w8_go(const t64_blk *b, const int16_t *x);
static void n1_w8_get(float *y, int i, float m);
/* one block for rsp_w8, in place and once: [16 groups][512 columns][8 lanes], lane l = row W8_LANE[l] of the group; then 128 float row scales in the last 512 bytes */
static void w8_prep(uint8_t *b) {
    static const uint8_t W8_LANE[8] = { 0, 4, 1, 5, 2, 6, 3, 7 }; static uint8_t g[4096]; float s[128];
    for (int k = 0; k < 16; k++) { uint8_t *o = b + 4096 * k; memcpy(g, o, 4096);
        for (int l = 0; l < 8; l++) { const uint8_t *i = g + 512 * W8_LANE[l]; for (int c = 0; c < 512; c++) o[8 * c + l] = i[c]; } }
    for (int r = 0; r < 128; r++) { const uint8_t *h = b + 65536 + 2 * r; s[r] = n1_half(h[0] << 8 | h[1]); }
    memcpy(b + 65536, s, 512);
}
#else
static int32_t n1_wd[16][128]; static float n1_ws[16][128];
static void n1_w8_go(const t64_blk *b, const int16_t *x) {
    for (int k = 0; b->bytes; b++, k++) { n1_read(n1_buf, b->cart, b->bytes); const int8_t *w = (const int8_t *)n1_buf;
        for (int r = 0; r < 128; r++) { int32_t d = 0; for (int i = 0; i < 512; i++) d += *w++ * x[i]; const uint8_t *s = n1_buf + 65536 + 2 * r; n1_wd[k][r] = d; n1_ws[k][r] = n1_half(s[0] << 8 | s[1]); } }
}
static void n1_w8_get(float *y, int i, float m) { for (int r = 0; r < 128; r++) y[r] = (float)n1_wd[i][r] * n1_ws[i][r] * m; }
#endif

/* ---- attention over kv[0..p]; q/k/v tiles contiguous in t */
static void n1_rope(float *x, int heads, int p) {
    #define N1_4(...) do { { enum { j = 0 }; __VA_ARGS__ } { enum { j = 1 }; __VA_ARGS__ } { enum { j = 2 }; __VA_ARGS__ } { enum { j = 3 }; __VA_ARGS__ } } while (0)
    float cs[32], sn[32]; for (int j = 0; j < 32; j++) cs[j] = n1_resf(RES_ROPE_COS, 32 * p + j); for (int j = 0; j < 32; j++) sn[j] = n1_resf(RES_ROPE_SIN, 32 * p + j);
    for (int h = 0; h < heads; h++, x += 64) for (int i = 0; i < 32; i += 4) { float a[4], b[4], c[4], s[4]; N1_4(a[j] = x[i + j];); N1_4(b[j] = x[i + 32 + j];); N1_4(c[j] = cs[i + j];); N1_4(s[j] = sn[i + j];); N1_4(x[i + j] = a[j] * c[j] - b[j] * s[j];); N1_4(x[i + 32 + j] = b[j] * c[j] + a[j] * s[j];); }
}
static void n1_kvq(int8_t *q, float *scale, const float *x) {
    float a = n1_peak(x, 64), s = 1.f; if (a != 0) s = n1_half(n1_to_half(a / 127.f)); float inv = 1.f / s; *scale = s;
    for (int i = 0; i < 64; i++) q[i] = n1_clip(n1_rne(x[i] * inv), 127);
}
/* the product of the q tiles (then k and v when append) with x is already running into result 0 */
/* x += attention; returns the sum of squares of x */
static float n1_attn(float *x, const t64_blk *lo, n1_kv *kv, int p, int append) {
    static float q[1024] N1_A16, w[N1_WIN], av[512] N1_A16; static int16_t c[512] __attribute__((aligned(16))), wq[8][N1_WIN] __attribute__((aligned(16))); float qs[8], ws[8]; int n = p + 1, n16 = (n + 15) & ~15;
    n1_w4_get(q, 0, 0, 512); n1_rope(q, 8, p);
    for (int h = 0; h < 8; h++) { float a = n1_peak(q + 64 * h, 64); if (a < 1e-8f) a = 1e-8f; float s = qs[h] = a / 8191.f; double is = 1.0 / (double)s; for (int i = 64 * h; i < 64 * h + 64; i++) c[i] = 4 * n1_ri((float)((double)q[i] * is)); }
    if (append) { float *k = q + 512, *v = q + 768; n1_w4_get(k, 0, 512, 256); n1_rope(k, 4, p); n1_w4_get(v, 0, 768, 256); n1_kvb *o = N1_KVW(kv->b + N1_KVN * (p >> 4));
        for (int h = 0; h < 4; h++) { int8_t b[64] __attribute__((aligned(4))); n1_kvq(b, &kv->ks[h][p], k + 64 * h); for (int i = 0; i < 64; i++) o->k[h][p >> 3 & 1][i][p & 7] = b[i];
            n1_kvq(b, &kv->vs[h][p], v + 64 * h); for (int g = 0; g < 8; g++) memcpy(o->v[h][g][p & 15], b + 8 * g, 8); } }
    N1_T0;
#ifdef N1_RSP
    const n1_lane *D = n1_rsp_dots(kv, c, n);
#else
    static int32_t d[8][N1_WIN], acc[512];
    for (int h = 0; h < 8; h++) for (int t = 0; t < n; t++) { int32_t s = 0; for (int i = 0; i < 64; i++) s += (c[64 * h + i] >> 2) * kv->b[N1_KVN * (t >> 4)].k[h / 2][t >> 3 & 1][i][t & 7]; d[h][t] = s; }
#endif
    /* softmax. Here and above, a float quotient a / b is the rounded double a * (1 / b), always: no quotient of floats lies within 2^-49 of a rounding midpoint */
    for (int h = 0; h < 8; h++) { const float *ks = kv->ks[h / 2], *vs = kv->vs[h / 2]; float mx = -INFINITY, tot = 0, mc = 0, f = qs[h] * 0.125f;
#ifdef N1_RSP
        const n1_ua *b = (const n1_ua *)(D + 32 * (h >> 1) + (h & 1));
        for (int t = 0; t < n; t += 8, b += 16) for (int i = 0; i < 4; i++) { uint32_t lo = b[i], hi = b[i + 4]; int32_t l = (hi & 0xffff0000u) | lo >> 16, r = hi << 16 | (lo & 0xffff);
            float u = (float)l * f * ks[t + 2 * i], v = (float)r * f * ks[t + 2 * i + 1]; w[t + 2 * i] = u; w[t + 2 * i + 1] = v; if (t + 2 * i < n && u > mx) mx = u; if (t + 2 * i + 1 < n && v > mx) mx = v; }
#else
        for (int t = 0; t < n; t++) { w[t] = (float)d[h][t] * f * ks[t]; if (w[t] > mx) mx = w[t]; }
#endif
        for (int t = 0; t < n; t++) { float e = n1_expn(w[t] - mx); w[t] = e; tot = t ? tot + e : e; }
        double it = 1.0 / (double)tot; for (int t = 0; t < n; t++) { float a = (float)((double)w[t] * it) * vs[t]; w[t] = a; if (a > mc) mc = a; }
        float u = mc / 32767.f; if (u < 1e-12f) u = 1e-12f; ws[h] = u; double iu = 1.0 / (double)u;
        for (int t = 0; t < n; t++) wq[h][t] = n1_ri((float)((double)w[t] * iu));      /* 0 to 32767: weights and scales are not negative */
        for (int t = n; t < n16; t++) wq[h][t] = 0; }
#ifdef N1_RSP                                   /* 128 * 32767 * 128 < 2^31 */
    const n1_lane *S = n1_rsp_sums(kv, wq[0], n); uint32_t top = 0;
    for (int h = 0; h < 8; h++) { float *y = av + 64 * h, f = ws[h]; const n1_ua *b = (const n1_ua *)(S + 16 * (h >> 1) + (h & 1));
        for (int i = 0; i < 64; i += 8, y += 8, b += 16) { float v[8]; n1_lane8(v, b, f); N1_OWN(y); N1_8(uint32_t u = n1_mag(v[j]); y[j] = v[j]; if (u > top) top = u;); } }
    float pk = n1_top(top);
#else
    for (int h = 0; h < 8; h++) for (int i = 0; i < 64; i++) { int32_t s = 0; for (int t = 0; t < n; t++) s += wq[h][t] * kv->b[N1_KVN * (t >> 4)].v[h / 2][i >> 3][t & 15][i & 7]; acc[64 * h + i] = s; }
    for (int h = 0; h < 8; h++) for (int i = 0; i < 64; i++) av[64 * h + i] = (float)acc[64 * h + i] * ws[h];
    float pk = n1_peak(av, 512);
#endif
    N1_T1(0); N1_TRACE(append ? "av" : "av.reread", n1_crcf(av, 512));
    n1_w4_prep(0, av, 512, pk); n1_w4_go(0, 0, n1_load(lo), 512); float ss = n1_w4_add(x, x, 0);
    N1_TRACE(append ? "attn" : "attn.reread", n1_rcrc(0)); return ss;
}

/* ---- routed experts */
/* q = x * 2^k rounded, a the peak of x, sum: of each 64 values */
static int n1_pow2(int16_t *q, const float *x, float a, int *sum) {
    if (a < 1e-8f) a = 1e-8f; float r = 8191.f / a; uint32_t u; memcpy(&u, &r, 4); int k = (int)(u >> 23) - 127;
    if (k < 0 || k > 30) { n1_err = "pow2 range"; k = 0; } float s = (float)(1u << k);
    for (int g = 0; g < 8; g++) { int t = 0; for (int i = 0; i < 64; i += 8, x += 8, q += 8) { N1_OWN1(q); N1_8(int v = n1_ri(x[j] * s); q[j] = v; t += v;); } sum[g] = t; } return k;
}
static inline int32_t n1_mf(int32_t a, int32_t b) { int32_t r = (a * b + 16384) >> 15; return r > 32767 ? 32767 : r < -32768 ? -32768 : r; }
/* go: start the 32 experts. get: their sum */
static int64_t n1_ea[512];
static int n1_mixk;       /* mixture weights carry this many extra bits (set by n1_choose) */
static int16_t n1_x1[512] N1_A16; static int n1_k1;
/* first the input of the gates, as soon as it is known; a1, a2: peaks */
static void n1_experts_x1(const float *u1, float a1) {
    int sum[8]; n1_k1 = n1_pow2(n1_x1, u1, a1, sum);
#ifdef N1_RSP
    n1_rsp_x1(n1_x1, sum);
#endif
}
static void n1_experts_go(int L, const float *u2, float a2, const int16_t *ids, const int16_t *mq) {
    static const uint32_t up[5] = { RES_CORE_0_UP_SHARED, RES_CORE_1_UP_SHARED, RES_CORE_2_UP_SHARED, RES_CORE_3_UP_SHARED, RES_CORE_4_UP_SHARED };
    int16_t *x1 = n1_x1; int sum[8];
#ifdef N1_RSP
    int16_t *x2 = n1_rsp_x2();
#else
    static int16_t x2[512];
#endif
    int k2 = n1_pow2(x2, u2, a2, sum), gs = n1_k1 + 2, cs = k2 + 3 - N1_HX;
    N1_TRACE("x1", n1_crcs(x1, 512)); N1_TRACE("x2", n1_crcs(x2, 512)); if (cs < 0) { n1_err = "content shift"; cs = 0; }
#ifdef N1_RSP
    n1_rsp_pairs_go(n1_res + up[L], x1, sum, mq, gs, cs);
#else
    static int64_t us[32]; int64_t *acc = n1_ea; memset(us, 0, sizeof us); N1_GEMV(us, n1_res + up[L], 32, 512, x2); memset(acc, 0, sizeof n1_ea);
    for (int e = 0; e < 32; e++) {
        int64_t g[64] = { 0 }, c[64] = { 0 }; int16_t h[64]; n1_read(n1_buf, N1_EXPERT[L][ids[e]], 41280);
        n1_gold(g, n1_buf, 64, 512, x1, 1); n1_gold(c, n1_buf + TILES(64, 512), 32, 512, x2, 1); memcpy(c + 32, us, sizeof us);
        for (int i = 0; i < 64; i++) { int64_t a = g[i] >> gs, b = c[i] >> cs; a = a < -128 ? -128 : a > 127 ? 127 : a; if (b > 8191 || b < -8191) { n1_sat++; b = b > 0 ? 8191 : -8191; }
            uint16_t l; memcpy(&l, n1_res + RES_SILU_LUT + 2 * (128 + a), 2); h[i] = n1_mf(n1_mf((int16_t)BE16(l), (int32_t)b), mq[e]); }
        n1_gold(acc, n1_buf + TILES(64, 512) + TILES(32, 512), 512, 64, h, 1);
    }
#endif
}
/* x += their sum + a + b */
static void n1_experts_get(float *x, const float *a, const float *b) {
    const float f = 1.f / (float)(1 << (N1_HX + 6 + n1_mixk)) * 11.3185f;      /* the first factor is a power of two */
#ifdef N1_RSP
    const n1_ua *o = (const n1_ua *)n1_rsp_pairs_get();
#define N1_CH(v) n1_lane8(v, o, f); o += 8
#else
    const int64_t *o = n1_ea;
#define N1_CH(v) for (int j = 0; j < 8; j++) v[j] = (float)*o++ * f
#endif
    for (int i = 0; i < 512; i += 8, x += 8, a += 8, b += 8) { float v[8]; N1_CH(v); N1_8(v[j] += a[j];); N1_8(v[j] += b[j];); N1_8(x[j] += v[j];); }
}
static void n1_routeq(int16_t *q, const float *z) {      /* 8 fraction bits, halves away from zero */
    for (int i = 0; i < 512; i++) { float v = z[i] * 256.f, a = fabsf(v) + 0.5f; int k = a < 32768.f ? (int)a : 32767; q[i] = v < 0 ? -k : k; }
    N1_TRACE("route.q", n1_crcs(q, 512));
}
static int16_t n1_like[33];                     /* 32 different experts, best those expected to be chosen next */
static void n1_like_init(void) { for (int i = 0; i < 32; i++) n1_like[i] = i; for (int i = 0; i < 258; i++) n1_sigt[i] = n1_sig((float)(i - 128) / 16.f); }
static void n1_choose(int16_t *ids, int16_t *mq, int L, int site, float *s) {
    static float o[256]; if (!n1_sigt[128]) n1_like_init(); N1_TRACE("route.logit", n1_crcf(s, 256));
    N1_T0; const uint32_t off = RES_ROUTE_OFFSET + 1024 * site; for (int i = 0; i < 256; i++) { int k = n1_ri(s[i] * 16.f) + 128; if ((unsigned)k > 256) k = k < 0 ? 0 : 256; o[i] = n1_sigt[k] + n1_resf(off, i); }      /* within 0.0084 */
    /* no 32nd largest is below the smallest of any 32; what is below that for certain needs no exact value */
    float least = INFINITY; for (int e = 0; e < 32; e++) if (o[n1_like[e]] < least) least = o[n1_like[e]]; least -= 0.0175f;
    /* the 32 largest in order, lowest index first on a tie: insertion into a sorted list */
    float top[33], t = 0; int m = 0; for (int i = 0; i < 256; i++) { if (o[i] < least) continue; s[i] = n1_sig(s[i]); float v = s[i] + n1_resf(off, i); if (m == 32 && !(v > top[31])) continue; int j = m < 32 ? m++ : 31; for (; j && v > top[j - 1]; j--) { top[j] = top[j - 1]; ids[j] = ids[j - 1]; } top[j] = v; ids[j] = i; }
    for (int e = 0; e < 32; e++) t = e ? t + s[ids[e]] : s[ids[e]];
#ifdef N1_RSP
    n1_prefetch(L, ids, site);
#endif
    if (t < 1e-9f) t = 1e-9f;
    float w = 0; for (int e = 0; e < 32; e++) if (s[ids[e]] > w) w = s[ids[e]];
    w /= t;
    int k = 0; while (k < 8 && w * (float)(32768 << (k + 1)) <= 32767.f) k++;       /* shared headroom: largest weight still fits */
    n1_mixk = k;
    for (int e = 0; e < 32; e++) { int32_t m = n1_rne(s[ids[e]] / t * (float)(32768 << k)); mq[e] = m > 32767 ? 32767 : m; }
#ifndef N1_RSP
    memcpy(n1_like, ids, 64);
#endif
    N1_T1(1); N1_TRACE("route.ids", n1_crcs(ids, 32)); N1_TRACE("route.mix", n1_crcs(mq, 32));
}
/* ---- one core visit, in place. kv: this visit's 128-entry cache.
 * The order of the products keeps the RSP busy: whatever does not depend on the main chain runs while the CPU prepares the chain's next operand */
static void n1_core(float *x, int L, int pass, n1_kv *kv, int p) {
    static float z[512] N1_A16, ts[512] N1_A16, t[512] N1_A16, u1[512] N1_A16, u2[512] N1_A16, a[128] N1_A16, mid[64] N1_A16, s[256] N1_A16; static int16_t ids[32], mq[32], q[512] N1_A16; int site = 5 * pass + L, G = TILES(256, 512); float k, ss;
    N1_SITE(site);
    k = n1_rms(z, x, RES_ATTENTION_GAIN + 2048 * (site + 2)); n1_routeq(q, z); n1_w8_go(N1_ROUTE[L], q); n1_w4_prep(0, z, 512, k);
    n1_w8_get(s, 0, 1.f / 256.f);
    n1_w4_go(0, 0, n1_load(N1_QKV[L]), 1024); n1_w8_get(s + 128, 1, 1.f / 256.f); n1_choose(ids, mq, L, site, s);
    ss = n1_attn(x, N1_O[L], kv, p, 1);
    if (L == 4) { k = n1_norm(z, x, ss, RES_REREAD_GAIN + 2048 * pass); n1_w4_prep(0, z, 512, k); n1_w4_go(0, 0, n1_load(N1_QKV[L]), 512); ss = n1_attn(x, N1_O[L], kv, p, 0); }
    k = n1_norm(z, x, ss, RES_FFN_GAIN + 2048 * (site + 2)); n1_w4_prep(1, z, 512, k); const float inv = n1_inv;
    const t64_blk *ad = pass == 1 ? N1_AD2[L] : N1_AD3[L];
    /* two refine steps, each t = z + glu(z); beside them the shared glu of z (operand 3, results 2) and the adapter of z (operand 4, result 3) */
    n1_w4_go(1, 1, n1_load(N1_REFINE[0]), 256); k = n1_gate(a, 1, 128);
    n1_w4_go(1, 2, n1_load(N1_SHARED[L]), 256); n1_w4_prep(2, a, 128, k); n1_w4_go(2, 1, n1_load(N1_REFINE[0]) + G, 512);
    k = n1_gate(a, 2, 128); n1_w4_prep(3, a, 128, k);
    if (pass) n1_w4_go(1, 3, n1_load(ad), 64);
    ss = n1_w4_add(t, z, 1); const float p1 = n1_norm(u1, t, ss, ~0u); n1_w4_prep(2, u1, 512, p1);
    n1_w4_go(2, 1, n1_load(N1_REFINE[0]), 256); if (pass) { n1_w4_get(mid, 3, 0, 64); n1_w4_prep(4, mid, 64, n1_peak(mid, 64)); } k = n1_gate(a, 1, 128);
    n1_w4_go(3, 2, n1_load(N1_SHARED[L]) + G, 512); n1_w4_prep(2, a, 128, k); n1_experts_x1(u1, p1);
    n1_w4_go(2, 1, n1_load(N1_REFINE[0]) + G, 512);
    if (pass) n1_w4_go(4, 3, n1_load(ad) + TILES(64, 512), 512);
    ss = n1_w4_add(t, u1, 1); k = n1_norm(u2, t, ss, ~0u);
    n1_experts_go(L, u2, k, ids, mq); n1_w4_get(ts, 2, 0, 512);      /* results 2 and 3 are left alone by the experts */
    if (pass) n1_w4_get(t, 3, 0, 512); else memset(t, 0, sizeof t);
#ifdef N1_RSP
    n1_rsp_ahead(x, ts, t, inv, site);
#endif
    n1_experts_get(x, ts, t);
    N1_TRACE("out", n1_crcf(x, 512));
}

/* ---- whole token. The includer also provides n1_row(dst, row): 64 big-endian bytes of the Engram table */
#ifdef N1_TOKEN
static void n1_row(uint8_t *dst, uint32_t row);
typedef struct { n1_kv kv[18]; int16_t ids[N1_WIN]; float raw[4][256]; int n; } n1_state;   /* kv: stem0 stem1 core[15] coda */
static void n1_dense(float *x, int d, int gi, n1_kv *kv, int p) {
    static float z[512] N1_A16, r[512] N1_A16, a[1152] N1_A16; const t64_blk (*b)[sizeof N1_DENSE[0] / sizeof(t64_blk)] = N1_DENSE + 7 * d; float k;
    N1_SITE(gi - 2); k = n1_rms(z, x, RES_ATTENTION_GAIN + 2048 * gi); n1_w4_prep(0, z, 512, k);
#ifdef N1_RSP
    const uint8_t *w = n1_load(b[0]);          /* q, k and v together */
#else
    uint8_t *w = n1_buf; n1_stage(b[0]); n1_buf += TILES(512, 512); n1_stage(b[1]); n1_buf += TILES(256, 512); n1_stage(b[2]); n1_buf = w;
#endif
    n1_w4_go(0, 0, w, 1024); float ss = n1_attn(x, b[3], kv, p, 1);
    k = n1_norm(z, x, ss, RES_FFN_GAIN + 2048 * gi); n1_w4_prep(1, z, 512, k);
    n1_w4_go(1, 1, n1_load(b[4]), 1152); n1_w4_go(1, 2, n1_load(b[5]), 1152); n1_glu(a, 1, 1152); k = n1_w4_mul(a, 2, 0, 1152);
    n1_w4wide(r, n1_load(b[6]), 512, 1152, a, k); n1_freed(); for (int i = 0; i < 512; i++) x[i] += r[i];
}
static void n1_engram(float *x, n1_state *s) {
    static const uint32_t size[8] = { 1u << 22, 1u << 20, 1u << 20, 1u << 20, 1u << 18, 1u << 18, 1u << 18, 1u << 18 };
    static const uint32_t salt[7] = { 0x47B55D71, 0xAE613E3B, 0x735A2D39, 0xE214C617, 0x236A71CD, 0xBBEF930D, 0x3107FAB9 };
    static float f[256], xr[512] N1_A16, kr[512] N1_A16; int p = s->n - 1; float *raw = s->raw[p & 3]; const int16_t *t = s->ids + p; uint32_t off = 0;
    for (int b = 0; b < 8; b++) { int order = b == 0 ? 2 : b < 4 ? 3 : 4; uint32_t r; uint8_t h[64];
        if (p < order - 1) memset(raw + 32 * b, 0, 128);
        else { if (!b) r = t[-1] * 2048 + t[0]; else { r = salt[b - 1]; for (int i = order - 1; i >= 0; i--) r = (r ^ (uint32_t)t[-i]) * 16777619u; r &= size[b] - 1; }
            n1_row(h, off + r); for (int i = 0; i < 32; i++) raw[32 * b + i] = n1_half(h[2 * i] << 8 | h[2 * i + 1]); }
        off += size[b]; }
    memcpy(f, raw, sizeof f);
    for (int d = 0; d < 4 && d <= p; d++) for (int i = 0; i < 256; i++) f[i] += s->raw[(p - d) & 3][i] * n1_resf(RES_ENGRAM_FILTER, 256 * d + i);
    for (int i = 0; i < 256; i++) if (p < (i < 32 ? 1 : i < 128 ? 2 : 3)) f[i] = 0;
    N1_TRACE("engram.feat", n1_crcf(f, 256));
    const uint8_t *w = n1_load(N1_NGRAM[0]); static float kv[1024] N1_A16; n1_w4_prep(0, f, 256, n1_peak(f, 256)); n1_w4_go(0, 0, w, 1024); n1_w4_get(kv, 0, 0, 1024); n1_freed(); const float *k = kv, *v = kv + 512;
    n1_rms(xr, x, ~0u); n1_rms(kr, k, ~0u); float g = 0; for (int i = 0; i < 512; i++) { float m = xr[i] * kr[i]; g = i ? g + m : m; }
    g = n1_sig(g / sqrtf(512.f)); for (int i = 0; i < 512; i++) x[i] += g * v[i];
    N1_TRACE("engram.out", n1_crcf(x, 512));
}
/* append token, fill y[2048] (aligned to 16), return the greedy choice (lowest id wins a tie) */
static int n1_step(n1_state *s, int tok, float *y) {
    static float x[512] N1_A16, z[512] N1_A16; static int16_t q[512] __attribute__((aligned(16))); int p = s->n; if (p >= N1_WIN) { n1_err = "window full"; return 0; } if ((uintptr_t)y & 15) { n1_err = "y alignment"; return 0; }
    s->ids[p] = tok; s->n = p + 1;
    const t64_blk *b = &N1_HEAD[0][tok / 128]; static uint8_t e[528] __attribute__((aligned(16)));
    /* cart reads stay 8-byte aligned in RAM and even on the cart */
#ifdef N1_RSP                                   /* the ROM holds these blocks in the order of w8_prep: eight rows interleaved, scales as floats */
    static uint8_t g[4112] __attribute__((aligned(16))); int r = tok % 128, l = 2 * (r & 3) + (r >> 2 & 1); float rs; n1_read(g, b->cart + 4096 * (r >> 3), 4096); n1_read(e, b->cart + 65536 + (r & ~3) * 4, 16); memcpy(&rs, e + 4 * (r & 3), 4);
    for (int i = 0; i < 512; i++) x[i] = (float)(int8_t)g[8 * i + l] * rs;
#else
    n1_read(e, b->cart + 512 * (tok % 128), 512); for (int i = 0; i < 512; i++) x[i] = (int8_t)e[i];
    n1_read(e, b->cart + 65536 + 2 * (tok % 128), 16); float rs = n1_half(e[0] << 8 | e[1]); for (int i = 0; i < 512; i++) x[i] *= rs;
#endif
    n1_wake(p); N1_SITE(99); N1_TRACE("embed", n1_crcf(x, 512));
    n1_dense(x, 0, 0, &s->kv[0], p); N1_SITE(99); N1_TRACE("stem0.out", n1_crcf(x, 512)); n1_engram(x, s);
    n1_dense(x, 1, 1, &s->kv[1], p); N1_SITE(99); N1_TRACE("stem1.out", n1_crcf(x, 512));
    for (int i = 0; i < 15; i++) n1_core(x, i % 5, i / 5, &s->kv[2 + i], p);
    n1_dense(x, 2, 17, &s->kv[17], p); N1_SITE(99); N1_TRACE("coda.out", n1_crcf(x, 512));
    float a = n1_rms(z, x, RES_FINAL_GAIN); if (a < 1e-8f) a = 1e-8f; a /= 8191.f; float inv = 1.f / a;
    for (int i = 0; i < 512; i++) q[i] = n1_ri(z[i] * inv);
    N1_TRACE("head.q", n1_crcs(q, 512)); n1_w8_go(N1_HEAD[0], q); for (int i = 0; i < 16; i++) n1_w8_get(y + 128 * i, i, a); n1_rest(); n1_peak(y, 2048); int m = 0; for (int i = 1; i < 2048; i++) if (y[i] > y[m]) m = i;
    return m;
}
#endif
#endif
