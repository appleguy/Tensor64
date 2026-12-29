/* N1 decoder in portable C, bit-exact with sc64/image/n1ref.py. Host and N64 build the same file.
 * The includer provides n1_read(dst, image offset, bytes). Compile with -ffp-contract=off.
 * Plain scalar kernels; RSP kernels replace n1_gold / n1_w8 / the expert body one at a time. */
#ifndef N1_H
#define N1_H
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "n1_map.h"
#ifndef N1_TOPK
#define N1_TOPK 32                     /* experts per visit; n1_map.h gives it when the export says otherwise (config.topk) */
#endif
#ifndef N1_SHARED_FFN
#define N1_SHARED_FFN 128              /* rows of the always-on layer; n1_map.h gives it when the export says otherwise */
#endif
_Static_assert(N1_SHARED_FFN == 128 || N1_SHARED_FFN == 192, "always-on layer: 128 or 192");
_Static_assert(N1_TOPK >= 12 && N1_TOPK <= 48 && !(N1_TOPK & 1), "experts per visit: 12 to 48, even (two per pair kernel; GUESS reads 12)");
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
#define BE16(x) (x)
#define BE32(x) (x)
#else
#define BE16(x) __builtin_bswap16(x)
#define BE32(x) __builtin_bswap32(x)
#endif
/* N1_WIDE (n1_map.h): the model has wide experts, each N1_PER pieces of the 64-wide kind, N1_PER w to N1_PER w + N1_PER - 1, piece h with shared up rows 32h
 * to 32h + 31. 1: 128 experts 128 wide. 2: 64 experts 256 wide. The router picks N1_PICKS wide experts out of N1_ROUTES; everything after works on N1_TOPK pieces. */
#ifdef N1_WIDE
enum { N1_PER = 2 * N1_WIDE, N1_ROUTES = 256 / N1_PER, N1_PICKS = N1_TOPK / N1_PER };
_Static_assert(!(N1_TOPK % N1_PER), "experts per visit: whole wide experts");
#else
enum { N1_PER = 1, N1_ROUTES = 256, N1_PICKS = N1_TOPK };
#endif
enum { N1_W = 512, N1_WIN = 128, N1_TILE = 1032, N1_HX = 5 };   /* HX 5: 0.070 nats better than 7 (ML HX-CHECK.md, December 21, 2026) */
static void n1_read(void *dst, uint32_t off, uint32_t bytes);
static uint8_t *n1_res;                       /* resident.bin, 8-byte aligned */
static uint8_t *n1_buf;                       /* weight staging, 304 KiB */
static const char *n1_err;
#ifdef N1_QUIET
static int n1_quiet;                          /* set before n1_step for a prompt piece that is not the last: nobody reads its scores, so the last layer only
                                               * leaves its keys and values behind. No output matrix, no feed-forward, no head; y is not written, 0 is returned */
#endif
static uint32_t n1_sat;                       /* expert content lanes clipped to 16 bits */
/* one layer's cache. Keys: dims down, 8 positions across. Values: positions down, 8 dims across. The attention kernel reads both as is.
 * On the console k and v are written uncached and never read by the CPU. */
/* keys and values of 16 positions of one layer. The layers lie side by side, b[N1_KVN * (t / 16)] for position t, so the positions not yet reached are one free piece of RAM, which n1_rsp.h uses for experts */
#ifndef N1_PASSES
#define N1_PASSES 3                   /* core passes; n1_map.h gives 4 for such an image */
#endif
_Static_assert(N1_PASSES == 3 || N1_PASSES == 4, "3 or 4 core passes");
#define N1_SITES (5 * N1_PASSES)      /* core visits per token */
#if N1_PASSES == 4
#define N1_AD(pass, L) ((pass) == 1 ? N1_AD2[L] : (pass) == 2 ? N1_AD3[L] : N1_AD4[L])        /* the adapter of a later pass */
#else
#define N1_AD(pass, L) ((pass) == 1 ? N1_AD2[L] : N1_AD3[L])
#endif
enum { N1_KVN = N1_SITES + 3 };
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
#ifndef N1_ROUTE
#define N1_ROUTE(layer, site, ids) ((void)0)
#endif
#ifndef N1_SITE
#define N1_SITE(i) ((void)0)           /* core visit 0..N1_SITES-1; dense -2, -1, N1_SITES; whole-token values 99 */
#endif
#ifdef N1_RSP                          /* exact replacements supplied by the includer */
static void n1_prefetch(int L, const int16_t *ids, int site);  /* start loading the routed experts; after the last core visit also the next dense layers */
static const uint8_t *n1_streamed(const t64_blk *b);           /* dense weights read ahead, in the order n1_step uses them */
static void n1_freed(void);                                    /* everything asked for so far has been used */
static void n1_wake(int p); static void n1_rest(void);          /* background reads run only inside n1_step */
static void n1_rsp_pairs_go(int L, const int16_t *ids, const uint8_t *up, const int16_t *x1, const int *sum, const int16_t *mq, int gs, int cs);
static void n1_rsp_ahead(const float *x, const float *a, const float *b, float inv, int site); static void n1_rsp_x1(const int16_t *x1, const int *sum); static int16_t *n1_rsp_x2(void);
static const uint32_t *n1_rsp_pairs_get(void);              /* 64 blocks of eight sums, see n1_lane8 */
/* d[query head][position] = sum of c * key; c is 4 times the operand (fits 16 bits). a[query head][dim] = sum of w * value, w zero past the last position */
typedef struct { uint16_t lo[8]; int16_t hi[8]; } n1_lane;
#define LANE(b, i) ((int32_t)((uint32_t)(b)[(i) >> 3].hi[(i) & 7] << 16 | (b)[(i) >> 3].lo[(i) & 7]))
/* go: start. get: wait and give the result. sums_go: the two heads that use keys and values h, get: all four pairs */
static void n1_rsp_dots_go(const n1_kv *kv, const int16_t *c4, int n); static const n1_lane *n1_rsp_dots_get(void);     /* [4][16][2] */
static void n1_rsp_sums_go(const n1_kv *kv, const int16_t *w, int n, int h); static const n1_lane *n1_rsp_sums_get(void);      /* [4][8][2] */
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
/* e[0] = n1_exp(x), e[1] = n1_exp(y). The two polynomials take turns, so that an addition stands between any two multiplications: no nops for the VR4300's multiplication bug */
#ifdef __mips__
static inline void n1_exp2(float *e, float x, float y) {
    float v, w, m, n, p, q; int a, b, s, t;
    __asm__(".set push\n.set noreorder\n"
        "mul.s %[v],%[x],%[l]\n"
        "add.s %[m],%[v],%[g]\n"
        "mul.s %[w],%[y],%[l]\n"
        "add.s %[n],%[w],%[g]\n"
        "sub.s %[p],%[m],%[g]\n"
        "sub.s %[q],%[n],%[g]\n"
        "sub.s %[v],%[v],%[p]\n"
        "sub.s %[w],%[w],%[q]\n"
        "mul.s %[v],%[v],%[k]\n"
        "mfc1 %[a],%[m]\n"
        "mul.s %[w],%[w],%[k]\n"
        "mfc1 %[b],%[n]\n"
        "mul.s %[p],%[v],%[c0]\n"
        "addu %[a],%[a],%[z]\n"
        "mul.s %[q],%[w],%[c0]\n"
        "add.s %[p],%[p],%[c1]\n"
        "mul.s %[p],%[p],%[v]\n"
        "add.s %[q],%[q],%[c1]\n"
        "mul.s %[q],%[q],%[w]\n"
        "add.s %[p],%[p],%[c2]\n"
        "mul.s %[p],%[p],%[v]\n"
        "add.s %[q],%[q],%[c2]\n"
        "mul.s %[q],%[q],%[w]\n"
        "add.s %[p],%[p],%[c3]\n"
        "mul.s %[p],%[p],%[v]\n"
        "add.s %[q],%[q],%[c3]\n"
        "mul.s %[q],%[q],%[w]\n"
        "add.s %[p],%[p],%[c4]\n"
        "mul.s %[p],%[p],%[v]\n"
        "add.s %[q],%[q],%[c4]\n"
        "mul.s %[q],%[q],%[w]\n"
        "add.s %[p],%[p],%[h]\n"
        "mul.s %[p],%[p],%[v]\n"
        "add.s %[q],%[q],%[h]\n"
        "mul.s %[q],%[q],%[w]\n"
        "add.s %[p],%[p],%[o]\n"
        "mul.s %[p],%[p],%[v]\n"
        "add.s %[q],%[q],%[o]\n"
        "mul.s %[q],%[q],%[w]\n"
        "add.s %[p],%[p],%[o]\n"
        "addu %[b],%[b],%[z]\n"
        "sll %[s],%[a],23\n"
        "sll %[t],%[b],23\n"
        "mtc1 %[s],%[m]\n"
        "mtc1 %[t],%[n]\n"
        "mul.s %[p],%[p],%[m]\n"
        "add.s %[q],%[q],%[o]\n"
        "mul.s %[q],%[q],%[n]\n"
        "nop\n"
        ".set pop" : [v] "=&f"(v), [w] "=&f"(w), [m] "=&f"(m), [n] "=&f"(n), [p] "=&f"(p), [q] "=&f"(q), [a] "=&r"(a), [b] "=&r"(b), [s] "=&r"(s), [t] "=&r"(t)
        : [x] "f"(x), [y] "f"(y), [z] "r"(127 - 0x4B400000), [l] "f"(0x1.715476p+0f), [g] "f"(12582912.f), [k] "f"(0x1.62e43p-1f), [c0] "f"(0x1.a01a02p-13f), [c1] "f"(0x1.6c16c2p-10f), [c2] "f"(0x1.111112p-7f), [c3] "f"(0x1.555556p-5f), [c4] "f"(0x1.555556p-3f), [h] "f"(0.5f), [o] "f"(1.f));
    if (__builtin_expect((unsigned)(a - 4) > 240, 0)) p = n1_exp(x);       /* near the ends, where n1_exp clamps */
    if (__builtin_expect((unsigned)(b - 4) > 240, 0)) q = n1_exp(y);
    e[0] = p; e[1] = q;
}
#else
static inline void n1_exp2(float *e, float x, float y) { e[0] = n1_exp(x); e[1] = n1_exp(y); }
#endif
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
/* The work arrays, placed for the 8 KiB direct-mapped data cache: what is used together lies at different offsets in 8 KiB, and arrays that are never needed at the same time share memory.
 * 0x0000 x: the state   0x0800 Z: the normalised vector of the moment (z, u1, u2, ts, av, xr, first part of q)   0x1000 T: the sum before it (t, r, kr, rest of q)   0x1800, then every 0x2000: RSP results, 0x1200 each
 * in the gaps: 0x2c00 w   0x3000 a, mid, s   0x5000 route.q, c   0x7000 wq, x1   0x9000 sums   0x9800 pout   0xb000 dots */
enum { N1_ACTIVATION_BYTES=0xc000, N1_ACTIVATION_ALIGNMENT=0x2000 };
#ifdef N1_HOST_ACTIVATION
static uint8_t *n1_m;
#else
static uint8_t n1_m[N1_ACTIVATION_BYTES] __attribute__((aligned(N1_ACTIVATION_ALIGNMENT)));
#endif
#define N1_MF(o) ((float *)(n1_m + (o)))
#define N1_MH(o) ((int16_t *)(n1_m + (o)))
/* Results are written eight at a time to whole cache lines. N1_OWN takes the two lines without reading them from RAM first; every byte must then be written, so such arrays are aligned to 16 */
#define N1_A16 __attribute__((aligned(16)))
#ifdef __mips__
#define N1_OWN(p) __asm__ volatile("cache 0xd,0(%0); cache 0xd,16(%0)" :: "r"(p) : "memory")
#define N1_OWN1(p) __asm__ volatile("cache 0xd,0(%0)" :: "r"(p) : "memory")
/* n bytes at p will not be read again before they are written: drop them from the cache instead of writing them to RAM. Whole lines of an N1_A16 array only */
static inline void n1_dead(void *p, int n) { for (char *c = p, *e = c + n; c < e; c += 64) __asm__ volatile("cache 0x11,0(%0); cache 0x11,16(%0); cache 0x11,32(%0); cache 0x11,48(%0)" :: "r"(c) : "memory"); }
#else
#define N1_OWN(p) ((void)0)
#define N1_OWN1(p) ((void)0)
static void n1_dead(void *p, int n) { memset(p, 0xFF, n); }      /* not a number, so that a wrong use shows */
#endif
static inline uint32_t n1_mag(float v) { uint32_t u; memcpy(&u, &v, 4); return u & 0x7fffffff; }
static inline float n1_top(uint32_t m) { float a; memcpy(&a, &m, 4); if (!(a <= 3e38f)) n1_err = "nonfinite"; return a; }
/* y = x / rms(x) * gain, s the sum of squares of x; returns the peak of y. gain: resident offset or ~0u */
static float n1_inv;                            /* 1 / rms of the last n1_norm */
/* The inner steps of the long loops. In the assembly another instruction stands between any two multiplications, so the VR4300's multiplication bug needs no nops */
#ifdef __mips__
/* v = t * f */
static inline void n1_conv4(float *v, int t0, int t1, int t2, int t3, float f) {
    float a, b, c, d; __asm__(".set push\n.set noreorder\n"
        "mtc1 %4,%0\n"
        "mtc1 %5,%1\n"
        "mtc1 %6,%2\n"
        "mtc1 %7,%3\n"
        "cvt.s.w %0,%0\n"
        "cvt.s.w %1,%1\n"
        "mul.s %0,%0,%8\n"
        "cvt.s.w %2,%2\n"
        "mul.s %1,%1,%8\n"
        "cvt.s.w %3,%3\n"
        "mul.s %2,%2,%8\n"
        "nop\n"
        "mul.s %3,%3,%8\n"
        "nop\n"
        ".set pop" : "=&f"(a), "=&f"(b), "=&f"(c), "=&f"(d) : "r"(t0), "r"(t1), "r"(t2), "r"(t3), "f"(f)); v[0] = a; v[1] = b; v[2] = c; v[3] = d;
}
/* y = b + t * f, y is one cache line and may be b; returns s + the squares of y, added in order */
static inline float n1_add4(float *y, const float *b, int t0, int t1, int t2, int t3, float f, float s) {
    float a0, a1, a2, a3, e0, e1, e2, e3; __asm__ volatile(".set push\n.set noreorder\n"
        "lwc1 %[e0],0(%[b])\n"
        "lwc1 %[e1],4(%[b])\n"
        "lwc1 %[e2],8(%[b])\n"
        "lwc1 %[e3],12(%[b])\n"
        "cache 0xd,0(%[y])\n"
        "mtc1 %[t0],%[a0]\n"
        "mtc1 %[t1],%[a1]\n"
        "mtc1 %[t2],%[a2]\n"
        "mtc1 %[t3],%[a3]\n"
        "cvt.s.w %[a0],%[a0]\n"
        "cvt.s.w %[a1],%[a1]\n"
        "mul.s %[a0],%[a0],%[f]\n"
        "cvt.s.w %[a2],%[a2]\n"
        "mul.s %[a1],%[a1],%[f]\n"
        "add.s %[a0],%[e0],%[a0]\n"
        "mul.s %[a2],%[a2],%[f]\n"
        "cvt.s.w %[a3],%[a3]\n"
        "add.s %[a1],%[e1],%[a1]\n"
        "mul.s %[a3],%[a3],%[f]\n"
        "add.s %[a2],%[e2],%[a2]\n"
        "mul.s %[e0],%[a0],%[a0]\n"
        "add.s %[a3],%[e3],%[a3]\n"
        "mul.s %[e1],%[a1],%[a1]\n"
        "add.s %[s],%[s],%[e0]\n"
        "mul.s %[e2],%[a2],%[a2]\n"
        "add.s %[s],%[s],%[e1]\n"
        "mul.s %[e3],%[a3],%[a3]\n"
        "add.s %[s],%[s],%[e2]\n"
        "swc1 %[a0],0(%[y])\n"
        "swc1 %[a1],4(%[y])\n"
        "swc1 %[a2],8(%[y])\n"
        "add.s %[s],%[s],%[e3]\n"
        "swc1 %[a3],12(%[y])\n"
        ".set pop" : [s] "+f"(s), [a0] "=&f"(a0), [a1] "=&f"(a1), [a2] "=&f"(a2), [a3] "=&f"(a3), [e0] "=&f"(e0), [e1] "=&f"(e1), [e2] "=&f"(e2), [e3] "=&f"(e3)
        : [y] "r"(y), [b] "r"(b), [t0] "r"(t0), [t1] "r"(t1), [t2] "r"(t2), [t3] "r"(t3), [f] "f"(f) : "memory"); return s;
}
/* y = x * k * g, y is one cache line and not x; u: the bits of y */
static inline void n1_gain4(float *y, const float *x, const n1_fa *g, float k, uint32_t *u) {
    float a, b, c, d; uint32_t t0, t1, t2, t3; __asm__ volatile(".set push\n.set noreorder\n"
        "cache 0xd,0(%[y])\n"
        "lwc1 %[a],0(%[x])\n"
        "lwc1 %[b],4(%[x])\n"
        "mul.s %[a],%[a],%[k]\n"
        "lwc1 %[c],0(%[g])\n"
        "mul.s %[b],%[b],%[k]\n"
        "lwc1 %[d],4(%[g])\n"
        "mul.s %[a],%[a],%[c]\n"
        "lwc1 %[c],8(%[x])\n"
        "mul.s %[b],%[b],%[d]\n"
        "lwc1 %[d],12(%[x])\n"
        "mul.s %[c],%[c],%[k]\n"
        "mfc1 %[t0],%[a]\n"
        "mul.s %[d],%[d],%[k]\n"
        "swc1 %[a],0(%[y])\n"
        "lwc1 %[a],8(%[g])\n"
        "mfc1 %[t1],%[b]\n"
        "mul.s %[c],%[c],%[a]\n"
        "lwc1 %[a],12(%[g])\n"
        "swc1 %[b],4(%[y])\n"
        "mul.s %[d],%[d],%[a]\n"
        "mfc1 %[t2],%[c]\n"
        "swc1 %[c],8(%[y])\n"
        "mfc1 %[t3],%[d]\n"
        "swc1 %[d],12(%[y])\n"
        ".set pop" : [a] "=&f"(a), [b] "=&f"(b), [c] "=&f"(c), [d] "=&f"(d), [t0] "=&r"(t0), [t1] "=&r"(t1), [t2] "=&r"(t2), [t3] "=&r"(t3) : [y] "r"(y), [x] "r"(x), [g] "r"(g), [k] "f"(k) : "memory"); u[0] = t0; u[1] = t1; u[2] = t2; u[3] = t3;
}
/* the same without g */
static inline void n1_scale4(float *y, const float *x, float k, uint32_t *u) {
    float a, b, c, d; uint32_t t0, t1, t2, t3; __asm__ volatile(".set push\n.set noreorder\n"
        "cache 0xd,0(%[y])\n"
        "lwc1 %[a],0(%[x])\n"
        "lwc1 %[b],4(%[x])\n"
        "mul.s %[a],%[a],%[k]\n"
        "lwc1 %[c],8(%[x])\n"
        "mul.s %[b],%[b],%[k]\n"
        "lwc1 %[d],12(%[x])\n"
        "mul.s %[c],%[c],%[k]\n"
        "mfc1 %[t0],%[a]\n"
        "mul.s %[d],%[d],%[k]\n"
        "swc1 %[a],0(%[y])\n"
        "mfc1 %[t1],%[b]\n"
        "swc1 %[b],4(%[y])\n"
        "mfc1 %[t2],%[c]\n"
        "swc1 %[c],8(%[y])\n"
        "mfc1 %[t3],%[d]\n"
        "swc1 %[d],12(%[y])\n"
        ".set pop" : [a] "=&f"(a), [b] "=&f"(b), [c] "=&f"(c), [d] "=&f"(d), [t0] "=&r"(t0), [t1] "=&r"(t1), [t2] "=&r"(t2), [t3] "=&r"(t3) : [y] "r"(y), [x] "r"(x), [k] "f"(k) : "memory"); u[0] = t0; u[1] = t1; u[2] = t2; u[3] = t3;
}
/* u = the bits of x * k + 12582912: 0x4B400000 + the rounded product */
static inline void n1_round4(uint32_t *u, const float *x, float k) {
    float a, b, c, d; uint32_t t0, t1, t2, t3; __asm__(".set push\n.set noreorder\n"
        "lwc1 %[a],0(%[x])\n"
        "lwc1 %[b],4(%[x])\n"
        "mul.s %[a],%[a],%[k]\n"
        "lwc1 %[c],8(%[x])\n"
        "mul.s %[b],%[b],%[k]\n"
        "lwc1 %[d],12(%[x])\n"
        "mul.s %[c],%[c],%[k]\n"
        "add.s %[a],%[a],%[m]\n"
        "mul.s %[d],%[d],%[k]\n"
        "add.s %[b],%[b],%[m]\n"
        "mfc1 %[t0],%[a]\n"
        "add.s %[c],%[c],%[m]\n"
        "mfc1 %[t1],%[b]\n"
        "add.s %[d],%[d],%[m]\n"
        "mfc1 %[t2],%[c]\n"
        "mfc1 %[t3],%[d]\n"
        "nop\n"
        ".set pop" : [a] "=&f"(a), [b] "=&f"(b), [c] "=&f"(c), [d] "=&f"(d), [t0] "=&r"(t0), [t1] "=&r"(t1), [t2] "=&r"(t2), [t3] "=&r"(t3) : [x] "r"(x), [k] "f"(k), [m] "f"(12582912.f), "m"(*(const float (*)[4])x)); u[0] = t0; u[1] = t1; u[2] = t2; u[3] = t3;
}
/* the same with the product rounded from a double first */
static inline void n1_roundd2(uint32_t *u, const float *x, double k) {
    double a, b; uint32_t t0, t1; __asm__(".set push\n.set noreorder\n"
        "lwc1 %[a],0(%[x])\n"
        "lwc1 %[b],4(%[x])\n"
        "cvt.d.s %[a],%[a]\n"
        "mul.d %[a],%[a],%[k]\n"
        "cvt.d.s %[b],%[b]\n"
        "mul.d %[b],%[b],%[k]\n"
        "cvt.s.d %[a],%[a]\n"
        "cvt.s.d %[b],%[b]\n"
        "add.s %[a],%[a],%[m]\n"
        "add.s %[b],%[b],%[m]\n"
        "mfc1 %[t0],%[a]\n"
        "mfc1 %[t1],%[b]\n"
        "nop\n"
        ".set pop" : [a] "=&f"(a), [b] "=&f"(b), [t0] "=&r"(t0), [t1] "=&r"(t1) : [x] "r"(x), [k] "f"(k), [m] "f"(12582912.f), "m"(*(const float (*)[2])x)); u[0] = t0; u[1] = t1;
}
/* w = (float)(w * k) * v; u: the bits of w */
static inline void n1_quot2(uint32_t *u, float *w, const float *v, double k) {
    double a, b; float e, g; uint32_t t0, t1; __asm__ volatile(".set push\n.set noreorder\n"
        "lwc1 %[a],0(%[w])\n"
        "lwc1 %[b],4(%[w])\n"
        "cvt.d.s %[a],%[a]\n"
        "mul.d %[a],%[a],%[k]\n"
        "cvt.d.s %[b],%[b]\n"
        "lwc1 %[e],0(%[v])\n"
        "mul.d %[b],%[b],%[k]\n"
        "cvt.s.d %[a],%[a]\n"
        "lwc1 %[g],4(%[v])\n"
        "mul.s %[a],%[a],%[e]\n"
        "cvt.s.d %[b],%[b]\n"
        "mul.s %[b],%[b],%[g]\n"
        "mfc1 %[t0],%[a]\n"
        "swc1 %[a],0(%[w])\n"
        "mfc1 %[t1],%[b]\n"
        "swc1 %[b],4(%[w])\n"
        ".set pop" : [a] "=&f"(a), [b] "=&f"(b), [e] "=&f"(e), [g] "=&f"(g), [t0] "=&r"(t0), [t1] "=&r"(t1) : [w] "r"(w), [v] "r"(v), [k] "f"(k) : "memory"); u[0] = t0; u[1] = t1;
}
#else
static void n1_scale4(float *y, const float *x, float k, uint32_t *u) { for (int j = 0; j < 4; j++) y[j] = x[j] * k; memcpy(u, y, 16); }
static void n1_gain4(float *y, const float *x, const uint8_t *g, float k, uint32_t *u) { for (int j = 0; j < 4; j++) { uint32_t b; float f; memcpy(&b, g + 4 * j, 4); b = BE32(b); memcpy(&f, &b, 4); y[j] = x[j] * k; y[j] *= f; } memcpy(u, y, 16); }
static void n1_roundd2(uint32_t *u, const float *x, double k) { for (int j = 0; j < 2; j++) { float a = (float)((double)x[j] * k) + 12582912.f; memcpy(u + j, &a, 4); } }
static void n1_quot2(uint32_t *u, float *w, const float *v, double k) { for (int j = 0; j < 2; j++) w[j] = (float)((double)w[j] * k) * v[j]; memcpy(u, w, 8); }
#endif
static float n1_norm(float *y, const float *x, float s, uint32_t gain) {
    float inv = n1_inv = 1.f / sqrtf(s / 512.f + 1e-5f); uint32_t m = 0;
#ifdef __mips__
    const n1_fa *g = (const n1_fa *)(n1_res + gain);
#else
    const uint8_t *g = n1_res + gain;
#endif
#define N1_M1(j) { uint32_t b = u[j] << 1; if (b > m) m = b; }
#define N1_M4 N1_M1(0) N1_M1(1) N1_M1(2) N1_M1(3)
    uint32_t u[4]; if (gain != ~0u) for (int i = 0; i < N1_W; i += 4) { n1_gain4(y + i, x + i, g + 4 * i / (int)sizeof *g, inv, u); N1_M4 } else for (int i = 0; i < N1_W; i += 4) { n1_scale4(y + i, x + i, inv, u); N1_M4 }
    return n1_top(m >> 1);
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
        for (int l = 0; l < 16; l++) { int32_t s = 0; for (int q = 0; q < 64; q += 16) { s += a[q + l]; s = s > 32767 ? 32767 : s < -32768 ? -32768 : s; } sum += s; }   /* four at a time, saturated, as rsp_pair.S adds hidden values */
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
#define N1_2(i) uint32_t l##i = b[i], h##i = b[i + 4]; int p##i = (h##i & 0xffff0000u) | l##i >> 16, q##i = h##i << 16 | (l##i & 0xffff);
    N1_2(0) N1_2(1) n1_conv4(v, p0, q0, p1, q1, f); N1_2(2) N1_2(3) n1_conv4(v + 4, p2, q2, p3, q3, f);
}
#define N1_RES const n1_ua
#define n1_w4_8 n1_lane8
static const n1_ua *n1_w4_at(int r, int i); static float n1_w4_f(int r);
#endif
/* y = b + result, y may be b; returns the sum of squares of y */
static float n1_w4_add(float *y, const float *b, int r) {
    float s = 0, f = n1_w4_f(r);
#ifdef N1_RSP
    for (int i = 0; i < 512; i += 8, y += 8, b += 8) { const n1_ua *o = n1_w4_at(r, i); uint32_t l, h, k, m; l = o[0]; h = o[4]; k = o[1]; m = o[5];
        s = n1_add4(y, b, (h & 0xffff0000u) | l >> 16, h << 16 | (l & 0xffff), (m & 0xffff0000u) | k >> 16, m << 16 | (k & 0xffff), f, s); l = o[2]; h = o[6]; k = o[3]; m = o[7];
        s = n1_add4(y + 4, b + 4, (h & 0xffff0000u) | l >> 16, h << 16 | (l & 0xffff), (m & 0xffff0000u) | k >> 16, m << 16 | (k & 0xffff), f, s); }
    return s;
#endif
    for (int i = 0; i < 512; i += 8, y += 8, b += 8) { float v[8]; N1_RES *o = n1_w4_at(r, i); n1_w4_8(v, o, f); N1_8(v[j] = b[j] + v[j];); N1_OWN(y); N1_8(y[j] = v[j]; s += v[j] * v[j];); }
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
/* the second read's matrices for its one product. 32-wide rows keep them in RAM; there is no room for a second 64-wide pair (n1_rsp.h) */
#if N1_SITE2 && defined(N1_ROW_W) && N1_ROW_W != 32 && defined(N1_RSP)     /* the map names a row width only here; its default comes later */
static const uint8_t *n1_second(void); static void n1_second_done(void);
#elif N1_SITE2
static const uint8_t *n1_second(void) { return n1_load(N1_NGRAM2[0]); }
static void n1_second_done(void) {}
#endif
#define TILES(r, c) ((r) / 32 * ((c) / 64) * N1_TILE)
/* a = g * sigmoid(g), g rows 0..h of result r */
static void n1_glu(float *a, int r, int h) {
    float f = n1_w4_f(r); for (int i = 0; i < h; i += 8, a += 8) { float v[8]; N1_RES *o = n1_w4_at(r, i); n1_w4_8(v, o, f); N1_OWN(a); for (int j = 0; j < 8; j += 2) { float e[2]; n1_exp2(e, -v[j], -v[j + 1]); a[j] = v[j] * (1.f / (1.f + e[0])); a[j + 1] = v[j + 1] * (1.f / (1.f + e[1])); } }
}
/* gate and up of h rows each from result r, gated in a; returns the peak */
static float n1_gate(float *a, int r, int h) { n1_glu(a, r, h); return n1_w4_mul(a, r, h, h); }
/* ---- W8 rows, 128 per block; logit = (dot * row scale) * m */
/* go: start a layer of up to 16 blocks on x. get: the logits of its block i, waiting for them if needed */
#ifdef N1_RSP
static void n1_w8_go(const t64_blk *b, const int16_t *x);
static void n1_head_gate_run(const uint8_t *w, const int16_t *x, int32_t *out);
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

#ifdef RES_ATTENTION_GATE_W8
/* Head-wise attention gate (the trainer's T64_ATTN_GATE=head, int8 weights): query head h's output is multiplied by sigmoid(w[h] . z + b[h]),
 * z the attention's normalised input, here int16 at 2^8 like the router's query. On when the image has the weights. at: stem0 stem1 A-E coda */
static float n1_head_g[8];
static void n1_head_gate(int at, const int16_t *q) {
    int32_t d[8]; const uint8_t *w = n1_res + RES_ATTENTION_GATE_W8 + 4096 * at;
#ifdef N1_RSP
    n1_head_gate_run(w, q, d);
#else
    static const uint8_t lane[8] = { 0, 4, 1, 5, 2, 6, 3, 7 };
    for (int l = 0; l < 8; l++) { int32_t s = 0; for (int c = 0; c < 512; c++) s += (int8_t)w[8 * c + l] * q[c]; d[lane[l]] = s; }
#endif
    for (int h = 0; h < 8; h++) n1_head_g[h] = n1_sig((float)d[h] * n1_resf(RES_ATTENTION_GATE_SC, 8 * at + h) + n1_resf(RES_ATTENTION_GATE_BIAS, 8 * at + h));
}
static void n1_head_gate_z(int at, const float *z) {                    /* where no router query of z exists; the rounding of n1_routeq */
    static int16_t q[512] __attribute__((aligned(16)));
    for (int i = 0; i < 512; i++) { float v = z[i] * 256.f, a = fabsf(v) + 0.5f; int k = a < 32768.f ? (int)a : 32767; q[i] = v < 0 ? -k : k; }
    n1_head_gate(at, q);
}
#define N1_HGATE(at, q) n1_head_gate(at, q)
#define N1_HGATE_Z(at, z) n1_head_gate_z(at, z)
#define N1_HGATE_F(f, h) ((f) * n1_head_g[h])
#else
#define N1_HGATE(at, q) (void)0
#define N1_HGATE_Z(at, z) (void)0
#define N1_HGATE_F(f, h) (f)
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
#ifdef RES_ATTENTION_Q_NORM
/* QK-norm (the trainer's T64_QK_NORM, F.rms_norm eps 1e-6): each query and key head is divided by its rms and scaled by 64 learned weights,
 * before the rotation. Weights per attention: stem0, stem1, core A-E, coda. On when the image has them (resident attention.q_norm, k_norm) */
static void n1_qk(float *x, int heads, uint32_t res, int at) {
    float w[64]; for (int i = 0; i < 64; i++) w[i] = n1_resf(res, 64 * at + i);
    for (int h = 0; h < heads; h++, x += 64) { float a = 0; for (int i = 0; i < 64; i++) a += x[i] * x[i];
        const float r = 1.f / sqrtf(a * (1.f / 64.f) + 1e-6f); for (int i = 0; i < 64; i++) x[i] = x[i] * r * w[i]; }
}
#define N1_QK(x, heads, res, at) n1_qk(x, heads, res, at)
#else
#define N1_QK(x, heads, res, at) (void)(at)
#endif
/* the product of the q tiles (then k and v when append) with x is already running into result 0 */
/* x += attention; returns the sum of squares of x */
static float n1_attn(float *x, const t64_blk *lo, n1_kv *kv, int p, int append, int at) {      /* at: which attention, for N1_QK */
    float *const q = N1_MF(0x800), *const w = N1_MF(0x2c00), *const av = N1_MF(0x800); int16_t *const c = N1_MH(0x5400), (*const wq)[N1_WIN] = (int16_t (*)[N1_WIN])N1_MH(0x7000); float qs[8], ws[8]; int n = p + 1, n16 = (n + 15) & ~15; n1_kvb *o = N1_KVW(kv->b + N1_KVN * (p >> 4)); int8_t b[64] __attribute__((aligned(4)));
    n1_w4_get(q, 0, 0, 512); N1_QK(q, 8, RES_ATTENTION_Q_NORM, at); n1_rope(q, 8, p);
    for (int h = 0; h < 8; h++) { float a = n1_peak(q + 64 * h, 64); if (a < 1e-8f) a = 1e-8f; float s = qs[h] = a / 8191.f; double is = 1.0 / (double)s; for (int i = 64 * h; i < 64 * h + 64; i += 2) { uint32_t u[2]; n1_roundd2(u, q + i, is); c[i] = u[0] << 2; c[i + 1] = u[1] << 2; } }
    n1_dead(q, 2048);
    if (append) { float *k = q + 512; n1_w4_get(k, 0, 512, 256); N1_QK(k, 4, RES_ATTENTION_K_NORM, at); n1_rope(k, 4, p); for (int h = 0; h < 4; h++) { n1_kvq(b, &kv->ks[h][p], k + 64 * h); for (int i = 0; i < 64; i++) o->k[h][p >> 3 & 1][i][p & 7] = b[i]; } }
#ifdef N1_RSP
    n1_rsp_dots_go(kv, c, n);
#endif
    if (append) { float *v = q + 512; n1_w4_get(v, 0, 768, 256); for (int h = 0; h < 4; h++) { n1_kvq(b, &kv->vs[h][p], v + 64 * h); for (int g = 0; g < 8; g++) memcpy(o->v[h][g][p & 15], b + 8 * g, 8); } n1_dead(v, 1024); }
    N1_T0;
#ifdef N1_RSP
    const n1_lane *D = n1_rsp_dots_get();
#else
    static int32_t d[8][N1_WIN], acc[512];
    for (int h = 0; h < 8; h++) for (int t = 0; t < n; t++) { int32_t s = 0; for (int i = 0; i < 64; i++) s += (c[64 * h + i] >> 2) * kv->b[N1_KVN * (t >> 4)].k[h / 2][t >> 3 & 1][i][t & 7]; d[h][t] = s; }
#endif
    /* softmax. Here and above, a float quotient a / b is the rounded double a * (1 / b), always: no quotient of floats lies within 2^-49 of a rounding midpoint */
    for (int h = 0; h < 8; h++) { const float *ks = kv->ks[h / 2], *vs = kv->vs[h / 2]; float mx = -INFINITY, tot = 0, mc = 0, f = qs[h] * 0.125f;
#ifdef N1_RSP
        const n1_ua *b = (const n1_ua *)(D + 32 * (h >> 1) + (h & 1));
        for (int t = 0; t < n; t += 8, b += 16) { float v[8]; n1_lane8(v, b, f); N1_8(v[j] *= ks[t + j];); N1_8(w[t + j] = v[j];); if (t + 8 <= n) N1_8(if (v[j] > mx) mx = v[j];); else for (int i = t; i < n; i++) if (w[i] > mx) mx = w[i]; }
#else
        for (int t = 0; t < n; t++) { w[t] = (float)d[h][t] * f * ks[t]; if (w[t] > mx) mx = w[t]; }
#endif
        w[n] = mx; for (int t = 0; t < n; t += 2) { float e[2]; n1_exp2(e, w[t] - mx, w[t + 1] - mx); w[t] = e[0]; tot = t ? tot + e[0] : e[0]; if (t + 1 < n) { w[t + 1] = e[1]; tot += e[1]; } }
        double it = 1.0 / (double)tot; int32_t mb = 0; for (int t = 0; t < n - 1; t += 2) { uint32_t u[2]; n1_quot2(u, w + t, vs + t, it); if ((int32_t)u[0] > mb) mb = u[0]; if ((int32_t)u[1] > mb) mb = u[1]; }
        memcpy(&mc, &mb, 4); if (n & 1) { float a = (float)((double)w[n - 1] * it) * vs[n - 1]; w[n - 1] = a; if (a > mc) mc = a; }
        float u = mc / 32767.f; if (u < 1e-12f) u = 1e-12f; ws[h] = u; double iu = 1.0 / (double)u;
        w[n] = 0; for (int t = 0; t < n; t += 2) { uint32_t u[2]; n1_roundd2(u, w + t, iu); wq[h][t] = u[0]; wq[h][t + 1] = u[1]; }      /* 0 to 32767: weights and scales are not negative */
        for (int t = n; t < n16; t++) wq[h][t] = 0;
#ifdef N1_RSP                                   /* 128 * 32767 * 128 < 2^31 */
        if (h & 1) n1_rsp_sums_go(kv, wq[h - 1], n, h >> 1);
#endif
    }
#ifdef N1_RSP
    const n1_lane *S = n1_rsp_sums_get(); uint32_t top = 0;
    for (int h = 0; h < 8; h++) { if (h == 6) n1_idle(); float *y = av + 64 * h, f = N1_HGATE_F(ws[h], h); const n1_ua *b = (const n1_ua *)(S + 16 * (h >> 1) + (h & 1));
        for (int i = 0; i < 64; i += 8, y += 8, b += 16) { float v[8]; n1_lane8(v, b, f); N1_OWN(y); N1_8(uint32_t u = n1_mag(v[j]); y[j] = v[j]; if (u > top) top = u;); } }
    float pk = n1_top(top);
#else
    for (int h = 0; h < 8; h++) for (int i = 0; i < 64; i++) { int32_t s = 0; for (int t = 0; t < n; t++) s += wq[h][t] * kv->b[N1_KVN * (t >> 4)].v[h / 2][i >> 3][t & 15][i & 7]; acc[64 * h + i] = s; }
    for (int h = 0; h < 8; h++) for (int i = 0; i < 64; i++) av[64 * h + i] = (float)acc[64 * h + i] * N1_HGATE_F(ws[h], h);
    float pk = n1_peak(av, 512);
#endif
    N1_T1(0); N1_TRACE(append ? "av" : "av.reread", n1_crcf(av, 512));
    n1_w4_prep(0, av, 512, pk); n1_dead(av, 2048); n1_w4_go(0, 0, n1_load(lo), 512); float ss = n1_w4_add(x, x, 0);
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
#define n1_x1 N1_MH(0x7000)
 #ifndef N1_EXPERT_GAIN
#define N1_EXPERT_GAIN 11.3185f          /* on the experts' sum, as trained; n1_map.h gives it when the export says otherwise */
#endif
static int n1_k1;
/* Residual blocks (n1_map.h, only when the export carries them): a second 4-bit matrix set, in the expert format, for a few experts of a layer. Their gate and
 * content sums add to the expert's own before the product, their output adds to its output (with the same hidden values). Absent parts have zero scales */
#ifdef N1_RESIDUAL
static inline int n1_resid(int L, int id) { for (int i = 0; i < N1_RESIDUAL; i++) if (N1_RESID[i].key == (L << 8 | id)) return i; return -1; }
#endif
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
    int k2 = n1_pow2(x2, u2, a2, sum), gs = n1_k1 + 5, cs = k2 + 3 - N1_HX;
    N1_TRACE("x1", n1_crcs(x1, 512)); N1_TRACE("x2", n1_crcs(x2, 512)); if (cs < 0) { n1_err = "content shift"; cs = 0; }
#ifdef N1_RSP
    n1_rsp_pairs_go(L, ids, n1_res + up[L], x1, sum, mq, gs, cs);
#else
    static int64_t us[32 * N1_PER]; int64_t *acc = n1_ea; memset(us, 0, sizeof us); N1_GEMV(us, n1_res + up[L], 32 * N1_PER, 512, x2); memset(acc, 0, sizeof n1_ea);
    for (int e = 0; e < N1_TOPK; e++) {
        int64_t g[64] = { 0 }, c[64] = { 0 }; int16_t h[64]; n1_read(n1_buf, N1_EXPERT[L][ids[e]], 41280);
        n1_gold(g, n1_buf, 64, 512, x1, 1); n1_gold(c, n1_buf + TILES(64, 512), 32, 512, x2, 1); memcpy(c + 32, us + 32 * (ids[e] % N1_PER), 32 * sizeof *us);
#ifdef N1_RESIDUAL
        static uint8_t rb[41280]; const int r = n1_resid(L, ids[e]);
        if (r >= 0) { n1_read(rb, N1_RESID[r].cart, 41280); n1_gold(g, rb, 64, 512, x1, 1); n1_gold(c, rb + TILES(64, 512), 32, 512, x2, 1); }
#endif
        for (int i = 0; i < 64; i++) { int64_t a = g[i] >> gs, b = c[i] >> cs; a = a < -128 ? -128 : a > 127 ? 127 : a; if (b > 32767 || b < -32767) { n1_sat++; b = b > 0 ? 32767 : -32767; }
            uint16_t l; memcpy(&l, n1_res + RES_SILU_LUT + 2 * (128 + a), 2); h[i] = n1_mf(n1_mf((int16_t)BE16(l), (int32_t)b), mq[e]); }
        n1_gold(acc, n1_buf + TILES(64, 512) + TILES(32, 512), 512, 64, h, 1);
#ifdef N1_RESIDUAL
        if (r >= 0) n1_gold(acc, rb + TILES(64, 512) + TILES(32, 512), 512, 64, h, 1);
#endif
    }
#endif
}
/* x += their sum + a + b */
static void n1_experts_get(float *x, const float *a, const float *b) {
    const float f = 1.f / (float)(1 << (N1_HX + 3 + n1_mixk)) * N1_EXPERT_GAIN;      /* the first factor is a power of two */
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
static int16_t n1_like[N1_PICKS + 1];           /* N1_PICKS different experts, best those expected to be chosen next */
static void n1_like_init(void) { for (int i = 0; i < N1_PICKS; i++) n1_like[i] = i; for (int i = 0; i < 258; i++) n1_sigt[i] = n1_sig((float)(i - 128) / 16.f); }
static void n1_choose(int16_t *ids, int16_t *mq, int L, int site, float *s) {
    static float o[N1_ROUTES]; int16_t pick[N1_PICKS + 1]; if (!n1_sigt[128]) n1_like_init(); N1_TRACE("route.logit", n1_crcf(s, N1_ROUTES));
    N1_T0; const uint32_t off = RES_ROUTE_OFFSET + 4 * N1_ROUTES * site; for (int i = 0; i < N1_ROUTES; i++) { int k = n1_ri(s[i] * 16.f) + 128; if ((unsigned)k > 256) k = k < 0 ? 0 : 256; o[i] = n1_sigt[k] + n1_resf(off, i); }      /* within 0.0084 */
    /* no N1_TOPK-th largest is below the smallest of any N1_TOPK; what is below that for certain needs no exact value */
    float least = INFINITY; for (int e = 0; e < N1_PICKS; e++) if (o[n1_like[e]] < least) least = o[n1_like[e]]; least -= 0.0175f;
    /* the N1_TOPK largest in order, lowest index first on a tie: insertion into a sorted list */
    float top[N1_PICKS + 1], t = 0; int m = 0; for (int i = 0; i < N1_ROUTES; i++) { if (o[i] < least) continue; s[i] = n1_sig(s[i]); float v = s[i] + n1_resf(off, i); if (m == N1_PICKS && !(v > top[N1_PICKS - 1])) continue; int j = m < N1_PICKS ? m++ : N1_PICKS - 1; for (; j && v > top[j - 1]; j--) { top[j] = top[j - 1]; pick[j] = pick[j - 1]; } top[j] = v; pick[j] = i; }
    for (int e = 0; e < N1_PICKS; e++) t = e ? t + s[pick[e]] : s[pick[e]];
    for (int e = 0; e < N1_TOPK; e++) ids[e] = N1_PER * pick[e / N1_PER] + e % N1_PER;
#ifdef N1_RSP
    n1_prefetch(L, ids, site);
#endif
    if (t < 1e-9f) t = 1e-9f;
    float w = 0; for (int e = 0; e < N1_PICKS; e++) if (s[pick[e]] > w) w = s[pick[e]];
    w /= t;
    int k = 0; while (k < 8 && w * (float)(32768 << (k + 1)) <= 32767.f) k++;       /* shared headroom: largest weight still fits */
    n1_mixk = k;
    for (int e = 0; e < N1_TOPK; e++) { int32_t m = n1_rne(s[pick[e / N1_PER]] / t * (float)(32768 << k)); mq[e] = m > 32767 ? 32767 : m; }
#ifndef N1_RSP
    memcpy(n1_like, pick, N1_PICKS * sizeof *pick);
#endif
    N1_T1(1); N1_ROUTE(L, site, ids); N1_TRACE("route.ids", n1_crcs(ids, N1_TOPK)); N1_TRACE("route.mix", n1_crcs(mq, N1_TOPK));
}
/* ---- one core visit, in place. kv: this visit's 128-entry cache.
 * The order of the products keeps the RSP busy: whatever does not depend on the main chain runs while the CPU prepares the chain's next operand */
static void n1_core(float *x, int L, int pass, n1_kv *kv, int p) {
    float *const z = N1_MF(0x800), *const ts = z, *const u1 = z, *const u2 = z, *const t = N1_MF(0x1000), *const a = N1_MF(0x3000), *const mid = N1_MF(0x3000 + 4 * N1_SHARED_FFN), *const s = N1_MF(0x3100 + 4 * N1_SHARED_FFN); int16_t *const q = N1_MH(0x5000); static int16_t ids[N1_TOPK], mq[N1_TOPK]; int site = 5 * pass + L, G = TILES(256, 512); float k, ss;
    N1_SITE(site);
    k = n1_rms(z, x, RES_ATTENTION_GAIN + 2048 * (site + 2)); n1_routeq(q, z); n1_w8_go(N1_ROUTE[L], q); n1_w4_prep(0, z, 512, k); n1_dead(z, 2048);
    n1_w8_get(s, 0, 1.f / 256.f); N1_HGATE(2 + L, q);
    n1_w4_go(0, 0, n1_load(N1_QKV[L]), 1024); if (N1_ROUTES > 128) n1_w8_get(s + 128, 1, 1.f / 256.f); n1_choose(ids, mq, L, site, s); n1_dead(s, 1024);
    ss = n1_attn(x, N1_O[L], kv, p, 1, 2 + L);
    if (L == 4) { k = n1_norm(z, x, ss, RES_REREAD_GAIN + 2048 * pass); n1_w4_prep(0, z, 512, k); N1_HGATE_Z(2 + L, z); n1_dead(z, 2048); n1_w4_go(0, 0, n1_load(N1_QKV[L]), 512); ss = n1_attn(x, N1_O[L], kv, p, 0, 2 + L); }
    k = n1_norm(z, x, ss, RES_FFN_GAIN + 2048 * (site + 2)); n1_w4_prep(1, z, 512, k); const float inv = n1_inv;
    const t64_blk *ad = N1_AD(pass, L);
    /* two refine steps, each t = z + glu(z); beside them the shared glu of z (operand 3, results 2) and the adapter of z (operand 4, result 3) */
    n1_w4_go(1, 1, n1_load(N1_REFINE[0]), 256); k = n1_gate(a, 1, 128);
    n1_w4_go(1, 2, n1_load(N1_SHARED[L]), 2 * N1_SHARED_FFN); n1_w4_prep(2, a, 128, k); n1_w4_go(2, 1, n1_load(N1_REFINE[0]) + G, 512);
    k = n1_gate(a, 2, N1_SHARED_FFN); n1_w4_prep(3, a, N1_SHARED_FFN, k);
    if (pass) n1_w4_go(1, 3, n1_load(ad), 64);
    ss = n1_w4_add(t, z, 1); n1_dead(z, 2048); const float p1 = n1_norm(u1, t, ss, ~0u); n1_dead(t, 2048); n1_w4_prep(2, u1, 512, p1);
    n1_w4_go(2, 1, n1_load(N1_REFINE[0]), 256); if (pass) { n1_w4_get(mid, 3, 0, 64); n1_w4_prep(4, mid, 64, n1_peak(mid, 64)); } k = n1_gate(a, 1, 128);
    n1_w4_go(3, 2, n1_load(N1_SHARED[L]) + TILES(2 * N1_SHARED_FFN, 512), 512); n1_w4_prep(2, a, 128, k); n1_experts_x1(u1, p1);
    n1_w4_go(2, 1, n1_load(N1_REFINE[0]) + G, 512);
    if (pass) n1_w4_go(4, 3, n1_load(ad) + TILES(64, 512), 512);
    ss = n1_w4_add(t, u1, 1); n1_dead(u1, 2048); k = n1_norm(u2, t, ss, ~0u); n1_dead(t, 2048);
    n1_experts_go(L, u2, k, ids, mq); n1_dead(u2, 2048); n1_w4_get(ts, 2, 0, 512);      /* results 2 and 3 are left alone by the experts */
    if (pass) n1_w4_get(t, 3, 0, 512); else memset(t, 0, 2048);
#ifdef N1_RSP
    n1_rsp_ahead(x, ts, t, inv, site);
#endif
    n1_experts_get(x, ts, t); n1_dead(ts, 2048); n1_dead(t, 2048);
    N1_TRACE("out", n1_crcf(x, 512));
}

/* ---- whole token. The includer also provides n1_row(dst, row): the N1_ROW_BYTES of Engram table row `row`, at n1_row_at(row) in the file */
#ifdef N1_TOKEN
/* Table rows: N1_ROW_W values (32, or 64) as big-endian binary16, or as one binary16 scale and N1_ROW_W int8 (n1_map.h, image/rows8.py).
 * A row never crosses a 512-byte sector, so a lookup is one sector read either way. */
#ifndef N1_ROW_W
#define N1_ROW_W 32
#endif
#define N1_FEAT (8 * N1_ROW_W)                /* features of the memory lookup: eight banks, one row each */
/* A second read of the table between the first and second core pass (n1_map.h): 0 none, 1 of the same features, 2 of 32 more values that each
 * row holds for it, behind the 32 of the first read and in the same sector */
#ifndef N1_SITE2
#define N1_SITE2 0
#endif
#if N1_SITE2 == 2
_Static_assert(N1_ROW_W == 32, "a row of its own columns is 32 + 32 values, as trained");
#endif
#define N1_TAB_W (N1_SITE2 == 2 ? 2 * N1_ROW_W : N1_ROW_W)      /* values in one table row */
#define N1_RAW (N1_SITE2 == 2 ? 2 * N1_FEAT : N1_FEAT)          /* values kept per position: the first read's, then the second's own */
#ifndef N1_ROW_BYTES
#define N1_ROW_BYTES (2 * N1_TAB_W)
#endif
#define N1_ROW_LOG (N1_ROW_BYTES <= 64 ? 72 : (8 + N1_ROW_BYTES + 7) / 8 * 8)      /* bytes per record of the emulator's replay file */
#define N1_ROWS_PER_SECTOR (512 / N1_ROW_BYTES)
static inline uint64_t n1_row_at(uint32_t r) { return 512ull * (r / N1_ROWS_PER_SECTOR) + N1_ROW_BYTES * (r % N1_ROWS_PER_SECTOR); }
static void n1_row(uint8_t *dst, uint32_t row);
static inline void n1_row_values(float *x, const uint8_t *h) {
#if N1_ROW_BYTES == 2 * N1_TAB_W
    for (int i = 0; i < N1_TAB_W; i++) x[i] = n1_half(h[2 * i] << 8 | h[2 * i + 1]);
#else
    float s = n1_half(h[0] << 8 | h[1]); for (int i = 0; i < N1_TAB_W; i++) x[i] = (float)(int8_t)h[2 + i] * s;   /* exact in binary32 */
#endif
}
typedef struct { n1_kv kv[N1_KVN]; int16_t ids[N1_WIN]; float raw[4][N1_RAW]; int n; } n1_state;   /* kv: stem0 stem1 core[N1_SITES] coda */
static void n1_dense(float *x, int d, int gi, n1_kv *kv, int p) {
    static float a[1152] N1_A16; float *const z = N1_MF(0x800), *const r = N1_MF(0x1000); const t64_blk (*b)[sizeof N1_DENSE[0] / sizeof(t64_blk)] = N1_DENSE + 7 * d; float k;
    N1_SITE(gi - 2); k = n1_rms(z, x, RES_ATTENTION_GAIN + 2048 * gi); n1_w4_prep(0, z, 512, k); N1_HGATE_Z(d < 2 ? d : 7, z); n1_dead(z, 2048);
#ifdef N1_RSP
    const uint8_t *w = n1_load(b[0]);          /* q, k and v together */
#else
    uint8_t *w = n1_buf; n1_stage(b[0]); n1_buf += TILES(512, 512); n1_stage(b[1]); n1_buf += TILES(256, 512); n1_stage(b[2]); n1_buf = w;
#endif
    n1_w4_go(0, 0, w, 1024); float ss = n1_attn(x, b[3], kv, p, 1, d < 2 ? d : 7);
    k = n1_norm(z, x, ss, RES_FFN_GAIN + 2048 * gi); n1_w4_prep(1, z, 512, k); n1_dead(z, 2048);
    n1_w4_go(1, 1, n1_load(b[4]), 1152); n1_w4_go(1, 2, n1_load(b[5]), 1152); n1_glu(a, 1, 1152); k = n1_w4_mul(a, 2, 0, 1152);
    n1_w4wide(r, n1_load(b[6]), 512, 1152, a, k); n1_freed(); n1_dead(a, sizeof a); for (int i = 0; i < 512; i++) x[i] += r[i]; n1_dead(r, 2048);
}
#ifdef N1_QUIET
/* the last layer of a quiet piece: its keys and values, the same bits as n1_dense leaves */
static void n1_keep(const float *x, int d, int gi, n1_kv *kv, int p) {
    float *const z = N1_MF(0x800), *const k = N1_MF(0x1000), *const v = k; const t64_blk (*b)[sizeof N1_DENSE[0] / sizeof(t64_blk)] = N1_DENSE + 7 * d; const int at = d < 2 ? d : 7;
    n1_kvb *o = N1_KVW(kv->b + N1_KVN * (p >> 4)); int8_t q[64] __attribute__((aligned(4)));
    N1_SITE(gi - 2); float pk = n1_rms(z, x, RES_ATTENTION_GAIN + 2048 * gi); n1_w4_prep(0, z, 512, pk); n1_dead(z, 2048);
#ifdef N1_RSP
    const uint8_t *w = n1_load(b[1]);          /* k and v together */
#else
    uint8_t *w = n1_buf; n1_stage(b[1]); n1_buf += TILES(256, 512); n1_stage(b[2]); n1_buf = w;
#endif
    n1_w4_go(0, 0, w, 512);
    n1_w4_get(k, 0, 0, 256); N1_QK(k, 4, RES_ATTENTION_K_NORM, at); n1_rope(k, 4, p); for (int h = 0; h < 4; h++) { n1_kvq(q, &kv->ks[h][p], k + 64 * h); for (int i = 0; i < 64; i++) o->k[h][p >> 3 & 1][i][p & 7] = q[i]; }
    n1_w4_get(v, 0, 256, 256); for (int h = 0; h < 4; h++) { n1_kvq(q, &kv->vs[h][p], v + 64 * h); for (int g = 0; g < 8; g++) memcpy(o->v[h][g][p & 15], q + 8 * g, 8); } n1_dead(v, 1024);
#ifdef N1_RSP
    n1_idle();
#endif
}
#endif
#ifdef N1_HIRES   /* for the screen's monitor: the newest piece's row in each bank and the first read's gate (below 0: none) */
static struct { uint32_t row[8]; unsigned active; float gate; } n1_seen = { .gate = -1 };
#endif
#ifdef N1_SDF
/* the rows of the newest token in table order: 8, fewer at the start of a text */
static int n1_rows(const n1_state *s, uint32_t *row) {
    static const uint8_t bits[8] = N1_BANK_BITS;
    static const uint32_t salt[7] = { 0x47B55D71, 0xAE613E3B, 0x735A2D39, 0xE214C617, 0x236A71CD, 0xBBEF930D, 0x3107FAB9 };
    int p = s->n - 1, n = 0; const int16_t *t = s->ids + p; uint32_t off = 0;
    for (int b = 0; b < 8; b++) { int order = b == 0 ? 2 : b < 4 ? 3 : 4; uint32_t r; if (p < order - 1) break;
        if (!b) r = t[-1] * 2048 + t[0]; else { r = salt[b - 1]; for (int i = order - 1; i >= 0; i--) r = (r ^ (uint32_t)t[-i]) * 16777619u; r &= (1u << bits[b]) - 1; }
        row[n++] = off + r; off += 1u << bits[b]; }
    return n;
}
static void n1_ask(const uint32_t *row, int n); static const uint8_t *n1_asked(int n); static int n1_stuck(void);
#endif
/* the four-tap filter over the rows of the last four positions, from value `from` of each position on */
static void n1_mix(float *f, const n1_state *s, int from) {
    int p = s->n - 1; memcpy(f, s->raw[p & 3] + from, N1_FEAT * sizeof *f);
    for (int d = 0; d < 4 && d <= p; d++) for (int i = 0; i < N1_FEAT; i++) f[i] += s->raw[(p - d) & 3][from + i] * n1_resf(RES_ENGRAM_FILTER, N1_FEAT * d + i);
    for (int i = 0; i < N1_FEAT; i++) if (p < (i < N1_ROW_W ? 1 : i < 4 * N1_ROW_W ? 2 : 3)) f[i] = 0;
}
/* x += sigmoid(rms(x) . rms(K f) / sqrt(512)) * V f. w: K then V, 512 rows each; queued: it came off the read-ahead queue */
static void n1_recall(float *x, const float *f, const uint8_t *w, int queued) {
    float *const xr = N1_MF(0x800), *const kr = N1_MF(0x1000); static float kv[1024] N1_A16;
    n1_w4_prep(0, f, N1_FEAT, n1_peak(f, N1_FEAT)); n1_w4_go(0, 0, w, 1024); n1_w4_get(kv, 0, 0, 1024); if (queued) n1_freed(); const float *k = kv, *v = kv + 512;
    n1_rms(xr, x, ~0u); n1_rms(kr, k, ~0u); float g = 0; for (int i = 0; i < 512; i++) { float m = xr[i] * kr[i]; g = i ? g + m : m; }
    g = n1_sig(g / sqrtf(512.f)); for (int i = 0; i < 512; i++) x[i] += g * v[i];
#ifdef N1_HIRES
    if (n1_seen.gate < 0) n1_seen.gate = g;
#endif
}
static float n1_feat[N1_FEAT] N1_A16;         /* this token's features; with N1_SITE2 == 1 read again after the first pass */
#if N1_SITE2 == 2
static float n1_far[N1_FEAT] N1_A16;          /* the same filter over the second read's own values */
#endif
static void n1_engram(float *x, n1_state *s) {
    static const uint8_t bits[8] = N1_BANK_BITS;   /* log2 rows per bank, from the packed table */
    static const uint32_t salt[7] = { 0x47B55D71, 0xAE613E3B, 0x735A2D39, 0xE214C617, 0x236A71CD, 0xBBEF930D, 0x3107FAB9 };
    int p = s->n - 1; float *raw = s->raw[p & 3]; const int16_t *t = s->ids + p; uint32_t off = 0;
#ifdef N1_SDF
    const uint8_t *got = n1_asked(p < 1 ? 0 : p < 2 ? 1 : p < 3 ? 4 : 8);
#endif
#ifdef N1_HIRES
    n1_seen.active = p < 1 ? 0 : p < 2 ? 1 : p < 3 ? 4 : 8; n1_seen.gate = -1;
#endif
    for (int b = 0; b < 8; b++) { int order = b == 0 ? 2 : b < 4 ? 3 : 4; uint32_t r; uint8_t h[N1_ROW_BYTES];
        if (p < order - 1) { memset(raw + N1_ROW_W * b, 0, 4 * N1_ROW_W);
#if N1_SITE2 == 2
            memset(raw + N1_FEAT + N1_ROW_W * b, 0, 4 * N1_ROW_W);
#endif
        } else { if (!b) r = t[-1] * 2048 + t[0]; else { r = salt[b - 1]; for (int i = order - 1; i >= 0; i--) r = (r ^ (uint32_t)t[-i]) * 16777619u; r &= (1u << bits[b]) - 1; }
#ifdef N1_HIRES
            n1_seen.row[b] = r;
#endif
#ifdef N1_SDF
            if (got) memcpy(h, got + ((N1_ROW_BYTES + 7) & ~7) * b, N1_ROW_BYTES); else if (n1_stuck()) memset(h, 0, N1_ROW_BYTES); else      /* stuck card: finish the token on zeros, then the program stops with n1_err */
#endif
            n1_row(h, off + r);
#if N1_SITE2 == 2
            float v[N1_TAB_W]; n1_row_values(v, h); memcpy(raw + N1_ROW_W * b, v, 4 * N1_ROW_W); memcpy(raw + N1_FEAT + N1_ROW_W * b, v + N1_ROW_W, 4 * N1_ROW_W); }
#else
            n1_row_values(raw + N1_ROW_W * b, h); }
#endif
        off += 1u << bits[b]; }
    n1_mix(n1_feat, s, 0);
#if N1_SITE2 == 2
    n1_mix(n1_far, s, N1_FEAT);
#endif
    N1_TRACE("engram.feat", n1_crcf(n1_feat, N1_FEAT));
    n1_recall(x, n1_feat, n1_load(N1_NGRAM[0]), 1);
    N1_TRACE("engram.out", n1_crcf(x, 512));
}
/* append token, fill y[2048] (aligned to 16), return the greedy choice (lowest id wins a tie) */
static int n1_step(n1_state *s, int tok, float *y) {
    float *const x = N1_MF(0), *const z = N1_MF(0x800); int16_t *const q = N1_MH(0x5000); int p = s->n; if (p >= N1_WIN) { n1_err = "window full"; return 0; } if ((uintptr_t)y & 15) { n1_err = "y alignment"; return 0; }
    s->ids[p] = tok; s->n = p + 1;
#ifdef N1_SDF
    { uint32_t row[8]; n1_ask(row, n1_rows(s, row)); }      /* before the first cart read */
#endif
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
    for (int i = 0; i < N1_SITES; i++) {
#if N1_SITE2
        if (i == 5) {                            /* the second read, between the first pass and the second; see n1_second */
#if N1_SITE2 == 2
            n1_recall(x, n1_far, n1_second(), 0);
#else
            n1_recall(x, n1_feat, n1_second(), 0);
#endif
            n1_second_done(); N1_SITE(99); N1_TRACE("second.out", n1_crcf(x, 512));
        }
#endif
        n1_core(x, i % 5, i / 5, &s->kv[2 + i], p);
    }
#ifdef N1_QUIET
    if (n1_quiet) { n1_keep(x, 2, N1_SITES + 2, &s->kv[N1_SITES + 2], p); n1_rest(); return 0; }
#endif
    n1_dense(x, 2, N1_SITES + 2, &s->kv[N1_SITES + 2], p); N1_SITE(99); N1_TRACE("coda.out", n1_crcf(x, 512));
    float a = n1_rms(z, x, RES_FINAL_GAIN); if (a < 1e-8f) a = 1e-8f; a /= 8191.f; float inv = 1.f / a;
    for (int i = 0; i < 512; i++) q[i] = n1_ri(z[i] * inv);
    N1_TRACE("head.q", n1_crcs(q, 512)); n1_w8_go(N1_HEAD[0], q); for (int i = 0; i < 16; i++) n1_w8_get(y + 128 * i, i, a); n1_rest(); n1_peak(y, 2048); int m = 0; for (int i = 1; i < 2048; i++) if (y[i] > y[m]) m = i;
    return m;
}
#endif
#endif
