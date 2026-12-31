/* The CPU's float loops of a token, one pass each (fast_loops.py). The VR4300's
 * FPU is not pipelined, so what counts is loads, cache misses and extra passes. */
#ifndef T64_FAST_LOOPS_H
#define T64_FAST_LOOPS_H
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

typedef uint32_t fl_word __attribute__((__may_alias__));
/* One small copy of each: the unrolled forms push other code out of the 16 KB cache. */
#if defined(__GNUC__) && !defined(__clang__)
#define FL_SMALL static __attribute__((noinline,noclone,unused,optimize("O2","no-unroll-loops","no-peel-loops","no-tree-loop-distribute-patterns")))
#else
#define FL_SMALL static __attribute__((noinline,unused))
#endif

/* The value of largest magnitude, the first of equals. False for a subnormal,
 * an infinity or a NaN. */
static inline bool fl_peak(const float *x, unsigned n, float *peak)
{
    const fl_word *w = (const fl_word *)x;
    uint32_t top = 0, value = 0, small = 0;
    for (const fl_word *end = w + n; w != end; w += 2) {
        const uint32_t a = w[0], b = w[1], a2 = a << 1, b2 = b << 1;
        small |= a2 - 1u < 0xffffffu;
        small |= b2 - 1u < 0xffffffu;
        if (a2 > top) { top = a2; value = a; }
        if (b2 > top) { top = b2; value = b; }
    }
    memcpy(peak, &value, sizeof *peak);
    return !small && top < 0xff000000u;
}

/* Nearest integer in the low half of the word. */
static inline int16_t fl_code(float scaled)
{
    const float biased = scaled + 12582912.0f;
    uint32_t bits;
    memcpy(&bits, &biased, sizeof bits);
    return (int16_t)bits;
}

/* The scale that brings a slab of 256 to -127..127, or 0 for a slab of zeros. */
FL_SMALL bool fl_scale(float *restrict alpha, float *restrict inverse, const float *restrict x)
{
    float peak;
    if (!fl_peak(x, 256, &peak) || (peak != 0.0f && peak < 0x1p-119f && peak > -0x1p-119f)) return false;
    *inverse = peak != 0.0f ? -127.0f / peak : 0.0f;
    *alpha = peak != 0.0f ? 1.0f / *inverse : 0.0f;
    return true;
}

/* One slab of a Q4 input: 256 values to act[272] as tb_pk_prepare lays them
 * out, with the same bits. */
FL_SMALL bool fl_prepare_q4(int16_t *restrict act, float *restrict alpha, const float *restrict x)
{
    float inv;
    if (!fl_scale(alpha, &inv, x)) return false;
    int16_t *sums = act + 256;
    for (unsigned g = 0; g < 8; ++g) {
        int sum = 0;
        for (unsigned half = 0; half < 2; ++half, act += 8)
            for (unsigned p = 0; p < 8; ++p, ++act, x += 2) {
                const int even = fl_code(inv * x[0]), odd = fl_code(inv * x[1]);
                act[0] = (int16_t)odd;
                act[8] = (int16_t)(16 * even - odd);
                sum += even + odd;
            }
        sums[g] = (int16_t)sum;
    }
    return true;
}

/* The same for Q6: 256 codes, then -4 times the sum of each 16. */
FL_SMALL bool fl_prepare_q6(int8_t *restrict code, int16_t *restrict correction, float *restrict alpha,
                                 const float *restrict x)
{
    float inv;
    if (!fl_scale(alpha, &inv, x)) return false;
    for (unsigned g = 0; g < 16; ++g) {
        int sum = 0;
        for (unsigned p = 0; p < 16; p += 2, code += 2, x += 2) {
            const int a = fl_code(inv * x[0]), b = fl_code(inv * x[1]);
            code[0] = (int8_t)a;
            code[1] = (int8_t)b;
            sum += a + b;
        }
        correction[g] = (int16_t)(-4 * sum);
    }
    return true;
}

/* 32 values of a Q8 input at up to `limit`; one reciprocal in place of 32 divisions. */
FL_SMALL bool fl_prepare_q8(int16_t *restrict code, float *restrict scale, const float *restrict x, int limit)
{
    float peak;
    if (!fl_peak(x, 32, &peak)) return false;
    if (peak < 0.0f) peak = -peak;
    if (peak != 0.0f && peak < 0x1p-126f * (float)limit) return false;
    *scale = peak / (float)limit;
    const float inv = peak != 0.0f ? (float)limit / peak : 0.0f;
    for (unsigned c = 0; c < 32; c += 2) {
        const int16_t a = fl_code(inv * x[c]), b = fl_code(inv * x[c + 1]);
        code[c] = a;
        code[c + 1] = b;
    }
    return true;
}

FL_SMALL void fl_swap(uint8_t *bytes, unsigned n)
{
    for (fl_word *w = (fl_word *)bytes, *end = w + n; w != end; ++w) {
        const uint8_t *b = (const uint8_t *)w;
        *w = (uint32_t)b[0] | (uint32_t)b[1] << 8 | (uint32_t)b[2] << 16 | (uint32_t)b[3] << 24;
    }
}

/* A whole line that is about to be written need not be read first. */
static inline void fl_claim(void *line)
{
#ifdef __mips__
    __asm__ volatile("cache 0x0d,0(%0)" :: "r"(line) : "memory");
#else
    (void)line;
#endif
}

/* x = state / rms(state) * weights. x starts a cache line. n is a multiple of 4. */
static inline void fl_norm(const float *restrict state, const float *restrict weights, float *restrict x,
                           unsigned n, float inverse)
{
    for (unsigned i = 0; i < n; i += 4) {
        fl_claim(x + i);
        x[i] = state[i] * inverse * weights[i];
        x[i + 1] = state[i + 1] * inverse * weights[i + 1];
        x[i + 2] = state[i + 2] * inverse * weights[i + 2];
        x[i + 3] = state[i + 3] * inverse * weights[i + 3];
    }
}

static inline void fl_combine(float *restrict state, const float *restrict a, const float *restrict p, unsigned n)
{
    const float *b = a + n, *c = b + n, *d = c + n;
    const float pa = p[0], pb = p[1], pc = p[2], pd = p[3];
    for (unsigned i = 0; i < n; i += 2) {
        const float s = pa * a[i] + pb * b[i] + pc * c[i] + pd * d[i];
        const float t = pa * a[i + 1] + pb * b[i + 1] + pc * c[i + 1] + pd * d[i + 1];
        state[i] += s;
        state[i + 1] += t;
    }
}
#endif
/* Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c */
