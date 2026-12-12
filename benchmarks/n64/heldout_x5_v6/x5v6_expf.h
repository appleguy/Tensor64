/* Bit-exact faster t64_expf() and softmax weight codes (build_cdb3_console.py --fast-exp, and --cpu-fast 6).
 * Host test: test_x5v6_expf.c (every float in the exp range; random, tied, huge and underflowing softmax rows).
 *
 * exp: same operations and roundings as t64_expf() in t64_kernels.h, except
 *  - n = round(y) comes from adding 1.5*2^23 (a float add rounds to nearest even, as round.w.s does), and
 *  - p*2^n adds n to p's exponent field: p is in [0.7, 1.42] and n >= -124, so the product is normal and exact.
 * The assembly leaves out the nop GCC puts after every mul.s; another instruction still separates the multiplies. */
#ifndef X5V6_EXPF_H
#define X5V6_EXPF_H
#include <stdint.h>
/* -86 <= x <= 87 */
static inline float x5v6_expf_core(float x) {
    const float A = 0x1.715476p+0f, M = 12582912.0f, L = 0x1.62e43p-1f, c7 = 0x1.a01a02p-13f, c6 = 0x1.6c16c2p-10f,
        c5 = 0x1.111112p-7f, c4 = 0x1.555556p-5f, c3 = 0x1.555556p-3f, c2 = 0.5f, c1 = 1.0f;
#ifdef __mips__
    float y, p; int32_t n, b;
    __asm__("mul.s %[y],%[x],%[A]\n\tadd.s %[p],%[y],%[M]\n\tmfc1 %[n],%[p]\n\tsub.s %[p],%[p],%[M]\n\t"
            "sub.s %[y],%[y],%[p]\n\tmul.s %[y],%[y],%[L]\n\tsll %[n],%[n],23\n\tmul.s %[p],%[y],%[c7]\n\t"
            "add.s %[p],%[p],%[c6]\n\tmul.s %[p],%[p],%[y]\n\tadd.s %[p],%[p],%[c5]\n\tmul.s %[p],%[p],%[y]\n\t"
            "add.s %[p],%[p],%[c4]\n\tmul.s %[p],%[p],%[y]\n\tadd.s %[p],%[p],%[c3]\n\tmul.s %[p],%[p],%[y]\n\t"
            "add.s %[p],%[p],%[c2]\n\tmul.s %[p],%[p],%[y]\n\tadd.s %[p],%[p],%[c1]\n\tmul.s %[p],%[p],%[y]\n\t"
            "add.s %[p],%[p],%[c1]\n\tmfc1 %[b],%[p]\n\taddu %[b],%[b],%[n]\n\tmtc1 %[b],%[p]"
            : [y] "=&f"(y), [p] "=&f"(p), [n] "=&r"(n), [b] "=&r"(b)
            : [x] "f"(x), [A] "f"(A), [M] "f"(M), [L] "f"(L), [c7] "f"(c7), [c6] "f"(c6), [c5] "f"(c5), [c4] "f"(c4),
              [c3] "f"(c3), [c2] "f"(c2), [c1] "f"(c1));
    return p;
#else
    union { float f; uint32_t u; } n, b;
    float y = x * A; n.f = y + M;
    float r = (y - (n.f - M)) * L, p = c7;
    p = p * r + c6; p = p * r + c5; p = p * r + c4; p = p * r + c3; p = p * r + c2; p = p * r + c1; p = p * r + c1;
    b.f = p; b.u += n.u << 23;
    return b.f;
#endif
}
static inline float x5v6_expf(float x) {
    if (x < -86.0f) return 0.0f;
    if (x > 87.0f) x = 87.0f;
    return x5v6_expf_core(x);
}
#ifdef __mips__
static inline float x5v6_absf(float x) { float y; __asm__("abs.s %0,%1" : "=f"(y) : "f"(x)); return y; }
static inline int32_t x5v6_roundf(float x) { union { float f; int32_t i; } w; __asm__("round.w.s %0,%1" : "=f"(w.f) : "f"(x)); return w.i; }
#else
#include <math.h>
static inline float x5v6_absf(float x) { return fabsf(x); }
static inline int32_t x5v6_roundf(float x) { return (int32_t)rintf(x); }
#endif
/* sc[0..n) holds scores on entry (destroyed), mxs their maximum; vs > 0 the value scales; av is scratch.
 * Writes the codes e_step() computes -- w = (exp(sc-mxs)/sum)*vs, ws = max(w)/32767, code = round(w/ws) -- and returns ws.
 * One multiply per code instead of two divides: the estimate is within 0.02 of w/ws (a few ulp of at most 32767), so it
 * rounds to the same code unless its fraction is within 0.02 of one half; those few use the original divides. */
static inline float x5v6_softmax_codes(float *restrict sc, float *restrict av, unsigned n, float mxs,
                                       const float *restrict vs, int16_t *restrict o) {
    const float M = 12582912.0f;
    float sum = 0.0f, best = -1.0f, low = -1.0f;
    unsigned at = 0, tie = 0;
    for (unsigned t = 0; t < n; ++t) {
        float x = sc[t] - mxs, e = x < -86.0f ? 0.0f : x5v6_expf_core(x);
        sc[t] = e; sum = sum + e;
        e = e * vs[t]; av[t] = e;
        if (__builtin_expect(e > low, 0)) {       /* a new maximum, or too close to it to rank without the divides */
            tie = !(e > best * 1.000002f);
            if (e > best) { best = e; at = t; low = e * 0.999998f; }
        }
    }
    float maxw = (sc[at] / sum) * vs[at];
    if (tie) for (unsigned t = 0; t < n; ++t) { float w = (sc[t] / sum) * vs[t]; if (w > maxw) maxw = w; }
    float ws = maxw / 32767.0f;
    if (ws < 1e-12f) ws = 1e-12f;
    float inv = (best > 1e-20f && ws > 1e-12f) ? 1.0f / (ws * sum) : 0.0f;
    if (inv == 0.0f) {
        for (unsigned t = 0; t < n; ++t) o[t] = (int16_t)x5v6_roundf(((sc[t] / sum) * vs[t]) / ws);
        return ws;
    }
    for (unsigned t = 0; t < n; ++t) {
        float q = av[t] * inv;
        union { float f; int32_t i; } c; c.f = q + M;
        o[t] = (int16_t)c.i;
        if (__builtin_expect(x5v6_absf(q - (c.f - M)) > 0.48f, 0))
            o[t] = (int16_t)x5v6_roundf(((sc[t] / sum) * vs[t]) / ws);
    }
    return ws;
}
#endif
