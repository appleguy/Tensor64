/* cc -O3 -std=gnu11 -ffp-contract=off test_x5v6_expf.c -lm && ./a.out   (arm64 hosts; FPCR.FZ stands in for FCR31.FS) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "../kernels/t64_kernels.h"
#include "x5v6_expf.h"
static uint32_t bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float ref(const float *in, unsigned n, float mxs, const float *vs, int16_t *o) {   /* e_step() */
    static float sc[256]; float sum = 0.0f, maxw = 0.0f;
    for (unsigned t = 0; t < n; t++) { sc[t] = t64_expf(in[t] - mxs); sum = sum + sc[t]; }
    for (unsigned t = 0; t < n; t++) { float w = (sc[t] / sum) * vs[t]; sc[t] = w; if (w > maxw) maxw = w; }
    float ws = maxw / 32767.0f; if (ws < 1e-12f) ws = 1e-12f;
    for (unsigned t = 0; t < n; t++) { long c = lrintf(sc[t] / ws); if (c < 0) c = 0; if (c > 32767) c = 32767; o[t] = (int16_t)c; }
    return ws;
}
static double u01(void) { return (double)(random() & 0x7fffffff) / 2147483647.0; }
int main(void) {
#ifdef __aarch64__
    uint64_t fpcr; __asm__("mrs %0,fpcr" : "=r"(fpcr)); __asm__("msr fpcr,%0" :: "r"(fpcr | (1u << 24)));
#endif
    unsigned long long exps = 0, rows = 0, codes = 0, bad = 0;
    for (unsigned long long k = 0; k <= 0xffffffffu; ++k) {
        uint32_t u = (uint32_t)k; float x; memcpy(&x, &u, 4);
        if (x != x || fabsf(x) > 1e4f) { if (!(fabsf(x) <= 3e38f)) continue; }
        ++exps;
        if (bits(t64_expf(x)) != bits(x5v6_expf(x))) { if (bad++ < 5) printf("exp %a\n", x); }
    }
    static float in[256], sc[256], av[256], vs[256]; static int16_t a[256], b[256];
    for (unsigned it = 0; it < 4000000; ++it) {
        unsigned kind = it % 8, n = 1 + (unsigned)random() % 256;
        float spread = kind == 0 ? 10.f : kind == 1 ? 40.f : kind == 2 ? 300.f : kind == 3 ? 1e-4f : kind == 4 ? 0.f : 20.f;
        float mx = -3.4e38f, base = kind == 5 ? 1e6f : 0.f;
        float vbase = kind == 6 ? 1e-12f : kind == 7 ? 1e-30f : 0.01f;
        for (unsigned t = 0; t < n; ++t) {
            in[t] = base + (float)(u01() * spread); if (t && random() % 16 == 0) in[t] = in[random() % t];
            vs[t] = vbase * (float)exp2(u01() * (it % 3 == 0 ? 12 : it % 3 == 1 ? 1 : 0)); if (t && random() % 4 == 0) vs[t] = vs[t-1];
            if (in[t] > mx) mx = in[t];
        }
        memcpy(sc, in, sizeof sc);
        float wa = ref(in, n, mx, vs, a), wb = x5v6_softmax_codes(sc, av, n, mx, vs, b);
        ++rows; codes += n;
        if (bits(wa) != bits(wb) || memcmp(a, b, n * 2)) { if (bad++ < 10) printf("softmax kind=%u n=%u it=%u\n", kind, n, it); }
    }
    printf("exp inputs %llu, softmax rows %llu, codes %llu, mismatches %llu\n", exps, rows, codes, bad);
    return bad != 0;
}
