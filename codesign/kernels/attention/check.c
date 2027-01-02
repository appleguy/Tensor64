// Exact words for a test: each stage for 4 queries on one plane. check SEED COUNT > cases.txt, decimal, one named array a line.
#include <stdio.h>
#include <stdlib.h>
#include "reference.h"
#define SHOW(name, x, n) do { printf("%s", name); for (int i_ = 0; i_ < (n); ++i_) printf(" %ld", (long)(x)[i_]); puts(""); } while (0)
static uint32_t state; static int32_t sample(int bits) { state = state * 1664525u + 1013904223u; int32_t x = (int32_t)state >> (32 - bits); state = state * 1664525u + 1013904223u; return x >> (state >> 30); }
int main(int argc, char **argv) {
    (void)argc; static struct att_plane pl; state = atoi(argv[1]); int count = atoi(argv[2]); int16_t a[64], b[64], m[64], w[ATT_MAX]; int32_t x[64], y[64], s[ATT_MAX], o[64];
    for (int n = 0; n < count; ++n) { att_table(a, b, n, 10000); for (int i = 0; i < 64; ++i) { x[i] = sample(26); y[i] = sample(25); } att_append(&pl, n, x, -22, y, -23, a, b); }
    printf("count %d\n", count); SHOW("key", &pl.key[0][0], count * 64); SHOW("key_scale", pl.key_scale, count); SHOW("value", &pl.value[0][0], count * 64); SHOW("value_scale", pl.value_scale, count);
    for (int h = 0; h < 4; ++h) {
        for (int i = 0; i < 64; ++i) x[i] = sample(26 - h);
        int up = att_prepare(m, x, -22, a, b); uint32_t sum; printf("query %d up %d\n", h, up); SHOW("raw", x, 64); SHOW("rotated", m, 64);
        att_score(s, pl.key, pl.key_scale, count, m, up); SHOW("score", s, count);
        int vs = att_weights(w, &sum, s, pl.value_scale, count); printf("sum %u value_shift %d\n", sum, vs); SHOW("weight", w, count);
        att_values(o, pl.value, w, count); SHOW("value_sum", o, 64);
        for (int g = 0; g < 2; ++g) { struct att_group t; att_output(&t, o + 32 * g); printf("group %d shift %d reciprocal %d\n", g, t.shift, t.reciprocal); SHOW("code", t.code, 32); }
    }
}
