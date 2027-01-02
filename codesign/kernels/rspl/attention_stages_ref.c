/* Fixtures for the independent integer attention reference. */
#include <stdio.h>
#include <stdlib.h>
#include "../attention/reference.h"

#define SHOW(name, x, n) do { \
    printf("%s", name); \
    for (int i = 0; i < (n); ++i) printf(" %ld", (long)(x)[i]); \
    puts(""); \
} while (0)

static uint32_t state;

static int32_t sample(void) {
    state = state * UINT32_C(1664525) + UINT32_C(1013904223);
    return (int32_t)state;
}

int main(int argc, char **argv) {
    if (argc != 6) return 2;
    state = strtoul(argv[1], NULL, 0);
    int count = atoi(argv[2]), queries = atoi(argv[3]), edge = atoi(argv[4]);
    double base = strtod(argv[5], NULL);
    if (count < 1 || count > ATT_MAX || queries < 1 || queries > 4) return 2;
    static struct att_plane plane;
    int16_t a[ATT_DIM], b[ATT_DIM];
    int32_t key[ATT_DIM], val[ATT_DIM], exponents[2] = {-22, -23};
    if (edge == 2) {
        exponents[0] = 16;
        exponents[1] = -46;
    }
    for (int n = 0; n < count; ++n) {
        att_table(a, b, n, base);
        for (int f = 0; f < ATT_DIM; ++f) {
            key[f] = sample() >> 6;
            val[f] = sample() >> 7;
            if (edge == 1) {
                key[f] = f & 1 ? INT32_MIN : INT32_MAX;
                val[f] = f & 2 ? INT32_MIN : INT32_MAX;
            } else if (edge == 3) {
                key[f] = 0;
                val[f] = 0;
            }
        }
        att_append(&plane, n, key, exponents[0], val, exponents[1], a, b);
    }
    SHOW("key_raw", key, ATT_DIM);
    SHOW("value_raw", val, ATT_DIM);
    SHOW("exponents", exponents, 2);
    SHOW("rotate_a", a, ATT_DIM);
    SHOW("rotate_b", b, ATT_DIM);
    SHOW("key", plane.key[count-1], ATT_DIM);
    SHOW("value", plane.value[count-1], ATT_DIM);
    SHOW("key_scale", plane.key_scale, count);
    SHOW("value_scale", plane.value_scale, count);
    SHOW("values", &plane.value[0][0], count * ATT_DIM);
    for (int q = 0; q < queries; ++q) {
        int32_t raw[ATT_DIM], s[ATT_MAX], o[ATT_DIM];
        int16_t m[ATT_DIM], w[ATT_MAX];
        for (int f = 0; f < ATT_DIM; ++f)
            raw[f] = edge == 1 ? (f & 1 ? INT32_MIN : INT32_MAX) : sample() >> 7;
        int up = att_prepare(m, raw, -22, a, b);
        att_score(s, plane.key, plane.key_scale, count, m, up);
        if (edge == 1) {
            s[0] = INT32_MIN;
            s[count-1] = INT32_MAX;
        }
        uint32_t sum;
        int vs = att_weights(w, &sum, s, plane.value_scale, count);
        int32_t receipt[] = {(int32_t)sum, vs};
        att_values(o, plane.value, w, count);
        SHOW("query_raw", raw, ATT_DIM);
        SHOW("query_normalized", m, ATT_DIM);
        printf("up %d\n", up);
        SHOW("scores", s, count);
        SHOW("weights", w, count);
        SHOW("weight_receipt", receipt, 2);
        SHOW("value_sum", o, ATT_DIM);
        for (int g = 0; g < ATT_DIM; g += 32) {
            struct att_group x;
            att_output(&x, o + g);
            SHOW("code", x.code, 32);
            printf("code_receipt %d %d\n", x.shift, x.reciprocal);
        }
    }
    return 0;
}
