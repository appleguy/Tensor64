/* Independent reference for the activation image and its packed output. */
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

enum { GROUP = 128, TABLE = 513 };

static int32_t shift_for(const int32_t *x)
{
    int32_t magnitude = 0;
    for (int i = 0; i < GROUP; ++i) {
        const int32_t folded = x[i] < 0 ? ~x[i] : x[i];
        magnitude |= folded;
    }
    int bits = 0;
    while (magnitude) {
        ++bits;
        magnitude >>= 1;
    }
    return bits > 30 ? 0 : bits > 16 ? 30 - bits : 14;
}

static int32_t mantissa(int32_t x, int32_t shift)
{
    return ((int64_t)x * (INT64_C(1) << shift)) >> 16;
}

static unsigned sigmoid(int32_t gate, int exponent, const uint16_t *table)
{
    int shift = exponent + 15;
    int64_t q = shift < 0 ? gate >> -shift : (int64_t)gate * (INT64_C(1) << shift);
    if (q >= 524288) return 32768;
    if (q <= -524288) return 0;
    q += 524288;
    unsigned index = q / 2048, frac = q % 2048;
    return (table[index] * (2048 - frac) + table[index + 1] * frac + 1024) / 2048;
}

static void emit(const int32_t *gate, const int32_t *up, int ge, int ue, const uint16_t *table)
{
    int gs = shift_for(gate), us = shift_for(up);
    int32_t product[GROUP];
    for (int i = 0; i < GROUP; ++i) {
        int32_t g = mantissa(gate[i], gs);
        int32_t u = mantissa(up[i], us);
        int32_t s = sigmoid(gate[i], ge, table);
        product[i] = ((g * s + 16384) >> 15) * u;
    }
    int ps = shift_for(product), peak = 0;
    for (int i = 0; i < GROUP; ++i) {
        product[i] = mantissa(product[i], ps);
        if (abs(product[i]) > peak) peak = abs(product[i]);
    }
    int reciprocal = peak ? (2047 << 15) / peak : 0;
    if (reciprocal > 32767) reciprocal = 32767;
    printf("result");
    for (int i = 0; i < GROUP; ++i) printf(" %d", (product[i] * reciprocal + 16384) >> 15);
    printf(" %d %d\n", ge + ue + 63 - gs - us - ps, reciprocal);
}

static uint32_t sample(uint32_t *state)
{
    *state = *state * 1664525u + 1013904223u;
    return *state;
}

int main(int argc, char **argv)
{
    if (argc != 6) return 2;
    uint32_t seed = strtoul(argv[1], NULL, 10);
    int count = atoi(argv[2]), ge = atoi(argv[3]), ue = atoi(argv[4]), edge = atoi(argv[5]);
    if (count < 1 || ge < -46 || ge > 16 || ue < -46 || ue > 16) return 2;
    uint16_t table[TABLE];
    for (int i = 0; i < TABLE; ++i) {
        int n = (int)lrint(32768.0 / (1.0 + exp(16.0 - i / 16.0)));
        table[i] = n > 32767 ? 32767 : n;
    }
    for (int base = 0; base < count; base += GROUP) {
        int32_t gate[GROUP] = {0}, up[GROUP] = {0};
        for (int i = 0; i < GROUP && base + i < count; ++i) {
            gate[i] = (int32_t)sample(&seed) >> 5;
            up[i] = (int32_t)sample(&seed) >> 6;
            if (edge == 1) {
                const int32_t bounds[] = {INT32_MIN, INT32_MAX, -1, 0, 1, -(16 << 20), 16 << 20,
                                          -(16 << 20) + 1, (16 << 20) - 1, 1 << 20, -(1 << 20)};
                gate[i] = bounds[i % 11];
                up[i] = bounds[(3 * i + 1) % 11];
            }
            if (edge == 2) gate[i] = up[i] = 0;
        }
        printf("gate");
        for (int i = 0; i < GROUP; ++i) printf(" %" PRId32, gate[i]);
        printf("\nup");
        for (int i = 0; i < GROUP; ++i) printf(" %" PRId32, up[i]);
        puts("");
        emit(gate, up, ge, ue, table);
    }
}
