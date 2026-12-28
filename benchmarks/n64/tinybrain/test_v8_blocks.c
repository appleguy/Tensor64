#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static inline float scale_of(const uint8_t *p)
{
    const unsigned h = p[0] | ((unsigned)p[1] << 8);
    const unsigned mantissa = h & 1023, exponent = (h >> 10) & 31;
    float value = exponent == 0 ? ldexpf((float)mantissa, -24)
                 : exponent == 31 ? (mantissa ? NAN : INFINITY)
                 : ldexpf((float)(1024 + mantissa), (int)exponent - 25);
    return h & 0x8000 ? -value : value;
}

#include "v8_blocks.h"

enum { COLS = 768 };
typedef void (*decode_fn)(const uint8_t *, float *);
typedef float (*dot_fn)(const uint8_t *, const float *, int);

static void check_row(int bytes, decode_fn decode, dot_fn dot,
                      const uint8_t *row, const float *expected)
{
    float x[COLS], lanes[4] = {0}, magnitude = 0.0f;
    double precise = 0;
    for (int i = 0; i < COLS; ++i) {
        x[i] = ((i * 29 % 137) - 69) / 71.0f;
        const float term = x[i] * expected[i];
        lanes[i & 3] += term;
        precise += (double)x[i] * expected[i];
        magnitude += fabsf(term);
    }
    for (int start = 0; start < COLS; start += 256) {
        float guarded[258];
        guarded[0] = guarded[257] = 1234.5f;
        decode(row + (start / 256) * bytes, guarded + 1);
        assert(guarded[0] == 1234.5f && guarded[257] == 1234.5f);
        assert(memcmp(guarded + 1, expected + start, 256 * sizeof(float)) == 0);
    }
    const float got = dot(row, x, COLS);
    assert(got == (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]));
    assert(fabs((double)got - precise) <= 0.00002 * magnitude);
    for (int i = 0; i < COLS; ++i) {
        memset(x, 0, sizeof(x));
        x[i] = -0.375f;
        assert(dot(row, x, COLS) == x[i] * expected[i]);
    }
}

static void synthetic(void)
{
    uint8_t raw4[3 * 144 + 1] = {0}, raw6[3 * 210 + 1] = {0};
    float expected4[COLS], expected6[COLS];
    for (int k = 0; k < 3; ++k) {
        uint8_t *b4 = raw4 + 1 + k * 144, *b6 = raw6 + 1 + k * 210;
        /* Q4 d={1,-1,subnormal}, dmin=1/4. Q6 uses the same d. */
        b4[0] = b6[208] = k == 2 ? 1 : 0;
        b4[1] = b6[209] = k == 2 ? 0 : (k == 1 ? 0xbc : 0x3c);
        b4[3] = 0x34;
        const float d = k == 2 ? 0x1p-24f : (k == 1 ? -1.0f : 1.0f);
        for (int g = 0; g < 8; ++g) {
            const unsigned s = (g * 17 + 7 * k) % 64;
            const unsigned m = (63 + g * 23 + k) % 64;
            if (g < 4) {
                b4[4 + g] |= s;
                b4[8 + g] |= m;
            } else {
                b4[g] |= (s & 48) << 2;
                b4[g + 4] |= (m & 48) << 2;
                b4[8 + g] = ((m & 15) << 4) | (s & 15);
            }
            for (int j = 0; j < 32; ++j) {
                const unsigned q = (j * 5 + g * 3 + k) % 16;
                b4[16 + (g / 2) * 32 + j] |= q << (4 * (g % 2));
                expected4[k * 256 + g * 32 + j] = d * s * q - 0.25f * m;
            }
        }
        for (int h = 0; h < 2; ++h) {
            for (int t = 0; t < 32; ++t) {
                for (int lane = 0; lane < 4; ++lane) {
                    const int g = h * 8 + lane * 2 + t / 16;
                    const unsigned q = (t * 11 + lane * 17 + h * 13 + k) % 64;
                    const int s = ((g * 17 + k * 31) & 255) - 128;
                    b6[192 + g] = (uint8_t)s;
                    b6[h * 64 + (lane % 2) * 32 + t] |= (q & 15) << ((lane / 2) * 4);
                    b6[128 + h * 32 + t] |= (q >> 4) << (lane * 2);
                    expected6[k * 256 + h * 128 + lane * 32 + t] = (d * s) * ((int)q - 32);
                }
            }
        }
    }
    assert(tb_v8_dot_q4(NULL, NULL, 0) == 0 && tb_v8_dot_q6(NULL, NULL, 0) == 0);
    check_row(144, tb_v8_decode_q4, tb_v8_dot_q4, raw4 + 1, expected4);
    check_row(210, tb_v8_decode_q6, tb_v8_dot_q6, raw6 + 1, expected6);
}

int main(int argc, char **argv)
{
    synthetic();
    puts("Q4_K/Q6_K synthetic decode, dot, one-hot and guards PASS");
    if (argc == 1)
        return 0;
    assert(argc == 2 && strcmp(argv[1], "--blocks-le") == 0);
    /* Each oracle record is type ('4'/'6'), three GGUF blocks, then 768 LE f32. */
    unsigned counts[2] = {0};
    int kind;
    while ((kind = getchar()) != EOF) {
        assert(kind == '4' || kind == '6');
        const int q4 = kind == '4', bytes = q4 ? 144 : 210;
        uint8_t raw[3 * 210], le[COLS * 4];
        float expected[COLS];
        assert(fread(raw, bytes, 3, stdin) == 3);
        assert(fread(le, 4, COLS, stdin) == COLS);
        for (int i = 0; i < COLS; ++i) {
            const uint8_t *p = le + i * 4;
            const uint32_t bits = p[0] | ((uint32_t)p[1] << 8) |
                                  ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
            memcpy(expected + i, &bits, sizeof(bits));
        }
        check_row(bytes, q4 ? tb_v8_decode_q4 : tb_v8_decode_q6,
                  q4 ? tb_v8_dot_q4 : tb_v8_dot_q6, raw, expected);
        ++counts[!q4];
    }
    assert(!ferror(stdin) && counts[0] && counts[1]);
    printf("GGUF/llama.cpp rows Q4_K=%u Q6_K=%u PASS\n", counts[0], counts[1]);
}
